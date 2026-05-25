"""DiffuScene CPU-only inference wrapper.

Loads pretrained DDPM weights to generate furniture layouts for bedroom,
living-room, and dining-room scenes. Falls back gracefully to empty list
on any failure so rules-based placement can handle the room instead.

Memory note: Each model is ~300MB on disk, ~600MB in RAM when loaded as
float32 tensors. To avoid OOM in memory-constrained environments the model
is loaded fresh per call and explicitly freed after inference (no caching).
"""
from __future__ import annotations

import gc
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

log = logging.getLogger(__name__)

_HERE = Path(__file__).parent
_DIFFUSCENE_DIR = _HERE.parent.parent.parent / "third_party" / "diffuscene"
_WEIGHTS_DIR = _HERE.parent.parent / "weights" / "diffuscene"
_STATS_DIR = _WEIGHTS_DIR / "3d_front_processed"
_MODELS_DIR = _WEIGHTS_DIR / "pretrained_models"
_CONFIGS_DIR = _DIFFUSCENE_DIR / "config" / "uncond"

# Minimum free memory (bytes) required before attempting DiffuScene inference.
# Each model needs ~600MB to load; 800MB gives headroom for inference buffers.
_MIN_FREE_BYTES = 800 * 1024 * 1024

# (config_yaml, stats_subdir, weight_file, n_classes)
_ROOM_CONFIGS: dict[str, tuple[Path, Path, Path, int]] = {
    "bedroom": (
        _CONFIGS_DIR / "diffusion_bedrooms_instancond_lat32_v.yaml",
        _STATS_DIR / "bedrooms_objfeats_32_64",
        _MODELS_DIR / "bedrooms_uncond" / "model_30000",
        23,
    ),
    "living_room": (
        _CONFIGS_DIR / "diffusion_livingrooms_instancond_lat32_v.yaml",
        _STATS_DIR / "livingrooms_objfeats_32_64",
        _MODELS_DIR / "livingrooms_uncond" / "model_96000",
        26,
    ),
    "dining_room": (
        _CONFIGS_DIR / "diffusion_livingrooms_instancond_lat32_v.yaml",
        _STATS_DIR / "diningrooms_objfeats_32_64",
        _MODELS_DIR / "diningrooms_uncond" / "model_82000",
        26,
    ),
}

_SKIP_CLASSES = frozenset(["ceiling_lamp", "pendant_lamp"])


@dataclass
class GeneratedItem:
    category: str
    x: float        # meters relative to room center (DiffuScene X-axis)
    y: float        # meters relative to room center (DiffuScene Z-axis → our Y)
    height: float   # meters above floor (DiffuScene Y-axis, informational)
    size_x: float   # meters
    size_z: float   # meters
    angle_rad: float


def _descale(x: np.ndarray, mn: np.ndarray, mx: np.ndarray) -> np.ndarray:
    return (x + 1) / 2 * (mx - mn) + mn


def _free_memory_bytes() -> int:
    """Return available system memory in bytes (Linux /proc/meminfo)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return _MIN_FREE_BYTES  # assume enough if we can't check


def generate_items(room_type: str, seed: int = 0) -> list[GeneratedItem]:
    """Run DiffuScene inference for a room type.

    Loads the model, runs inference, then immediately frees the model to
    reclaim memory. Returns [] on any failure or when memory is too low.
    """
    if room_type not in _ROOM_CONFIGS:
        return []

    # Memory gate: skip inference if free RAM is below the safety threshold
    free = _free_memory_bytes()
    if free < _MIN_FREE_BYTES:
        log.warning(
            "DiffuScene skipped for %s: only %dMB free (need %dMB)",
            room_type, free // (1024 * 1024), _MIN_FREE_BYTES // (1024 * 1024),
        )
        return []

    config_path, stats_dir, weight_file, n_classes = _ROOM_CONFIGS[room_type]

    if not weight_file.exists():
        log.warning("DiffuScene weights missing for %s: %s", room_type, weight_file)
        return []
    if not (stats_dir / "dataset_stats.txt").exists():
        log.warning("DiffuScene stats missing for %s", room_type)
        return []

    network = None
    try:
        ds_path = str(_DIFFUSCENE_DIR)
        if ds_path not in sys.path:
            sys.path.insert(0, ds_path)

        from scene_synthesis.networks import build_network  # type: ignore

        with open(config_path) as f:
            config = yaml.safe_load(f)

        # Patch the hardcoded cluster path to our local stats file
        config["network"]["diffusion_kwargs"]["train_stats_file"] = str(
            stats_dir / "dataset_stats.txt"
        )

        log.info("DiffuScene: loading network for %s (%dMB free)", room_type, free // (1024 * 1024))
        network, _, _ = build_network(
            input_dims=None,
            n_classes=n_classes,
            config=config,
            weight_file=str(weight_file),
            device="cpu",
        )
        network.eval()

        with open(stats_dir / "dataset_stats.txt") as f:
            stats = json.load(f)

        torch.manual_seed(seed)
        room_mask = torch.zeros(1, 1, 64, 64)
        with torch.no_grad():
            raw = network.generate_layout(
                room_mask=room_mask,
                num_points=config["network"]["sample_num_points"],
                point_dim=config["network"]["point_dim"],
                device="cpu",
                clip_denoised=False,
                batch_seeds=torch.arange(seed, seed + 1),
            )

        items = _post_process(raw, stats)
        log.info("DiffuScene: generated %d items for %s", len(items), room_type)
        return items

    except Exception:
        log.exception("DiffuScene inference failed for %s", room_type)
        return []

    finally:
        # Always free the model to reclaim ~600MB of RAM
        if network is not None:
            del network
        gc.collect()


def _post_process(raw: dict, stats: dict) -> list[GeneratedItem]:
    class_labels_list = [l for l in stats["class_labels"] if l not in ("start", "end")]

    trans_min = np.array(stats["bounds_translations"][:3])
    trans_max = np.array(stats["bounds_translations"][3:])
    size_min = np.array(stats["bounds_sizes"][:3])
    size_max = np.array(stats["bounds_sizes"][3:])

    n_items = raw["translations"].shape[1]
    if n_items == 0:
        return []

    translations = _descale(raw["translations"][0].numpy(), trans_min, trans_max)
    sizes = _descale(raw["sizes"][0].numpy(), size_min, size_max)
    angles_np = raw["angles"][0].numpy()
    angles = np.arctan2(angles_np[:, 1], angles_np[:, 0])
    class_ids = np.argmax(raw["class_labels"][0].numpy(), axis=-1)

    items: list[GeneratedItem] = []
    for i in range(n_items):
        cls_id = int(class_ids[i])
        category = class_labels_list[cls_id] if cls_id < len(class_labels_list) else None
        if category is None or category in _SKIP_CLASSES:
            continue
        tx, ty, tz = translations[i]
        sx, _sy, sz = sizes[i]
        items.append(GeneratedItem(
            category=category,
            x=float(tx),
            y=float(tz),       # DiffuScene Z → our Y floor plane
            height=float(ty),
            size_x=float(sx),
            size_z=float(sz),
            angle_rad=float(angles[i]),
        ))

    return items
