"""PBR material assignment and texture loading for glTF export."""
from __future__ import annotations

import os
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# ── Room-type → material keys ──────────────────────────────────────────────────

ROOM_MATERIALS: dict[str, dict[str, str]] = {
    "bedroom":     {"floor": "wood_oak",        "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "living_room": {"floor": "wood_herringbone", "wall": "paint_beige",     "ceiling": "ceiling_wood"},
    "kitchen":     {"floor": "tile_hexagonal",   "wall": "tile_subway",     "ceiling": "ceiling_wood"},
    "bath":        {"floor": "tile_white_marble","wall": "tile_subway",     "ceiling": "ceiling_wood"},
    "dining":      {"floor": "wood_herringbone", "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "office":      {"floor": "wood_oak",         "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "study":       {"floor": "wood_oak",         "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "hallway":     {"floor": "wood_oak",         "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "entry":       {"floor": "tile_hexagonal",   "wall": "paint_beige",     "ceiling": "ceiling_wood"},
    "storage":     {"floor": "tile_hexagonal",   "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "balcony":     {"floor": "tile_hexagonal",   "wall": "paint_beige",     "ceiling": "ceiling_wood"},
    "outdoor":     {"floor": "tile_hexagonal",   "wall": "paint_beige",     "ceiling": "ceiling_wood"},
    "garage":      {"floor": "tile_hexagonal",   "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "nursery":     {"floor": "wood_oak",         "wall": "paint_white",     "ceiling": "ceiling_wood"},
    "_default":    {"floor": "wood_oak",         "wall": "paint_white",     "ceiling": "ceiling_wood"},
}

# UV tiling: how many texture repeats per metre
UV_TILING: dict[str, float] = {
    "wood_oak":         0.5,   # ~2m plank repeat
    "wood_herringbone": 0.6,
    "tile_white_marble":0.3,
    "tile_hexagonal":   1.5,
    "paint_white":      0.25,
    "paint_beige":      0.25,
    "tile_subway":      2.0,
    "ceiling_white":    0.25,
    "ceiling_wood":     0.4,   # wood planks on ceiling, ~1 repeat per 2.5m
}

# ── Asset catalog path resolution ─────────────────────────────────────────────

_ASSETS_DIR = Path(__file__).parent.parent.parent.parent / "assets"
_CATALOG_PATH = _ASSETS_DIR / "texture_catalog.json"

_catalog: dict | None = None


def _load_catalog() -> dict:
    global _catalog
    if _catalog is not None:
        return _catalog
    if _CATALOG_PATH.exists():
        with open(_CATALOG_PATH) as f:
            _catalog = json.load(f)
    else:
        _catalog = {}
        log.warning("texture_catalog.json not found — PBR textures disabled")
    return _catalog


# ── Texture loading ───────────────────────────────────────────────────────────

def load_texture_bytes(material_key: str, map_name: str) -> bytes | None:
    """Return raw JPEG bytes for a given material + map, or None if unavailable."""
    cat = _load_catalog()
    entry = cat.get(material_key)
    if not entry or not isinstance(entry, dict):
        return None
    path = entry.get("maps", {}).get(map_name)
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def material_keys_for_room(room_type: str) -> dict[str, str]:
    """Return {floor/wall/ceiling -> material_key} for a given room type."""
    return ROOM_MATERIALS.get(room_type, ROOM_MATERIALS["_default"])


def uv_tiling(material_key: str) -> float:
    return UV_TILING.get(material_key, 0.5)
