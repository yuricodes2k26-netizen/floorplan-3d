"""Celery pipeline tasks.

Chain: parse → label_refine → resolve_scale → build_shell → place_furniture → export_glb

Each task updates job status in Redis before/after execution.
On failure the Celery error handler sets status=failed with the error message.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import traceback

from celery import Celery

# ── Celery app ─────────────────────────────────────────────────────────────────

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "floorplan3d",
    broker=REDIS_URL,
    backend=REDIS_URL,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_prefetch_multiplier=1,   # heavy tasks — one at a time
    task_acks_late=True,
)

log = logging.getLogger(__name__)

# ── Redis job-state helpers ────────────────────────────────────────────────────

def _redis():
    import redis as _redis_lib
    return _redis_lib.from_url(REDIS_URL, decode_responses=True)


def _job_key(job_id: str) -> str:
    return f"job:{job_id}"


def _set_status(job_id: str, status: str, progress: int = 0, error: str = "") -> None:
    r = _redis()
    r.hset(_job_key(job_id), mapping={
        "status":   status,
        "progress": progress,
        "error":    error,
    })


def _update_warnings(job_id: str, warnings: list[str]) -> None:
    r = _redis()
    r.hset(_job_key(job_id), "warnings", json.dumps(warnings))


def get_job_state(job_id: str) -> dict:
    r = _redis()
    data = r.hgetall(_job_key(job_id))
    if not data:
        return {}
    return {
        "status":   data.get("status", "unknown"),
        "progress": int(data.get("progress", 0)),
        "error":    data.get("error", ""),
        "warnings": json.loads(data.get("warnings", "[]")),
    }


# ── Pipeline task ──────────────────────────────────────────────────────────────

@celery_app.task(bind=True, name="pipeline.run")
def run_pipeline(self, job_id: str, mpp_override: float | None = None) -> str:
    """Run the full parsing + 3D pipeline for a job.

    Returns job_id on success; raises on failure (Celery marks as FAILED).
    """
    from app.storage.local import get_storage
    from app.parsing.cubicasa import load_model, infer, extract_polygons
    from app.parsing.adapter import build_scene
    from app.parsing.ocr import run_ocr, classify_boxes
    from app.parsing.labels import apply_label_fusion
    from app.parsing.scale import resolve_scale
    from app.geometry.shell import build_shell
    from app.geometry.boolean_ops import cut_openings
    from app.geometry.gltf_export import export_glb
    from app.furniture.placer import embed_furniture_meshes
    from app.furniture.hybrid_placer import place_all_hybrid as place_all

    import numpy as np
    from PIL import Image

    storage = get_storage()

    try:
        # ── parse ──────────────────────────────────────────────────────────────
        _set_status(job_id, "parsing", 5)
        weights = os.environ.get(
            "MODEL_WEIGHTS",
            os.path.join(os.path.dirname(__file__), "../../weights/model_best_val_loss_var.pkl"),
        )
        weights = os.path.abspath(weights)

        img_path = storage.upload_path(job_id)
        image = np.array(Image.open(img_path).convert("RGB"))

        model = load_model(weights, device="cpu")
        heatmaps, rooms_seg, icons_seg = infer(model, image, device="cpu")
        polygons, types, room_polygons, room_types = extract_polygons(
            heatmaps, rooms_seg, icons_seg
        )
        scene = build_scene(
            polygons=polygons,
            types=types,
            room_polygons=room_polygons,
            room_types=room_types,
            rooms_seg=rooms_seg,
            image_shape=image.shape[:2],
        )

        # ── labeling ───────────────────────────────────────────────────────────
        _set_status(job_id, "labeling", 40)
        raw_ocr = run_ocr(image)
        classified_ocr = classify_boxes(raw_ocr)
        scene.ocr_boxes = classified_ocr
        apply_label_fusion(scene, classified_ocr)

        # ── scaling ────────────────────────────────────────────────────────────
        _set_status(job_id, "scaling", 55)
        if mpp_override is not None:
            from app.parsing.scale import _apply_scale
            scene.meters_per_pixel = mpp_override
            _apply_scale(scene, mpp_override)
        else:
            resolve_scale(scene)

        _update_warnings(job_id, scene.metadata.get("warnings", []))

        # ── building ───────────────────────────────────────────────────────────
        _set_status(job_id, "building", 65)
        shell = build_shell(scene)
        if scene.openings:
            wall_meshes = {
                k.removeprefix("wall_"): shell.geometry[k]
                for k in shell.geometry if k.startswith("wall_")
            }
            wall_meshes_cut = cut_openings(wall_meshes, scene)
            for wall_id, mesh in wall_meshes_cut.items():
                shell.geometry[f"wall_{wall_id}"] = mesh

        # ── placing ────────────────────────────────────────────────────────────
        _set_status(job_id, "placing", 80)
        place_all(scene)
        embed_furniture_meshes(shell, scene)

        # ── export ─────────────────────────────────────────────────────────────
        _set_status(job_id, "building", 90)
        scene_json = scene.model_dump_json(indent=2)
        storage.save_scene(job_id, scene_json)

        glb_path = storage.job_dir(job_id) / "shell.glb"
        export_glb(shell, scene, glb_path)

        _set_status(job_id, "done", 100)
        _update_warnings(job_id, scene.metadata.get("warnings", []))
        log.info("Pipeline complete for job %s", job_id)
        return job_id

    except Exception as exc:
        tb = traceback.format_exc()
        log.error("Pipeline failed for job %s: %s\n%s", job_id, exc, tb)
        _set_status(job_id, "failed", 0, error=str(exc))
        raise
