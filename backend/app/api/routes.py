"""FastAPI route definitions for Milestone 5."""
from __future__ import annotations

import json
import uuid

import redis as _redis_lib
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.storage.local import get_storage
from app.tasks.pipeline import REDIS_URL, _job_key, get_job_state, run_pipeline

router = APIRouter()

# ── Upload ─────────────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    meters_per_pixel: float | None = Form(default=None),
):
    """Accept a floor plan image and enqueue the processing pipeline."""
    content_type = file.content_type or ""
    if content_type not in ("image/png", "image/jpeg", "image/jpg") and not (
        file.filename or ""
    ).lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(status_code=400, detail="Only PNG/JPG images accepted")

    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")

    job_id = str(uuid.uuid4())
    storage = get_storage()
    storage.save_upload(job_id, data, file.filename or "upload.png")

    # Set initial state before enqueueing so GET /jobs/:id works immediately
    r = _redis_lib.from_url(REDIS_URL, decode_responses=True)
    r.hset(_job_key(job_id), mapping={
        "status": "queued", "progress": 0, "error": "", "warnings": "[]"
    })

    run_pipeline.delay(job_id, mpp_override=meters_per_pixel)
    return {"job_id": job_id}


# ── Job status ─────────────────────────────────────────────────────────────────

@router.get("/jobs/{job_id}")
async def job_status(job_id: str):
    state = get_job_state(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")
    return state


# ── Scene JSON ─────────────────────────────────────────────────────────────────

@router.get("/scenes/{job_id}")
async def get_scene(job_id: str):
    state = get_job_state(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")
    if state["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not done (status: {state['status']})")
    try:
        scene_json = get_storage().load_scene_json(job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Scene not found")
    return JSONResponse(content=json.loads(scene_json))


# ── GLB stream ─────────────────────────────────────────────────────────────────

@router.get("/scenes/{job_id}/glb")
async def get_glb(job_id: str):
    state = get_job_state(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")
    if state["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not done (status: {state['status']})")
    try:
        glb_path = get_storage().glb_path(job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="GLB not found")
    return FileResponse(
        path=str(glb_path),
        media_type="model/gltf-binary",
        filename=f"{job_id}.glb",
    )


# ── Rescale ────────────────────────────────────────────────────────────────────

@router.post("/scenes/{job_id}/rescale")
async def rescale(job_id: str, body: dict):
    """Re-export with a user-supplied scale.

    Body: {"point_a": [x, y], "point_b": [x, y], "real_world_m": float}
    Coordinates are pixel-space on the original image.
    """
    state = get_job_state(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")
    if state["status"] != "done":
        raise HTTPException(status_code=409, detail="Job not done")

    pa = body.get("point_a")
    pb = body.get("point_b")
    real_m = body.get("real_world_m")
    if pa is None or pb is None or real_m is None:
        raise HTTPException(status_code=422, detail="point_a, point_b, real_world_m required")

    import math
    px_dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    if px_dist < 1:
        raise HTTPException(status_code=422, detail="Points too close")

    new_mpp = float(real_m) / px_dist

    from app.schema.scene import Scene
    from app.parsing.scale import _apply_scale
    from app.geometry.shell import build_shell
    from app.geometry.boolean_ops import cut_openings
    from app.geometry.gltf_export import export_glb
    from app.furniture.placer import embed_furniture_meshes
    from app.furniture.hybrid_placer import place_all_hybrid as place_all

    storage = get_storage()
    scene = Scene.model_validate_json(storage.load_scene_json(job_id))

    # Undo previous scale if any, then apply new one
    if scene.meters_per_pixel and scene.meters_per_pixel > 0:
        old_mpp = scene.meters_per_pixel
        undo_mpp = 1.0 / old_mpp
        _apply_scale(scene, undo_mpp)

    scene.meters_per_pixel = new_mpp
    _apply_scale(scene, new_mpp)

    # Rebuild shell + furniture with new scale
    shell = build_shell(scene)
    if scene.openings:
        wall_meshes = {
            k.removeprefix("wall_"): shell.geometry[k]
            for k in shell.geometry if k.startswith("wall_")
        }
        wall_meshes_cut = cut_openings(wall_meshes, scene)
        for wall_id, mesh in wall_meshes_cut.items():
            shell.geometry[f"wall_{wall_id}"] = mesh

    scene.furniture = []
    place_all(scene)
    embed_furniture_meshes(shell, scene)

    storage.save_scene(job_id, scene.model_dump_json(indent=2))
    glb_bytes = (storage.job_dir(job_id) / "shell.glb")
    export_glb(shell, scene, glb_bytes)

    return {"meters_per_pixel": new_mpp}


# ── Room type override ─────────────────────────────────────────────────────────

@router.post("/scenes/{job_id}/rooms/{room_id}/type")
async def override_room_type(job_id: str, room_id: str, body: dict):
    """Override a room type and re-furnish (no full re-parse)."""
    state = get_job_state(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found")
    if state["status"] != "done":
        raise HTTPException(status_code=409, detail="Job not done")

    new_type = body.get("type")
    if not new_type:
        raise HTTPException(status_code=422, detail="'type' field required")

    from app.schema.scene import Scene, KNOWN_ROOM_TYPES
    from app.geometry.shell import build_shell
    from app.geometry.boolean_ops import cut_openings
    from app.geometry.gltf_export import export_glb
    from app.furniture.placer import embed_furniture_meshes
    from app.furniture.hybrid_placer import place_all_hybrid as place_all

    storage = get_storage()
    scene = Scene.model_validate_json(storage.load_scene_json(job_id))

    room = next((r for r in scene.rooms if r.id == room_id), None)
    if room is None:
        raise HTTPException(status_code=404, detail="Room not found")

    room.type = new_type
    room.type_source = "label"

    # Re-furnish only
    scene.furniture = []
    place_all(scene)

    # Rebuild GLB with new furniture
    shell = build_shell(scene)
    if scene.openings:
        wall_meshes = {
            k.removeprefix("wall_"): shell.geometry[k]
            for k in shell.geometry if k.startswith("wall_")
        }
        wall_meshes_cut = cut_openings(wall_meshes, scene)
        for wall_id, mesh in wall_meshes_cut.items():
            shell.geometry[f"wall_{wall_id}"] = mesh

    embed_furniture_meshes(shell, scene)
    storage.save_scene(job_id, scene.model_dump_json(indent=2))
    export_glb(shell, scene, storage.job_dir(job_id) / "shell.glb")

    return {"room_id": room_id, "type": new_type}
