"""CLI entry point for the floor plan parsing pipeline.

Usage:
    python -m app.parsing.run assets/sample_plans/plan1.png \\
        --weights backend/weights/model_best_val_loss_var.pkl \\
        --output debug/plan1_scene.json \\
        --debug-image debug/plan1_parsed.png \\
        --glb debug/plan1_shell.glb
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

# Allow running as `python -m app.parsing.run` from the backend/ dir
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.parsing.cubicasa import load_model, infer, extract_polygons, ROOM_CLASSES
from app.parsing.adapter import build_scene, _ROOM_CLASS_MAP
from app.parsing.ocr import run_ocr, classify_boxes
from app.parsing.labels import apply_label_fusion
from app.parsing.scale import resolve_scale, _per_wall_candidates, _per_room_candidates, _door_width_candidates, parse_dimension_text
from app.geometry.shell import build_shell
from app.geometry.boolean_ops import cut_openings
from app.geometry.gltf_export import export_glb
from app.furniture.placer import embed_furniture_meshes
from app.furniture.hybrid_placer import place_all_hybrid as place_all


def _load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def _draw_debug(
    image: np.ndarray,
    scene,
    output_path: str,
) -> None:
    """Draw parsed polygons over the source image and save to output_path."""
    import cv2

    vis = image.copy()
    h, w = vis.shape[:2]

    ROOM_COLORS: dict[str, tuple[int, int, int]] = {
        "background":   (200, 200, 200),
        "outdoor":      (144, 238, 144),
        "kitchen":      (255, 165, 0),
        "living_room":  (135, 206, 250),
        "bedroom":      (147, 112, 219),
        "bath":         (64, 224, 208),
        "entry":        (255, 255, 0),
        "railing":      (169, 169, 169),
        "storage":      (210, 180, 140),
        "garage":       (128, 128, 128),
        "undefined":    (255, 99, 71),
        "dining":       (255, 182, 193),
        "office":       (173, 216, 230),
        "study":        (221, 160, 221),
        "laundry":      (152, 251, 152),
    }

    overlay = vis.copy()

    # Draw room polygons (semi-transparent fill)
    for room in scene.rooms:
        pts = np.array([[v.x, v.y] for v in room.polygon], dtype=np.int32)
        color = ROOM_COLORS.get(room.type, (200, 100, 100))
        cv2.fillPoly(overlay, [pts], color)

    cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)

    # Draw room polygons (outline) and label
    for room in scene.rooms:
        pts = np.array([[v.x, v.y] for v in room.polygon], dtype=np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        # Show model_top → fused_type with * when they differ
        model_top = room.model_top_class.lower().replace(" ", "_")
        fused = room.type
        if fused != model_top:
            label = f"{model_top}→{fused}* ({room.model_confidence:.2f})"
        else:
            label = f"{fused} ({room.model_confidence:.2f})"
        cv2.putText(vis, label, (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (0, 0, 0), 1, cv2.LINE_AA)

    # Draw walls (red outlines)
    for wall in scene.walls:
        pts = np.array([[v.x, v.y] for v in wall.polygon], dtype=np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 0, 200), thickness=2)

    # Draw openings (yellow)
    for opening in scene.openings:
        sx, sy = int(opening.start.x), int(opening.start.y)
        ex, ey = int(opening.end.x), int(opening.end.y)
        cx, cy = (sx + ex) // 2, (sy + ey) // 2
        marker_color = (0, 255, 255)  # yellow in BGR
        cv2.circle(vis, (cx, cy), 5, marker_color, -1)
        cv2.line(vis, (sx, sy), (ex, ey), marker_color, 2)
        cv2.putText(vis, opening.type[0].upper(), (cx + 4, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, marker_color, 1)

    # Draw OCR boxes: labels=green, dimensions=magenta, unknown=gray
    OCR_COLORS = {"label": (0, 200, 0), "dimension": (200, 0, 200), "unknown": (150, 150, 150)}
    for box in scene.ocr_boxes:
        pts = np.array([[v.x, v.y] for v in box.polygon], dtype=np.int32)
        color = OCR_COLORS.get(box.role, (150, 150, 150))
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
        tx, ty = int(pts[:, 0].min()), int(pts[:, 1].min()) - 4
        cv2.putText(vis, box.text, (tx, max(ty, 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1, cv2.LINE_AA)

    # Convert RGB → BGR for cv2.imwrite
    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, vis_bgr)
    print(f"Debug image saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a floor plan image into Scene JSON.")
    parser.add_argument("image", help="Path to floor plan image (PNG/JPG)")
    parser.add_argument("--weights", default="backend/weights/model_best_val_loss_var.pkl")
    parser.add_argument("--output", default="debug/scene.json")
    parser.add_argument("--debug-image", default="debug/parsed.png")
    parser.add_argument("--glb", default="debug/shell.glb")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print(f"Loading model from {args.weights} ...")
    model = load_model(args.weights, device=args.device)

    print(f"Loading image {args.image} ...")
    image = _load_image(args.image)
    print(f"  Image shape: {image.shape}")

    print("Running inference (4-rotation averaging)...")
    heatmaps, rooms_seg, icons_seg = infer(model, image, device=args.device)

    print("Extracting polygons...")
    polygons, types, room_polygons, room_types = extract_polygons(heatmaps, rooms_seg, icons_seg)
    print(f"  Walls: {sum(1 for t in types if t['type']=='wall')}")
    print(f"  Openings: {sum(1 for t in types if t['type']=='icon' and t['class'] in [1,2])}")
    print(f"  Icons: {sum(1 for t in types if t['type']=='icon' and t['class'] not in [1,2])}")
    print(f"  Rooms: {len(room_polygons)}")

    print("Building Scene JSON...")
    scene = build_scene(
        polygons=polygons,
        types=types,
        room_polygons=room_polygons,
        room_types=room_types,
        rooms_seg=rooms_seg,
        image_shape=image.shape[:2],
    )

    print("Running OCR...")
    raw_ocr = run_ocr(image)
    classified_ocr = classify_boxes(raw_ocr)
    scene.ocr_boxes = classified_ocr
    labels = [b for b in classified_ocr if b.role == "label"]
    dims = [b for b in classified_ocr if b.role == "dimension"]
    print(f"  {len(classified_ocr)} boxes: {len(labels)} labels, {len(dims)} dimensions")
    for b in classified_ocr:
        print(f"    [{b.role:9s}] conf={b.confidence:.2f}  {b.text!r}")

    print("Fusing model predictions with OCR labels...")
    # Snapshot model_top_class before fusion consumes model_softmax
    pre_fusion = {r.id: r.model_top_class for r in scene.rooms}
    apply_label_fusion(scene, classified_ocr)

    print("\nRoom fusion summary:")
    print(f"  {'room_id':8s}  {'model_top':20s}  {'model_conf':10s}  {'label_text':25s}  {'fused_type':20s}  {'source':6s}")
    for room in scene.rooms:
        print(
            f"  {room.id[:8]}  {pre_fusion[room.id]:20s}  "
            f"{room.model_confidence:.3f}       "
            f"{(room.label_text or ''):25s}  "
            f"{room.type:20s}  {room.type_source}"
        )

    print("\nResolving scale...")
    wall_cands  = _per_wall_candidates(scene)
    room_cands  = _per_room_candidates(scene)
    door_cands  = _door_width_candidates(scene)
    print(f"  Per-wall candidates  ({len(wall_cands)}):")
    for c in wall_cands:
        print(f"    mpp={c.mpp:.6f}  {c.detail}")
    print(f"  Per-room candidates  ({len(room_cands)}):")
    for c in room_cands:
        print(f"    mpp={c.mpp:.6f}  {c.detail}")
    print(f"  Door-width candidates ({len(door_cands)}):")
    for c in door_cands:
        print(f"    mpp={c.mpp:.6f}  {c.detail}")

    resolve_scale(scene)
    if scene.meters_per_pixel is not None:
        print(f"  → meters_per_pixel = {scene.meters_per_pixel:.6f}")
        bounds = scene.bounds
        if bounds:
            w_m = bounds[1].x - bounds[0].x
            h_m = bounds[1].y - bounds[0].y
            print(f"  → plan dimensions  = {w_m:.2f}m × {h_m:.2f}m")
    else:
        print("  → scale_unresolved")

    warnings = scene.metadata.get("warnings", [])
    if warnings:
        print(f"\n  Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        f.write(scene.model_dump_json(indent=2))
    print(f"\nScene JSON saved: {args.output}")

    _draw_debug(image, scene, args.debug_image)

    print("\nBuilding 3D shell...")
    shell = build_shell(scene)
    geom_counts = {
        "walls":    sum(1 for k in shell.geometry if k.startswith("wall_")),
        "floors":   sum(1 for k in shell.geometry if k.startswith("floor_")),
        "ceilings": sum(1 for k in shell.geometry if k.startswith("ceiling_")),
    }
    print(f"  {geom_counts['walls']} wall meshes, {geom_counts['floors']} floors, {geom_counts['ceilings']} ceilings")

    if scene.openings:
        print(f"  Cutting {len(scene.openings)} opening(s) into walls...")
        wall_meshes = {
            k.removeprefix("wall_"): shell.geometry[k]
            for k in shell.geometry if k.startswith("wall_")
        }
        wall_meshes_cut = cut_openings(wall_meshes, scene)
        for wall_id, mesh in wall_meshes_cut.items():
            shell.geometry[f"wall_{wall_id}"] = mesh

    print("\nPlacing furniture...")
    place_all(scene)
    print(f"  Placed {len(scene.furniture)} item(s):")
    for fp in scene.furniture:
        print(f"    {fp.model_id:20s}  pos=({fp.position.x:.2f}, {fp.position.y:.2f})  rot={fp.rotation_y:.2f}rad")

    embed_furniture_meshes(shell, scene)
    print(f"  Total scene geometry: {len(shell.geometry)} meshes")

    # Re-save JSON with furniture field populated
    with open(args.output, "w") as f:
        f.write(scene.model_dump_json(indent=2))

    glb_path = export_glb(shell, scene, args.glb)
    print(f"\nGLB saved: {glb_path}")


if __name__ == "__main__":
    main()
