"""Furniture placer — three-layer (primary → secondary → accent).

For each layer: generate candidate poses → validate → pick best.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from shapely.geometry import Polygon as ShapelyPolygon

from app.schema.scene import FurniturePlacement, Opening, Scene, Vec3
from app.furniture.library import (
    FurnitureItem,
    build_proxy_mesh,
    build_real_mesh,
    get_item,
    get_item_by_model_id,
)
from app.furniture.templates import TEMPLATES
from app.furniture.constraints import (
    PlacedFootprint,
    against_wall_candidates,
    around_table_candidates,
    beside_sofa_candidates,
    blocks_opening,
    center_of_room_candidate,
    facing_anchor_candidates,
    flanking_candidates,
    footprint_aabb,
    in_front_of_candidates,
    is_in_room,
    overlaps_icons,
    overlaps_placed,
)

if TYPE_CHECKING:
    from app.schema.scene import FixedIcon, Room

log = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _room_pts(room) -> np.ndarray:
    return np.array([[v.x, v.y] for v in room.polygon], dtype=float)


def _room_poly(room) -> ShapelyPolygon:
    return ShapelyPolygon([(v.x, v.y) for v in room.polygon])


def _room_area(room_pts: np.ndarray) -> float:
    x, y = room_pts[:, 0], room_pts[:, 1]
    return abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _openings_near_room(room_poly: ShapelyPolygon, openings: list[Opening]) -> list[Opening]:
    from shapely.geometry import Point
    buffered = room_poly.buffer(0.6)
    result = []
    for op in openings:
        mx = (op.start.x + op.end.x) / 2
        my = (op.start.y + op.end.y) / 2
        if buffered.contains(Point(mx, my)):
            result.append(op)
    return result


def _icons_in_room(room_poly: ShapelyPolygon, icons: list) -> list:
    from shapely.geometry import Point
    buffered = room_poly.buffer(0.3)
    result = []
    for icon in icons:
        xs = [v.x for v in icon.polygon]
        ys = [v.y for v in icon.polygon]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        if buffered.contains(Point(cx, cy)):
            result.append(icon)
    return result


def _eval_condition(condition: str, room_area: float) -> bool:
    if not condition:
        return True
    try:
        return bool(eval(condition, {"room_area": room_area}))
    except Exception:
        return True


def _validate(
    x: float, y: float, rot: float,
    item: FurnitureItem,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
    door_clearance: float = 0.85,
) -> bool:
    w, d, _ = item.dims
    if not is_in_room(x, y, w, d, rot, room_poly):
        return False
    if overlaps_placed(x, y, w, d, rot, placed):
        return False
    if blocks_opening(x, y, w, d, rot, near_openings, clearance=door_clearance):
        return False
    if overlaps_icons(x, y, w, d, rot, near_icons):
        return False
    return True


def _to_placement(
    x: float, y: float, rot: float, item: FurnitureItem, room_id: str
) -> FurniturePlacement:
    return FurniturePlacement(
        room_id=room_id,
        model_id=item.model_id,
        category=item.category,
        layer=item.layer,
        position=Vec3(x=x, y=y, z=0.0),
        rotation_y=rot,
    )


def _to_footprint(p: FurniturePlacement, item: FurnitureItem) -> PlacedFootprint:
    return PlacedFootprint(
        category=item.category,
        x=p.position.x,
        y=p.position.y,
        rot=p.rotation_y,
        w=item.dims[0],
        d=item.dims[1],
    )


# ── Anchor queries ─────────────────────────────────────────────────────────────

def _find_anchor(placed: list[PlacedFootprint], category: str) -> PlacedFootprint | None:
    for p in placed:
        if p.category == category:
            return p
    return None


def _room_corners(room_pts: np.ndarray, n_corners: int = 4) -> list[tuple[float, float]]:
    """Return up to n_corners of the room polygon."""
    return [(float(p[0]), float(p[1])) for p in room_pts[:n_corners]]


def _windows_near_room(openings: list[Opening]) -> list[Opening]:
    return [op for op in openings if op.type == "window"]


# ── Per-item placer ────────────────────────────────────────────────────────────

def _try_against_wall(
    item: FurnitureItem,
    room_pts: np.ndarray,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
    prefer_longest: bool = False,
    door_clearance: float = 0.85,
) -> tuple[float, float, float] | None:
    from app.furniture.constraints import blocks_opening as _bo, is_in_room, overlaps_placed, overlaps_icons, footprint_aabb
    w, d, _ = item.dims
    cands = against_wall_candidates(room_pts, w, d)
    if prefer_longest:
        cands.sort(key=lambda c: -c[3])

    def _val(x: float, y: float, rot: float, clearance: float) -> bool:
        if not is_in_room(x, y, w, d, rot, room_poly):
            return False
        if overlaps_placed(x, y, w, d, rot, placed):
            return False
        if _bo(x, y, w, d, rot, near_openings, clearance=clearance):
            return False
        if overlaps_icons(x, y, w, d, rot, near_icons):
            return False
        return True

    # First pass with full clearance
    for x, y, rot, _ in cands:
        if _val(x, y, rot, door_clearance):
            return x, y, rot

    # Second pass: reduced clearance (allow tighter placement near doors)
    if door_clearance > 0.4:
        for x, y, rot, _ in cands:
            if _val(x, y, rot, 0.4):
                return x, y, rot

    # Last resort: ignore door clearance (constrained layouts)
    for x, y, rot, _ in cands:
        if _val(x, y, rot, 0.0):
            return x, y, rot

    # Final fallback: ignore both clearance and icon overlap (primary placement must succeed)
    for x, y, rot, _ in cands:
        if is_in_room(x, y, w, d, rot, room_poly) and not overlaps_placed(x, y, w, d, rot, placed):
            return x, y, rot

    return None


def _place_accent_corner(
    item: FurnitureItem,
    room_pts: np.ndarray,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
) -> tuple[float, float, float] | None:
    """Place accent item in an empty corner of the room."""
    w, d, _ = item.dims
    corners = _room_corners(room_pts, len(room_pts))
    from shapely.geometry import Point
    for cx, cy in corners:
        # Nudge slightly inward
        centroid_x = float(room_pts[:, 0].mean())
        centroid_y = float(room_pts[:, 1].mean())
        dx, dy = centroid_x - cx, centroid_y - cy
        norm = max(np.hypot(dx, dy), 1e-6)
        nudge = max(w, d) * 0.6
        x = cx + dx / norm * nudge
        y = cy + dy / norm * nudge
        rot = float(np.arctan2(dy, dx))
        if room_poly.contains(Point(x, y)) and _validate(x, y, rot, item, room_poly,
                                                          near_openings, near_icons, placed):
            return x, y, rot
    return _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)


def _place_accent_at_window(
    item: FurnitureItem,
    windows: list[Opening],
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
) -> tuple[float, float, float] | None:
    from shapely.geometry import Point
    w, d, _ = item.dims
    for win in windows:
        mx = (win.start.x + win.end.x) / 2
        my = (win.start.y + win.end.y) / 2
        # Nudge slightly inside the room
        centroid = room_poly.centroid
        dx = centroid.x - mx
        dy = centroid.y - my
        norm = max(np.hypot(dx, dy), 1e-6)
        x = mx + dx / norm * (d + 0.1)
        y = my + dy / norm * (d + 0.1)
        rot = float(np.arctan2(dy, dx))
        if room_poly.contains(Point(x, y)) and _validate(x, y, rot, item, room_poly,
                                                          near_openings, near_icons, placed):
            return x, y, rot
    return None


def _place_anchor_relative(
    item: FurnitureItem,
    anchor: PlacedFootprint | None,
    offset_fwd: float,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
) -> tuple[float, float, float] | None:
    """Place item at anchor's position (for rugs / on-surface items)."""
    if anchor is None:
        return None
    from shapely.geometry import Point
    x, y, rot = anchor.x, anchor.y, anchor.rot
    # Small forward offset for rugs under beds
    cos_r, sin_r = np.cos(rot), np.sin(rot)
    front_dir = np.array([-sin_r, cos_r])
    x += front_dir[0] * offset_fwd
    y += front_dir[1] * offset_fwd
    w, d, _ = item.dims
    if room_poly.contains(Point(x, y)):
        return x, y, rot
    return None


def _place_one(
    category: str,
    constraint: str,
    room_id: str,
    room_pts: np.ndarray,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
) -> FurniturePlacement | None:
    item = get_item(category)
    if item is None:
        log.warning("No catalog entry for category: %s", category)
        return None
    w, d, _ = item.dims

    pose: tuple[float, float, float] | None = None
    windows = _windows_near_room(near_openings)

    if constraint in ("against_wall", "against_wall_not_under_window",
                      "against_wall_not_bed_wall", "against_wall_near_window_preferred"):
        pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "against_longest_wall":
        pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed,
                                 prefer_longest=True)

    elif constraint == "center_of_room":
        x, y, rot = center_of_room_candidate(room_pts)
        if _validate(x, y, rot, item, room_poly, near_openings, near_icons, placed):
            pose = (x, y, rot)
        else:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "flanking_bed":
        anchor = _find_anchor(placed, "bed")
        if anchor is not None:
            for cx, cy, crot in flanking_candidates(anchor, w, d):
                if _validate(cx, cy, crot, item, room_poly, near_openings, near_icons, placed):
                    pose = (cx, cy, crot)
                    break
        if pose is None:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint in ("in_front_of_sofa", "in_front_of_desk"):
        anchor_cat = "sofa" if "sofa" in constraint else "desk"
        anchor = _find_anchor(placed, anchor_cat)
        if anchor is not None:
            for cx, cy, crot in in_front_of_candidates(anchor, w, d):
                if _validate(cx, cy, crot, item, room_poly, near_openings, near_icons, placed):
                    pose = (cx, cy, crot)
                    break
        if pose is None:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "beside_sofa":
        anchor = _find_anchor(placed, "sofa")
        if anchor is not None:
            for cx, cy, crot in beside_sofa_candidates(anchor, room_pts, w, d):
                if _validate(cx, cy, crot, item, room_poly, near_openings, near_icons, placed):
                    pose = (cx, cy, crot)
                    break
        if pose is None:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "facing_sofa":
        anchor = _find_anchor(placed, "sofa")
        if anchor is not None:
            for cx, cy, crot, _ in facing_anchor_candidates(anchor, room_pts, w, d):
                if _validate(cx, cy, crot, item, room_poly, near_openings, near_icons, placed):
                    pose = (cx, cy, crot)
                    break
        if pose is None:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "around_table":
        anchor = _find_anchor(placed, "dining_table")
        if anchor is not None:
            for cx, cy, crot in around_table_candidates(anchor, w, d, count=4):
                if _validate(cx, cy, crot, item, room_poly, near_openings, near_icons, placed):
                    pose = (cx, cy, crot)
                    break
        if pose is None:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    # ── Accent constraints ────────────────────────────────────────────────────

    elif constraint == "corner":
        pose = _place_accent_corner(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "at_window":
        pose = _place_accent_at_window(item, windows, room_poly, near_openings, near_icons, placed)
        if pose is None:
            pose = _place_accent_corner(item, room_pts, room_poly, near_openings, near_icons, placed)

    elif constraint == "under_bed":
        anchor = _find_anchor(placed, "bed")
        pose = _place_anchor_relative(item, anchor, 0.3, room_poly, near_openings, near_icons, placed)

    elif constraint == "under_coffee_table":
        anchor = _find_anchor(placed, "coffee_table")
        pose = _place_anchor_relative(item, anchor, 0.0, room_poly, near_openings, near_icons, placed)

    elif constraint == "under_desk":
        anchor = _find_anchor(placed, "desk")
        pose = _place_anchor_relative(item, anchor, 0.2, room_poly, near_openings, near_icons, placed)

    elif constraint in ("on_coffee_table", "on_dining_table"):
        anchor_cat = "coffee_table" if "coffee" in constraint else "dining_table"
        anchor = _find_anchor(placed, anchor_cat)
        if anchor is not None:
            pose = (anchor.x, anchor.y, anchor.rot)

    elif constraint in ("ceiling_center", "above_headboard"):
        # Ceiling / wall-anchored: just use room centroid or near anchor
        if constraint == "above_headboard":
            anchor = _find_anchor(placed, "bed")
            if anchor:
                pose = (anchor.x, anchor.y, anchor.rot)
        if pose is None:
            cx, cy, rot = center_of_room_candidate(room_pts)
            pose = (cx, cy, rot)

    else:
        pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    if pose is None:
        return None
    x, y, rot = pose
    return _to_placement(x, y, rot, item, room_id)


# ── Room placer ────────────────────────────────────────────────────────────────

def place_room(room, scene: Scene) -> list[FurniturePlacement]:
    """Place furniture for one room in 3 layers. Returns list of FurniturePlacements."""
    template = TEMPLATES.get(room.type)
    if template is None:
        log.debug("No template for room type: %s (id=%s)", room.type, room.id[:8])
        return []

    room_pts = _room_pts(room)
    if len(room_pts) < 3:
        return []

    room_poly = _room_poly(room)
    if not room_poly.is_valid or room_poly.area < 1.0:
        return []

    room_area = _room_area(room_pts)
    near_openings = _openings_near_room(room_poly, scene.openings)
    near_icons = _icons_in_room(room_poly, scene.fixed_icons)

    placed: list[PlacedFootprint] = []
    placements: list[FurniturePlacement] = []

    for layer in ("primary", "secondary", "accent"):
        layer_specs = template.get(layer, [])
        is_required = layer == "primary"

        for spec in layer_specs:
            category   = spec["category"]
            constraint = spec.get("constraint", "against_wall")
            count      = spec.get("count", 1)
            condition  = spec.get("condition", "")

            if not _eval_condition(condition, room_area):
                continue

            for _ in range(count):
                fp = _place_one(
                    category, constraint, room.id,
                    room_pts, room_poly,
                    near_openings, near_icons, placed,
                )
                if fp is None:
                    if is_required:
                        scene.metadata.setdefault("warnings", []).append(
                            f"Could not place required '{category}' in {room.type} ({room.id[:8]})"
                        )
                    else:
                        log.debug("Optional/accent %s not placed in %s", category, room.type)
                else:
                    item = get_item(category)
                    if item is not None:
                        placed.append(_to_footprint(fp, item))
                    placements.append(fp)

    log.info("Room %s (%s): placed %d item(s)", room.id[:8], room.type, len(placements))
    return placements


def place_all(scene: Scene) -> None:
    """Place furniture in every room and populate scene.furniture in-place."""
    scene.furniture = []
    for room in scene.rooms:
        fps = place_room(room, scene)
        scene.furniture.extend(fps)
    log.info("Total furniture placements: %d", len(scene.furniture))


# ── GLB embedding ──────────────────────────────────────────────────────────────

def embed_furniture_meshes(ts: trimesh.Scene, scene: Scene) -> None:
    """Embed real GLB meshes (scaled to item.dims) or proxy boxes as fallback."""
    for fp in scene.furniture:
        item = get_item_by_model_id(fp.model_id)
        if item is None:
            continue

        real = build_real_mesh(item)

        if real is not None:
            rot_mat = trimesh.transformations.rotation_matrix(fp.rotation_y, [0, 0, 1])
            translate = trimesh.transformations.translation_matrix(
                [fp.position.x, fp.position.y, fp.position.z]
            )
            transform = translate @ rot_mat
            for i, mesh in enumerate(real):
                mesh.apply_transform(transform)
                ts.add_geometry(mesh, geom_name=f"furniture_{fp.id}_{i}")
        # No GLB → skip; don't render proxy boxes
