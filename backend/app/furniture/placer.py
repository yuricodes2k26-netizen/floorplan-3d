"""Milestone 4: Greedy furniture placer.

Processes each room in template order (required items first, then optional),
filters by constraint validity, picks the best candidate.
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
    get_item,
    get_item_by_model_id,
)
from app.furniture.templates import TEMPLATES
from app.furniture.constraints import (
    PlacedFootprint,
    against_wall_candidates,
    around_table_candidates,
    blocks_opening,
    center_of_room_candidate,
    facing_anchor_candidates,
    flanking_candidates,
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


def _validate(
    x: float, y: float, rot: float,
    item: FurnitureItem,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
) -> bool:
    w, d, _ = item.dims
    if not is_in_room(x, y, w, d, rot, room_poly):
        return False
    if overlaps_placed(x, y, w, d, rot, placed):
        return False
    if blocks_opening(x, y, w, d, rot, near_openings):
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


# ── Per-item placer ────────────────────────────────────────────────────────────

def _try_against_wall(
    item: FurnitureItem,
    room_pts: np.ndarray,
    room_poly: ShapelyPolygon,
    near_openings: list[Opening],
    near_icons: list,
    placed: list[PlacedFootprint],
    prefer_longest: bool = False,
) -> tuple[float, float, float] | None:
    w, d, _ = item.dims
    cands = against_wall_candidates(room_pts, w, d)
    if prefer_longest:
        cands.sort(key=lambda c: -c[3])  # sort by wall_len descending
    for x, y, rot, _ in cands:
        if _validate(x, y, rot, item, room_poly, near_openings, near_icons, placed):
            return x, y, rot
    return None


def _find_anchor(placed: list[PlacedFootprint], category: str) -> PlacedFootprint | None:
    for p in placed:
        if p.category == category:
            return p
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

    if constraint in ("against_wall", "against_wall_under_window_if_present",
                      "against_wall_not_under_window"):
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
                    break  # place one; caller loops for count>1
        if pose is None:
            pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    else:
        # Unknown constraint: fall back to against_wall
        pose = _try_against_wall(item, room_pts, room_poly, near_openings, near_icons, placed)

    if pose is None:
        return None
    x, y, rot = pose
    return _to_placement(x, y, rot, item, room_id)


# ── Room placer ────────────────────────────────────────────────────────────────

def place_room(room, scene: Scene) -> list[FurniturePlacement]:
    """Place furniture for one room. Returns list of FurniturePlacements."""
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

    near_openings = _openings_near_room(room_poly, scene.openings)
    near_icons = _icons_in_room(room_poly, scene.fixed_icons)

    placed: list[PlacedFootprint] = []
    placements: list[FurniturePlacement] = []

    all_specs = (
        [(spec, True)  for spec in template["required"]] +
        [(spec, False) for spec in template["optional"]]
    )

    for spec, is_required in all_specs:
        category   = spec["category"]
        constraint = spec.get("constraint", "against_wall")
        count      = spec.get("count", 1)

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
                    log.debug("Optional %s not placed in %s", category, room.type)
            else:
                item = get_item(category)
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
    """Add proxy box meshes for each FurniturePlacement into the trimesh.Scene."""
    for fp in scene.furniture:
        item = get_item_by_model_id(fp.model_id)
        if item is None:
            continue
        mesh = build_proxy_mesh(item)

        # Rotate around Z (vertical axis in Z-up internal space)
        if abs(fp.rotation_y) > 1e-6:
            rot_mat = trimesh.transformations.rotation_matrix(
                fp.rotation_y, [0, 0, 1]
            )
            mesh.apply_transform(rot_mat)

        mesh.apply_translation([fp.position.x, fp.position.y, fp.position.z])
        ts.add_geometry(mesh, geom_name=f"furniture_{fp.id}")
