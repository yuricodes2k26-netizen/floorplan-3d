"""Hybrid furniture placer: DiffuScene for bedroom/living/dining, rules for everything else.

For ML-supported room types:
  1. Generate a DiffuScene layout (positions, categories) relative to room center.
  2. Map DiffuScene class labels to our furniture catalog categories.
  3. Validate each item against room polygon, openings, icons, and overlaps.
  4. Fill missing template categories with rules-based placement.
  5. Always apply accent layer via rules (DiffuScene is not trained on accent items).

For unsupported room types, delegates entirely to the rules-based placer.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from app.furniture.constraints import (
    PlacedFootprint,
    blocks_opening,
    is_in_room,
    overlaps_icons,
    overlaps_placed,
)
from app.furniture.diffuscene_placer import GeneratedItem, generate_items
from app.furniture.library import get_item
from app.furniture.placer import (
    _eval_condition,
    _icons_in_room,
    _openings_near_room,
    _place_one,
    _room_area,
    _room_poly,
    _room_pts,
    _to_footprint,
    _to_placement,
    place_room as rules_place_room,
)
from app.furniture.templates import TEMPLATES
from app.schema.scene import FurniturePlacement, Scene

if TYPE_CHECKING:
    from app.schema.scene import Room

log = logging.getLogger(__name__)

# Room types handled by DiffuScene
_DIFFUSCENE_ROOMS = frozenset(["bedroom", "living_room", "dining_room"])

# Maps DiffuScene class labels → our furniture catalog categories
_BEDROOM_CLASS_MAP: dict[str, str] = {
    "double_bed": "bed",
    "single_bed": "bed",
    "kids_bed": "bed",
    "nightstand": "nightstand",
    "wardrobe": "wardrobe",
    "desk": "desk",
    "chair": "office_chair",
    "dressing_chair": "office_chair",
    "dressing_table": "dresser",
    "cabinet": "dresser",
    "tv_stand": "tv_stand",
    "armchair": "armchair",
    "bookshelf": "bookshelf",
    "shelf": "bookshelf",
    "table": "side_table",
    "coffee_table": "coffee_table",
    "sofa": "sofa",
    "stool": "ottoman",
    "children_cabinet": "dresser",
}

_LIVING_CLASS_MAP: dict[str, str] = {
    "multi_seat_sofa": "sofa",
    "loveseat_sofa": "sofa",
    "l_shaped_sofa": "sofa",
    "chaise_longue_sofa": "sofa",
    "lazy_sofa": "sofa",
    "coffee_table": "coffee_table",
    "armchair": "armchair",
    "lounge_chair": "armchair",
    "tv_stand": "tv_stand",
    "bookshelf": "bookshelf",
    "shelf": "bookshelf",
    "dining_chair": "dining_chair",
    "chinese_chair": "dining_chair",
    "dining_table": "dining_table",
    "corner_side_table": "side_table",
    "round_end_table": "side_table",
    "wine_cabinet": "wine_rack",
    "desk": "desk",
    "stool": "ottoman",
    "console_table": "side_table",
}

_CLASS_MAPS: dict[str, dict[str, str]] = {
    "bedroom": _BEDROOM_CLASS_MAP,
    "living_room": _LIVING_CLASS_MAP,
    "dining_room": _LIVING_CLASS_MAP,
}


def _validate_pose(
    x: float,
    y: float,
    rot: float,
    w: float,
    d: float,
    room_poly,
    near_openings,
    near_icons,
    placed: list[PlacedFootprint],
) -> bool:
    if not is_in_room(x, y, w, d, rot, room_poly):
        return False
    if overlaps_placed(x, y, w, d, rot, placed):
        return False
    if blocks_opening(x, y, w, d, rot, near_openings, clearance=0.85):
        return False
    if overlaps_icons(x, y, w, d, rot, near_icons):
        return False
    return True


def _diffuscene_place_room(room, scene: Scene, seed: int = 0) -> list[FurniturePlacement]:
    room_type = room.type
    room_pts = _room_pts(room)
    room_poly = _room_poly(room)
    room_area = _room_area(room_pts)
    near_openings = _openings_near_room(room_poly, scene.openings)
    near_icons = _icons_in_room(room_poly, scene.fixed_icons)

    # Use Shapely centroid (more accurate than vertex mean for non-convex rooms)
    centroid = room_poly.centroid
    cx, cy = float(centroid.x), float(centroid.y)

    # Scale DiffuScene output to match this room's size.
    # DiffuScene trains on rooms up to 6×6m; translation range ≈ ±2.76m per axis.
    # Our room may be much smaller, so scale positions proportionally.
    room_bounds = room_poly.bounds  # (minx, miny, maxx, maxy)
    room_half_x = (room_bounds[2] - room_bounds[0]) / 2.0
    room_half_y = (room_bounds[3] - room_bounds[1]) / 2.0
    ds_half = 2.76  # half of DiffuScene training translation range
    scale = min(room_half_x / ds_half, room_half_y / ds_half, 1.0) * 0.85  # 0.85 keeps items off walls

    class_map = _CLASS_MAPS[room_type]

    placed: list[PlacedFootprint] = []
    placements: list[FurniturePlacement] = []
    placed_counts: dict[str, int] = {}

    # ── DiffuScene primary+secondary items ────────────────────────────────────
    # Try up to 3 seeds; stop once at least one item lands in the room.
    _MAX_SEEDS = 3
    ds_placed_count = 0
    for attempt in range(_MAX_SEEDS):
        current_seed = seed + attempt
        ds_items = generate_items(room_type, seed=current_seed)
        if not ds_items:
            log.info("DiffuScene returned no items for %s (seed=%d), using rules", room_type, current_seed)
            break

        trial_placed: list[PlacedFootprint] = []
        trial_placements: list[FurniturePlacement] = []
        trial_counts: dict[str, int] = {}

        for ds_item in ds_items:
            our_cat = class_map.get(ds_item.category)
            if our_cat is None:
                continue

            item = get_item(our_cat)
            if item is None:
                continue

            ox = cx + ds_item.x * scale
            oy = cy + ds_item.y * scale
            rot = ds_item.angle_rad
            w, d, _ = item.dims

            if not _validate_pose(ox, oy, rot, w, d, room_poly, near_openings, near_icons, trial_placed):
                log.debug(
                    "DiffuScene %s at (%.2f, %.2f) invalid in %s (seed=%d), skipping",
                    our_cat, ox, oy, room_type, current_seed,
                )
                continue

            fp = _to_placement(ox, oy, rot, item, room.id)
            trial_placed.append(_to_footprint(fp, item))
            trial_placements.append(fp)
            trial_counts[our_cat] = trial_counts.get(our_cat, 0) + 1
            log.debug("DiffuScene placed %s at (%.2f, %.2f) (seed=%d)", our_cat, ox, oy, current_seed)

        if trial_placements:
            placed = trial_placed
            placements = trial_placements
            placed_counts = trial_counts
            ds_placed_count = len(placements)
            if attempt > 0:
                log.info("DiffuScene found valid layout on seed=%d for %s", current_seed, room_type)
            break
        else:
            log.info("DiffuScene seed=%d produced no valid items for %s, trying next seed", current_seed, room_type)

    # ── Rules-based fill for items missing from DiffuScene output ─────────────
    template = TEMPLATES.get(room_type, {})
    for layer in ("primary", "secondary"):
        is_required = layer == "primary"
        for spec in template.get(layer, []):
            category = spec["category"]
            constraint = spec.get("constraint", "against_wall")
            count = spec.get("count", 1)
            condition = spec.get("condition", "")

            if not _eval_condition(condition, room_area):
                continue

            already = placed_counts.get(category, 0)
            needed = count - already

            for _ in range(needed):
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
                    item = get_item(category)
                    if item is not None:
                        placed.append(_to_footprint(fp, item))
                    placements.append(fp)
                    placed_counts[category] = placed_counts.get(category, 0) + 1

    # ── Accent layer always uses rules ─────────────────────────────────────────
    for spec in template.get("accent", []):
        category = spec["category"]
        constraint = spec.get("constraint", "corner")
        count = spec.get("count", 1)
        condition = spec.get("condition", "")

        if not _eval_condition(condition, room_area):
            continue

        for _ in range(count):
            fp = _place_one(
                category, constraint, room.id,
                room_pts, room_poly,
                near_openings, near_icons, placed,
            )
            if fp is not None:
                item = get_item(category)
                if item is not None:
                    placed.append(_to_footprint(fp, item))
                placements.append(fp)

    log.info(
        "Room %s (%s): DiffuScene contributed %d, total %d placements",
        room.id[:8], room.type, ds_placed_count, len(placements),
    )
    return placements


def place_room_hybrid(room, scene: Scene) -> list[FurniturePlacement]:
    """Place furniture using DiffuScene for supported rooms, rules for the rest."""
    if room.type in _DIFFUSCENE_ROOMS:
        try:
            return _diffuscene_place_room(room, scene)
        except Exception:
            log.exception(
                "DiffuScene hybrid placement failed for %s, falling back to rules", room.type
            )
    return rules_place_room(room, scene)


def place_all_hybrid(scene: Scene) -> None:
    """Place furniture in every room using the hybrid DiffuScene+rules approach."""
    scene.furniture = []
    for room in scene.rooms:
        fps = place_room_hybrid(room, scene)
        scene.furniture.extend(fps)
    log.info("Total hybrid furniture placements: %d", len(scene.furniture))
