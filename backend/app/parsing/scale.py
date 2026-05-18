"""Milestone 2: Scale Resolution.

Derives meters_per_pixel from cached OCR dimension boxes.
Does NOT re-run OCR — reads scene.ocr_boxes where role == 'dimension'.

Three candidate sources (in priority order):
  a) Per-wall:  dimension text near a wall → parsed_m / wall_pixel_length
  b) Per-room:  dimension text inside a room → parsed_m / room_bbox_axis_px
  c) Door-width prior: detected door pixel widths / 0.9m  (fallback only)

Final estimate: median of (a)+(b) candidates within 2σ.
Falls back to (c) only when (a)+(b) are empty.
"""
from __future__ import annotations

import logging
import re
from typing import NamedTuple

import numpy as np
from shapely.geometry import Point, Polygon as ShapelyPolygon

from app.schema.scene import Scene, Vec2

log = logging.getLogger(__name__)

# ── Dimension parsing ──────────────────────────────────────────────────────────

_FEET_INCH = re.compile(
    r"(\d+)"           # feet
    r"\s*[''']"        # foot mark (straight, left, right)
    r"(?:\s*(\d+)"     # optional inches
    r'(?:["”]'    # optional inch mark: straight or right-double-quote
    r"|''|in\b))?",
)
_DECIMAL_METRIC = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(m|cm|mm)\b",
    re.IGNORECASE,
)
# "3.5 × 4.2 m" — several numbers followed by one trailing unit
_TRAILING_UNIT_METRIC = re.compile(
    r"(\d+(?:[.,]\d+)?)(?:\s*[×x]\s*(\d+(?:[.,]\d+)?))+\s*(m|cm|mm)\b",
    re.IGNORECASE,
)
_BARE_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _parse_one_imperial(text: str) -> list[float]:
    """Extract all feet′inch″ values from text, return list of metres."""
    results = []
    for m in _FEET_INCH.finditer(text):
        feet = int(m.group(1))
        inches = int(m.group(2)) if m.group(2) else 0
        results.append((feet * 12 + inches) * 0.0254)
    return results


def _apply_unit(value: float, unit: str) -> float:
    unit = unit.lower()
    if unit == "cm":
        return value / 100
    if unit == "mm":
        return value / 1000
    return value


def _parse_one_metric(text: str) -> list[float]:
    """Extract all metric values from text, return list of metres.

    Handles both inline units ("3.5m × 4.2m") and trailing units ("3.5 × 4.2 m").
    """
    results = []

    # First: trailing-unit pattern "3.5 × 4.2 m" — extract all bare numbers + unit
    for m in _TRAILING_UNIT_METRIC.finditer(text):
        unit = m.group(m.lastindex)   # last capture group is the unit
        # Re-extract all numbers from the matched span
        span = m.group(0)
        unit_match = re.search(r"(m|cm|mm)\b$", span, re.IGNORECASE)
        if unit_match:
            numbers_part = span[: unit_match.start()]
            for nm in _BARE_NUMBER.finditer(numbers_part):
                v = _apply_unit(float(nm.group(0).replace(",", ".")), unit_match.group(1))
                results.append(v)

    # Then: inline units "3.5m", "350cm" — but skip spans already matched above
    matched_spans = {m.span() for m in _TRAILING_UNIT_METRIC.finditer(text)}
    for m in _DECIMAL_METRIC.finditer(text):
        # Skip if this span is inside a trailing-unit match
        if any(s[0] <= m.start() < s[1] for s in matched_spans):
            continue
        v = _apply_unit(float(m.group(1).replace(",", ".")), m.group(2))
        results.append(v)

    return results


def parse_dimension_text(text: str) -> list[float]:
    """Return all real-world lengths found in a dimension string, in metres.

    Tries imperial first (more common in floor plans with ' marks),
    falls back to metric. Ignores values < 0.1 m or > 50 m as noise.
    """
    values = _parse_one_imperial(text)
    if not values:
        values = _parse_one_metric(text)
    return [v for v in values if 0.1 <= v <= 50.0]


# ── Geometry helpers ───────────────────────────────────────────────────────────

class Candidate(NamedTuple):
    mpp: float        # meters per pixel
    source: str       # 'wall', 'room', 'door'
    detail: str       # human-readable for debugging


def _bbox_bounds(polygon) -> tuple[float, float, float, float]:
    xs = [v.x for v in polygon]
    ys = [v.y for v in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _wall_pixel_length(wall) -> float:
    """Longer axis of the wall polygon's bounding box."""
    xmin, ymin, xmax, ymax = _bbox_bounds(wall.polygon)
    return max(xmax - xmin, ymax - ymin)


def _box_centroid(polygon) -> tuple[float, float]:
    xs = [v.x for v in polygon]
    ys = [v.y for v in polygon]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


# ── Candidate generators ───────────────────────────────────────────────────────

def _per_wall_candidates(scene: Scene) -> list[Candidate]:
    """For each dimension box, associate to nearest wall and compute scale."""
    candidates: list[Candidate] = []
    if not scene.walls:
        return candidates

    wall_polys = [
        ShapelyPolygon([(v.x, v.y) for v in w.polygon])
        for w in scene.walls
    ]
    wall_lengths = [_wall_pixel_length(w) for w in scene.walls]

    for box in scene.ocr_boxes:
        if box.role != "dimension":
            continue
        values = parse_dimension_text(box.text)
        if not values:
            continue

        cx, cy = _box_centroid(box.polygon)
        pt = Point(cx, cy)

        # Nearest wall
        best_idx, best_dist = 0, float("inf")
        for i, wp in enumerate(wall_polys):
            d = wp.distance(pt)
            if d < best_dist:
                best_dist = d
                best_idx = i

        px_len = wall_lengths[best_idx]
        if px_len < 5:
            continue

        for v in values:
            mpp = v / px_len
            if 1e-5 < mpp < 1.0:
                candidates.append(Candidate(
                    mpp=mpp,
                    source="wall",
                    detail=f"{box.text!r} → {v:.3f}m / {px_len:.1f}px",
                ))

    return candidates


def _per_room_candidates(scene: Scene) -> list[Candidate]:
    """Associate dimension boxes to rooms; compare parsed dims to room bbox axes."""
    candidates: list[Candidate] = []
    if not scene.rooms:
        return candidates

    room_polys = [
        ShapelyPolygon([(v.x, v.y) for v in r.polygon])
        for r in scene.rooms
    ]

    for box in scene.ocr_boxes:
        if box.role != "dimension":
            continue
        values = parse_dimension_text(box.text)
        if len(values) < 1:
            continue

        cx, cy = _box_centroid(box.polygon)
        pt = Point(cx, cy)

        # Find associated room: containment first, then nearest
        assigned_idx = None
        for i, rp in enumerate(room_polys):
            if rp.contains(pt):
                assigned_idx = i
                break
        if assigned_idx is None:
            best_d = float("inf")
            for i, rp in enumerate(room_polys):
                d = rp.distance(pt)
                if d < best_d:
                    best_d = d
                    assigned_idx = i
            # Only use if reasonably close (within 100px)
            if best_d > 100:
                assigned_idx = None

        if assigned_idx is None:
            continue

        room = scene.rooms[assigned_idx]
        xmin, ymin, xmax, ymax = _bbox_bounds(room.polygon)
        bbox_w = xmax - xmin
        bbox_h = ymax - ymin

        # Each parsed value could correspond to either axis
        for v in values:
            for px_axis in (bbox_w, bbox_h):
                if px_axis < 10:
                    continue
                mpp = v / px_axis
                if 1e-5 < mpp < 1.0:
                    candidates.append(Candidate(
                        mpp=mpp,
                        source="room",
                        detail=f"{box.text!r} → {v:.3f}m / {px_axis:.1f}px ({room.type})",
                    ))

    return candidates


def _door_width_candidates(scene: Scene) -> list[Candidate]:
    """Door pixel widths / 0.9m as a coarse fallback."""
    STANDARD_DOOR_M = 0.9
    candidates: list[Candidate] = []
    for opening in scene.openings:
        if opening.type != "door":
            continue
        dx = opening.end.x - opening.start.x
        dy = opening.end.y - opening.start.y
        px_width = float(np.hypot(dx, dy))
        if px_width < 5:
            continue
        mpp = STANDARD_DOOR_M / px_width
        if 1e-5 < mpp < 1.0:
            candidates.append(Candidate(
                mpp=mpp,
                source="door",
                detail=f"door {px_width:.1f}px → {STANDARD_DOOR_M}m",
            ))
    return candidates


# ── Robust estimator ───────────────────────────────────────────────────────────

def _robust_median(values: list[float], sigma: float = 2.0) -> float | None:
    """Median of values within `sigma` standard deviations of the mean."""
    if not values:
        return None
    arr = np.array(values)
    if len(arr) == 1:
        return float(arr[0])
    mean, std = arr.mean(), arr.std()
    if std < 1e-9:
        return float(np.median(arr))
    inliers = arr[np.abs(arr - mean) <= sigma * std]
    return float(np.median(inliers)) if len(inliers) else float(np.median(arr))


# ── Public API ─────────────────────────────────────────────────────────────────

def resolve_scale(scene: Scene) -> None:
    """Compute meters_per_pixel and update scene in place.

    Also scales all polygon coordinates from pixels to metres.
    """
    warnings: list[str] = scene.metadata.setdefault("warnings", [])

    wall_cands = _per_wall_candidates(scene)
    room_cands = _per_room_candidates(scene)
    door_cands = _door_width_candidates(scene)

    primary = wall_cands + room_cands
    log.info("Scale candidates: %d wall, %d room, %d door",
             len(wall_cands), len(room_cands), len(door_cands))

    # Print all candidates for sanity-check output
    for c in primary:
        log.debug("  [%s] mpp=%.6f  %s", c.source, c.mpp, c.detail)
    for c in door_cands:
        log.debug("  [%s] mpp=%.6f  %s", c.source, c.mpp, c.detail)

    mpp: float | None = None

    if primary:
        mpp = _robust_median([c.mpp for c in primary])
        log.info("Scale resolved from wall+room candidates: %.6f m/px", mpp)
    elif door_cands:
        mpp = _robust_median([c.mpp for c in door_cands])
        warnings.append("scale_inferred_from_door_width")
        log.info("Scale inferred from door-width prior: %.6f m/px", mpp)
    else:
        warnings.append("scale_unresolved")
        log.warning("Scale could not be resolved")

    scene.meters_per_pixel = mpp

    if mpp is not None:
        _apply_scale(scene, mpp)


def _apply_scale(scene: Scene, mpp: float) -> None:
    """Multiply all pixel coordinates by mpp to convert to metres."""
    def scale_poly(polygon: list[Vec2]) -> list[Vec2]:
        return [Vec2(x=v.x * mpp, y=v.y * mpp) for v in polygon]

    for wall in scene.walls:
        wall.polygon = scale_poly(wall.polygon)
    for room in scene.rooms:
        room.polygon = scale_poly(room.polygon)
    for opening in scene.openings:
        opening.start = Vec2(x=opening.start.x * mpp, y=opening.start.y * mpp)
        opening.end   = Vec2(x=opening.end.x   * mpp, y=opening.end.y   * mpp)
    for icon in scene.fixed_icons:
        icon.polygon = scale_poly(icon.polygon)
    for box in scene.ocr_boxes:
        box.polygon = scale_poly(box.polygon)
    if scene.bounds:
        lo, hi = scene.bounds
        scene.bounds = (
            Vec2(x=lo.x * mpp, y=lo.y * mpp),
            Vec2(x=hi.x * mpp, y=hi.y * mpp),
        )
