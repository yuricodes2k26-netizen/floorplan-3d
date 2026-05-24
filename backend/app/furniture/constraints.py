"""Furniture placement constraint helpers.

All geometry is 2D in the XY plane (Z-up convention, metres).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from shapely.geometry import Point, Polygon as ShapelyPolygon

if TYPE_CHECKING:
    from app.schema.scene import Opening, FixedIcon
    from app.furniture.library import FurnitureItem

# ── Footprint helpers ──────────────────────────────────────────────────────────

def footprint_aabb(
    x: float, y: float, w: float, d: float, rot: float
) -> tuple[float, float, float, float]:
    """Axis-aligned bounding box of a rotated rectangle centred at (x, y)."""
    cos_r, sin_r = abs(np.cos(rot)), abs(np.sin(rot))
    hw = (w * cos_r + d * sin_r) / 2
    hd = (w * sin_r + d * cos_r) / 2
    return x - hw, y - hd, x + hw, y + hd


def footprint_corners(
    x: float, y: float, w: float, d: float, rot: float
) -> np.ndarray:
    """Return (4, 2) array of rotated rectangle corners."""
    cos_r, sin_r = np.cos(rot), np.sin(rot)
    hw, hd = w / 2, d / 2
    local = np.array([[hw, hd], [hw, -hd], [-hw, -hd], [-hw, hd]], dtype=float)
    R = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    return (R @ local.T).T + np.array([x, y])


def aabbs_overlap(a: tuple, b: tuple) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


@dataclass
class PlacedFootprint:
    category: str
    x: float
    y: float
    rot: float
    w: float
    d: float
    aabb: tuple[float, float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        self.aabb = footprint_aabb(self.x, self.y, self.w, self.d, self.rot)


# ── Polygon helpers ────────────────────────────────────────────────────────────

def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    area = 0.5 * (
        np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
        - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
    )
    return pts if area > 0 else pts[::-1]


# ── Candidate generators ───────────────────────────────────────────────────────

def against_wall_candidates(
    room_pts: np.ndarray,
    item_w: float,
    item_d: float,
    stride: float = 0.25,
    wall_gap: float = 0.03,
) -> list[tuple[float, float, float, float]]:
    """Yield (x, y, rot_z, wall_len) candidates along each room edge.

    Items are placed with their back face touching the edge and their front
    facing into the room. wall_len is passed through for scoring.
    """
    pts = _ensure_ccw(room_pts)
    n = len(pts)
    candidates: list[tuple[float, float, float, float]] = []

    for i in range(n):
        A = pts[i]
        B = pts[(i + 1) % n]
        edge = B - A
        edge_len = float(np.linalg.norm(edge))
        if edge_len < item_w + 0.15:
            continue
        dir_v = edge / edge_len
        # Inward normal for CCW winding: left perpendicular
        normal = np.array([-dir_v[1], dir_v[0]])
        # Proxy box: depth along local Y. Want R@[0,1]=normal, so (-sinθ, cosθ)=normal
        # → θ = atan2(-nx, ny)
        rot_z = float(np.arctan2(-normal[0], normal[1]))

        t_start = item_w / 2 + 0.08
        t_end = edge_len - item_w / 2 - 0.08
        if t_end < t_start:
            continue

        t = t_start
        while t <= t_end + 1e-6:
            wall_pt = A + t * dir_v
            center = wall_pt + normal * (item_d / 2 + wall_gap)
            candidates.append((float(center[0]), float(center[1]), rot_z, edge_len))
            t += stride

    return candidates


def center_of_room_candidate(
    room_pts: np.ndarray,
) -> tuple[float, float, float]:
    """Return (x, y, rot) placing item at room centroid, rotation 0."""
    cx = float(room_pts[:, 0].mean())
    cy = float(room_pts[:, 1].mean())
    return cx, cy, 0.0


def beside_sofa_candidates(
    sofa: PlacedFootprint,
    room_pts: np.ndarray,
    item_w: float,
    item_d: float,
    wall_gap: float = 0.03,
    stride: float = 0.25,
) -> list[tuple[float, float, float]]:
    """Place armchair on a side wall (perpendicular to sofa), angled toward the
    seating focal point (the space in front of the sofa). This creates a natural
    L-shaped conversation group rather than a random wall placement."""
    pts = _ensure_ccw(room_pts)
    n = len(pts)

    cos_r, sin_r = np.cos(sofa.rot), np.sin(sofa.rot)
    front = np.array([-sin_r, cos_r])          # sofa facing direction
    focal = np.array([sofa.x, sofa.y]) + front * (sofa.d / 2 + 0.7)

    candidates = []
    for i in range(n):
        A = pts[i]
        B = pts[(i + 1) % n]
        edge = B - A
        edge_len = float(np.linalg.norm(edge))
        if edge_len < item_w + 0.15:
            continue
        dir_v = edge / edge_len
        normal = np.array([-dir_v[1], dir_v[0]])

        # Side wall: normal roughly perpendicular to sofa front (cross < 0.5)
        if abs(np.dot(normal, front)) > 0.55:
            continue

        # Skip the sofa's own back wall (normal opposes front direction of sofa)
        wall_mid = (A + B) / 2
        to_wall = wall_mid - np.array([sofa.x, sofa.y])
        if np.dot(to_wall, front) < -sofa.d:
            continue

        t_start = item_w / 2 + 0.08
        t_end   = edge_len - item_w / 2 - 0.08
        if t_end < t_start:
            continue

        t = t_start
        while t <= t_end + 1e-6:
            wall_pt = A + t * dir_v
            cx_  = wall_pt[0] + normal[0] * (item_d / 2 + wall_gap)
            cy_  = wall_pt[1] + normal[1] * (item_d / 2 + wall_gap)

            # Rotate to face the seating focal point
            dx = focal[0] - cx_
            dy = focal[1] - cy_
            dist = np.hypot(dx, dy)
            if dist > 0.1:
                rot_z = float(np.arctan2(-dx / dist, dy / dist))
                candidates.append((float(cx_), float(cy_), rot_z))
            t += stride

    return candidates


# ── Relational candidates ──────────────────────────────────────────────────────

def in_front_of_candidates(
    anchor: PlacedFootprint,
    item_w: float,
    item_d: float,
    clearance: float = 0.45,
) -> list[tuple[float, float, float]]:
    """Place item centred in front of anchor's front face."""
    cos_r, sin_r = np.cos(anchor.rot), np.sin(anchor.rot)
    # Depth axis = local Y direction = R@[0,1] = (-sin, cos)
    front_dir = np.array([-sin_r, cos_r])
    offset = anchor.d / 2 + item_d / 2 + clearance
    cx = anchor.x + front_dir[0] * offset
    cy = anchor.y + front_dir[1] * offset
    # Face back toward anchor (opposite direction)
    rot = anchor.rot + np.pi
    return [(float(cx), float(cy), float(rot))]


def facing_anchor_candidates(
    anchor: PlacedFootprint,
    room_pts: np.ndarray,
    item_w: float,
    item_d: float,
    wall_gap: float = 0.05,
) -> list[tuple[float, float, float, float]]:
    """Place item on the wall opposite to the anchor, facing back toward it."""
    pts = _ensure_ccw(room_pts)
    n = len(pts)

    # Use anchor's actual facing direction to find the wall it faces toward.
    # The TV wall is in FRONT of the sofa; its inward normal points back toward the sofa,
    # which is opposite to the sofa's facing direction.
    cos_r, sin_r = np.cos(anchor.rot), np.sin(anchor.rot)
    sofa_front = np.array([-sin_r, cos_r])   # direction sofa faces into the room

    candidates: list[tuple[float, float, float, float]] = []
    for i in range(n):
        A = pts[i]
        B = pts[(i + 1) % n]
        edge = B - A
        edge_len = float(np.linalg.norm(edge))
        if edge_len < item_w + 0.15:
            continue
        dir_v = edge / edge_len
        normal = np.array([-dir_v[1], dir_v[0]])

        # Wall normal points TOWARD the sofa (opposite its facing direction)
        if np.dot(normal, -sofa_front) < 0.4:
            continue  # wrong wall

        # Face toward anchor: same rotation formula as against_wall
        rot_z = float(np.arctan2(-normal[0], normal[1]))
        t_start = item_w / 2 + 0.08
        t_end = edge_len - item_w / 2 - 0.08
        if t_end < t_start:
            continue
        # One centred candidate per matching wall segment
        t_mid = (t_start + t_end) / 2
        wall_pt = A + t_mid * dir_v
        center = wall_pt + normal * (item_d / 2 + wall_gap)
        candidates.append((float(center[0]), float(center[1]), rot_z, edge_len))

    return candidates


def flanking_candidates(
    anchor: PlacedFootprint,
    item_w: float,
    item_d: float,
    gap: float = 0.05,
) -> list[tuple[float, float, float]]:
    """Left and right candidates flanking the anchor item."""
    cos_r, sin_r = np.cos(anchor.rot), np.sin(anchor.rot)
    # Width axis = local X direction = R@[1,0] = (cos, sin)
    width_dir = np.array([cos_r, sin_r])
    offset = anchor.w / 2 + item_w / 2 + gap
    rot = anchor.rot  # same rotation as anchor

    left  = (anchor.x + width_dir[0] * offset, anchor.y + width_dir[1] * offset, float(rot))
    right = (anchor.x - width_dir[0] * offset, anchor.y - width_dir[1] * offset, float(rot))
    return [left, right]


def around_table_candidates(
    anchor: PlacedFootprint,
    item_w: float,
    item_d: float,
    count: int = 4,
) -> list[tuple[float, float, float]]:
    """Evenly-spaced candidates around the anchor table."""
    candidates = []
    for k in range(count):
        angle = anchor.rot + (2 * np.pi * k / count)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        # Offset from anchor center in that direction
        offset = max(anchor.w, anchor.d) / 2 + item_d / 2 + 0.05
        cx = anchor.x + cos_a * offset
        cy = anchor.y + sin_a * offset
        # Chair depth axis must point toward table: (-sin r, cos r) = (-cos_a, -sin_a)
        # → r = atan2(-nx, ny) = atan2(cos_a, -sin_a)
        rot = np.arctan2(cos_a, -sin_a)
        candidates.append((float(cx), float(cy), float(rot)))
    return candidates


# ── Validity checks ────────────────────────────────────────────────────────────

def is_in_room(
    x: float, y: float, w: float, d: float, rot: float,
    room_poly: ShapelyPolygon,
    margin: float = 0.05,
) -> bool:
    """Check that all four corners of the item footprint are inside the room."""
    corners = footprint_corners(x, y, w - margin * 2, d - margin * 2, rot)
    for cx, cy in corners:
        if not room_poly.contains(Point(cx, cy)):
            return False
    return True


def overlaps_placed(
    x: float, y: float, w: float, d: float, rot: float,
    placed: list[PlacedFootprint],
    padding: float = 0.05,
) -> bool:
    """Return True if this footprint (with padding) overlaps any placed item."""
    my_aabb = footprint_aabb(x, y, w + padding * 2, d + padding * 2, rot)
    return any(aabbs_overlap(my_aabb, p.aabb) for p in placed)


def blocks_opening(
    x: float, y: float, w: float, d: float, rot: float,
    openings: list,  # list[Opening]
    clearance: float = 0.85,
) -> bool:
    """Return True if the item's AABB comes within clearance of any door opening."""
    my_aabb = footprint_aabb(x, y, w, d, rot)
    ax1, ay1, ax2, ay2 = my_aabb
    for op in openings:
        if op.type != "door":
            continue
        mx = (op.start.x + op.end.x) / 2
        my_ = (op.start.y + op.end.y) / 2
        # Closest point on AABB to door midpoint
        closest_x = max(ax1, min(mx, ax2))
        closest_y = max(ay1, min(my_, ay2))
        if np.hypot(mx - closest_x, my_ - closest_y) < clearance:
            return True
    return False


def overlaps_icons(
    x: float, y: float, w: float, d: float, rot: float,
    icons: list,  # list[FixedIcon]
    padding: float = 0.0,
) -> bool:
    """Return True if this footprint overlaps any fixed icon footprint."""
    my_aabb = footprint_aabb(x, y, w + padding, d + padding, rot)
    for icon in icons:
        xs = [v.x for v in icon.polygon]
        ys = [v.y for v in icon.polygon]
        icon_aabb = (min(xs), min(ys), max(xs), max(ys))
        if aabbs_overlap(my_aabb, icon_aabb):
            return True
    return False
