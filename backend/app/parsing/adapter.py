"""Convert CubiCasa polygon output into Scene JSON."""
from __future__ import annotations

import logging
import uuid
import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon, Point, MultiPolygon, GeometryCollection
from skimage import draw as skdraw

from app.schema.scene import (
    Scene, Wall, Opening, Room, FixedIcon, Vec2, Vec3,
    KNOWN_ROOM_TYPES,
)
from app.parsing.cubicasa import ROOM_CLASSES, ICON_CLASSES

log = logging.getLogger(__name__)

# CubiCasa room class index → scene type string
_ROOM_CLASS_MAP: dict[int, str] = {
    0: "background",
    1: "outdoor",
    2: "wall",        # excluded from room list by CubiCasa post-proc
    3: "kitchen",
    4: "living_room",
    5: "bedroom",
    6: "bath",
    7: "entry",
    8: "railing",     # excluded from room list by CubiCasa post-proc
    9: "storage",
    10: "garage",
    11: "undefined",
}

# CubiCasa icon class index → FixedIcon.type  (openings 1,2 are handled separately)
_FIXED_ICON_MAP: dict[int, str] = {
    3:  "closet",
    4:  "electrical_appliance",
    5:  "toilet",
    6:  "sink",
    7:  "sauna_bench",
    8:  "fireplace",
    9:  "bathtub",
    10: "chimney",
}

_OPENING_CLASS_MAP: dict[int, str] = {
    1: "window",
    2: "door",
}

DOOR_HEIGHT = 2.1
WINDOW_HEIGHT = 1.2
WINDOW_SILL = 0.9
DOOR_SILL = 0.0


def _poly_to_vec2_list(polygon: np.ndarray) -> list[Vec2]:
    """Convert (N,2) array with columns [x, y] to list[Vec2]."""
    return [Vec2(x=float(p[0]), y=float(p[1])) for p in polygon]


_MIN_POLYGON_AREA_PX2 = 200  # skip truly degenerate fragments


def _as_simple_polygon(geom) -> ShapelyPolygon | None:
    """Coerce any geometry to a single valid Polygon; None if degenerate."""
    if geom is None or geom.is_empty:
        return None

    # Fix self-intersections before type-checking
    if not geom.is_valid:
        geom = geom.buffer(0)
        if geom is None or geom.is_empty:
            return None

    if isinstance(geom, ShapelyPolygon):
        return geom if geom.area >= _MIN_POLYGON_AREA_PX2 else None

    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        polys = [
            g for g in geom.geoms
            if isinstance(g, ShapelyPolygon) and not g.is_empty and g.area >= _MIN_POLYGON_AREA_PX2
        ]
        if not polys:
            return None
        return max(polys, key=lambda p: p.area)

    return None


def _shapely_to_vec2_list(poly: ShapelyPolygon) -> list[Vec2]:
    coords = list(poly.exterior.coords)[:-1]  # drop closing repeat
    return [Vec2(x=float(x), y=float(y)) for x, y in coords]


def _polygon_bounds(polygons_or_rooms: list) -> tuple[Vec2, Vec2]:
    """Compute (min, max) bounding box over all polygon coordinates."""
    xs, ys = [], []
    for p in polygons_or_rooms:
        if isinstance(p, ShapelyPolygon):
            coords = list(p.exterior.coords)
            xs += [c[0] for c in coords]
            ys += [c[1] for c in coords]
        else:
            xs += [v.x for v in p.polygon]
            ys += [v.y for v in p.polygon]
    if not xs:
        return Vec2(x=0, y=0), Vec2(x=0, y=0)
    return Vec2(x=min(xs), y=min(ys)), Vec2(x=max(xs), y=max(ys))


def _find_host_wall(opening_poly: np.ndarray, walls: list[Wall]) -> str | None:
    """Return the wall_id of the wall that best contains this opening."""
    op = ShapelyPolygon(opening_poly)
    best_id, best_iou = None, 0.0
    for wall in walls:
        wp = ShapelyPolygon([(v.x, v.y) for v in wall.polygon])
        if not wp.is_valid:
            wp = wp.buffer(0)
        try:
            inter = wp.intersection(op).area
            union = wp.union(op).area
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_id = wall.id
        except Exception:
            pass
    return best_id


def _find_room_for_centroid(
    cx: float, cy: float, rooms: list[Room]
) -> str | None:
    pt = Point(cx, cy)
    # First: strict containment
    for room in rooms:
        poly = ShapelyPolygon([(v.x, v.y) for v in room.polygon])
        if poly.contains(pt):
            return room.id
    # Fallback: nearest
    best_id, best_dist = None, float("inf")
    for room in rooms:
        poly = ShapelyPolygon([(v.x, v.y) for v in room.polygon])
        d = poly.distance(pt)
        if d < best_dist:
            best_dist = d
            best_id = room.id
    return best_id


def _average_softmax_over_polygon(
    rooms_seg: np.ndarray,  # (12, H, W)
    shapely_poly: ShapelyPolygon,
) -> np.ndarray:
    """Average per-class softmax probabilities over pixels inside polygon."""
    h, w = rooms_seg.shape[1], rooms_seg.shape[2]
    coords = np.array(list(shapely_poly.exterior.coords))
    # coords are (x, y); skimage.draw.polygon expects (row=y, col=x)
    rows = np.clip(coords[:, 1].astype(int), 0, h - 1)
    cols = np.clip(coords[:, 0].astype(int), 0, w - 1)
    rr, cc = skdraw.polygon(rows, cols, shape=(h, w))
    if len(rr) == 0:
        return np.ones(rooms_seg.shape[0]) / rooms_seg.shape[0]
    return rooms_seg[:, rr, cc].mean(axis=1)


def build_scene(
    polygons: np.ndarray,        # (N, 4, 2)
    types: list[dict],
    room_polygons: list,         # list of Shapely Polygon
    room_types: list[dict],
    rooms_seg: np.ndarray,       # (12, H, W) — softmax distribution
    image_shape: tuple[int, int],
) -> Scene:
    """Convert CubiCasa output to a Scene object.

    Coordinates remain in pixel space; scale resolution happens in Milestone 2.
    """
    warnings: list[str] = []
    h, w = image_shape

    # ── Walls ──────────────────────────────────────────────────────────────
    walls: list[Wall] = []
    for poly, t in zip(polygons, types):
        if t["type"] == "wall":
            pts = _poly_to_vec2_list(poly)
            if len(pts) < 3:
                warnings.append(f"Degenerate wall polygon with {len(pts)} pts — skipped")
                continue
            walls.append(Wall(polygon=pts))

    # ── Rooms ──────────────────────────────────────────────────────────────
    rooms: list[Room] = []
    for raw_poly, rt in zip(room_polygons, room_types):
        shapely_poly = _as_simple_polygon(raw_poly)
        if shapely_poly is None:
            warnings.append("Room polygon could not be simplified — skipped")
            continue

        cls_idx: int = rt["class"]
        room_type = _ROOM_CLASS_MAP.get(cls_idx, "undefined")

        # Average softmax over interior pixels → per-class distribution
        softmax_dist = _average_softmax_over_polygon(rooms_seg, shapely_poly)
        model_confidence = float(softmax_dist.max())
        model_top_idx = int(softmax_dist.argmax())
        model_top_class = ROOM_CLASSES[model_top_idx]

        # Build softmax dict keyed by room type string (for Milestone 1.5 fusion)
        softmax_dict = {
            _ROOM_CLASS_MAP[i]: float(softmax_dist[i])
            for i in range(len(ROOM_CLASSES))
        }

        pts = _shapely_to_vec2_list(shapely_poly)
        if len(pts) < 3:
            warnings.append("Degenerate room polygon — skipped")
            continue

        rooms.append(Room(
            polygon=pts,
            type=room_type,
            type_source="model",
            model_confidence=model_confidence,
            model_top_class=model_top_class,
            metadata={"model_softmax": softmax_dict},
        ))

    # ── Openings ───────────────────────────────────────────────────────────
    openings: list[Opening] = []
    for poly, t in zip(polygons, types):
        if t["type"] != "icon":
            continue
        cls = int(t["class"])
        if cls not in _OPENING_CLASS_MAP:
            continue
        opening_type = _OPENING_CLASS_MAP[cls]
        host_id = _find_host_wall(poly, walls)
        if host_id is None:
            warnings.append(f"Opening {opening_type} could not be assigned to a wall — skipped")
            continue
        # Opening endpoints: use the shorter dimension of the bounding box
        x_coords = poly[:, 0]
        y_coords = poly[:, 1]
        if opening_type == "door":
            sill, height = DOOR_SILL, DOOR_HEIGHT
        else:
            sill, height = WINDOW_SILL, WINDOW_HEIGHT

        start = Vec2(x=float(x_coords.min()), y=float(y_coords.min()))
        end = Vec2(x=float(x_coords.max()), y=float(y_coords.max()))
        openings.append(Opening(
            wall_id=host_id,
            start=start,
            end=end,
            height=height,
            sill_height=sill,
            type=opening_type,
        ))

    # ── Fixed icons ────────────────────────────────────────────────────────
    fixed_icons: list[FixedIcon] = []
    for poly, t in zip(polygons, types):
        if t["type"] != "icon":
            continue
        cls = int(t["class"])
        if cls not in _FIXED_ICON_MAP:
            continue
        icon_type = _FIXED_ICON_MAP[cls]
        pts = _poly_to_vec2_list(poly)
        cx = float(poly[:, 0].mean())
        cy = float(poly[:, 1].mean())
        room_id = _find_room_for_centroid(cx, cy, rooms)
        if room_id is None:
            warnings.append(f"Fixed icon {icon_type} could not be placed in any room")
            room_id = "unassigned"
        fixed_icons.append(FixedIcon(
            room_id=room_id,
            type=icon_type,
            polygon=pts,
        ))

    # ── Bounds ─────────────────────────────────────────────────────────────
    bounds = (Vec2(x=0, y=0), Vec2(x=float(w), y=float(h)))

    return Scene(
        bounds=bounds,
        walls=walls,
        openings=openings,
        rooms=rooms,
        fixed_icons=fixed_icons,
        metadata={"warnings": warnings},
    )
