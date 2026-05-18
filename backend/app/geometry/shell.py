"""Milestone 3: 3D Shell Generation.

Converts a scaled Scene (all coordinates in metres) into a trimesh.Scene
containing wall, floor, and ceiling meshes with PBR materials.

Coordinate convention: Z-up internally (floor_plan_x→x, floor_plan_y→y, z=height).
The glTF exporter applies a -90° X rotation to flip to Y-up.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import trimesh
import trimesh.creation
from trimesh.visual.material import PBRMaterial

from app.schema.scene import Room, Scene, Wall

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

# ── Material palette ───────────────────────────────────────────────────────────

_MATERIALS: dict[str, list[float]] = {
    "wood_oak":    [0.65, 0.50, 0.30, 1.0],
    "wood_pine":   [0.80, 0.68, 0.45, 1.0],
    "paint_white": [0.92, 0.92, 0.92, 1.0],
    "paint_gray":  [0.70, 0.70, 0.70, 1.0],
    "tile_white":  [0.88, 0.88, 0.90, 1.0],
    "tile_stone":  [0.60, 0.58, 0.55, 1.0],
    "concrete":    [0.55, 0.55, 0.55, 1.0],
    "carpet_gray": [0.65, 0.63, 0.61, 1.0],
}

# Default materials by room type
_ROOM_FLOOR_MATERIAL: dict[str, str] = {
    "bedroom":     "carpet_gray",
    "living_room": "wood_oak",
    "kitchen":     "tile_white",
    "bath":        "tile_stone",
    "dining":      "wood_oak",
    "office":      "wood_pine",
    "study":       "wood_pine",
    "entry":       "tile_white",
    "laundry":     "tile_white",
    "garage":      "concrete",
}

_ROOM_WALL_MATERIAL: dict[str, str] = {
    "bath":    "tile_white",
    "kitchen": "tile_white",
    "laundry": "tile_white",
}

DEFAULT_FLOOR_MATERIAL = "wood_oak"
DEFAULT_WALL_MATERIAL = "paint_white"
DEFAULT_CEILING_MATERIAL = "paint_white"


def _pbr(name: str, roughness: float = 0.8, metallic: float = 0.0) -> PBRMaterial:
    rgba = _MATERIALS.get(name, _MATERIALS["paint_white"])
    return PBRMaterial(
        baseColorFactor=rgba,
        roughnessFactor=roughness,
        metallicFactor=metallic,
        name=name,
    )


# ── Polygon helpers ────────────────────────────────────────────────────────────

def _vec2_to_xy(polygon) -> np.ndarray:
    """Convert list[Vec2] to (N,2) float64 array."""
    return np.array([[v.x, v.y] for v in polygon], dtype=np.float64)


def _polygon_area(pts: np.ndarray) -> float:
    """Signed area via shoelace formula."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    """Return pts wound counter-clockwise (positive area in XY for Z-up)."""
    if _polygon_area(pts) < 0:
        return pts[::-1]
    return pts


def _triangulate_polygon(pts: np.ndarray) -> np.ndarray:
    """Triangulate a simple polygon via mapbox-earcut.

    Returns (M,3) int32 index array.
    """
    import mapbox_earcut as earcut  # type: ignore[import]

    rings = [len(pts)]
    result = earcut.triangulate_float64(pts.astype(np.float64), np.array(rings, dtype=np.uint32))
    if len(result) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    return result.reshape(-1, 3).astype(np.int32)


# ── Mesh builders ──────────────────────────────────────────────────────────────

def build_wall_mesh(wall: Wall, material_name: str = "paint_white") -> trimesh.Trimesh | None:
    """Extrude a wall polygon upward to wall.height metres."""
    pts = _vec2_to_xy(wall.polygon)
    if len(pts) < 3:
        return None

    try:
        from shapely.geometry import Polygon as ShapelyPolygon
        poly = ShapelyPolygon(pts)
        if not poly.is_valid or poly.area < 1e-6:
            return None
        mesh = trimesh.creation.extrude_polygon(poly, height=wall.height)
        mesh.visual = trimesh.visual.TextureVisuals(material=_pbr(material_name))
        return mesh
    except Exception as e:
        log.warning("Wall mesh failed (id=%s): %s", wall.id, e)
        return None


def build_floor_mesh(room: Room) -> trimesh.Trimesh | None:
    """Triangulate the room polygon at z=0 for the floor."""
    pts = _vec2_to_xy(room.polygon)
    if len(pts) < 3:
        return None

    pts = _ensure_ccw(pts)
    faces = _triangulate_polygon(pts)
    if len(faces) == 0:
        return None

    verts_3d = np.column_stack([pts, np.zeros(len(pts))])
    mesh = trimesh.Trimesh(vertices=verts_3d, faces=faces, process=False)

    mat_name = _ROOM_FLOOR_MATERIAL.get(room.type, DEFAULT_FLOOR_MATERIAL)
    # Override with explicit room material if set and known
    if room.floor_material in _MATERIALS:
        mat_name = room.floor_material
    mesh.visual = trimesh.visual.TextureVisuals(material=_pbr(mat_name, roughness=0.9))
    return mesh


def build_ceiling_mesh(room: Room) -> trimesh.Trimesh | None:
    """Triangulate the room polygon at z=ceiling_height for the ceiling (normals flipped)."""
    pts = _vec2_to_xy(room.polygon)
    if len(pts) < 3:
        return None

    # Ceiling winds CW so normals point downward (inward)
    pts_cw = _ensure_ccw(pts)[::-1]
    faces = _triangulate_polygon(pts_cw)
    if len(faces) == 0:
        return None

    z = room.ceiling_height
    verts_3d = np.column_stack([pts_cw, np.full(len(pts_cw), z)])
    mesh = trimesh.Trimesh(vertices=verts_3d, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(material=_pbr(DEFAULT_CEILING_MATERIAL))
    return mesh


# ── Scene assembler ────────────────────────────────────────────────────────────

def build_shell(scene: Scene) -> trimesh.Scene:
    """Assemble all wall, floor, and ceiling meshes from a scaled Scene.

    Returns a trimesh.Scene with named geometry entries.
    Skips rooms/walls that produce degenerate meshes.
    """
    ts = trimesh.Scene()

    skip_room_types = {"background", "outdoor", "railing", "undefined"}

    wall_count = floor_count = ceiling_count = 0

    # Walls
    for wall in scene.walls:
        mesh = build_wall_mesh(wall)
        if mesh is not None and len(mesh.faces) > 0:
            ts.add_geometry(mesh, geom_name=f"wall_{wall.id}")
            wall_count += 1

    # Floors and ceilings (only habitable rooms)
    for room in scene.rooms:
        if room.type in skip_room_types:
            continue

        floor = build_floor_mesh(room)
        if floor is not None and len(floor.faces) > 0:
            ts.add_geometry(floor, geom_name=f"floor_{room.id}")
            floor_count += 1

        ceiling = build_ceiling_mesh(room)
        if ceiling is not None and len(ceiling.faces) > 0:
            ts.add_geometry(ceiling, geom_name=f"ceiling_{room.id}")
            ceiling_count += 1

    log.info(
        "Shell built: %d walls, %d floors, %d ceilings",
        wall_count, floor_count, ceiling_count,
    )
    return ts
