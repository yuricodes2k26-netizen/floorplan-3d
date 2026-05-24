"""3D Shell Generation — walls, floors, ceilings with PBR textures.

Coordinate convention: Z-up internally. The glTF exporter flips to Y-up.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import trimesh
import trimesh.creation
from trimesh.visual.material import PBRMaterial
from trimesh.visual import TextureVisuals

from app.schema.scene import Room, Scene, Wall
from app.geometry.materials import (
    material_keys_for_room, uv_tiling, load_texture_bytes,
    ROOM_MATERIALS,
)

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

WALL_HEIGHT   = 2.7   # metres
CEILING_HEIGHT = WALL_HEIGHT


# ── PBR material factory ───────────────────────────────────────────────────────

def _load_image(material_key: str, map_name: str):
    """Load a PIL image for a texture map, or None."""
    try:
        from PIL import Image
        import io
        data = load_texture_bytes(material_key, map_name)
        if data:
            return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        pass
    return None


def _fallback_color(material_key: str) -> list[float]:
    COLORS = {
        "wood_oak":         [0.65, 0.50, 0.30, 1.0],
        "wood_herringbone": [0.72, 0.55, 0.32, 1.0],
        "tile_white_marble":[0.92, 0.91, 0.90, 1.0],
        "tile_hexagonal":   [0.65, 0.65, 0.65, 1.0],
        "paint_white":      [0.93, 0.93, 0.93, 1.0],
        "paint_beige":      [0.88, 0.84, 0.76, 1.0],
        "tile_subway":      [0.94, 0.94, 0.96, 1.0],
        "ceiling_white":    [0.96, 0.96, 0.96, 1.0],
        "ceiling_wood":     [0.68, 0.52, 0.34, 1.0],
    }
    return COLORS.get(material_key, [0.80, 0.80, 0.80, 1.0])


def _make_pbr(material_key: str, roughness: float = 0.8) -> PBRMaterial:
    """Create a PBRMaterial, using Poly Haven textures when available."""
    diff     = _load_image(material_key, "diff")
    nor_gl   = _load_image(material_key, "nor_gl")
    arm      = _load_image(material_key, "arm")   # AO+Roughness+Metalness

    if diff:
        return PBRMaterial(
            name=material_key,
            baseColorTexture=diff,
            normalTexture=nor_gl,
            metallicRoughnessTexture=arm,
            occlusionTexture=arm,
            roughnessFactor=roughness,
            metallicFactor=0.0,
        )
    # fallback: flat colour
    return PBRMaterial(
        name=material_key,
        baseColorFactor=_fallback_color(material_key),
        roughnessFactor=roughness,
        metallicFactor=0.0,
    )


# Cache materials so each unique key is only created once per build
_material_cache: dict[str, PBRMaterial] = {}


def _get_material(material_key: str, roughness: float = 0.8) -> PBRMaterial:
    cache_key = f"{material_key}_{roughness}"
    if cache_key not in _material_cache:
        _material_cache[cache_key] = _make_pbr(material_key, roughness)
    return _material_cache[cache_key]


def _clear_material_cache():
    _material_cache.clear()


# ── UV coordinate helpers ──────────────────────────────────────────────────────

def _planar_uv(verts: np.ndarray, tiling: float, axis0: int = 0, axis1: int = 1) -> np.ndarray:
    """World-space planar UV mapping. tiling = repeats per metre."""
    u = verts[:, axis0] * tiling
    v = verts[:, axis1] * tiling
    return np.column_stack([u, v]).astype(np.float32)


def _apply_uv(mesh: trimesh.Trimesh, uv: np.ndarray, material: PBRMaterial):
    mesh.visual = TextureVisuals(uv=uv, material=material)


# ── Polygon helpers ────────────────────────────────────────────────────────────

def _vec2_to_xy(polygon) -> np.ndarray:
    return np.array([[v.x, v.y] for v in polygon], dtype=np.float64)


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    if _polygon_area(pts) < 0:
        return pts[::-1]
    return pts


def _triangulate_polygon(pts: np.ndarray) -> np.ndarray:
    import mapbox_earcut as earcut
    rings = [len(pts)]
    result = earcut.triangulate_float64(pts.astype(np.float64), np.array(rings, dtype=np.uint32))
    if len(result) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    return result.reshape(-1, 3).astype(np.int32)


# ── Mesh builders ──────────────────────────────────────────────────────────────

def build_wall_mesh(wall: Wall, material_key: str = "paint_white") -> trimesh.Trimesh | None:
    pts = _vec2_to_xy(wall.polygon)
    if len(pts) < 3:
        return None
    try:
        from shapely.geometry import Polygon as ShapelyPolygon
        poly = ShapelyPolygon(pts)
        if not poly.is_valid or poly.area < 1e-6:
            return None
        # Stop 5 mm short of ceiling so wall top doesn't Z-fight with roof slab bottom
        mesh = trimesh.creation.extrude_polygon(poly, height=wall.height - 0.005)
        tiling = uv_tiling(material_key)
        mat    = _get_material(material_key, roughness=0.85)
        uv     = _planar_uv(mesh.vertices, tiling, axis0=0, axis1=2)
        _apply_uv(mesh, uv, mat)
        return mesh
    except Exception as e:
        log.warning("Wall mesh failed (id=%s): %s", wall.id, e)
        return None


def build_floor_mesh(room: Room, material_key: str = "wood_oak") -> trimesh.Trimesh | None:
    pts = _vec2_to_xy(room.polygon)
    if len(pts) < 3:
        return None
    pts   = _ensure_ccw(pts)
    faces = _triangulate_polygon(pts)
    if len(faces) == 0:
        return None
    verts = np.column_stack([pts, np.zeros(len(pts))])
    mesh  = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    tiling = uv_tiling(material_key)
    mat    = _get_material(material_key, roughness=0.9)
    uv     = _planar_uv(verts, tiling, axis0=0, axis1=1)
    _apply_uv(mesh, uv, mat)
    return mesh


def build_ceiling_mesh(room: Room, material_key: str = "ceiling_white") -> trimesh.Trimesh | None:
    pts = _vec2_to_xy(room.polygon)
    if len(pts) < 3:
        return None
    pts_cw = _ensure_ccw(pts)[::-1]
    faces  = _triangulate_polygon(pts_cw)
    if len(faces) == 0:
        return None
    z     = CEILING_HEIGHT
    verts = np.column_stack([pts_cw, np.full(len(pts_cw), z)])
    mesh  = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    tiling = uv_tiling(material_key)
    mat    = _get_material(material_key, roughness=0.95)
    uv     = _planar_uv(verts, tiling, axis0=0, axis1=1)
    _apply_uv(mesh, uv, mat)
    return mesh


# ── Scene assembler ────────────────────────────────────────────────────────────

_SKIP_ROOM_TYPES = {"background", "outdoor", "railing", "undefined"}


ROOF_THICKNESS = 0.25  # metres — gives solid depth, bottom face = interior ceiling


def build_roof(scene: Scene, overhang: float = 0.3) -> trimesh.Trimesh | None:
    """Extruded roof slab from CEILING_HEIGHT to CEILING_HEIGHT+ROOF_THICKNESS.

    trimesh.creation.extrude_polygon guarantees correct face winding:
      - Bottom face (Z=CEILING_HEIGHT)              normal -Z → after GLB flip → -Y (down) → visible from inside
      - Top face    (Z=CEILING_HEIGHT+ROOF_THICKNESS) normal +Z → after GLB flip → +Y (up)  → visible from outside
    """
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.ops import unary_union

    polys = []
    for room in scene.rooms:
        if room.type in _SKIP_ROOM_TYPES:
            continue
        pts = _vec2_to_xy(room.polygon)
        if len(pts) >= 3:
            try:
                p = ShapelyPolygon(pts).buffer(0)
                if p.is_valid and not p.is_empty:
                    polys.append(p)
            except Exception:
                pass

    if not polys:
        return None

    try:
        union = unary_union(polys).buffer(overhang)
        if union.is_empty:
            return None
        if union.geom_type == "MultiPolygon":
            union = union.convex_hull

        roof_poly = ShapelyPolygon(union.exterior)
        if not roof_poly.is_valid or roof_poly.area < 0.1:
            return None

        # Solid slab: extrude from 0 → ROOF_THICKNESS then translate to ceiling height
        slab = trimesh.creation.extrude_polygon(roof_poly, height=ROOF_THICKNESS)
        slab.apply_translation([0.0, 0.0, CEILING_HEIGHT])

        mat = _get_material("ceiling_wood", roughness=0.85)
        uv = _planar_uv(slab.vertices, uv_tiling("ceiling_wood"), axis0=0, axis1=1)
        _apply_uv(slab, uv, mat)
        return slab
    except Exception as e:
        log.warning("Roof build failed: %s", e)
        return None


def build_ground_plane(scene: Scene, extend: float = 25.0) -> trimesh.Trimesh | None:
    """Large exterior ground plane at Z=0 (concrete/grass outside the building)."""
    xs = [v.x for room in scene.rooms for v in room.polygon]
    ys = [v.y for room in scene.rooms for v in room.polygon]
    if not xs:
        return None

    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + extend

    # CCW square at Z=0 → face normal +Z (upward)
    pts = np.array([
        [cx - half, cy - half],
        [cx + half, cy - half],
        [cx + half, cy + half],
        [cx - half, cy + half],
    ])
    # Sit 5 mm below room floors (Z=0) to eliminate Z-fighting
    verts = np.column_stack([pts, np.full(4, -0.005)])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mat = PBRMaterial(
        name="ground_exterior",
        baseColorFactor=[0.42, 0.48, 0.38, 1.0],
        roughnessFactor=0.95,
        metallicFactor=0.0,
    )
    uv = _planar_uv(verts, 0.08, axis0=0, axis1=1)
    _apply_uv(mesh, uv, mat)
    return mesh


def build_shell(scene: Scene) -> trimesh.Scene:
    """Assemble wall/floor/ceiling meshes with PBR textures from a scaled Scene."""
    _clear_material_cache()
    ts = trimesh.Scene()

    wall_count = floor_count = ceiling_count = 0

    # ── Walls ──────────────────────────────────────────────────────────────────
    for wall in scene.walls:
        mesh = build_wall_mesh(wall, material_key="paint_white")
        if mesh is not None and len(mesh.faces) > 0:
            ts.add_geometry(mesh, geom_name=f"wall_{wall.id}")
            wall_count += 1

    # ── Floors ─────────────────────────────────────────────────────────────────
    # Ceilings are provided by the unified roof slab (build_roof) so we skip
    # per-room ceiling meshes to avoid z-fighting.
    for room in scene.rooms:
        if room.type in _SKIP_ROOM_TYPES:
            continue

        mat_keys = material_keys_for_room(room.type)

        floor = build_floor_mesh(room, material_key=mat_keys["floor"])
        if floor is not None and len(floor.faces) > 0:
            ts.add_geometry(floor, geom_name=f"floor_{room.id}")
            floor_count += 1

    # ── Roof slab (seals the top of the building interior) ────────────────────
    roof = build_roof(scene)
    if roof is not None and len(roof.faces) > 0:
        ts.add_geometry(roof, geom_name="roof_slab")

    # ── Exterior ground plane ──────────────────────────────────────────────────
    ground = build_ground_plane(scene)
    if ground is not None and len(ground.faces) > 0:
        ts.add_geometry(ground, geom_name="exterior_ground")

    log.info("Shell: %d walls, %d floors + unified roof + ground", wall_count, floor_count)
    return ts
