"""Furniture library — catalog with real GLB paths where available, proxy boxes otherwise.

GLBs are downloaded from Poly Haven and stored in assets/furniture/.
Items without a GLB fall back to colored proxy boxes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import trimesh
import trimesh.creation
from trimesh.visual.material import PBRMaterial

_FURNITURE_DIR = Path(__file__).parent.parent.parent.parent / "assets" / "furniture"


@dataclass(frozen=True)
class FurnitureItem:
    model_id: str
    category: str
    dims: tuple[float, float, float]  # (width, depth, height) metres
    color: tuple[float, float, float]  # RGB 0-1 fallback
    anchor: Literal["floor", "wall", "ceiling", "surface"] = "floor"
    layer: Literal["primary", "secondary", "accent"] = "primary"
    glb_file: str | None = None       # filename inside assets/furniture/

    @property
    def glb_path(self) -> Path | None:
        if not self.glb_file:
            return None
        p = _FURNITURE_DIR / self.glb_file
        return p if p.exists() else None


_ITEMS: list[FurnitureItem] = [
    # ── Primary ───────────────────────────────────────────────────────────────
    FurnitureItem("bed_double",     "bed",          (1.60, 2.00, 0.55), (0.60, 0.50, 0.40), layer="primary",    glb_file="bed_double.glb"),
    FurnitureItem("sofa_3seat",     "sofa",         (2.20, 0.90, 0.85), (0.50, 0.55, 0.65), layer="primary",    glb_file="sofa.glb"),
    FurnitureItem("dining_table_4", "dining_table", (1.20, 0.80, 0.75), (0.70, 0.60, 0.50), layer="primary",    glb_file="dining_table.glb"),
    FurnitureItem("desk",           "desk",         (1.40, 0.70, 0.75), (0.60, 0.60, 0.50), layer="primary",    glb_file="desk.glb"),
    FurnitureItem("crib",           "crib",         (1.40, 0.70, 1.00), (0.85, 0.85, 0.75), layer="primary",    glb_file="crib.glb"),

    # ── Secondary ─────────────────────────────────────────────────────────────
    FurnitureItem("nightstand",     "nightstand",   (0.50, 0.40, 0.60), (0.55, 0.45, 0.35), layer="secondary",  glb_file="nightstand_classic.glb"),
    FurnitureItem("wardrobe",       "wardrobe",     (1.80, 0.60, 2.20), (0.70, 0.65, 0.55), layer="secondary",  glb_file="wardrobe.glb"),
    FurnitureItem("dresser",        "dresser",      (1.20, 0.50, 0.80), (0.65, 0.58, 0.45), layer="secondary",  glb_file="dresser.glb"),
    FurnitureItem("coffee_table",   "coffee_table", (1.20, 0.60, 0.45), (0.55, 0.45, 0.35), layer="secondary",  glb_file="coffee_table.glb"),
    FurnitureItem("tv_stand",       "tv_stand",     (1.60, 0.40, 0.50), (0.30, 0.30, 0.30), layer="secondary",  glb_file="drawer_cabinet.glb"),
    FurnitureItem("armchair",       "armchair",     (0.85, 0.85, 0.85), (0.55, 0.50, 0.60), layer="secondary",  glb_file="armchair.glb"),
    FurnitureItem("dining_chair",   "dining_chair", (0.45, 0.50, 0.90), (0.60, 0.55, 0.45), layer="secondary",  glb_file="dining_chair_wooden.glb"),
    FurnitureItem("office_chair",   "office_chair", (0.60, 0.60, 1.10), (0.30, 0.30, 0.35), layer="secondary",  glb_file="office_chair.glb"),
    FurnitureItem("bookshelf",      "bookshelf",    (0.90, 0.30, 1.80), (0.50, 0.40, 0.30), layer="secondary",  glb_file="bookshelf.glb"),
    FurnitureItem("changing_table", "changing_table",(0.90,0.60, 0.95), (0.75, 0.75, 0.65), layer="secondary",  glb_file="changing_table.glb"),
    FurnitureItem("ottoman",        "ottoman",       (0.60, 0.60, 0.40), (0.65, 0.55, 0.50), layer="secondary",  glb_file="ottoman.glb"),
    FurnitureItem("rocking_chair",  "rocking_chair", (0.70, 0.90, 1.00), (0.70, 0.65, 0.55), layer="secondary",  glb_file="rocking_chair.glb"),
    FurnitureItem("side_table",     "side_table",    (0.45, 0.45, 0.55), (0.55, 0.50, 0.40), layer="secondary",  glb_file="side_table.glb"),

    # ── Accent ────────────────────────────────────────────────────────────────
    FurnitureItem("floor_lamp",         "floor_lamp",         (0.35, 0.35, 1.60), (0.90, 0.85, 0.70), layer="accent",   glb_file="floor_lamp_industrial.glb"),
    FurnitureItem("desk_lamp",          "desk_lamp",          (0.20, 0.20, 0.45), (0.85, 0.80, 0.70), anchor="surface", layer="accent", glb_file="desk_lamp.glb"),
    FurnitureItem("plant_potted_small", "plant_potted_small", (0.25, 0.25, 0.35), (0.30, 0.60, 0.25), layer="accent",   glb_file="plant_potted_04.glb"),
    FurnitureItem("plant_potted_tall",  "plant_potted_tall",  (0.45, 0.45, 1.30), (0.25, 0.55, 0.20), layer="accent",   glb_file="plant_potted_01.glb"),
    FurnitureItem("area_rug_rect",      "area_rug_rect",      (2.00, 3.00, 0.02), (0.70, 0.65, 0.60), layer="accent"),
    FurnitureItem("table_lamp",         "table_lamp",         (0.25, 0.25, 0.45), (0.95, 0.90, 0.75), anchor="surface", layer="accent", glb_file="table_lamp.glb"),
    FurnitureItem("wall_art_frame",     "wall_art_frame",     (0.60, 0.05, 0.80), (0.85, 0.82, 0.78), anchor="wall",    layer="accent", glb_file="wall_art.glb"),
    FurnitureItem("television",         "television",         (1.10, 0.08, 0.65), (0.15, 0.15, 0.15), anchor="surface", layer="accent", glb_file="television.glb"),
    FurnitureItem("vase",               "vase",               (0.15, 0.15, 0.30), (0.80, 0.75, 0.65), anchor="surface", layer="accent", glb_file="vase_ceramic_01.glb"),
    FurnitureItem("pendant_light",      "pendant_light",      (0.30, 0.30, 0.40), (0.95, 0.92, 0.80), anchor="ceiling", layer="accent", glb_file="pendant_light.glb"),
    FurnitureItem("curtain",            "curtain",            (1.50, 0.10, 2.40), (0.92, 0.90, 0.88), anchor="wall",    layer="accent"),
    FurnitureItem("throw_pillow",       "throw_pillow",       (0.40, 0.40, 0.15), (0.70, 0.65, 0.75), anchor="surface", layer="accent"),
    FurnitureItem("mirror",             "mirror",             (0.50, 0.05, 1.60), (0.85, 0.85, 0.90), anchor="wall",    layer="accent", glb_file="mirror_ornate.glb"),
    FurnitureItem("wine_rack",          "wine_rack",          (0.60, 0.35, 1.00), (0.60, 0.50, 0.40), layer="accent",   glb_file="wine_rack.glb"),
    FurnitureItem("coat_rack",          "coat_rack",          (0.45, 0.45, 1.75), (0.65, 0.60, 0.50), layer="accent",   glb_file="coat_rack.glb"),
]

CATALOG: dict[str, FurnitureItem] = {item.category: item for item in _ITEMS}
_BY_MODEL_ID: dict[str, FurnitureItem] = {item.model_id: item for item in _ITEMS}


def get_item(category: str) -> FurnitureItem | None:
    return CATALOG.get(category)


def get_item_by_model_id(model_id: str) -> FurnitureItem | None:
    return _BY_MODEL_ID.get(model_id)


def build_proxy_mesh(item: FurnitureItem) -> trimesh.Trimesh:
    """Colored box fallback. Origin at floor level, bottom-center."""
    w, d, h = item.dims
    box = trimesh.creation.box(extents=[w, d, h])
    box.apply_translation([0.0, 0.0, h / 2])
    r, g, b = item.color
    box.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(
            baseColorFactor=[r, g, b, 1.0],
            roughnessFactor=0.8,
            metallicFactor=0.1,
            name=item.category,
        )
    )
    return box


def build_real_mesh(item: FurnitureItem) -> list[trimesh.Trimesh] | None:
    """Load real GLB, bake node transforms, scale to item.dims, convert Y-up → Z-up.

    Poly Haven GLBs are Y-up (glTF standard): X=width, Y=height(up), Z=depth.
    Our scene is Z-up, and gltf_export applies R_x(-π/2) to the whole scene.
    We must pre-apply R_x(+π/2) to each piece so the double-flip cancels out.

    Returns a list of Trimesh objects (one per material group), or None on failure.
    """
    glb_path = item.glb_path
    if glb_path is None:
        return None
    try:
        import numpy as np

        scene = trimesh.load(str(glb_path), force="scene")

        # dump() applies each mesh's node transform so geometry is in world space
        meshes = [m for m in scene.dump()
                  if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0]
        if not meshes:
            return None

        # Global bounding box across all pieces
        all_verts = np.vstack([m.vertices for m in meshes])
        lo = all_verts.min(axis=0)
        span = all_verts.max(axis=0) - lo

        w_tgt, d_tgt, h_tgt = item.dims
        # Y-up layout: axis-0=width(X), axis-1=height(Y), axis-2=depth(Z)
        sx = max(span[0], 1e-6)
        sy = max(span[1], 1e-6)
        sz = max(span[2], 1e-6)

        # Build a single 4×4 transform that:
        #   1. shifts origin to bounding-box minimum
        #   2. scales to target dims
        #   3. centres width (X) and depth (Z); floor stays at Y=0
        #   4. rotates R_x(+π/2): (x,y,z)→(x,−z,y)  — converts Y-up → Z-up
        shift = np.eye(4); shift[:3, 3] = -lo
        scale_m = np.diag([w_tgt / sx, h_tgt / sy, d_tgt / sz, 1.0])
        centre = np.eye(4); centre[0, 3] = -w_tgt / 2; centre[2, 3] = -d_tgt / 2
        # R_x(+π/2): row-major rotation
        Rx = np.array([
            [1,  0,  0,  0],
            [0,  0, -1,  0],
            [0,  1,  0,  0],
            [0,  0,  0,  1],
        ], dtype=float)
        T = Rx @ centre @ scale_m @ shift

        for mesh in meshes:
            mesh.apply_transform(T)

        return meshes
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("build_real_mesh failed for %s: %s", item.category, e)
        return None
