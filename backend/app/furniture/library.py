"""Furniture library: proxy box catalog.

Each item has real-world dims (w=width-along-wall, d=depth-from-wall, h=height),
a display color for the proxy mesh, and an anchor type.

No external assets needed — meshes are generated at placement time via trimesh.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import trimesh
import trimesh.creation
from trimesh.visual.material import PBRMaterial


@dataclass(frozen=True)
class FurnitureItem:
    model_id: str
    category: str
    dims: tuple[float, float, float]  # (width, depth, height) metres
    color: tuple[float, float, float]  # RGB 0-1 for proxy
    anchor: Literal["floor", "wall", "ceiling", "surface"] = "floor"
    layer: Literal["primary", "secondary", "accent"] = "primary"


_ITEMS: list[FurnitureItem] = [
    # ── Primary ───────────────────────────────────────────────────────────────
    FurnitureItem("bed_double",       "bed",            (1.60, 2.00, 0.50), (0.60, 0.50, 0.40), layer="primary"),
    FurnitureItem("sofa_3seat",       "sofa",           (2.20, 0.90, 0.85), (0.50, 0.55, 0.65), layer="primary"),
    FurnitureItem("dining_table_4",   "dining_table",   (1.20, 0.80, 0.75), (0.70, 0.60, 0.50), layer="primary"),
    FurnitureItem("desk",             "desk",           (1.40, 0.70, 0.75), (0.60, 0.60, 0.50), layer="primary"),
    FurnitureItem("crib",             "crib",           (1.40, 0.70, 1.00), (0.85, 0.85, 0.75), layer="primary"),

    # ── Secondary ─────────────────────────────────────────────────────────────
    FurnitureItem("nightstand",       "nightstand",     (0.50, 0.40, 0.60), (0.55, 0.45, 0.35), layer="secondary"),
    FurnitureItem("wardrobe",         "wardrobe",       (1.80, 0.60, 2.20), (0.70, 0.65, 0.55), layer="secondary"),
    FurnitureItem("dresser",          "dresser",        (1.20, 0.50, 0.80), (0.65, 0.58, 0.45), layer="secondary"),
    FurnitureItem("coffee_table",     "coffee_table",   (1.20, 0.60, 0.45), (0.55, 0.45, 0.35), layer="secondary"),
    FurnitureItem("tv_stand",         "tv_stand",       (1.60, 0.40, 0.50), (0.30, 0.30, 0.30), layer="secondary"),
    FurnitureItem("armchair",         "armchair",       (0.85, 0.85, 0.85), (0.55, 0.50, 0.60), layer="secondary"),
    FurnitureItem("dining_chair",     "dining_chair",   (0.45, 0.45, 0.90), (0.60, 0.55, 0.45), layer="secondary"),
    FurnitureItem("office_chair",     "office_chair",   (0.60, 0.60, 1.00), (0.30, 0.30, 0.35), layer="secondary"),
    FurnitureItem("bookshelf",        "bookshelf",      (0.90, 0.30, 1.80), (0.50, 0.40, 0.30), layer="secondary"),
    FurnitureItem("changing_table",   "changing_table", (0.90, 0.60, 1.00), (0.75, 0.75, 0.65), layer="secondary"),

    # ── Accent ────────────────────────────────────────────────────────────────
    FurnitureItem("floor_lamp",          "floor_lamp",          (0.35, 0.35, 1.60), (0.90, 0.85, 0.70), layer="accent"),
    FurnitureItem("table_lamp",          "table_lamp",          (0.25, 0.25, 0.45), (0.95, 0.90, 0.75), anchor="surface", layer="accent"),
    FurnitureItem("plant_potted_small",  "plant_potted_small",  (0.25, 0.25, 0.40), (0.30, 0.60, 0.25), layer="accent"),
    FurnitureItem("plant_potted_tall",   "plant_potted_tall",   (0.40, 0.40, 1.20), (0.25, 0.55, 0.20), layer="accent"),
    FurnitureItem("area_rug_rect",       "area_rug_rect",       (2.00, 3.00, 0.02), (0.70, 0.65, 0.60), layer="accent"),
    FurnitureItem("wall_art_frame",      "wall_art_frame",      (0.60, 0.05, 0.80), (0.85, 0.82, 0.78), anchor="wall", layer="accent"),
    FurnitureItem("vase",                "vase",                (0.15, 0.15, 0.30), (0.80, 0.75, 0.65), anchor="surface", layer="accent"),
    FurnitureItem("pendant_light",       "pendant_light",       (0.30, 0.30, 0.40), (0.95, 0.92, 0.80), anchor="ceiling", layer="accent"),
    FurnitureItem("curtain",             "curtain",             (1.50, 0.10, 2.40), (0.92, 0.90, 0.88), anchor="wall", layer="accent"),
    FurnitureItem("throw_pillow",        "throw_pillow",        (0.40, 0.40, 0.15), (0.70, 0.65, 0.75), anchor="surface", layer="accent"),
]

CATALOG: dict[str, FurnitureItem] = {item.category: item for item in _ITEMS}
_BY_MODEL_ID: dict[str, FurnitureItem] = {item.model_id: item for item in _ITEMS}


def get_item(category: str) -> FurnitureItem | None:
    return CATALOG.get(category)


def get_item_by_model_id(model_id: str) -> FurnitureItem | None:
    return _BY_MODEL_ID.get(model_id)


def build_proxy_mesh(item: FurnitureItem) -> trimesh.Trimesh:
    """Build a colored box mesh for the item. Origin at floor level, bottom-center."""
    w, d, h = item.dims
    box = trimesh.creation.box(extents=[w, d, h])
    # Translate so bottom face sits at z=0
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
