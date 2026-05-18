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
    anchor: Literal["floor", "wall"] = "floor"


# One representative item per movable category
_ITEMS: list[FurnitureItem] = [
    FurnitureItem("bed_double",       "bed",            (1.60, 2.00, 0.50), (0.60, 0.50, 0.40)),
    FurnitureItem("nightstand",       "nightstand",     (0.50, 0.40, 0.60), (0.55, 0.45, 0.35)),
    FurnitureItem("wardrobe",         "wardrobe",       (1.80, 0.60, 2.20), (0.70, 0.65, 0.55)),
    FurnitureItem("sofa_3seat",       "sofa",           (2.20, 0.90, 0.85), (0.50, 0.55, 0.65)),
    FurnitureItem("coffee_table",     "coffee_table",   (1.20, 0.60, 0.45), (0.55, 0.45, 0.35)),
    FurnitureItem("tv_stand",         "tv_stand",       (1.60, 0.40, 0.50), (0.30, 0.30, 0.30)),
    FurnitureItem("dining_table_4",   "dining_table",   (1.20, 0.80, 0.75), (0.70, 0.60, 0.50)),
    FurnitureItem("dining_chair",     "dining_chair",   (0.45, 0.45, 0.90), (0.60, 0.55, 0.45)),
    FurnitureItem("desk",             "desk",           (1.40, 0.70, 0.75), (0.60, 0.60, 0.50)),
    FurnitureItem("office_chair",     "office_chair",   (0.60, 0.60, 1.00), (0.30, 0.30, 0.35)),
    FurnitureItem("bookshelf",        "bookshelf",      (0.90, 0.30, 1.80), (0.50, 0.40, 0.30)),
    FurnitureItem("crib",             "crib",           (1.40, 0.70, 1.00), (0.85, 0.85, 0.75)),
    FurnitureItem("changing_table",   "changing_table", (0.90, 0.60, 1.00), (0.75, 0.75, 0.65)),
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
