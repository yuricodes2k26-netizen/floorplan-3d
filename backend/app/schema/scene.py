from __future__ import annotations
from typing import Literal, Any
from pydantic import BaseModel, Field
import uuid


KNOWN_ROOM_TYPES: set[str] = {
    # CubiCasa native
    "background", "outdoor", "kitchen", "living_room", "bedroom",
    "bath", "entry", "railing", "storage", "garage", "undefined",
    # Label-derived extensions
    "dining", "office", "study", "laundry", "pantry", "walk_in_closet",
    "mudroom", "nursery", "hallway", "closet", "balcony", "porch",
}


class Vec2(BaseModel):
    x: float
    y: float


class Vec3(BaseModel):
    x: float
    y: float
    z: float


class Wall(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    polygon: list[Vec2]
    height: float = 2.7


class Opening(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    wall_id: str
    start: Vec2
    end: Vec2
    height: float
    sill_height: float  # 0 for door, ~0.9 for window
    type: Literal["door", "window"]


class Room(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    polygon: list[Vec2]
    type: str
    type_source: Literal["model", "label", "fused"]
    label_text: str | None = None
    model_confidence: float
    label_confidence: float | None = None
    model_top_class: str
    ceiling_height: float = 2.7
    floor_material: str = "wood_oak"
    wall_material: str = "paint_white"
    metadata: dict[str, Any] = Field(default_factory=dict)


class FixedIcon(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    room_id: str
    type: Literal[
        "toilet", "sink", "bathtub", "fireplace", "chimney",
        "closet", "electrical_appliance", "sauna_bench",
    ]
    polygon: list[Vec2]
    rotation: float = 0.0


class FurniturePlacement(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    room_id: str
    model_id: str
    category: str = ""
    layer: Literal["primary", "secondary", "accent"] = "primary"
    position: Vec3
    rotation_y: float
    scale: float = 1.0


class OcrBox(BaseModel):
    text: str
    polygon: list[Vec2]
    confidence: float
    role: Literal["label", "dimension", "unknown"]


class Scene(BaseModel):
    version: str = "1.0"
    meters_per_pixel: float | None = None
    bounds: tuple[Vec2, Vec2] | None = None
    walls: list[Wall] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    rooms: list[Room] = Field(default_factory=list)
    fixed_icons: list[FixedIcon] = Field(default_factory=list)
    furniture: list[FurniturePlacement] = Field(default_factory=list)
    ocr_boxes: list[OcrBox] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
