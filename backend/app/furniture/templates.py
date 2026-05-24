"""Per-room-type furniture placement templates (3-layer: primary → secondary → accent)."""
from __future__ import annotations

from typing import TypedDict


class ItemSpec(TypedDict, total=False):
    category: str
    constraint: str
    count: int          # default 1
    condition: str      # evaluated at placement time (see placer.py)
    surface: str        # anchor surface category for surface-placed items


class RoomTemplate(TypedDict):
    primary:   list[ItemSpec]
    secondary: list[ItemSpec]
    accent:    list[ItemSpec]


TEMPLATES: dict[str, RoomTemplate] = {
    "bedroom": {
        "primary": [
            {"category": "bed", "constraint": "against_longest_wall"},
        ],
        "secondary": [
            {"category": "nightstand", "constraint": "flanking_bed", "count": 2},
            {"category": "wardrobe",   "constraint": "against_wall",  "condition": "room_area>9"},
            {"category": "dresser",    "constraint": "against_wall",  "condition": "room_area>12"},
        ],
        "accent": [
            {"category": "area_rug_rect",    "constraint": "under_bed"},
            {"category": "plant_potted_small","constraint": "corner"},
            {"category": "floor_lamp",       "constraint": "corner"},
            {"category": "mirror",           "constraint": "against_wall", "condition": "room_area>8"},
            {"category": "curtain",          "constraint": "at_window"},
        ],
    },

    "living_room": {
        "primary": [
            {"category": "sofa", "constraint": "against_longest_wall"},
        ],
        "secondary": [
            {"category": "coffee_table", "constraint": "in_front_of_sofa"},
            {"category": "tv_stand",     "constraint": "facing_sofa"},
            {"category": "armchair",     "constraint": "beside_sofa", "condition": "room_area>10"},
            {"category": "ottoman",      "constraint": "in_front_of_sofa", "condition": "room_area>12"},
            {"category": "bookshelf",    "constraint": "against_wall", "condition": "room_area>14"},
        ],
        "accent": [
            {"category": "area_rug_rect",    "constraint": "under_coffee_table"},
            {"category": "floor_lamp",       "constraint": "corner"},
            {"category": "plant_potted_tall","constraint": "corner"},
            {"category": "vase",             "constraint": "on_coffee_table"},
            {"category": "curtain",          "constraint": "at_window"},
            {"category": "pendant_light",    "constraint": "ceiling_center"},
        ],
    },

    "dining": {
        "primary": [
            {"category": "dining_table", "constraint": "center_of_room"},
        ],
        "secondary": [
            {"category": "dining_chair", "constraint": "around_table", "count": 4},
        ],
        "accent": [
            {"category": "pendant_light",      "constraint": "ceiling_center"},
            {"category": "vase",               "constraint": "on_dining_table"},
            {"category": "plant_potted_small", "constraint": "corner"},
            {"category": "curtain",            "constraint": "at_window"},
            {"category": "wine_rack",          "constraint": "against_wall", "condition": "room_area>10"},
        ],
    },

    "kitchen": {
        "primary": [],
        "secondary": [],
        "accent": [
            {"category": "plant_potted_small", "constraint": "corner"},
        ],
    },

    "bath": {
        "primary":   [],
        "secondary": [],
        "accent": [
            {"category": "plant_potted_small", "constraint": "corner", "condition": "room_area>4"},
        ],
    },

    "office": {
        "primary": [
            {"category": "desk", "constraint": "against_wall"},
        ],
        "secondary": [
            {"category": "office_chair", "constraint": "in_front_of_desk"},
            {"category": "bookshelf",    "constraint": "against_wall"},
        ],
        "accent": [
            {"category": "area_rug_rect",      "constraint": "under_desk"},
            {"category": "plant_potted_small", "constraint": "corner"},
            {"category": "floor_lamp",         "constraint": "corner"},
            {"category": "curtain",            "constraint": "at_window"},
            {"category": "desk_lamp",          "constraint": "on_coffee_table"},
        ],
    },

    "hallway": {
        "primary":   [],
        "secondary": [],
        "accent": [
            {"category": "plant_potted_tall", "constraint": "corner"},
        ],
    },

    "entry": {
        "primary":   [],
        "secondary": [],
        "accent": [
            {"category": "plant_potted_tall", "constraint": "corner"},
            {"category": "coat_rack",         "constraint": "corner"},
        ],
    },

    "nursery": {
        "primary": [
            {"category": "crib", "constraint": "against_wall"},
        ],
        "secondary": [
            {"category": "changing_table", "constraint": "against_wall"},
            {"category": "rocking_chair",  "constraint": "against_wall", "condition": "room_area>8"},
        ],
        "accent": [
            {"category": "plant_potted_small", "constraint": "corner"},
        ],
    },

    "storage": {"primary": [], "secondary": [], "accent": []},
    "garage":  {"primary": [], "secondary": [], "accent": []},
}

TEMPLATES["study"] = TEMPLATES["office"]
