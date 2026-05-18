"""Per-room-type furniture placement templates."""
from __future__ import annotations

from typing import TypedDict


class ItemSpec(TypedDict, total=False):
    category: str
    constraint: str
    count: int  # default 1


class RoomTemplate(TypedDict):
    required: list[ItemSpec]
    optional: list[ItemSpec]


TEMPLATES: dict[str, RoomTemplate] = {
    "bedroom": {
        "required": [
            {"category": "bed", "constraint": "against_longest_wall"},
        ],
        "optional": [
            {"category": "nightstand", "constraint": "flanking_bed", "count": 2},
            {"category": "wardrobe",   "constraint": "against_wall"},
        ],
    },
    "living_room": {
        "required": [
            {"category": "sofa", "constraint": "against_wall"},
        ],
        "optional": [
            {"category": "coffee_table", "constraint": "in_front_of_sofa"},
            {"category": "tv_stand",     "constraint": "facing_sofa"},
        ],
    },
    "dining": {
        "required": [
            {"category": "dining_table", "constraint": "center_of_room"},
        ],
        "optional": [
            {"category": "dining_chair", "constraint": "around_table", "count": 4},
        ],
    },
    "kitchen": {
        "required": [],
        "optional": [],
    },
    "bath": {
        "required": [],
        "optional": [],
    },
    "office": {
        "required": [
            {"category": "desk", "constraint": "against_wall"},
        ],
        "optional": [
            {"category": "office_chair", "constraint": "in_front_of_desk"},
            {"category": "bookshelf",    "constraint": "against_wall"},
        ],
    },
    "nursery": {
        "required": [
            {"category": "crib", "constraint": "against_wall"},
        ],
        "optional": [
            {"category": "changing_table", "constraint": "against_wall"},
        ],
    },
}

TEMPLATES["study"] = TEMPLATES["office"]
