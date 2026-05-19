"""Room label dictionary, fuzzy matcher, geometric association, and fusion logic."""
from __future__ import annotations

import re
import logging
from typing import TYPE_CHECKING

from shapely.geometry import Point, Polygon as ShapelyPolygon

from app.schema.scene import OcrBox, Room, Vec2

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

LABEL_DICT: dict[str, list[str]] = {
    "bedroom":        ["bedroom", "bed room", "br", "mbr", "master bedroom",
                       "guest bedroom", "principal", "chambre", "schlafzimmer",
                       "dormitorio", "habitacion"],
    "living_room":    ["living", "living room", "lounge", "lr", "family room",
                       "great room", "salon", "wohnzimmer", "sala"],
    "kitchen":        ["kitchen", "kit", "kuche", "cocina", "cuisine"],
    "dining":         ["dining", "dining room", "dr", "esszimmer", "comedor",
                       "salle a manger"],
    "bath":           ["bath", "bathroom", "wc", "toilet", "ensuite", "powder",
                       "powder room", "salle de bain", "badezimmer", "bano"],
    "office":         ["office", "den", "library", "bureau", "despacho"],
    "study":          ["study"],
    "laundry":        ["laundry", "utility", "wash"],
    "mudroom":        ["mud room", "mudroom"],
    "pantry":         ["pantry", "larder"],
    "walk_in_closet": ["wic", "walk in closet", "walk-in", "walk in"],
    "closet":         ["closet", "wardrobe"],
    "garage":         ["garage"],
    "hallway":        ["hall", "hallway", "corridor", "foyer", "entrance"],
    "entry":          ["entry", "entryway", "vestibule"],
    "balcony":        ["balcony", "terrace", "deck", "patio"],
    "porch":          ["porch", "verandah", "veranda"],
    "storage":        ["storage", "store"],
    "nursery":        ["nursery"],
}

# Flat map: synonym -> room_type (built once)
_SYNONYM_TO_TYPE: dict[str, str] = {
    syn: room_type
    for room_type, synonyms in LABEL_DICT.items()
    for syn in synonyms
}
_ALL_SYNONYMS: list[str] = list(_SYNONYM_TO_TYPE.keys())

_TRAILING_DIGITS = re.compile(r"\s*\d+\s*$")
_PUNCTUATION = re.compile(r"[^\w\s]")
# Common OCR digit-for-letter substitutions in floor plan text
_OCR_SUBS: list[tuple[str, str]] = [
    ("0", "o"),
    ("1", "i"),
    ("5", "s"),
    ("6", "b"),
    ("8", "b"),
]


def _normalize(text: str) -> str:
    t = text.lower().strip()
    t = _PUNCTUATION.sub(" ", t)
    t = _TRAILING_DIGITS.sub("", t)
    # Apply OCR digit substitutions (only within word characters)
    for digit, letter in _OCR_SUBS:
        t = re.sub(rf"(?<=[a-z]){re.escape(digit)}(?=[a-z])|(?<=[a-z]){re.escape(digit)}$", letter, t)
    return t.strip()


def classify_label(text: str) -> tuple[str | None, float]:
    """Return (room_type, confidence_0_to_1) or (None, 0.0).

    Uses rapidfuzz to fuzzy-match against the flat synonym list.
    Threshold: score >= 85 (rapidfuzz 0..100 scale).
    """
    from rapidfuzz import process, fuzz

    normalized = _normalize(text)
    if not normalized:
        return None, 0.0

    match = process.extractOne(
        normalized,
        _ALL_SYNONYMS,
        scorer=fuzz.WRatio,
        score_cutoff=85,
    )
    if match is None:
        return None, 0.0

    synonym, score, _ = match
    room_type = _SYNONYM_TO_TYPE[synonym]
    return room_type, float(score) / 100.0


def associate_labels_to_rooms(
    rooms: list[Room],
    label_boxes: list[OcrBox],
    max_distance_px: float = 300.0,
) -> dict[str, list[tuple[str, str, float]]]:
    """Map label OCR boxes to rooms.

    Returns: {room_id -> [(raw_text, room_type, label_confidence), ...]}
    """
    result: dict[str, list[tuple[str, str, float]]] = {r.id: [] for r in rooms}
    room_polys = [
        ShapelyPolygon([(v.x, v.y) for v in r.polygon])
        for r in rooms
    ]

    for box in label_boxes:
        if box.role != "label":
            continue
        room_type, conf = classify_label(box.text)
        if room_type is None:
            continue

        xs = [v.x for v in box.polygon]
        ys = [v.y for v in box.polygon]
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
        centroid = Point(cx, cy)

        # Strict containment first
        assigned = None
        for room, poly in zip(rooms, room_polys):
            if poly.contains(centroid):
                assigned = room.id
                break

        # Nearest within threshold
        if assigned is None:
            best_d = float("inf")
            for room, poly in zip(rooms, room_polys):
                d = poly.distance(centroid)
                if d < best_d:
                    best_d = d
                    assigned = room.id
            if best_d > max_distance_px:
                assigned = None

        if assigned is not None:
            result[assigned].append((box.text, room_type, conf))

    return result


ALPHA = 1.0  # model weight
BETA = 2.0   # label weight (labels = low recall, high precision)


def fuse_room_type(
    model_softmax: dict[str, float],
    label_matches: list[tuple[str, str, float]],
) -> tuple[str, str, float, str | None, float | None]:
    """Fuse model softmax and label evidence to produce a final room type.

    Returns: (type, type_source, model_conf, label_text, label_conf)
    """
    model_top = max(model_softmax, key=lambda k: model_softmax[k])
    model_conf = float(model_softmax[model_top])

    if not label_matches:
        return model_top, "model", model_conf, None, None

    label_text = " / ".join(t for t, _, _ in label_matches)
    best_label_match = max(label_matches, key=lambda x: x[2])
    _, best_label_type, best_label_conf = best_label_match

    # When model is uninformative (undefined/background) → trust label directly
    is_uninformative = model_top in ("undefined", "background", "outdoor")
    if is_uninformative:
        return best_label_type, "label", model_conf, label_text, best_label_conf

    # When model is uncertain but has a real prediction → fuse (label wins)
    is_uncertain = model_conf < 0.6
    if is_uncertain:
        source = "fused" if best_label_type != model_top else "model"
        return best_label_type, source, model_conf, label_text, best_label_conf

    # General scoring: fuse model probability with label evidence
    label_types = {t for (_, t, _) in label_matches}
    candidates = set(model_softmax.keys()) | label_types

    best_type, best_score = model_top, -1.0
    for ctype in candidates:
        model_prob = model_softmax.get(ctype, 0.05)
        label_prob = max(
            (conf for (_, t, conf) in label_matches if t == ctype),
            default=0.0,
        )
        score = (model_prob ** ALPHA) * (label_prob ** BETA) if label_prob > 0 else model_prob ** ALPHA * 0.001
        if score > best_score:
            best_score = score
            best_type = ctype

    source = "model" if best_type == model_top else "fused"
    label_conf = max((c for (_, t, c) in label_matches if t == best_type), default=best_label_conf)
    return best_type, source, model_conf, label_text, label_conf


def apply_label_fusion(scene, label_boxes: list[OcrBox]):  # type: ignore[return]
    """Run OCR label association + fusion for every room in the scene.

    Mutates room objects in-place (updates type, type_source, label_text,
    label_confidence) and removes the internal model_softmax from metadata.
    """
    from app.parsing.adapter import _as_simple_polygon  # noqa: F401 (import guard)

    associations = associate_labels_to_rooms(scene.rooms, label_boxes)

    for room in scene.rooms:
        softmax_dict: dict[str, float] = room.metadata.pop("model_softmax", {})
        label_matches = associations.get(room.id, [])

        fused_type, source, model_conf, label_text, label_conf = fuse_room_type(
            softmax_dict, label_matches
        )

        room.type = fused_type
        room.type_source = source  # type: ignore[assignment]
        room.label_text = label_text
        room.label_confidence = label_conf
        room.model_confidence = model_conf
