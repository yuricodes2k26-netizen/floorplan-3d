"""Shared OCR pass — runs once, feeds both label refinement and scale resolution.

Uses EasyOCR (PaddleOCR 3.x had unresolvable paddlex dependency issues in this env).
The interface is compatible with the spec: run_ocr + classify_boxes.
"""
from __future__ import annotations

import re
import logging
from typing import TYPE_CHECKING

import numpy as np

from app.schema.scene import OcrBox, Vec2

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

# Dimension patterns (compiled once)
_DIM_METRIC = re.compile(
    r"""
    \d+(?:[.,]\d+)?          # integer or decimal
    \s*(?:m|cm|mm)\b         # metric unit
    (?:                      # optional second dimension
        \s*[x×]\s*
        \d+(?:[.,]\d+)?
        \s*(?:m|cm|mm)\b
    )?
    """,
    re.VERBOSE | re.IGNORECASE,
)
_DIM_IMPERIAL = re.compile(
    r"""
    \d+                      # feet
    \s*['’‘]       # foot mark (', ', ')
    (?:                      # optional inches
        \s*\d+
        (?:["“”]|''|in\b)?
    )?
    (?:                      # optional second dimension
        \s*[x×]\s*
        \d+\s*['’‘](?:\s*\d+(?:["“”]|''|in\b)?)?
    )?
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _bbox_to_vec2(bbox: list) -> list[Vec2]:
    """Convert EasyOCR bbox (list of 4 [x,y] pairs) to list[Vec2]."""
    return [Vec2(x=float(pt[0]), y=float(pt[1])) for pt in bbox]


def _bbox_bounds(polygon: list[Vec2]) -> tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) of a polygon."""
    xs = [v.x for v in polygon]
    ys = [v.y for v in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _overlap_1d(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    """Fraction of the shorter segment that overlaps with the other."""
    overlap = max(0.0, min(a_max, b_max) - max(a_min, b_min))
    shorter = min(a_max - a_min, b_max - b_min)
    return overlap / shorter if shorter > 0 else 0.0


def _classify_role(text: str) -> str:
    """Pre-classify a single text string as 'dimension', 'label', or 'unknown'.

    Used before merging so we never collapse a label box into a dimension box.
    Lazy-imports classify_label to avoid a circular dependency at module load time.
    """
    from app.parsing.labels import classify_label  # lazy — avoid circular import

    if _DIM_METRIC.search(text) or _DIM_IMPERIAL.search(text):
        return "dimension"
    room_type, _ = classify_label(text)
    if room_type is not None:
        return "label"
    return "unknown"


def _merge_multiline(boxes: list[OcrBox]) -> list[OcrBox]:
    """Merge vertically adjacent boxes that form multi-line labels.

    Criteria: vertical gap < 1.5 × line_height AND horizontal overlap > 50%.
    Boxes with incompatible roles are never merged — a label box will not be
    absorbed into a dimension box and vice versa.
    """
    if not boxes:
        return boxes

    # Sort top-to-bottom, then left-to-right
    sorted_boxes = sorted(
        boxes,
        key=lambda b: (_bbox_bounds(b.polygon)[1], _bbox_bounds(b.polygon)[0]),
    )
    merged: list[OcrBox] = []
    used = [False] * len(sorted_boxes)

    for i, box in enumerate(sorted_boxes):
        if used[i]:
            continue
        xmin_i, ymin_i, xmax_i, ymax_i = _bbox_bounds(box.polygon)
        h_i = ymax_i - ymin_i
        group_text = box.text
        group_role = box.role
        group_conf = box.confidence
        group_xmin, group_ymin = xmin_i, ymin_i
        group_xmax, group_ymax = xmax_i, ymax_i
        used[i] = True

        for j, other in enumerate(sorted_boxes):
            if used[j]:
                continue

            # Never merge boxes with incompatible roles
            if other.role != "unknown" and group_role != "unknown" and other.role != group_role:
                continue

            xmin_j, ymin_j, xmax_j, ymax_j = _bbox_bounds(other.polygon)
            h_j = ymax_j - ymin_j
            line_height = max(h_i, h_j)

            # Check vertical proximity
            vert_gap = max(0.0, ymin_j - group_ymax, group_ymin - ymax_j)
            if vert_gap > 1.5 * line_height:
                continue

            # Check horizontal overlap
            horiz_overlap = _overlap_1d(group_xmin, group_xmax, xmin_j, xmax_j)
            if horiz_overlap < 0.5:
                continue

            # Adopt other's role if it's more specific than 'unknown'
            if group_role == "unknown" and other.role != "unknown":
                group_role = other.role

            group_text = group_text + " " + other.text
            group_conf = min(group_conf, other.confidence)
            group_xmin = min(group_xmin, xmin_j)
            group_ymin = min(group_ymin, ymin_j)
            group_xmax = max(group_xmax, xmax_j)
            group_ymax = max(group_ymax, ymax_j)
            used[j] = True

        merged.append(OcrBox(
            text=group_text,
            polygon=[
                Vec2(x=group_xmin, y=group_ymin),
                Vec2(x=group_xmax, y=group_ymin),
                Vec2(x=group_xmax, y=group_ymax),
                Vec2(x=group_xmin, y=group_ymax),
            ],
            confidence=group_conf,
            role=group_role,
        ))

    return merged


_CONF_THRESHOLD_LABEL = 0.70   # plain words OCR well
_CONF_THRESHOLD_DIM   = 0.35   # feet/inch marks score lower — use a relaxed cutoff


def run_ocr(image: np.ndarray) -> list[OcrBox]:
    """Run EasyOCR on the image. Returns classified, merged OcrBox list.

    Pipeline:
      1. Detect raw boxes.
         - Dimension-pattern text: keep if conf >= 0.35 (special chars score lower).
         - Everything else: keep if conf >= 0.70.
      2. Pre-classify each box individually (dimension / label / unknown).
      3. Merge vertically adjacent boxes with compatible roles only.
    """
    import easyocr  # lazy import — heavy load

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    raw_results = reader.readtext(image)

    boxes: list[OcrBox] = []
    for bbox, text, conf in raw_results:
        text = text.strip()
        is_dim = bool(_DIM_METRIC.search(text) or _DIM_IMPERIAL.search(text))
        threshold = _CONF_THRESHOLD_DIM if is_dim else _CONF_THRESHOLD_LABEL
        if conf < threshold:
            log.debug("OCR box dropped (conf %.2f < %.2f): %r", conf, threshold, text)
            continue
        role = _classify_role(text)
        boxes.append(OcrBox(
            text=text,
            polygon=_bbox_to_vec2(bbox),
            confidence=float(conf),
            role=role,
        ))

    boxes = _merge_multiline(boxes)
    log.info("OCR: %d boxes after merge (from %d raw)", len(boxes), len(raw_results))
    return boxes


def classify_boxes(boxes: list[OcrBox]) -> list[OcrBox]:
    """Re-classify boxes after merging (roles are already set; this is a no-op
    for boxes that were pre-classified, but re-runs classification on any box
    whose role is still 'unknown' after merging).
    """
    from app.parsing.labels import classify_label  # lazy import

    classified: list[OcrBox] = []
    for box in boxes:
        if box.role != "unknown":
            classified.append(box)
            continue
        text = box.text.strip()
        if _DIM_METRIC.search(text) or _DIM_IMPERIAL.search(text):
            role = "dimension"
        else:
            room_type, _ = classify_label(text)
            role = "label" if room_type is not None else "unknown"
        classified.append(box.model_copy(update={"role": role}))

    return classified
