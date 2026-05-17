"""Tests for label dictionary, fuzzy matching, and fusion logic."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.parsing.labels import classify_label, fuse_room_type, LABEL_DICT


def test_exact_match_bedroom():
    room_type, conf = classify_label("BEDROOM")
    assert room_type == "bedroom"
    assert conf > 0.85


def test_fuzzy_match_ocr_typo():
    # OCR zero-for-O typo
    room_type, conf = classify_label("BEDR0OM")
    assert room_type == "bedroom"


def test_trailing_digit_stripped():
    room_type, conf = classify_label("BEDROOM 2")
    assert room_type == "bedroom"


def test_living_room_variants():
    for text in ["LIVING ROOM", "Living", "Family Room", "Great Room"]:
        room_type, _ = classify_label(text)
        assert room_type == "living_room", f"{text!r} should match living_room"


def test_balcony_from_terrace():
    room_type, conf = classify_label("TERRACE")
    assert room_type == "balcony"


def test_no_match_returns_none():
    room_type, conf = classify_label("XYZZY")
    assert room_type is None
    assert conf == 0.0


def test_dimension_text_should_not_match():
    # A pure dimension string should not fuzzy-match as a room label
    # (the classify_label function doesn't filter dimensions — that's done in classify_boxes)
    # But it should not match a room type
    room_type, _ = classify_label("10'1\" x 11'1\"")
    assert room_type is None


def test_fuse_no_labels_returns_model():
    softmax = {"bedroom": 0.9, "living_room": 0.05, "undefined": 0.05}
    room_type, source, model_conf, label_text, label_conf = fuse_room_type(softmax, [])
    assert room_type == "bedroom"
    assert source == "model"
    assert label_text is None


def test_fuse_label_overrides_undefined():
    softmax = {"undefined": 0.8, "bedroom": 0.1, "living_room": 0.1}
    matches = [("BEDROOM", "bedroom", 0.95)]
    room_type, source, model_conf, label_text, label_conf = fuse_room_type(softmax, matches)
    assert room_type == "bedroom"
    assert source == "label"


def test_fuse_label_confirms_model():
    softmax = {"kitchen": 0.85, "undefined": 0.10, "living_room": 0.05}
    matches = [("KITCHEN", "kitchen", 1.0)]
    room_type, source, _, _, _ = fuse_room_type(softmax, matches)
    assert room_type == "kitchen"


def test_fuse_label_corrects_model():
    # Model says living_room but OCR says bedroom strongly
    softmax = {"living_room": 0.5, "bedroom": 0.3, "undefined": 0.2}
    matches = [("BEDROOM", "bedroom", 1.0)]
    room_type, source, _, _, _ = fuse_room_type(softmax, matches)
    assert room_type == "bedroom"
    assert source == "fused"
