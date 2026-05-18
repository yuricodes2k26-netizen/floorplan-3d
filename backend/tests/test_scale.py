"""Tests for dimension parsing and robust scale estimation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.parsing.scale import parse_dimension_text, _robust_median


def test_imperial_feet_only():
    assert parse_dimension_text("12'") == pytest_approx([3.6576], rel=1e-3)


def test_imperial_feet_and_inches():
    vals = parse_dimension_text("10'1\"")
    assert len(vals) == 1
    assert abs(vals[0] - 3.0734) < 0.001


def test_imperial_combined():
    vals = parse_dimension_text("10'1\" x 11'1\"")
    assert len(vals) == 2
    assert abs(vals[0] - 3.0734) < 0.001
    assert abs(vals[1] - 3.378)  < 0.001


def test_imperial_x_fragment():
    # "x 13'6\"" — starts mid-expression
    vals = parse_dimension_text("x 13'6\"")
    assert len(vals) == 1
    assert abs(vals[0] - 4.1148) < 0.001


def test_metric_meters():
    vals = parse_dimension_text("3.5m")
    assert abs(vals[0] - 3.5) < 0.001


def test_metric_cm():
    vals = parse_dimension_text("350cm")
    assert abs(vals[0] - 3.5) < 0.001


def test_metric_mm():
    vals = parse_dimension_text("3500mm")
    assert abs(vals[0] - 3.5) < 0.001


def test_metric_combined():
    vals = parse_dimension_text("3.5 × 4.2 m")
    assert len(vals) == 2
    assert abs(vals[0] - 3.5) < 0.001
    assert abs(vals[1] - 4.2) < 0.001


def test_noise_filtered():
    # Values outside [0.1, 50] are noise
    vals = parse_dimension_text("0'0\"")
    assert vals == []


def test_robust_median_removes_outlier():
    vals = [0.001, 0.001, 0.001, 0.001, 5.0]  # 5.0 is an outlier
    result = _robust_median(vals)
    assert result < 0.01


def test_robust_median_single():
    assert abs(_robust_median([0.0025]) - 0.0025) < 1e-9


def test_robust_median_empty():
    assert _robust_median([]) is None


# ── helpers ────────────────────────────────────────────────────────────────────

def pytest_approx(values, **kwargs):
    import pytest
    return pytest.approx(values, **kwargs)
