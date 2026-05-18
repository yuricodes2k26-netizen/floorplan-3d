"""Unit tests for Milestone 4: furniture library, constraints, and placer."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import numpy as np
import trimesh

from app.schema.scene import Scene, Room, Wall, Vec2, Vec3
from app.furniture.library import CATALOG, get_item, build_proxy_mesh
from app.furniture.templates import TEMPLATES
from app.furniture.constraints import (
    footprint_aabb,
    aabbs_overlap,
    against_wall_candidates,
    is_in_room,
    overlaps_placed,
    PlacedFootprint,
)
from app.furniture.placer import place_all, embed_furniture_meshes


def _square_room(side: float = 5.0, room_type: str = "living_room") -> Room:
    poly = [Vec2(x=0, y=0), Vec2(x=side, y=0), Vec2(x=side, y=side), Vec2(x=0, y=side)]
    return Room(
        polygon=poly, type=room_type,
        type_source="model", model_confidence=0.9, model_top_class=room_type,
        ceiling_height=2.7,
    )


def _make_scene(*rooms) -> Scene:
    return Scene(rooms=list(rooms))


# ── library ────────────────────────────────────────────────────────────────────

def test_catalog_not_empty():
    assert len(CATALOG) >= 10


def test_get_item_known():
    item = get_item("bed")
    assert item is not None
    assert item.category == "bed"


def test_get_item_unknown():
    assert get_item("spacecraft") is None


def test_proxy_mesh_is_trimesh():
    item = get_item("sofa")
    mesh = build_proxy_mesh(item)
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.faces) > 0


def test_proxy_mesh_bottom_at_zero():
    item = get_item("bed")
    mesh = build_proxy_mesh(item)
    assert abs(mesh.vertices[:, 2].min()) < 1e-6


def test_proxy_mesh_height_correct():
    item = get_item("wardrobe")
    mesh = build_proxy_mesh(item)
    assert abs(mesh.vertices[:, 2].max() - item.dims[2]) < 0.01


# ── templates ─────────────────────────────────────────────────────────────────

def test_bedroom_template_has_bed():
    t = TEMPLATES["bedroom"]
    cats = [s["category"] for s in t["required"]]
    assert "bed" in cats


def test_living_room_template_has_sofa():
    t = TEMPLATES["living_room"]
    cats = [s["category"] for s in t["required"]]
    assert "sofa" in cats


def test_study_is_office_alias():
    assert TEMPLATES["study"] is TEMPLATES["office"]


# ── constraints ───────────────────────────────────────────────────────────────

def test_footprint_aabb_no_rotation():
    # Axis-aligned box of 2×1 centred at (3,4)
    aabb = footprint_aabb(3.0, 4.0, 2.0, 1.0, 0.0)
    assert abs(aabb[0] - 2.0) < 1e-6  # xmin
    assert abs(aabb[1] - 3.5) < 1e-6  # ymin
    assert abs(aabb[2] - 4.0) < 1e-6  # xmax
    assert abs(aabb[3] - 4.5) < 1e-6  # ymax


def test_aabbs_overlap_true():
    a = (0.0, 0.0, 2.0, 2.0)
    b = (1.0, 1.0, 3.0, 3.0)
    assert aabbs_overlap(a, b)


def test_aabbs_overlap_false():
    a = (0.0, 0.0, 1.0, 1.0)
    b = (2.0, 0.0, 3.0, 1.0)
    assert not aabbs_overlap(a, b)


def test_against_wall_candidates_non_empty():
    room_pts = np.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=float)
    cands = against_wall_candidates(room_pts, 1.5, 0.8)
    assert len(cands) > 0


def test_against_wall_candidate_inside_room():
    from shapely.geometry import Polygon
    room_pts = np.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=float)
    room_poly = Polygon(room_pts)
    cands = against_wall_candidates(room_pts, 1.5, 0.8)
    # All valid candidates should be inside room
    valid = [c for c in cands if is_in_room(c[0], c[1], 1.5, 0.8, c[2], room_poly)]
    assert len(valid) > 0


def test_overlaps_placed_detects_collision():
    p = PlacedFootprint(category="sofa", x=2.5, y=2.5, rot=0.0, w=2.2, d=0.9)
    # Item centred almost at the same spot
    assert overlaps_placed(2.5, 2.5, 1.6, 2.0, 0.0, [p])


def test_overlaps_placed_no_collision():
    p = PlacedFootprint(category="sofa", x=0.5, y=0.5, rot=0.0, w=2.2, d=0.9)
    # Item on the opposite side
    assert not overlaps_placed(4.5, 4.5, 1.6, 2.0, 0.0, [p])


# ── placer ────────────────────────────────────────────────────────────────────

def test_place_all_living_room():
    scene = _make_scene(_square_room(6.0, "living_room"))
    place_all(scene)
    cats = {f.model_id for f in scene.furniture}
    # Sofa is required and should always be placed
    assert any("sofa" in mid for mid in cats)


def test_place_all_bedroom():
    scene = _make_scene(_square_room(5.0, "bedroom"))
    place_all(scene)
    cats = {f.model_id for f in scene.furniture}
    assert any("bed" in mid for mid in cats)


def test_place_all_unknown_room_type():
    scene = _make_scene(_square_room(5.0, "sauna"))
    place_all(scene)
    assert len(scene.furniture) == 0


def test_place_all_furniture_in_room():
    """All placed furniture should have positions inside the room polygon."""
    from shapely.geometry import Point, Polygon
    size = 6.0
    scene = _make_scene(_square_room(size, "living_room"))
    place_all(scene)
    room_poly = Polygon([(0, 0), (size, 0), (size, size), (0, size)])
    for fp in scene.furniture:
        pt = Point(fp.position.x, fp.position.y)
        assert room_poly.contains(pt), f"{fp.model_id} placed outside room: {fp.position}"


def test_embed_furniture_meshes():
    scene = _make_scene(_square_room(6.0, "living_room"))
    place_all(scene)
    ts = trimesh.Scene()
    embed_furniture_meshes(ts, scene)
    furniture_keys = [k for k in ts.geometry if k.startswith("furniture_")]
    assert len(furniture_keys) == len(scene.furniture)
