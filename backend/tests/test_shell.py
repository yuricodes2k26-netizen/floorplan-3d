"""Unit tests for Milestone 3: shell geometry and GLB export."""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import trimesh

from app.schema.scene import Scene, Wall, Room, Opening, Vec2
from app.geometry.shell import build_shell, build_wall_mesh, build_floor_mesh, build_ceiling_mesh
from app.geometry.gltf_export import export_glb


def _square_poly(side: float) -> list[Vec2]:
    return [Vec2(x=0, y=0), Vec2(x=side, y=0), Vec2(x=side, y=side), Vec2(x=0, y=side)]


def _rect_poly(w: float, t: float) -> list[Vec2]:
    return [Vec2(x=0, y=0), Vec2(x=w, y=0), Vec2(x=w, y=t), Vec2(x=0, y=t)]


def _make_room(room_type: str = "living_room", size: float = 5.0) -> Room:
    return Room(
        polygon=_square_poly(size),
        type=room_type,
        type_source="model",
        model_confidence=0.9,
        model_top_class=room_type,
        ceiling_height=2.7,
    )


def _make_wall(width: float = 5.0, thickness: float = 0.2, height: float = 2.7) -> Wall:
    return Wall(polygon=_rect_poly(width, thickness), height=height)


# ── wall mesh ──────────────────────────────────────────────────────────────────

def test_wall_mesh_non_empty():
    wall = _make_wall()
    mesh = build_wall_mesh(wall)
    assert mesh is not None
    assert len(mesh.faces) > 0


def test_wall_mesh_height():
    wall = _make_wall(width=4.0, thickness=0.2, height=3.0)
    mesh = build_wall_mesh(wall)
    zmax = mesh.vertices[:, 2].max()
    assert abs(zmax - 3.0) < 0.01


def test_wall_mesh_degenerate():
    wall = Wall(polygon=[Vec2(x=0, y=0), Vec2(x=0.001, y=0)], height=2.7)
    mesh = build_wall_mesh(wall)
    assert mesh is None or len(mesh.faces) == 0


# ── floor mesh ─────────────────────────────────────────────────────────────────

def test_floor_mesh_non_empty():
    room = _make_room()
    mesh = build_floor_mesh(room)
    assert mesh is not None
    assert len(mesh.faces) > 0


def test_floor_mesh_at_z0():
    room = _make_room()
    mesh = build_floor_mesh(room)
    assert np.allclose(mesh.vertices[:, 2], 0.0)


def test_floor_mesh_area():
    room = _make_room(size=4.0)
    mesh = build_floor_mesh(room)
    # Area should be ~16 m²
    assert abs(mesh.area - 16.0) < 0.1


# ── ceiling mesh ───────────────────────────────────────────────────────────────

def test_ceiling_mesh_non_empty():
    room = _make_room()
    mesh = build_ceiling_mesh(room)
    assert mesh is not None
    assert len(mesh.faces) > 0


def test_ceiling_mesh_at_ceiling_height():
    room = _make_room()
    room.ceiling_height = 2.7
    mesh = build_ceiling_mesh(room)
    assert np.allclose(mesh.vertices[:, 2], 2.7)


# ── build_shell ────────────────────────────────────────────────────────────────

def _make_minimal_scene() -> Scene:
    wall = _make_wall()
    room = _make_room()
    return Scene(walls=[wall], rooms=[room])


def test_build_shell_returns_trimesh_scene():
    scene = _make_minimal_scene()
    ts = build_shell(scene)
    assert isinstance(ts, trimesh.Scene)


def test_build_shell_has_wall_and_floor():
    scene = _make_minimal_scene()
    ts = build_shell(scene)
    keys = list(ts.geometry.keys())
    assert any(k.startswith("wall_") for k in keys)
    assert any(k.startswith("floor_") for k in keys)
    # Ceilings are now provided by the unified roof slab
    assert "roof_slab" in keys


def test_build_shell_skips_background():
    scene = Scene(
        walls=[],
        rooms=[_make_room("background"), _make_room("living_room")],
    )
    ts = build_shell(scene)
    floor_keys = [k for k in ts.geometry if k.startswith("floor_")]
    # Only living_room floor should be present
    assert len(floor_keys) == 1


# ── gltf export ────────────────────────────────────────────────────────────────

def test_export_glb_writes_file():
    scene = _make_minimal_scene()
    ts = build_shell(scene)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "shell.glb")
        path = export_glb(ts, scene, out)
        assert path.exists()
        assert path.stat().st_size > 100


def test_export_glb_is_valid_glb():
    scene = _make_minimal_scene()
    ts = build_shell(scene)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "shell.glb")
        path = export_glb(ts, scene, out)
        data = path.read_bytes()
        # GLB magic: 0x46546C67 ('glTF')
        assert data[:4] == b"glTF"
