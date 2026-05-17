"""Basic tests for the Scene schema."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.schema.scene import Scene, Wall, Room, Opening, FixedIcon, Vec2, Vec3


def test_scene_serializes_empty():
    scene = Scene()
    data = scene.model_dump()
    assert data["version"] == "1.0"
    assert data["walls"] == []
    assert data["rooms"] == []


def test_wall_roundtrip():
    wall = Wall(polygon=[Vec2(x=0, y=0), Vec2(x=10, y=0), Vec2(x=10, y=5), Vec2(x=0, y=5)])
    assert len(wall.polygon) == 4
    assert wall.height == 2.7


def test_room_requires_type_source():
    room = Room(
        polygon=[Vec2(x=0, y=0), Vec2(x=5, y=0), Vec2(x=5, y=5), Vec2(x=0, y=5)],
        type="bedroom",
        type_source="model",
        model_confidence=0.9,
        model_top_class="Bed Room",
    )
    assert room.type == "bedroom"
    assert room.type_source == "model"


def test_opening_door():
    opening = Opening(
        wall_id="w1",
        start=Vec2(x=1, y=0),
        end=Vec2(x=2, y=0),
        height=2.1,
        sill_height=0.0,
        type="door",
    )
    assert opening.type == "door"
    assert opening.sill_height == 0.0
