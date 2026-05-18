"""API endpoint tests — uses httpx TestClient, mocks Celery and Redis."""
import sys, os, json, io, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.storage.local import LocalStorage, set_storage
from app.schema.scene import Scene, Room, Wall, Vec2


# ── fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_storage(tmp_path):
    s = LocalStorage(base_dir=tmp_path)
    set_storage(s)
    return s


@pytest.fixture
def client(tmp_storage):
    return TestClient(app)


def _done_job_id(tmp_storage) -> str:
    """Create a pre-built job artifact set and return its job_id."""
    job_id = str(uuid.uuid4())
    scene = Scene(
        walls=[Wall(polygon=[Vec2(x=0, y=0), Vec2(x=5, y=0), Vec2(x=5, y=0.2), Vec2(x=0, y=0.2)])],
        rooms=[
            Room(
                polygon=[Vec2(x=0, y=0), Vec2(x=5, y=0), Vec2(x=5, y=5), Vec2(x=0, y=5)],
                type="living_room",
                type_source="model",
                model_confidence=0.9,
                model_top_class="living_room",
            )
        ],
    )
    tmp_storage.save_upload(job_id, b"fakepng", "plan.png")
    tmp_storage.save_scene(job_id, scene.model_dump_json())
    tmp_storage.save_glb(job_id, b"glTF" + b"\x00" * 100)
    return job_id


# ── health ─────────────────────────────────────────────────────────────────────

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ── upload ─────────────────────────────────────────────────────────────────────

def test_upload_enqueues_job(client):
    with patch("app.api.routes.run_pipeline") as mock_task, \
         patch("app.api.routes._redis_lib") as mock_redis_mod:
        mock_task.delay = MagicMock(return_value=None)
        mock_redis_mod.from_url = MagicMock(return_value=MagicMock(hset=MagicMock()))  # type: ignore
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
        r = client.post(
            "/api/upload",
            files={"file": ("plan.png", io.BytesIO(png), "image/png")},
        )
    assert r.status_code == 200
    assert "job_id" in r.json()
    mock_task.delay.assert_called_once()


def test_upload_rejects_oversized(client):
    with patch("app.api.routes.run_pipeline"), \
         patch("app.api.routes._redis_lib"):
        big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (11 * 1024 * 1024)
        r = client.post(
            "/api/upload",
            files={"file": ("plan.png", io.BytesIO(big), "image/png")},
        )
    assert r.status_code == 413


def test_upload_rejects_non_image(client):
    with patch("app.api.routes.run_pipeline"), \
         patch("app.api.routes._redis_lib"):
        r = client.post(
            "/api/upload",
            files={"file": ("doc.pdf", io.BytesIO(b"%PDF"), "application/pdf")},
        )
    assert r.status_code == 400


# ── job status ─────────────────────────────────────────────────────────────────

def test_job_not_found(client):
    with patch("app.api.routes.get_job_state", return_value={}):
        r = client.get("/api/jobs/no-such-id")
    assert r.status_code == 404


def test_job_status_queued(client):
    state = {"status": "queued", "progress": 0, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.get("/api/jobs/fake-id")
    assert r.status_code == 200
    assert r.json()["status"] == "queued"


def test_job_status_done(client):
    state = {"status": "done", "progress": 100, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.get("/api/jobs/fake-id")
    assert r.status_code == 200
    assert r.json()["progress"] == 100


# ── scene JSON ────────────────────────────────────────────────────────────────

def test_get_scene_not_done(client):
    state = {"status": "parsing", "progress": 10, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.get("/api/scenes/fake-id")
    assert r.status_code == 409


def test_get_scene_returns_json(client, tmp_storage):
    job_id = _done_job_id(tmp_storage)
    state = {"status": "done", "progress": 100, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.get(f"/api/scenes/{job_id}")
    assert r.status_code == 200
    data = r.json()
    assert "rooms" in data
    assert len(data["rooms"]) == 1


# ── GLB stream ────────────────────────────────────────────────────────────────

def test_get_glb_not_done(client):
    state = {"status": "building", "progress": 70, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.get("/api/scenes/fake-id/glb")
    assert r.status_code == 409


def test_get_glb_returns_bytes(client, tmp_storage):
    job_id = _done_job_id(tmp_storage)
    state = {"status": "done", "progress": 100, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.get(f"/api/scenes/{job_id}/glb")
    assert r.status_code == 200
    assert r.headers["content-type"] == "model/gltf-binary"
    assert r.content[:4] == b"glTF"


# ── room type override ────────────────────────────────────────────────────────

def test_override_room_type(client, tmp_storage):
    job_id = _done_job_id(tmp_storage)
    scene = Scene.model_validate_json(tmp_storage.load_scene_json(job_id))
    room_id = scene.rooms[0].id

    state = {"status": "done", "progress": 100, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.post(
            f"/api/scenes/{job_id}/rooms/{room_id}/type",
            json={"type": "bedroom"},
        )
    assert r.status_code == 200
    assert r.json()["type"] == "bedroom"

    # Verify persisted
    updated = Scene.model_validate_json(tmp_storage.load_scene_json(job_id))
    assert updated.rooms[0].type == "bedroom"


def test_override_room_missing_type_field(client, tmp_storage):
    job_id = _done_job_id(tmp_storage)
    state = {"status": "done", "progress": 100, "error": "", "warnings": []}
    with patch("app.api.routes.get_job_state", return_value=state):
        r = client.post(
            f"/api/scenes/{job_id}/rooms/some-id/type",
            json={},
        )
    assert r.status_code == 422


# ── storage ────────────────────────────────────────────────────────────────────

def test_local_storage_roundtrip(tmp_path):
    s = LocalStorage(tmp_path)
    job_id = "test-job"
    s.save_upload(job_id, b"data", "plan.png")
    assert s.upload_path(job_id).exists()
    s.save_scene(job_id, '{"version":"1.0"}')
    assert s.load_scene_json(job_id) == '{"version":"1.0"}'
    s.save_glb(job_id, b"glTFbinary")
    assert s.glb_path(job_id).read_bytes() == b"glTFbinary"
    s.delete_job(job_id)
    assert not (tmp_path / job_id).exists()
