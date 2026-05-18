"""Local filesystem storage backend.

Writes all job artifacts to ./data/<job_id>/.
Abstracted behind StorageBackend so an S3 implementation can swap in later.
"""
from __future__ import annotations

import json
import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path


class StorageBackend(ABC):
    @abstractmethod
    def save_upload(self, job_id: str, data: bytes, filename: str) -> Path:
        ...

    @abstractmethod
    def upload_path(self, job_id: str) -> Path:
        ...

    @abstractmethod
    def save_scene(self, job_id: str, scene_json: str) -> Path:
        ...

    @abstractmethod
    def load_scene_json(self, job_id: str) -> str:
        ...

    @abstractmethod
    def save_glb(self, job_id: str, data: bytes) -> Path:
        ...

    @abstractmethod
    def glb_path(self, job_id: str) -> Path:
        ...

    @abstractmethod
    def job_dir(self, job_id: str) -> Path:
        ...

    @abstractmethod
    def delete_job(self, job_id: str) -> None:
        ...


class LocalStorage(StorageBackend):
    """Store artifacts in <base_dir>/<job_id>/."""

    def __init__(self, base_dir: str | Path = "./data") -> None:
        self._base = Path(base_dir)

    def job_dir(self, job_id: str) -> Path:
        d = self._base / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_upload(self, job_id: str, data: bytes, filename: str) -> Path:
        ext = Path(filename).suffix or ".png"
        path = self.job_dir(job_id) / f"upload{ext}"
        path.write_bytes(data)
        return path

    def upload_path(self, job_id: str) -> Path:
        d = self.job_dir(job_id)
        for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
            p = d / f"upload{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"No upload found for job {job_id}")

    def save_scene(self, job_id: str, scene_json: str) -> Path:
        path = self.job_dir(job_id) / "scene.json"
        path.write_text(scene_json, encoding="utf-8")
        return path

    def load_scene_json(self, job_id: str) -> str:
        return (self.job_dir(job_id) / "scene.json").read_text(encoding="utf-8")

    def save_glb(self, job_id: str, data: bytes) -> Path:
        path = self.job_dir(job_id) / "shell.glb"
        path.write_bytes(data)
        return path

    def glb_path(self, job_id: str) -> Path:
        p = self.job_dir(job_id) / "shell.glb"
        if not p.exists():
            raise FileNotFoundError(f"No GLB for job {job_id}")
        return p

    def delete_job(self, job_id: str) -> None:
        d = self._base / job_id
        if d.exists():
            shutil.rmtree(d)


# Module-level singleton — overrideable in tests
_storage: StorageBackend = LocalStorage()


def get_storage() -> StorageBackend:
    return _storage


def set_storage(backend: StorageBackend) -> None:
    global _storage
    _storage = backend
