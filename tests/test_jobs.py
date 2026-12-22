"""Offline regression tests. Storage and the 3D pipeline are isolated."""
import asyncio
import importlib.util
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi import BackgroundTasks, HTTPException, UploadFile
from fastapi.testclient import TestClient
from app import frontend


class JobTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        spec = importlib.util.spec_from_file_location("jobs_test_api", frontend.ROOT / "app/main.py")
        self.api = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, MODEL_API_STORAGE_DIR=tmp.name), patch.dict(
            sys.modules, {"jobs_test_api": self.api, "open3d": MagicMock(), "app.convert": MagicMock()}
        ):
            spec.loader.exec_module(self.api)

    def test_concurrent_upload_and_restore(self):
        api = self.api
        project = api.projects.create("Offline")

        def upload(i):
            tasks = BackgroundTasks()
            video = UploadFile(io.BytesIO(b"fixture"), filename=f"{i}.mp4")
            job = asyncio.run(api._create_job(tasks, video, project.id))
            self.assertEqual(len(tasks.tasks), 1)
            return job

        with patch.object(api, "validate_video", side_effect=ValueError("bad media")):
            with self.assertRaises(HTTPException) as error:
                upload(-1)
            self.assertEqual(error.exception.status_code, 422)
        with patch.object(api, "validate_video"), ThreadPoolExecutor(max_workers=6) as pool:
            jobs = list(pool.map(upload, range(12)))
        restored = api.ProjectStore().get(project.id)
        self.assertEqual(len(restored.job_ids), 12)
        self.assertEqual(set(restored.job_ids), {j.id for j in jobs})
        for seq, jid in enumerate(restored.job_ids, 1):
            job = api.JobStore().update(jid, progress=42)
            self.assertEqual(job.project_sequence, seq)
            self.assertEqual(job.project_id, project.id)
        self.assertFalse((self.root / "projects.json.tmp").exists())

    def test_failed_replace_keeps_previous_job(self):
        api = self.api
        job = api.store.create("demo.mp4")
        api.persist_job(job)
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                api.persist_job(api.store.update(job.id, progress=60))
        self.assertEqual(api.JobStore().get(job.id).progress, 0)
        self.assertEqual(len(list(api.job_dir(job.id).iterdir())), 1)

    def test_resume_needs_complete_sparse_trio(self):
        api = self.api
        for ext in ("txt", "bin"):
            job = api.store.create("demo.mp4")
            api.store.update(job.id, progress=95, status=api.JobStatus.failed)
            tasks = BackgroundTasks()
            dense = api.job_dir(job.id) / "dense"
            for directory in ("images", "stereo", "sparse"):
                (dense / directory).mkdir(parents=True)
            for part in ("cameras", "images", "points3D"):
                file = dense / "sparse" / f"{part}.{ext}"
                file.touch()
                with self.assertRaises(HTTPException) as error:
                    api.resume_job(job.id, tasks)
                self.assertEqual(error.exception.status_code, 409)
                self.assertFalse(tasks.tasks)
                file.write_bytes(b"fixture")
            updated = api.resume_job(job.id, tasks)
            self.assertEqual(tasks.tasks[0].args, (job.id, 95))
            self.assertEqual(updated.progress, 95)
            self.assertEqual(json.loads((dense.parent / "job.json").read_text())["progress"], 95)

    def test_local_origins(self):
        client = TestClient(self.api.app, base_url="http://127.0.0.1:8000")
        self.assertEqual(client.get("/health", headers={"Origin": "https://example.org"}).status_code, 403)
        self.assertEqual(client.get("/health", headers={"Origin": "http://localhost:5500"}).status_code, 200)
        self.assertEqual(client.get("/health", headers={"Host": "example.org"}).status_code, 400)

    def test_viewer_file_scope(self):
        client = TestClient(frontend.app, base_url="http://localhost:5500")
        self.assertEqual(client.get("/video_upload.html").status_code, 200)
        with patch.object(frontend, "ROOT", self.root):
            storage = self.root / "storage"
            storage.mkdir()
            (storage / "demo.glb").write_bytes(b"model")
            (storage / "index.json").write_bytes(b"{}")
            (storage / "link.glb").symlink_to(self.root / "projects.json")
            self.assertEqual(client.get("/storage/demo.glb").content, b"model")
            for path in ("/storage/index.json", "/storage/link.glb", "/projects.json"):
                self.assertEqual(client.get(path).status_code, 404)

    def test_job_directory_and_assistant_endpoint_limits(self):
        with self.assertRaises(HTTPException):
            self.api.job_dir("..")
        with self.assertRaises(HTTPException):
            self.api._post_chat_completions("http://example.org", {}, [], "", None)
