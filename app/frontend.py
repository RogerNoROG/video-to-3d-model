"""Serve the local viewer and its model previews without exposing the project tree."""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/")
@app.get("/video_upload.html")
def viewer():
    return FileResponse(ROOT / "video_upload.html")


@app.get("/storage/{name:path}")
def preview(name: str):
    storage = (ROOT / "storage").resolve()
    path = (storage / name).resolve()
    if storage not in path.parents or path.suffix.lower() != ".glb" or not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="model/gltf-binary")
