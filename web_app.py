"""FastAPI + Uvicorn Web Dashboard and Control API for Canon PTZ Auto-Tracker."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from tracker_engine import AutoTrackerEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

engine = AutoTrackerEngine(config_path=BASE_DIR / "config.json")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    try:
        yield
    finally:
        engine.stop()


app = FastAPI(title="Canon PTZ Auto-Tracker", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def get_status() -> JSONResponse:
    return JSONResponse(engine.get_status())


@app.get("/api/config")
async def get_config() -> JSONResponse:
    return JSONResponse(engine.get_config())


@app.post("/api/config")
async def update_config(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    updated = await asyncio.to_thread(engine.update_config, payload)
    return JSONResponse({"status": "ok", "config": updated})


@app.post("/api/tracking")
async def set_tracking(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    enabled = bool(payload.get("enabled", False))
    updated = await asyncio.to_thread(engine.set_tracking_enabled, enabled)
    return JSONResponse({"status": "ok", "tracking_enabled": updated["tracking_enabled"]})


async def _mjpeg_stream(request: Request):
    last_seq = 0
    with engine.stream_client():
        while True:
            if await request.is_disconnected():
                break
            jpeg_bytes, new_seq = await asyncio.to_thread(engine.get_latest_jpeg, last_seq, 0.5)
            if jpeg_bytes is not None and new_seq != last_seq:
                last_seq = new_seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg_bytes)).encode("ascii") + b"\r\n\r\n"
                    + jpeg_bytes
                    + b"\r\n"
                )
            else:
                await asyncio.sleep(0.05)


@app.get("/video_feed")
async def video_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_stream(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )
