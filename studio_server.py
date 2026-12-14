#!/usr/bin/env python3
"""Local FastAPI server for the Img-3D Web Studio UI and Colab GPU Worker proxy."""

from __future__ import annotations

import argparse
import asyncio
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR = ROOT_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
STUDIO_HTML = ROOT_DIR / "studio.html"

app = FastAPI(title="Img-3D Local Web Studio")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

COLAB_CONN: dict[str, str] = {"url": "", "token": ""}
LOCAL_JOBS: dict[str, dict[str, Any]] = {}


class ConnectRequest(BaseModel):
    url: str
    token: str


def _colab_headers() -> dict[str, str]:
    if not COLAB_CONN["url"] or not COLAB_CONN["token"]:
        raise HTTPException(status_code=400, detail="Not connected to a Colab GPU Worker yet.")
    return {"Authorization": f"Bearer {COLAB_CONN['token']}"}


async def _poll_colab_job(job_id: str, worker_url: str, token: str) -> None:
    """Poll Colab worker until completion, then download generated artifacts into outputs/."""
    job = LOCAL_JOBS[job_id]
    headers = {"Authorization": f"Bearer {token}"}
    offset = 0
    poll_failures = 0
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            while True:
                try:
                    resp = await client.get(f"{worker_url}/api/jobs/{job_id}", params={"offset": offset}, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    poll_failures = 0
                except (httpx.HTTPError, httpx.TimeoutException) as exc:
                    poll_failures += 1
                    err_desc = f"{type(exc).__name__}: {exc}".strip(": ")
                    job["logs"].append(f"[Local] Transient poll retry ({poll_failures}/15): {err_desc}")
                    if poll_failures >= 15:
                        raise RuntimeError(f"Lost connection to Colab worker after 15 retries ({err_desc})") from exc
                    await asyncio.sleep(3.0)
                    continue

                job["stage"] = data["stage"]
                job["progress"] = data["progress"]
                job["logs"].extend(data.get("logs", []))
                offset = data.get("next_offset", offset)
                job["error"] = data.get("error")

                if data["status"] == "error":
                    job["status"] = "error"
                    job["downloading"] = None
                    break

                if data["status"] == "done":
                    outs = data.get("outputs", {})
                    glb_raw = outs.get("glb_name")
                    glb_safe = Path(glb_raw).name if glb_raw else "model.glb"
                    job["status"] = "downloading"
                    job["stage"] = "Downloading outputs to local disk..."
                    job["progress"] = 90
                    job["downloading"] = {"glb_name": glb_safe, "percent": 2}

                    file_keys = [k for k in ("glb_name", "obj_zip_name", "preview_png_name") if outs.get(k)]
                    total_files = max(1, len(file_keys))
                    saved: dict[str, str | None] = {"glb_name": None, "obj_zip_name": None, "preview_png_name": None}

                    for idx, key in enumerate(file_keys):
                        safe_name = Path(outs[key]).name
                        dest = OUTPUTS_DIR / safe_name
                        part = dest.with_suffix(dest.suffix + ".part")
                        base_pct = int((idx / total_files) * 100)
                        span_pct = int((1 / total_files) * 100)
                        last_err: Exception | None = None

                        for attempt in range(1, 4):
                            try:
                                async with client.stream("GET", f"{worker_url}/api/jobs/{job_id}/files/{safe_name}", headers=headers) as fresp:
                                    fresp.raise_for_status()
                                    cl_hdr = fresp.headers.get("content-length")
                                    expected = int(cl_hdr) if cl_hdr and cl_hdr.isdigit() else 0
                                    got = 0
                                    with part.open("wb") as fh:
                                        async for chunk in fresp.aiter_bytes(chunk_size=131072):
                                            fh.write(chunk)
                                            got += len(chunk)
                                            if expected > 0:
                                                frac = min(1.0, got / expected)
                                                job["downloading"]["percent"] = max(2, min(99, base_pct + int(frac * span_pct)))
                                if expected > 0 and got != expected:
                                    raise IOError(f"Truncated download for {safe_name}: got {got} of {expected} bytes")
                                if safe_name.lower().endswith(".zip"):
                                    with zipfile.ZipFile(part) as zf:
                                        if zf.testzip() is not None:
                                            raise zipfile.BadZipFile(f"Corrupt zip entry in {safe_name}")
                                part.replace(dest)
                                job["downloading"]["percent"] = min(99, base_pct + span_pct)
                                last_err = None
                                break
                            except Exception as exc:
                                last_err = exc
                                if part.exists():
                                    part.unlink(missing_ok=True)
                                job["logs"].append(f"[Local] Download retry ({attempt}/3) for {safe_name}: {type(exc).__name__}: {exc}")
                                await asyncio.sleep(3.0)
                        if last_err is not None:
                            raise last_err
                        saved[key] = safe_name

                    job["outputs"] = saved
                    job["downloading"] = None
                    job["progress"] = 100
                    job["stage"] = "Saved to outputs/"
                    job["status"] = "done"
                    job["logs"].append(f"[Local] Saved outputs to {OUTPUTS_DIR}")
                    break

                job["status"] = data["status"]
                await asyncio.sleep(2.0)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}".strip(": ")
        job["downloading"] = None
        job["status"] = "error"
        job["error"] = err_msg
        job["logs"].append(f"[Local] Poll/download error: {err_msg}")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not STUDIO_HTML.is_file():
        raise HTTPException(status_code=404, detail="studio.html not found")
    return HTMLResponse(STUDIO_HTML.read_text(encoding="utf-8"))


@app.post("/api/colab/connect")
async def colab_connect(req: ConnectRequest) -> dict[str, Any]:
    url = req.url.strip().rstrip("/")
    token = req.token.strip()
    if not url.startswith("http"):
        raise HTTPException(status_code=400, detail="Worker URL must start with http:// or https://")
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{url}/api/info", headers={"Authorization": f"Bearer {token}"})
            if resp.status_code == 401:
                raise HTTPException(status_code=401, detail="Colab Worker rejected the Session Token.")
            resp.raise_for_status()
            info = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Colab Worker: {exc}") from exc

    COLAB_CONN["url"] = url
    COLAB_CONN["token"] = token
    return {"connected": True, **info}


@app.get("/api/colab/status")
async def colab_status() -> dict[str, Any]:
    if not COLAB_CONN["url"]:
        return {"connected": False}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{COLAB_CONN['url']}/api/info", headers=_colab_headers())
            resp.raise_for_status()
            return {"connected": True, **resp.json()}
    except Exception as exc:
        return {"connected": False, "error": str(exc)}


@app.post("/api/jobs")
async def create_job(
    image: UploadFile = File(...),
    config_json: str = Form(...),
    mesh_name: str = Form(default=""),
) -> dict[str, str]:
    headers = _colab_headers()
    worker_url = COLAB_CONN["url"]
    token = COLAB_CONN["token"]
    json.loads(config_json)  # validate JSON early
    img_bytes = await image.read()

    files: dict[str, Any] = {
        "image": (image.filename or "input.png", img_bytes, image.content_type or "image/png"),
    }
    if mesh_name.strip():
        mesh_path = OUTPUTS_DIR / Path(mesh_name.strip()).name
        if not mesh_path.is_file():
            raise HTTPException(status_code=404, detail=f"Mesh not found in outputs/: {mesh_path.name}")
        files["mesh"] = (mesh_path.name, mesh_path.read_bytes(), "model/gltf-binary")

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            f"{worker_url}/api/jobs",
            headers=headers,
            files=files,
            data={"config_json": config_json},
        )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        job_id = resp.json()["job_id"]

    LOCAL_JOBS[job_id] = {
        "status": "queued",
        "stage": "Submitted to Colab GPU...",
        "progress": 5,
        "logs": [f"[Local] Submitted job {job_id} to {worker_url}"],
        "outputs": {},
        "error": None,
    }
    asyncio.create_task(_poll_colab_job(job_id, worker_url, token))
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    if job_id not in LOCAL_JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return LOCAL_JOBS[job_id]


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    headers = _colab_headers()
    async with httpx.AsyncClient(timeout=15.0) as client:
        await client.post(f"{COLAB_CONN['url']}/api/jobs/{job_id}/cancel", headers=headers)
    if job_id in LOCAL_JOBS:
        LOCAL_JOBS[job_id]["logs"].append("[Local] Cancel requested.")
    return {"ok": True}


@app.get("/api/library")
def get_library() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    downloading_names: set[str] = set()
    for j in LOCAL_JOBS.values():
        dl = j.get("downloading")
        if j.get("status") == "downloading" and dl and dl.get("glb_name"):
            gname = dl["glb_name"]
            downloading_names.add(gname)
            items.append({
                "glb_name": gname,
                "obj_zip_name": None,
                "preview_png_name": None,
                "size_mb": 0,
                "mtime": 0,
                "downloading": True,
                "download_pct": int(dl.get("percent", 5)),
            })
    glbs = sorted(OUTPUTS_DIR.glob("*.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
    for g in glbs:
        if g.name in downloading_names:
            continue
        stem = g.stem
        base = stem[:-9] if stem.endswith("_textured") else stem[:-9] if stem.endswith("_trellis2") else stem
        zip_p = OUTPUTS_DIR / f"{base}_textured_obj.zip"
        if not zip_p.is_file():
            zip_p = OUTPUTS_DIR / f"{base}_trellis2_obj.zip"
        prev_p = OUTPUTS_DIR / f"{base}_preview_pbr.png"
        items.append({
            "glb_name": g.name,
            "obj_zip_name": zip_p.name if zip_p.is_file() else None,
            "preview_png_name": prev_p.name if prev_p.is_file() else None,
            "size_mb": round(g.stat().st_size / (1024 * 1024), 2),
            "mtime": int(g.stat().st_mtime),
            "downloading": False,
        })
    return items


@app.delete("/api/library/{glb_name}")
def delete_library_item(glb_name: str) -> dict[str, Any]:
    safe = Path(glb_name).name
    target = OUTPUTS_DIR / safe
    if not target.is_file() or target.suffix.lower() != ".glb":
        raise HTTPException(status_code=404, detail="Model not found")
    removed = []
    stem = target.stem
    base = stem[:-9] if stem.endswith(("_textured", "_trellis2")) else stem[:-6] if stem.endswith("_shape") else stem
    for candidate in (
        target,
        OUTPUTS_DIR / f"{base}_textured_obj.zip",
        OUTPUTS_DIR / f"{base}_trellis2_obj.zip",
        OUTPUTS_DIR / f"{base}_preview_pbr.png",
        OUTPUTS_DIR / f"{base}.obj",
    ):
        if candidate.is_file():
            candidate.unlink()
            removed.append(candidate.name)
    return {"ok": True, "removed": removed}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Img-3D Local Web Studio server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    print(f"Img-3D Web Studio running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
