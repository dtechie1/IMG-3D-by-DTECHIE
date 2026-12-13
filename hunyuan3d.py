#!/usr/bin/env python3
"""Free Image-to-3D CLI & Python wrapper powered by Tencent Hunyuan3D Hugging Face Spaces."""

from __future__ import annotations

import argparse
from collections import deque
import inspect
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
import trimesh
from gradio_client import Client, handle_file

DEFAULT_SPACES: list[str] = [
    "tencent/Hunyuan3D-2.1",
    "dylanebert/Hunyuan3D-2.1",
    "tencent/Hunyuan3D-2",
]
TEXTURED_AUTO_SPACES: list[str] = [
    "tencent/Hunyuan3D-2.1",
    "dylanebert/Hunyuan3D-2.1",
]
SHAPE_SPACES: list[str] = [
    "tencent/Hunyuan3D-2.1",
    "tencent/Hunyuan3D-2",
    "dylanebert/Hunyuan3D-2.1",
]

MESH_EXTENSIONS: tuple[str, ...] = (".glb", ".obj", ".ply", ".stl")
SUPPORTED_FORMATS: tuple[str, ...] = ("glb", "obj", "ply", "stl")
DEFAULT_ENV_PATH: Path = Path(__file__).resolve().parent / ".env"


def load_hf_token(cli_token: str | None = None, env_path: Path = DEFAULT_ENV_PATH) -> str | None:
    """Resolve an optional Hugging Face token from CLI arg, env var, or local .env file."""
    if cli_token and cli_token.strip():
        return cli_token.strip()

    env_token = os.environ.get("HF_TOKEN", "").strip()
    if env_token:
        return env_token

    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "HF_TOKEN":
                cleaned = value.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


def create_client(space_id: str, token: str | None = None, verbose: bool = False) -> Client:
    """Instantiate gradio_client.Client handling token vs hf_token and extended HTTP timeouts."""
    init_params = inspect.signature(Client.__init__).parameters
    kwargs: dict[str, Any] = {}
    if "verbose" in init_params:
        kwargs["verbose"] = verbose
    if "httpx_kwargs" in init_params:
        kwargs["httpx_kwargs"] = {"timeout": httpx.Timeout(180.0, connect=30.0)}
    if token:
        if "token" in init_params:
            kwargs["token"] = token
        elif "hf_token" in init_params:
            kwargs["hf_token"] = token
    return Client(space_id, **kwargs)


def _get_api_info(client: Client) -> dict[str, Any]:
    """Fetch Gradio endpoint metadata without printing noisy usage tables to stdout."""
    view_params = inspect.signature(client.view_api).parameters
    kwargs: dict[str, Any] = {"return_format": "dict"}
    if "print_info" in view_params:
        kwargs["print_info"] = False
    info = client.view_api(**kwargs)
    return info if isinstance(info, dict) else {}


def list_spaces(limit: int = 10, token: str | None = None) -> list[dict[str, Any]]:
    """Query Hugging Face Hub for Hunyuan3D Spaces and print their live runtime status."""
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    spaces_by_id: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=20.0, headers=headers) as http:
        resp = http.get(
            "https://huggingface.co/api/spaces",
            params={
                "search": "Hunyuan3D",
                "sort": "likes",
                "direction": -1,
                "limit": limit,
                "full": "true",
            },
        )
        resp.raise_for_status()
        for item in resp.json():
            sid = item.get("id")
            if sid:
                spaces_by_id[sid] = item

        # Search results omit runtime status; hydrate each Space's runtime metadata individually
        ids_to_hydrate = list(spaces_by_id.keys())
        for sid in DEFAULT_SPACES:
            if sid not in spaces_by_id:
                ids_to_hydrate.append(sid)

        for sid in ids_to_hydrate:
            existing = spaces_by_id.get(sid) or {}
            if existing.get("runtime"):
                continue
            try:
                detail = http.get(f"https://huggingface.co/api/spaces/{sid}")
                if detail.status_code == 200:
                    spaces_by_id[sid] = detail.json()
            except httpx.HTTPError:
                pass

    ordered = sorted(
        spaces_by_id.values(),
        key=lambda item: (item.get("likes") or 0),
        reverse=True,
    )

    print(f"{'SPACE ID':42s} {'STAGE':15s} {'HARDWARE':16s} {'LIKES':>6s}")
    print("-" * 83)
    for item in ordered:
        sid = item.get("id", "unknown")
        runtime = item.get("runtime") or {}
        stage = runtime.get("stage", "UNKNOWN")
        hw_info = runtime.get("hardware") or {}
        hardware = hw_info.get("current") or hw_info.get("requested") or "unknown"
        likes = item.get("likes") or 0
        print(f"{sid:42s} {stage:15s} {str(hardware):16s} {likes:6d}")

    return ordered


def inspect_space(space_id: str, token: str | None = None) -> dict[str, Any]:
    """Connect to a Space and print its named Gradio endpoints and parameter signatures."""
    client = create_client(space_id, token=token, verbose=False)
    api_info = _get_api_info(client)
    named = api_info.get("named_endpoints", {})

    print(f"Space: {space_id} ({len(named)} named endpoints)")
    for ep_name, ep_info in named.items():
        print(f"\n  Endpoint: {ep_name}")
        params = ep_info.get("parameters", [])
        if params:
            print("    Parameters:")
            for p in params:
                pname = p.get("parameter_name") or p.get("label")
                ptype = (p.get("python_type") or {}).get("type", "any")
                default = p.get("parameter_default")
                print(f"      - {pname}: {ptype} (default={default!r})")
        returns = ep_info.get("returns", [])
        if returns:
            print("    Returns:")
            for r in returns:
                rlabel = r.get("label")
                rcomp = r.get("component")
                rtype = (r.get("python_type") or {}).get("type", "any")
                print(f"      - {rlabel} [{rcomp}]: {rtype}")

    return api_info


def _coerce_octree_resolution(value: int | str, param_info: dict[str, Any]) -> int | str:
    """Match octree_resolution value type to the Gradio endpoint's expected schema."""
    default = param_info.get("parameter_default")
    ptype = str((param_info.get("python_type") or {}).get("type", ""))
    if isinstance(default, str) or "Literal[" in ptype or ptype == "str":
        return str(value)
    return int(value)


def build_endpoint_kwargs(
    endpoint_info: dict[str, Any],
    image_path: str,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Map user CLI options onto the exact parameter names exposed by a Gradio endpoint."""
    params = endpoint_info.get("parameters", [])
    param_map: dict[str, dict[str, Any]] = {}
    for p in params:
        pname = p.get("parameter_name")
        if pname:
            param_map[pname] = p

    kwargs: dict[str, Any] = {}

    if "image" in param_map:
        kwargs["image"] = handle_file(image_path)
    elif "image_path" in param_map:
        kwargs["image_path"] = handle_file(image_path)
    else:
        raise ValueError(
            f"Endpoint does not expose a recognized image input parameter (found: {list(param_map)})"
        )

    caption = options.get("caption")
    if caption:
        if "caption" in param_map:
            kwargs["caption"] = caption
        elif "prompt" in param_map:
            kwargs["prompt"] = caption

    steps = options.get("steps")
    if steps is not None:
        if "steps" in param_map:
            kwargs["steps"] = int(steps)
        elif "num_inference_steps" in param_map:
            kwargs["num_inference_steps"] = int(steps)

    guidance_scale = options.get("guidance_scale")
    if guidance_scale is not None and "guidance_scale" in param_map:
        kwargs["guidance_scale"] = float(guidance_scale)

    seed = options.get("seed")
    if seed is not None:
        if "seed" in param_map:
            kwargs["seed"] = int(seed)
        if "randomize_seed" in param_map and options.get("randomize_seed") is None:
            kwargs["randomize_seed"] = False

    if options.get("randomize_seed") is not None and "randomize_seed" in param_map:
        kwargs["randomize_seed"] = bool(options["randomize_seed"])

    octree_resolution = options.get("octree_resolution")
    if octree_resolution is not None and "octree_resolution" in param_map:
        kwargs["octree_resolution"] = _coerce_octree_resolution(
            octree_resolution, param_map["octree_resolution"]
        )

    check_box_rembg = options.get("check_box_rembg")
    if check_box_rembg is not None and "check_box_rembg" in param_map:
        kwargs["check_box_rembg"] = bool(check_box_rembg)

    num_chunks = options.get("num_chunks")
    if num_chunks is not None and "num_chunks" in param_map:
        kwargs["num_chunks"] = int(num_chunks)

    return kwargs


def _to_existing_mesh_path(item: Any) -> Path | None:
    """Resolve a Gradio return value element into an existing mesh Path if valid."""
    candidate: str | None = None
    if isinstance(item, (str, Path)):
        candidate = str(item)
    elif isinstance(item, dict):
        for key in ("path", "value", "name"):
            val = item.get(key)
            if isinstance(val, str) and val:
                candidate = val
                break

    if not candidate:
        return None

    path = Path(candidate)
    if path.suffix.lower() in MESH_EXTENSIONS and path.is_file():
        return path
    return None


def extract_mesh_paths(result: Any) -> list[Path]:
    """Recursively collect existing local 3D mesh file paths from a Gradio response."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _walk(node: Any) -> None:
        mesh_path = _to_existing_mesh_path(node)
        if mesh_path is not None:
            resolved = mesh_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(mesh_path)
            return

        if isinstance(node, (list, tuple)):
            for child in node:
                _walk(child)
        elif isinstance(node, dict):
            for val in node.values():
                _walk(val)

    _walk(result)
    return found


def _select_generation_mesh(
    result: Any, endpoint_name: str
) -> tuple[Path | None, bool]:
    """Pick the best mesh from a Hunyuan3D result and report whether it is textured."""
    if endpoint_name == "/generation_all" and isinstance(result, (list, tuple)) and len(result) >= 2:
        shape_path = _to_existing_mesh_path(result[0])
        textured_path = _to_existing_mesh_path(result[1])
        if textured_path is not None:
            return textured_path, True
        if shape_path is not None:
            return shape_path, False

    paths = extract_mesh_paths(result)
    if not paths:
        return None, False

    if endpoint_name == "/generation_all" and len(paths) >= 2:
        return paths[1], True

    return paths[0], endpoint_name == "/generation_all"


def _mesh_geometry_stats(loaded: trimesh.Trimesh | trimesh.Scene) -> tuple[int, int]:
    """Return total (vertices, faces) for either a single Trimesh or a Scene."""
    if isinstance(loaded, trimesh.Scene):
        vertices = 0
        faces = 0
        for geom in loaded.geometry.values():
            if hasattr(geom, "vertices"):
                vertices += len(geom.vertices)
            if hasattr(geom, "faces"):
                faces += len(geom.faces)
        return vertices, faces

    vertices = len(loaded.vertices) if hasattr(loaded, "vertices") else 0
    faces = len(loaded.faces) if hasattr(loaded, "faces") else 0
    return vertices, faces


def _normalize_formats(formats: list[str]) -> list[str]:
    """Validate and deduplicate requested export formats while preserving order."""
    normalized: list[str] = []
    for raw in formats:
        fmt = raw.strip().lower().lstrip(".")
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format '{raw}'. Supported formats: {', '.join(SUPPORTED_FORMATS)}"
            )
        if fmt not in normalized:
            normalized.append(fmt)
    return normalized


def export_formats(
    source_mesh: Path,
    output_dir: Path,
    base_name: str,
    formats: list[str],
) -> list[Path]:
    """Save the native mesh and convert into any additional requested 3D formats."""
    if not source_mesh.is_file():
        raise FileNotFoundError(f"Source mesh does not exist: {source_mesh}")

    requested = _normalize_formats(formats)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_ext = source_mesh.suffix.lower().lstrip(".")
    exported: list[Path] = []
    loaded: trimesh.Trimesh | trimesh.Scene | None = None

    def _get_loaded() -> trimesh.Trimesh | trimesh.Scene:
        nonlocal loaded
        if loaded is None:
            loaded = trimesh.load(str(source_mesh))
        return loaded

    for fmt in requested:
        dest = output_dir / f"{base_name}.{fmt}"
        if fmt == "obj":
            if source_ext == "obj":
                shutil.copy2(source_mesh, dest)
                # Copy sibling .mtl and texture images if present alongside source .obj
                for sibling in source_mesh.parent.iterdir():
                    if sibling.is_file() and sibling != source_mesh and sibling.suffix.lower() in {
                        ".mtl",
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".webp",
                    }:
                        shutil.copy2(sibling, output_dir / sibling.name)
            else:
                _get_loaded().export(str(dest), mtl_name=f"{base_name}.mtl")
        else:
            if source_ext == fmt:
                shutil.copy2(source_mesh, dest)
            else:
                _get_loaded().export(str(dest))

        exported.append(dest)

    mesh_obj = _get_loaded()
    verts, faces = _mesh_geometry_stats(mesh_obj)
    print(f"Mesh stats: {verts:,} vertices, {faces:,} faces")
    if hasattr(mesh_obj, "extents") and mesh_obj.extents is not None:
        dx, dy, dz = (float(v) for v in mesh_obj.extents)
        print(f"Bounding box: {dx:.3f} x {dy:.3f} x {dz:.3f}")
        max_dim = max(dx, dy, dz, 1e-6)
        if min(dx, dy, dz) / max_dim < 0.05:
            print(
                "[warn] Mesh is nearly flat (thickness ratio < 0.05) — check input image background!",
                file=sys.stderr,
            )
    for path in exported:
        size_kb = path.stat().st_size / 1024.0
        print(f"  Saved {path} ({size_kb:.1f} KB)")

    return exported


def _center_on_square_rgba(cropped_rgba: Image.Image) -> Image.Image:
    """Center an RGBA cutout on a transparent square canvas with ~10% padding."""
    cw, ch = cropped_rgba.size
    side = max(512, int(max(cw, ch) * 1.22))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(cropped_rgba, ((side - cw) // 2, (side - ch) // 2))
    if side > 1024:
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        canvas = canvas.resize((512, 512), resampling)
    return canvas


def _flood_exterior_bg(is_bg_like: np.ndarray) -> np.ndarray:
    """4-connected BFS from outer borders to mark connected exterior background pixels."""
    h, w = is_bg_like.shape
    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if is_bg_like[y, x] and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_like[y, x] and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))

    while queue:
        cy, cx = queue.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_like[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    return visited


def _keep_significant_components(fg: np.ndarray, min_fraction: float = 0.005) -> np.ndarray:
    """Drop tiny stray foreground speckles smaller than min_fraction of total pixels."""
    h, w = fg.shape
    min_area = int(h * w * min_fraction)
    fg_clean = np.zeros_like(fg)
    seen = np.zeros_like(fg)

    for y in range(h):
        for x in range(w):
            if fg[y, x] and not seen[y, x]:
                comp = [(y, x)]
                seen[y, x] = True
                idx = 0
                while idx < len(comp):
                    cy, cx = comp[idx]
                    idx += 1
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            comp.append((ny, nx))
                if len(comp) >= min_area:
                    for cy, cx in comp:
                        fg_clean[cy, cx] = True

    return fg_clean


def preprocess_image_for_3d(
    image_path: Path, remove_bg: bool, temp_dir: Path
) -> tuple[Path, bool]:
    """Prepare input image for Hunyuan3D and return (prepared_path, remote_check_box_rembg).

    Extracts a clean RGBA cutout locally for transparent images or solid/rounded-card
    backgrounds so Hunyuan3D's remote rembg never mistakes a colored card frame for the
    3D object itself.
    """
    if not remove_bg:
        return image_path, False

    with Image.open(image_path) as img:
        # Branch A: existing real transparent RGBA cutout
        if img.mode == "RGBA":
            alpha = np.array(img)[..., 3]
            transparent_frac = float((alpha < 128).mean())
            if 0.05 < transparent_frac < 0.95:
                ys, xs = np.where(alpha > 16)
                if len(xs) > 0 and len(ys) > 0:
                    cropped = img.crop(
                        (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                    )
                    out_path = temp_dir / "prepared_rgba.png"
                    _center_on_square_rgba(cropped).save(out_path, format="PNG")
                    return out_path, False

        # Branch B: uniform / rounded-card background cutout
        rgb_img = img.convert("RGB")
        arr = np.array(rgb_img, dtype=np.float32)
        h, w, _ = arr.shape
        ix = max(4, int(w * 0.08))
        iy = max(4, int(h * 0.08))
        samples = np.array(
            [
                arr[iy, ix],
                arr[iy, w - 1 - ix],
                arr[h // 2, ix],
                arr[h // 2, w - 1 - ix],
            ]
        )
        bg = np.median(samples, axis=0)
        spread = float(np.max(np.linalg.norm(samples - bg, axis=-1)))

        if spread < 25.0:
            dist_bg = np.linalg.norm(arr - bg, axis=-1)
            is_bg_like = dist_bg < 55.0

            yy, xx = np.ogrid[:h, :w]
            near_edge = (xx < w * 0.12) | (xx > w * 0.88) | (yy < h * 0.12) | (yy > h * 0.88)
            for cc in (arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]):
                vec = cc - bg
                norm2 = float(np.dot(vec, vec))
                if norm2 > 900.0:
                    t = np.clip(np.sum((arr - bg) * vec, axis=-1) / norm2, 0.0, 1.0)
                    proj = bg + t[..., None] * vec
                    seg_dist = np.linalg.norm(arr - proj, axis=-1)
                    is_bg_like = is_bg_like | (near_edge & (seg_dist < 45.0))

            visited = _flood_exterior_bg(is_bg_like)
            fg_clean = _keep_significant_components(~visited, min_fraction=0.005)
            fg_ratio = float(fg_clean.mean())

            if 0.06 <= fg_ratio <= 0.88:
                rgba = np.zeros((h, w, 4), dtype=np.uint8)
                rgba[..., :3] = np.clip(arr, 0, 255).astype(np.uint8)
                rgba[fg_clean, 3] = 255

                padded_bg = np.pad(~fg_clean, 1, mode="constant", constant_values=True)
                has_bg_neighbor = (
                    padded_bg[:-2, 1:-1]
                    | padded_bg[2:, 1:-1]
                    | padded_bg[1:-1, :-2]
                    | padded_bg[1:-1, 2:]
                )
                edge_mask = fg_clean & has_bg_neighbor & (dist_bg < 95.0)
                if np.any(edge_mask):
                    alpha_edge = np.clip((dist_bg[edge_mask] - 35.0) / 60.0, 0.15, 1.0)
                    fg_rgb = (
                        arr[edge_mask] - (1.0 - alpha_edge[:, None]) * bg[None, :]
                    ) / alpha_edge[:, None]
                    rgba[edge_mask, :3] = np.clip(fg_rgb, 0, 255).astype(np.uint8)
                    rgba[edge_mask, 3] = np.clip(alpha_edge * 255.0, 0, 255).astype(np.uint8)

                ys, xs = np.where(fg_clean)
                cropped_arr = rgba[
                    int(ys.min()) : int(ys.max()) + 1,
                    int(xs.min()) : int(xs.max()) + 1,
                ]
                out_path = temp_dir / "prepared_cutout.png"
                _center_on_square_rgba(Image.fromarray(cropped_arr, mode="RGBA")).save(
                    out_path, format="PNG"
                )
                print(
                    "[info] Extracted clean RGBA foreground cutout "
                    "(removed card frame / solid background)."
                )
                return out_path, False

        # Branch C: complex or photographic background fallback
        if img.mode != "RGB":
            out_path = temp_dir / "prepared_rgb.png"
            rgb_img.save(out_path, format="PNG")
            return out_path, True

    return image_path, True


def _format_exception(exc: Exception) -> str:
    """Compact an exception message for clear CLI reporting."""
    msg = str(exc).strip().splitlines()
    summary = msg[0] if msg else repr(exc)
    return f"{type(exc).__name__}: {summary}"


def _is_zerogpu_duration_error(exc: Exception) -> bool:
    """Return True if an exception indicates a ZeroGPU duration cap or PRO upgrade gate."""
    text = str(exc).lower()
    return "requested gpu duration" in text or "subscribe to hugging face pro" in text


def _run_space_endpoint(
    space_id: str,
    endpoint_name: str,
    image_path: Path,
    options: dict[str, Any],
    token: str | None,
) -> tuple[Path | None, bool]:
    """Connect to a Space, verify endpoint availability, and run prediction."""
    client = create_client(space_id, token=token, verbose=False)
    api_info = _get_api_info(client)
    named = api_info.get("named_endpoints", {})
    if endpoint_name not in named:
        raise ValueError(f"Endpoint '{endpoint_name}' not found on {space_id} (available: {list(named)})")

    kwargs = build_endpoint_kwargs(named[endpoint_name], str(image_path), options)
    print(f"Calling {space_id} {endpoint_name} ...")
    result = client.predict(**kwargs, api_name=endpoint_name)
    mesh_path, is_textured = _select_generation_mesh(result, endpoint_name)
    return mesh_path, is_textured


def _run_shape_fallback(
    candidates: list[str],
    image_path: Path,
    options: dict[str, Any],
    token: str | None,
    errors: list[str],
) -> Path | None:
    """Try /shape_generation across candidate Spaces and return the first valid mesh."""
    for sid in candidates:
        try:
            mesh_path, _ = _run_space_endpoint(
                sid, "/shape_generation", image_path, options, token
            )
            if mesh_path is not None:
                return mesh_path
            errors.append(f"{sid} (/shape_generation): no mesh file returned")
        except Exception as exc:
            msg = f"{sid} (/shape_generation): {_format_exception(exc)}"
            print(f"[warn] {msg}", file=sys.stderr)
            errors.append(msg)
    return None


def generate_model(
    image_path: Path,
    output_dir: Path,
    base_name: str | None = None,
    formats: list[str] | None = None,
    mode: str = "auto",
    space_id: str | None = None,
    fallback_shape: bool = False,
    token: str | None = None,
    options: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate a 3D model from an image on Hugging Face Spaces and export requested formats."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    target_formats = formats or ["glb"]
    resolved_name = base_name or image_path.stem
    call_options = dict(options or {})

    chosen_mesh: Path | None = None
    untextured_fallback: Path | None = None
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="hunyuan3d_") as tmp_dir:
        prepared_image, remote_rembg = preprocess_image_for_3d(
            image_path,
            remove_bg=bool(call_options.get("check_box_rembg", True)),
            temp_dir=Path(tmp_dir),
        )
        call_options["check_box_rembg"] = remote_rembg

        if mode == "shape":
            shape_candidates = [space_id] if space_id else list(SHAPE_SPACES)
            chosen_mesh = _run_shape_fallback(
                shape_candidates, prepared_image, call_options, token, errors
            )
        else:
            if mode == "auto":
                textured_candidates = [space_id] if space_id else list(TEXTURED_AUTO_SPACES)
                shape_candidates = (
                    [space_id] if space_id else ["tencent/Hunyuan3D-2.1", "tencent/Hunyuan3D-2"]
                )
                allow_shape_fallback = True
            else:
                textured_candidates = [space_id] if space_id else list(DEFAULT_SPACES)
                shape_candidates = [space_id] if space_id else list(SHAPE_SPACES)
                allow_shape_fallback = fallback_shape

            for sid in textured_candidates:
                try:
                    mesh_path, is_textured = _run_space_endpoint(
                        sid, "/generation_all", prepared_image, call_options, token
                    )
                    if mesh_path is not None and is_textured:
                        chosen_mesh = mesh_path
                        break
                    if mesh_path is not None and not is_textured:
                        print(
                            f"[warn] {sid} (/generation_all) returned only untextured geometry.",
                            file=sys.stderr,
                        )
                        if untextured_fallback is None:
                            untextured_fallback = mesh_path
                        errors.append(f"{sid} (/generation_all): textured mesh missing")
                    else:
                        errors.append(f"{sid} (/generation_all): no mesh file returned")
                except Exception as exc:
                    msg = f"{sid} (/generation_all): {_format_exception(exc)}"
                    errors.append(msg)
                    if mode == "auto" and not token and _is_zerogpu_duration_error(exc):
                        print(
                            "[info] Remote PBR texture baking exceeds anonymous ZeroGPU duration "
                            "limit (270s); falling back to high-detail 3D shape generation "
                            "(/shape_generation). Add HF_TOKEN / PRO for remote PBR baking."
                        )
                        break
                    print(f"[warn] {msg}", file=sys.stderr)

            if chosen_mesh is None and allow_shape_fallback:
                if untextured_fallback is not None:
                    print(
                        "[warn] Textured pipeline unavailable across tested Spaces; "
                        "using untextured geometry fallback.",
                        file=sys.stderr,
                    )
                    chosen_mesh = untextured_fallback
                else:
                    if mode == "textured":
                        print(
                            "[warn] Textured pipeline failed; falling back to /shape_generation ...",
                            file=sys.stderr,
                        )
                    chosen_mesh = _run_shape_fallback(
                        shape_candidates, prepared_image, call_options, token, errors
                    )

        if chosen_mesh is None:
            detail = "\n  - ".join(errors) if errors else "No candidate Space produced a mesh."
            raise RuntimeError(
                "3D generation failed across all candidate Spaces:\n"
                f"  - {detail}\n"
                "Tip: Run `hunyuan3d.py spaces` to find active Spaces, or add a free HF_TOKEN "
                "to .env to increase daily ZeroGPU quota."
            )

        return export_formats(chosen_mesh, output_dir, resolved_name, target_formats)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="hunyuan3d.py",
        description="Free Image-to-3D CLI powered by Tencent Hunyuan3D-2 / 2.1 on Hugging Face Spaces.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # generate
    gen_parser = subparsers.add_parser(
        "generate", help="Generate a 3D model (.glb/.obj) from an input image."
    )
    gen_parser.add_argument("image", type=Path, help="Path to input image (.png, .jpg, .webp)")
    gen_parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("outputs"), help="Output directory (default: outputs)"
    )
    gen_parser.add_argument("--name", type=str, default=None, help="Base output filename (default: image stem)")
    gen_parser.add_argument(
        "--format",
        nargs="+",
        default=["glb"],
        choices=list(SUPPORTED_FORMATS),
        help="Output format(s), e.g. --format glb obj (default: glb)",
    )
    gen_parser.add_argument(
        "--mode",
        choices=["auto", "textured", "shape"],
        default="auto",
        help="auto = try PBR textures and fall back to shape-only if ZeroGPU blocks remote baking; textured = require PBR textures; shape = geometry only (default: auto)",
    )
    gen_parser.add_argument(
        "--space",
        type=str,
        default=None,
        help="Specific Hugging Face Space ID (default: auto-fallback across tencent/Hunyuan3D-2.1, dylanebert/Hunyuan3D-2.1, tencent/Hunyuan3D-2)",
    )
    gen_parser.add_argument("--caption", type=str, default=None, help="Optional text prompt (supported on Hunyuan3D-2)")
    gen_parser.add_argument("--steps", type=int, default=30, help="Diffusion steps (default: 30)")
    gen_parser.add_argument("--guidance-scale", type=float, default=5.0, help="CFG guidance scale (default: 5.0)")
    gen_parser.add_argument("--octree-resolution", type=int, default=256, help="Octree resolution (default: 256)")
    gen_parser.add_argument("--seed", type=int, default=None, help="Fixed random seed")
    gen_parser.add_argument("--num-chunks", type=int, default=8000, help="Mesh extraction chunk count (default: 8000)")
    gen_parser.add_argument("--keep-bg", action="store_true", help="Disable automatic background removal")
    gen_parser.add_argument(
        "--fallback-shape",
        action="store_true",
        help="Fall back to /shape_generation if --mode textured fails on all Spaces",
    )
    gen_parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face Read token")

    # spaces
    spaces_parser = subparsers.add_parser("spaces", help="List live Hunyuan3D Hugging Face Spaces.")
    spaces_parser.add_argument("--limit", type=int, default=10, help="Max Spaces to fetch (default: 10)")
    spaces_parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face Read token")

    # inspect
    inspect_parser = subparsers.add_parser("inspect", help="Inspect a Space's live Gradio endpoints.")
    inspect_parser.add_argument(
        "--space", type=str, default=DEFAULT_SPACES[0], help=f"Space ID (default: {DEFAULT_SPACES[0]})"
    )
    inspect_parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face Read token")

    # convert
    convert_parser = subparsers.add_parser("convert", help="Convert an existing local 3D mesh offline.")
    convert_parser.add_argument("input_mesh", type=Path, help="Input mesh path (.glb, .obj, .ply, .stl)")
    convert_parser.add_argument(
        "--format",
        nargs="+",
        required=True,
        choices=list(SUPPORTED_FORMATS),
        help="Target format(s), e.g. --format glb obj",
    )
    convert_parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("outputs"), help="Output directory (default: outputs)"
    )
    convert_parser.add_argument("--name", type=str, default=None, help="Base output filename (default: input stem)")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "spaces":
            token = load_hf_token(args.hf_token)
            list_spaces(limit=args.limit, token=token)
            return 0

        if args.command == "inspect":
            token = load_hf_token(args.hf_token)
            inspect_space(args.space, token=token)
            return 0

        if args.command == "convert":
            base_name = args.name or args.input_mesh.stem
            export_formats(args.input_mesh, args.output_dir, base_name, args.format)
            return 0

        if args.command == "generate":
            token = load_hf_token(args.hf_token)
            options = {
                "caption": args.caption,
                "steps": args.steps,
                "guidance_scale": args.guidance_scale,
                "octree_resolution": args.octree_resolution,
                "seed": args.seed,
                "num_chunks": args.num_chunks,
                "check_box_rembg": not args.keep_bg,
            }
            generate_model(
                image_path=args.image,
                output_dir=args.output_dir,
                base_name=args.name,
                formats=args.format,
                mode=args.mode,
                space_id=args.space,
                fallback_shape=args.fallback_shape,
                token=token,
                options=options,
            )
            return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
