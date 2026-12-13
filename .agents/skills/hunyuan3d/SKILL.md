---
name: hunyuan3d
description: Generate high-detail 3D meshes and PBR-textured models (.glb and .obj) from images for free using Tencent Hunyuan3D-2 / 2.1 on Hugging Face Spaces. Use whenever the user asks to convert an image to 3D, generate a 3D model, check Hunyuan3D Spaces, or convert between GLB and OBJ.
---

# Hunyuan3D Image-to-3D Skill

Generate 3D geometry and PBR-textured assets (`.glb` and `.obj`) from reference images for free via public Tencent Hunyuan3D-2 / 2.1 Hugging Face Spaces—no paid API key or local GPU required.

## Prerequisites & Workspace Paths

- **Virtualenv Python**: `/home/d_techie/Documents/Img-3D/.venv/bin/python`
- **CLI Entrypoint**: `/home/d_techie/Documents/Img-3D/hunyuan3d.py`
- **Browser Previewer**: `/home/d_techie/Documents/Img-3D/viewer.html`
- **Optional Free Token**: Putting `HF_TOKEN=hf_...` (a free Read token from https://huggingface.co/settings/tokens) in `/home/d_techie/Documents/Img-3D/.env` increases daily Hugging Face ZeroGPU quota. Never ask the user to paste tokens directly into chat if `.env` can be used.

## Common Workflows

### 1. Generate a 3D Model from an Image

Run the CLI directly with the workspace virtualenv Python (note that Hugging Face Space calls require network access; run sandboxed first and only retry outside sandbox if network resolution fails):

```bash
/home/d_techie/Documents/Img-3D/.venv/bin/python /home/d_techie/Documents/Img-3D/hunyuan3d.py generate <image_path> --format glb obj -o /home/d_techie/Documents/Img-3D/outputs
```

Useful flags:
- `--mode auto` (default): tries full PBR texture baking (`/generation_all`) and automatically falls back to high-detail 3D shape generation (`/shape_generation`) if ZeroGPU blocks remote 270s texture baking without `HF_TOKEN`/PRO
- `--mode shape`: runs geometry-only `/shape_generation` directly (fast, fits free anonymous ZeroGPU limits)
- `--mode textured`: requires `/generation_all` PBR textures (use `--fallback-shape` to allow fallback if unavailable)
- `--format glb obj` (supports `glb`, `obj`, `ply`, `stl`)
- `--name <output_base_name>`
- `--space <owner/space_id>` (override automatic Space selection)
- `--caption "<text>"` (optional prompt hint if supported by the Space)
- `--steps <int>` (diffusion steps, e.g., `30` or `50`)
- `--guidance-scale <float>` (CFG scale, e.g., `5.0` or `5.5`)
- `--octree-resolution <int>` (mesh resolution density, e.g., `256` or `384`)
- `--seed <int>` (reproducible seed)
- `--keep-bg` (disable automatic background removal)
- `--fallback-shape` (allow falling back to `/shape_generation` when `--mode textured` fails)
- `--hf-token <token>` (override `.env` / `HF_TOKEN`)

Wait patiently for remote inference (~30–180s on public ZeroGPU queues).

### 2. List Live Hunyuan3D Spaces or Inspect Endpoints

Check which public Spaces are currently `RUNNING` and their hardware/likes:

```bash
/home/d_techie/Documents/Img-3D/.venv/bin/python /home/d_techie/Documents/Img-3D/hunyuan3d.py spaces
```

Inspect a Space's live Gradio endpoint signatures and parameter types:

```bash
/home/d_techie/Documents/Img-3D/.venv/bin/python /home/d_techie/Documents/Img-3D/hunyuan3d.py inspect --space tencent/Hunyuan3D-2.1
```

### 3. Convert Existing 3D Meshes Offline

Convert locally between `.glb`, `.obj` (in `outputs/<name>.obj` alongside `.mtl`/textures if any), `.ply`, and `.stl` via `trimesh` with no network access:

```bash
/home/d_techie/Documents/Img-3D/.venv/bin/python /home/d_techie/Documents/Img-3D/hunyuan3d.py convert <input_mesh> --format glb obj -o /home/d_techie/Documents/Img-3D/outputs
```

### 4. Previewing Results

Tell the user they can open `/home/d_techie/Documents/Img-3D/viewer.html` in a browser and drop any generated `.glb` file onto it (works directly over `file://`), or serve the workspace over HTTP (`python3 -m http.server`) and open `viewer.html?model=outputs/<name>.glb`.

## Troubleshooting

- **ZeroGPU duration / daily quota limits**: Remote PBR texture baking (`/generation_all` on `tencent/Hunyuan3D-2.1`) requests up to 180–270s of ZeroGPU, which exceeds anonymous ZeroGPU per-call caps. `--mode auto` automatically handles this by falling back to `/shape_generation`. For full remote PBR baking or higher daily ZeroGPU quotas, recommend adding `HF_TOKEN=...` to `/home/d_techie/Documents/Img-3D/.env` (with an account/PRO tier that permits longer ZeroGPU durations).
- **Space paused or busy**: Run `hunyuan3d.py spaces` to find active `RUNNING` Spaces and pass `--space <id>`.
- **Texture pipeline disabled on a Space**: `tencent/Hunyuan3D-2` disables `texgen_worker` on the public Space; `--mode auto` or `--mode shape` produces high-detail geometry cleanly.
