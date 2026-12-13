# Img-3D Studio — Free Image-to-3D Toolkit (`TRELLIS.2-4B` + `Hunyuan3D-2mv / Paint 2.1`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dtechie1/IMG-3D-by-DTECHIE/blob/main/Colab_GPU_Worker.ipynb)

Convert single 3/4 images or 4-view turnaround sheets into high-detail PBR 3D meshes (`.glb`, `.obj`, `.ply`, `.stl`) using a **Local Web Studio** (`http://127.0.0.1:8787`) backed by a unified **Google Colab GPU Worker** (`A100` / `L4` / `T4`) or free Hugging Face Spaces—no paid 3D API or local GPU required.

## Quick Start — Local Web Studio + Colab GPU Worker

1. **Install local dependencies & start the Web Studio:**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python studio_server.py
   ```
   Open **http://127.0.0.1:8787** in your browser.
2. **Launch the GPU Worker in Google Colab:**
   - Click the **Open in Colab** badge above (or upload `Colab_GPU_Worker.ipynb` to Colab).
   - Set **Runtime → Change runtime type** to **A100** or **L4** (and add your free Hugging Face Read token as `HF_TOKEN` in Colab Secrets for `TRELLIS.2-4B`).
   - Run **Step 1** (builds isolated `TRELLIS.2-4B` + `Hunyuan3D-2 / Paint 2.1` environments on Colab's servers) then **Step 2** (starts the FastAPI worker + Cloudflare Quick Tunnel).
3. **Connect & Generate:**
   - Paste the **Worker URL** and **Session Token** printed by Step 2 into the top-right bar of `http://127.0.0.1:8787` and click **Connect**.
   - Features include a **Showroom Garage 3D viewport**, **Textures / Studio Clay toggle**, **Shape Only → Texture This Mesh** 2-step workflow, live Colab logs, PBR map preview, and a local **Library** with 1-click load/delete.

## Included Files

- `studio_server.py`, `studio.html`, `assets/` — **Local Web Studio** (`http://127.0.0.1:8787`) with Titanium Graphite + Copper-Orange UI, Showroom Garage 3D viewport, resizable/collapsible panels, and resilient Colab polling/downloads
- `Colab_GPU_Worker.ipynb` — Unified Colab GPU Worker (`TRELLIS.2-4B` + `Hunyuan3D-2mv / Paint 2.1` in isolated venvs over a Cloudflare Quick Tunnel)
- `hunyuan3d.py` — CLI & Python wrapper for Hugging Face Spaces (`generate`, `spaces`, `inspect`, `convert`)
- `Hunyuan3D_Studio_T4.ipynb` — Ready-to-upload Google Colab notebook (`L4` / `A100` / `T4` auto-detection, `"machine_shape": "hm"` High-RAM metadata, `Hunyuan3D-2mv` shape + `Hunyuan3D-Paint 2.1` PBR / Hybrid / Paint 2.0 Turbo texturing, `.glb` + `.obj` PBR bundle + inline 3D viewer)
- `TRELLIS2_Studio_Colab.ipynb` — Google Colab Pro notebook for **Microsoft `TRELLIS.2-4B`** (`A100` + High-RAM recommended, up to `1536³` voxels + true PBR base-color/roughness/metallic `.glb` + `.obj` bundle)
- `viewer.html` — Self-contained local PBR/GLB 3D model previewer (drag-and-drop)
- `.agents/skills/hunyuan3d/SKILL.md` — Antigravity workspace skill so you can drive 3D generation from chat
- `.agents/skills/turnaround/SKILL.md` & `.agents/skills/turnaround/resources/turnaround_prompt.txt` — **`/turnaround`** slash command & saved 4-view turnaround prompt template
- `images/ceramic_cup.png` — Sample reference image for quick testing
- `.env.example` — Optional `HF_TOKEN` template for higher Hugging Face ZeroGPU quotas

---

## Use in Antigravity Chat

Because workspace skills are installed under `.agents/skills/`, you can drive the workflow directly in chat:

- **`/turnaround`** *(or `/turnaround prompt`)* — prints the saved 4-view Pixar-style turnaround prompt ready to copy.
- **`/turnaround` + image** *(optional `full` or `bust`)* — generates a clean `Front / Left / Right / Back` turnaround sheet into `images/<name>_turnaround.png` ready for Colab Step 2.
- Drop an image into `/home/d_techie/Documents/Img-3D` and ask: *"Convert `my_object.png` into a 3D model and export both GLB and OBJ."*

---

## CLI Usage

Activate or call the workspace virtual environment directly:

```bash
# 1. Generate a 3D model from an image (auto mode tries PBR textures, falls back to shape geometry)
.venv/bin/python hunyuan3d.py generate images/ceramic_cup.png --format glb obj -o outputs

# 2. Generate geometry directly without waiting on remote PBR baking
.venv/bin/python hunyuan3d.py generate images/ceramic_cup.png --mode shape --format glb obj

# 3. Require PBR textures (requires an HF_TOKEN / PRO tier allowing >180s ZeroGPU calls)
.venv/bin/python hunyuan3d.py generate images/ceramic_cup.png --mode textured --format glb

# 4. Check live Hunyuan3D Hugging Face Spaces & hardware status
.venv/bin/python hunyuan3d.py spaces

# 5. Inspect a Space's live Gradio endpoints
.venv/bin/python hunyuan3d.py inspect --space tencent/Hunyuan3D-2.1

# 6. Convert an existing local mesh offline (.glb <-> .obj / .ply / .stl)
.venv/bin/python hunyuan3d.py convert outputs/ceramic_cup.glb --format obj ply -o outputs
```

### ZeroGPU Quotas & PBR Textures

- **High-detail 3D geometry (`/shape_generation`)** runs within Hugging Face's free unauthenticated ZeroGPU duration limits (`40–60s`) and works out of the box with no account.
- **Full remote PBR texture baking (`/generation_all` on `Hunyuan3D-2.1`)** reserves `180–270s` of ZeroGPU per job, which Hugging Face rejects for anonymous requests (and `tencent/Hunyuan3D-2` disables `texgen_worker` on its public Space).
- By default, `--mode auto` attempts remote PBR texturing first and automatically falls back to high-detail `/shape_generation` if ZeroGPU rejects the 270s duration limit.
- To increase daily ZeroGPU quota (or use a Hugging Face PRO account for full remote PBR baking), copy `.env.example` to `.env` and add your token:
  ```text
  HF_TOKEN=hf_your_token_here
  ```

---

## Google Colab (`L4` / `A100` / `T4` + Full Textures)

If Hugging Face ZeroGPU hits shared-IP/hotspot limits or you want **full color textures** without local RAM/GPU usage:

1. Open [Google Colab](https://colab.research.google.com) and click **File → Upload notebook**.
2. Upload `Hunyuan3D_Studio_T4.ipynb` (preconfigured with `"gpuType": "L4"` and `"machine_shape": "hm"` High-RAM metadata; works on Colab Pro **L4**, **A100**, or **T4**).
3. *(Optional)* Switch **Runtime → Change runtime type** between **L4**, **A100**, or **T4** — **Step 1** auto-detects the attached GPU.
4. Run **Step 1** through **Step 4** cell-by-cell:
   - **Step 1:** Auto-detects GPU (`L4` `sm_89`, `A100` `sm_80`, `T4` `sm_75`), installs `Hunyuan3D-2` + `Hunyuan3D-2.1` (`hy3dpaint`) + `spandrel`, and builds CUDA/C++ extensions
   - **Step 2:** Upload a 4-side turnaround sheet (auto-splits into `front`, `left`, `right`, `back`, or switch dropdown for separate view files)
   - **Step 3:** Generate full-depth 3D geometry with `Hunyuan3D-2mv`
   - **Step 4:** Choose **`Paint 2.1 — Full PBR`** (Albedo + Metallic + Roughness), **`Paint 2.1 — Hybrid / Portrait-Safe PBR`** (suppresses stray metallic bleed on skin/cloth), or **`Paint 2.0 Turbo`** (fast diffuse), optionally load any mesh via `CUSTOM_MESH_PATH` or synthesize micro-bump normals, preview the PBR maps / 3D viewer, and automatically download `<name>_textured.glb` and `<name>_textured_obj.zip`.

---

## Google Colab — Microsoft `TRELLIS.2-4B` (`A100` / `L4`, True PBR)

Use `TRELLIS2_Studio_Colab.ipynb` when you want finer **`1024³`–`1536³`** micro-detail and **full PBR materials** (roughness/metallic/opacity) from a **single image** (use `Hunyuan3D_Studio_T4.ipynb` instead when you want strict **4-view turnaround control**):

1. Set **Runtime → Change runtime type → A100 GPU + High-RAM** (`L4` works at `512` / `1024` with `low_vram`; `T4` cannot fit the 4B model).
2. Add a free Hugging Face **Read** token as `HF_TOKEN` in Colab's **Secrets** sidebar and request access on Meta's gated encoder `facebook/dinov3-vitl16-pretrain-lvd1689m` (only also accept `briaai/RMBG-2.0` if uploading photos with busy backgrounds; transparent PNGs and `/turnaround` sheets skip it).
3. Run **Step 1 → Step 4** cell-by-cell (`TRELLIS.2` uses Colab's native PyTorch + `CUDA 13.0` with built-in `sdpa` attention, so run it in a fresh runtime separate from `Hunyuan3D_Studio_T4.ipynb`).

---

## Previewing 3D Models Locally

Open `viewer.html` directly in your browser and drag-and-drop any `.glb` file from `outputs/` (works over `file://`), or run a quick local static server:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/viewer.html?model=outputs/ceramic_cup.glb`.
