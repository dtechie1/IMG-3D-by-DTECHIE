---
name: turnaround
description: >-
  Convert a 2D character or reference image into a volumetric 3D Pixar-style
  orthographic 4-view turnaround sheet (Front, Left, Right, Back) or output
  the saved turnaround prompt template. Triggered via /turnaround or when the
  user asks for a 4-side turnaround sheet or turnaround prompt.
---

# 3D Character Turnaround Skill (`/turnaround`)

Converts a 2D character reference into a clean, 4-view orthographic turnaround sheet (`Front`, `Left`, `Right`, `Back` side-by-side) ready for Step 2 of [Hunyuan3D_Studio_T4.ipynb](/home/d_techie/Documents/Img-3D/Hunyuan3D_Studio_T4.ipynb), or prints the saved copy-paste prompt template from [turnaround_prompt.txt](./resources/turnaround_prompt.txt).

## Prompt Source

Always read the canonical saved template and ready-to-use variants from:
- [turnaround_prompt.txt](./resources/turnaround_prompt.txt)

## Mode 1 — Image Provided (Default When Image Attached or Path Given)

Use this mode whenever the user attaches a character image or provides an image path (unless they explicitly ask for prompt text only, e.g. `/turnaround prompt`):

1. **Inspect inputs:**
   - Read [turnaround_prompt.txt](./resources/turnaround_prompt.txt).
   - Inspect the user's reference image with `read_file`.
2. **Choose framing:**
   - Use **`as a rounded 3D bust`** if the user asks for `bust` (or if the reference is a head/chest portrait and the user did not specify `full` / `body` / `a-pose`).
   - Use **`in a symmetric relaxed A-pose head-to-toe`** if the user asks for `full`, `body`, or `a-pose`, or provides a full-body reference.
3. **Generate the turnaround sheet:**
   - Invoke the `image-generator` subagent (`TypeName: "image-generator"`, `Role: "3D Turnaround Sheet Artist"`).
   - Pass the reference image path, specify a **wide horizontal `16:9` layout**, and pass the exact selected prompt from `./resources/turnaround_prompt.txt`.
4. **Normalize margins & save to workspace:**
   - Run [normalize_sheet.py](./scripts/normalize_sheet.py) to losslessly save and center the 4 isolated views onto a pure `#FFFFFF` PNG at `/home/d_techie/Documents/Img-3D/images/<source_stem>_turnaround.png` (preserving 1:1 proportions while guaranteeing clean `>= 5%` outer white margins and balanced inter-view gaps for Colab Step 2):
     ```bash
     /home/d_techie/Documents/Img-3D/.venv/bin/python /home/d_techie/Documents/Img-3D/.agents/skills/turnaround/scripts/normalize_sheet.py <generated_image_path> /home/d_techie/Documents/Img-3D/images/<source_stem>_turnaround.png
     ```
5. **Visual verification:**
   - Open `/home/d_techie/Documents/Img-3D/images/<source_stem>_turnaround.png` with `read_file` and verify that all 4 views appear **left-to-right in strict `Front`, `Left`, `Right`, `Back` order**, cleanly separated on a **solid white background** with margin around every view so Step 2 of `Hunyuan3D_Studio_T4.ipynb` auto-splits all 4 views accurately.
   - Return the file link to the user for upload into Colab Step 2.

## Mode 2 — Prompt Only (No Image Provided or `/turnaround prompt`)

Use this mode when the user invokes `/turnaround` with no image attached/referenced or explicitly writes `/turnaround prompt`:

1. Read [turnaround_prompt.txt](./resources/turnaround_prompt.txt).
2. Output the ready-to-copy **Full-Body A-Pose** and **Rounded 3D Bust** prompt blocks cleanly in markdown code fences.
3. Remind the user they can also run `/turnaround` while attaching an image (optionally adding `full` or `bust`) to generate the 4-view sheet directly into `/home/d_techie/Documents/Img-3D/images/`.
