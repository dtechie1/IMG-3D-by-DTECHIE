#!/usr/bin/env python3
"""Losslessly center 4 isolated turnaround views on a #FFFFFF or transparent RGBA canvas."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


def find_view_spans(arr: np.ndarray, bg_tol: float = 25.0, min_col_px: int = 1) -> list[tuple[int, int]]:
    """Return horizontal (x0, x1) bounding spans separated by pure white columns."""
    dist = np.linalg.norm(arr.astype(np.float32) - 255.0, axis=-1)
    col_fg = (dist > bg_tol).sum(axis=0)
    active = col_fg >= min_col_px

    spans: list[tuple[int, int]] = []
    start: int | None = None
    for x, is_fg in enumerate(active):
        if is_fg and start is None:
            start = x
        elif not is_fg and start is not None:
            spans.append((start, x - 1))
            start = None
    if start is not None:
        spans.append((start, len(active) - 1))

    # Merge tiny isolated noise fragments separated by <= 3px when > 4 spans exist
    merged: list[tuple[int, int]] = []
    for sp in spans:
        if merged and (sp[0] - merged[-1][1] <= 3) and len(spans) > 4:
            merged[-1] = (merged[-1][0], sp[1])
        else:
            merged.append(sp)

    # Drop tiny noise specs (< 12px wide) if more than 4 regions remain
    if len(merged) > 4:
        significant = [s for s in merged if (s[1] - s[0] + 1) >= 12]
        if len(significant) == 4:
            merged = significant

    return merged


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


def _apply_exterior_rgba(canvas: Image.Image, bg_tol: float) -> Image.Image:
    """Convert exterior white background to transparent while preserving interior whites."""
    arr = np.array(canvas.convert("RGB"), dtype=np.float32)
    dist_bg = np.linalg.norm(arr - 255.0, axis=-1)
    visited = _flood_exterior_bg(dist_bg < bg_tol)

    # Smooth 1px anti-aliased boundary spillover directly adjacent to exterior background
    padded_bg = np.pad(visited, 1, mode="constant", constant_values=True)
    has_bg_neighbor = (
        padded_bg[:-2, 1:-1]
        | padded_bg[2:, 1:-1]
        | padded_bg[1:-1, :-2]
        | padded_bg[1:-1, 2:]
    )
    fg = ~visited
    lo_tol = bg_tol * 0.6
    hi_tol = bg_tol * 1.4
    edge_mask = fg & has_bg_neighbor & (dist_bg < hi_tol)

    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(arr, 0, 255).astype(np.uint8)
    rgba[fg, 3] = 255

    if np.any(edge_mask):
        denom = max(hi_tol - lo_tol, 1e-4)
        alpha_edge = np.clip((dist_bg[edge_mask] - lo_tol) / denom, 0.15, 1.0)
        fg_rgb = (arr[edge_mask] - (1.0 - alpha_edge[:, None]) * 255.0) / alpha_edge[:, None]
        rgba[edge_mask, :3] = np.clip(fg_rgb, 0, 255).astype(np.uint8)
        rgba[edge_mask, 3] = np.clip(alpha_edge * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(rgba, mode="RGBA")


def normalize_sheet(
    src_path: Path,
    dst_path: Path,
    *,
    bg_tol: float = 25.0,
    rgba_out: bool = False,
) -> Path:
    """Place the 4 full-height strips 1:1 on an evenly padded #FFFFFF or RGBA PNG canvas."""
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.array(rgb)

        spans = find_view_spans(arr, bg_tol=bg_tol)
        if len(spans) != 4:
            raise ValueError(
                f"Expected 4 separated foreground views in {src_path}, found {len(spans)}: {spans}"
            )

        widths = [x1 - x0 + 1 for x0, x1 in spans]
        # Guarantee >= 5% outer margin and generous inter-panel spacing for Step 2 auto-split
        min_out_for_sides = int(max(widths[0], widths[3]) / 0.21)
        out_w = max(1920, int(round(w * 1.40)), min_out_for_sides)
        pad_y = max(80, int(round(h * 0.12)))
        out_h = h + pad_y
        y_off = pad_y // 2

        centers_frac = (0.154, 0.380, 0.620, 0.846)
        min_margin = max(64, int(round(out_w * 0.05)))
        min_gap = 64

        xs: list[int] = []
        for idx, (frac, strip_w) in enumerate(zip(centers_frac, widths)):
            x = int(round(out_w * frac)) - strip_w // 2
            if idx == 0:
                x = max(min_margin, x)
            elif idx == 3:
                x = min(out_w - min_margin - strip_w, x)
            xs.append(x)

        for i in range(3):
            gap = xs[i + 1] - (xs[i] + widths[i])
            if gap < min_gap:
                raise ValueError(
                    f"Insufficient gap ({gap}px) between normalized view {i} and {i + 1}; widen canvas."
                )

        canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
        for (x0, x1), dest_x in zip(spans, xs):
            strip = rgb.crop((x0, 0, x1 + 1, h))
            canvas.paste(strip, (dest_x, y_off))

        if rgba_out:
            canvas = _apply_exterior_rgba(canvas, bg_tol=bg_tol)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst_path, format="PNG")
    print(
        f"Normalized {src_path.name} -> {dst_path} "
        f"({out_w}x{out_h}, mode={canvas.mode}, spans_x={xs}, widths={widths}, bg_tol={bg_tol})"
    )
    return dst_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize outer margins and inter-view gaps of a 4-view turnaround sheet."
    )
    parser.add_argument("input_image", type=Path, help="Generated turnaround sheet (.jpg/.png)")
    parser.add_argument("output_png", type=Path, help="Destination normalized .png path")
    parser.add_argument(
        "--rgba",
        action="store_true",
        help="Flood-fill exterior white background to transparent RGBA (preserves light shirts & enclosed whites)",
    )
    parser.add_argument(
        "--bg-tol",
        type=float,
        default=None,
        help="Euclidean RGB tolerance from #FFFFFF (default: 18.0 with --rgba, else 25.0)",
    )
    args = parser.parse_args()
    bg_tol = args.bg_tol if args.bg_tol is not None else (18.0 if args.rgba else 25.0)
    normalize_sheet(args.input_image, args.output_png, bg_tol=bg_tol, rgba_out=args.rgba)


if __name__ == "__main__":
    main()
