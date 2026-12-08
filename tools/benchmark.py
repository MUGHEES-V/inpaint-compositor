"""A controlled comparison of ways to put a model's fill back into a photo.

There is no object to remove here. A real photo is the truth, a brush-shaped area of it is marked as the
hole, and a simulated model returns the truth for that area, damaged in the ways a hosted model damages a
picture: a little lighter, flatter and softer. Nothing is painted into the hole first, so the soft edge of the
old way has no object to drag back in; with a real object its edge would be worse than it is here. Because the truth is known, every way of compositing can be scored
against it. What this measures is the compositing, with a model that is as good as a model can be apart
from the damage. It says nothing about how well any real model invents what was behind an object.

    python tools/benchmark.py --photos /path/to/photos --out results/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inpaintcomp.baseline import remove_whole_photo  # noqa: E402
from inpaintcomp.colour import delta_e, seam, srgb_to_lab  # noqa: E402
from inpaintcomp.crop import Box, pad_to_multiple  # noqa: E402
from inpaintcomp.files import load_photo  # noqa: E402
from inpaintcomp.pipeline import Settings, plan, remove  # noqa: E402

LIMIT_PX = 4_000_000

# What the simulated model does to the picture it returns. Chosen before any run and not tuned.
DAMAGE = {
    "mild": dict(gain=1.02, offset=2.0, flatten=0.10, blur=0.6),
    "medium": dict(gain=1.04, offset=5.0, flatten=0.25, blur=1.0),
    "strong": dict(gain=1.07, offset=9.0, flatten=0.40, blur=1.6),
}

# name -> (kind, colour match, blend)
METHODS = {
    "whole photo, feathered": ("old", None, None),
    "crop, pasted": ("crop", "none", "paste"),
    "crop, fill-to-ring, pasted": ("crop", "fill-to-ring", "paste"),
    "crop, ring-to-ring, pasted": ("crop", "ring-to-ring", "paste"),
    "crop, Poisson": ("crop", "none", "seamless"),
    "crop, fill-to-ring, Poisson": ("crop", "fill-to-ring", "seamless"),
    "crop, ring-to-ring, Poisson": ("crop", "ring-to-ring", "seamless"),
}


def damage(rgb: np.ndarray, gain: float, offset: float, flatten: float, blur: float) -> np.ndarray:
    out = rgb.astype(np.float64)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if flatten > 0:
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = mean + (out - mean) * (1.0 - flatten)
    return np.clip(np.rint(out * gain + offset), 0, 255).astype(np.uint8)


class Oracle:
    """Returns the truth for whatever part of the photo it is shown, at the size it is shown it, then damages it."""

    def __init__(self, truth: np.ndarray, level: dict):
        self.truth, self.level = truth, level

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        t = self.truth
        if t.shape != rgb.shape:
            t, _, _ = pad_to_multiple(t, np.zeros(t.shape[:2], dtype=bool), 16)
        if t.shape != rgb.shape:
            t = cv2.resize(t, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
        return damage(t, **self.level)


def brush(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """A brush-shaped mask whose longer side is 4% to 14% of the photo's shorter side, anywhere in the photo."""
    short = min(width, height)
    reach = rng.uniform(0.04, 0.14) * short / 2
    cx, cy = rng.uniform(0.08, 0.92) * width, rng.uniform(0.08, 0.92) * height
    canvas = np.zeros((height, width), dtype=np.uint8)
    for _ in range(6):
        r = max(3, int(rng.uniform(0.35, 0.6) * reach))
        x = int(cx + rng.uniform(-1, 1) * (reach - r))
        y = int(cy + rng.uniform(-1, 1) * (reach - r))
        cv2.circle(canvas, (x, y), r, 1, -1)
    return canvas.astype(bool)


def score(result: np.ndarray, truth: np.ndarray, before: np.ndarray, hole: np.ndarray, view: Box) -> dict:
    """Scores of one result. Colour figures are worked out inside `view`, a box around the hole."""
    r, t, h = view.cut(result), view.cut(truth), view.cut(hole)
    lab_r, lab_t = srgb_to_lab(r), srgb_to_lab(t)
    lap = lambda img: cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64), cv2.CV_64F)
    changed = (result != before).any(axis=2) & ~hole
    return {
        "seam": seam(r, h)["mean"],
        "error": round(float(delta_e(lab_r[h], lab_t[h]).mean()), 3),
        "sharpness": round(float(lap(r)[h].std() / max(lap(t)[h].std(), 1e-9)), 3),
        "changed_outside": int(np.count_nonzero(changed)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", required=True, help="a folder of photos; every .jpg, .jpeg and .png in it is used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--masks", type=int, default=6, help="brush masks per photo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.photos).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        print("no photos found", file=sys.stderr)
        return 2
    settings = Settings(limit_px=LIMIT_PX)
    cases = []
    t_all = time.perf_counter()
    for pi, path in enumerate(paths):
        truth, info = load_photo(path)
        height, width = truth.shape[:2]
        rng = np.random.default_rng([args.seed, pi])
        for mi in range(args.masks):
            mask = brush(width, height, rng)
            hole, box = plan(mask, settings)
            before = truth                                    # no object is painted in: see the note at the top
            view = Box(max(0, box.x0 - 16), max(0, box.y0 - 16), min(width, box.x1 + 16), min(height, box.y1 + 16))
            truth_seam = seam(view.cut(truth), view.cut(hole))["mean"]
            for level_name, level in DAMAGE.items():
                rows = {}
                for name, (kind, match, blend) in METHODS.items():
                    if kind == "old":
                        result = remove_whole_photo(before, hole, Oracle(truth, level), LIMIT_PX)   # the same hole
                        shown_scale = min(1.0, (LIMIT_PX / (width * height)) ** 0.5)
                    else:
                        s = Settings(limit_px=LIMIT_PX, match=match, blend=blend)
                        result, report = remove(before, mask, Oracle(np.ascontiguousarray(box.cut(truth)), level), s)
                        shown_scale = report.scale
                    rows[name] = score(result, truth, before, hole, view)
                    rows[name]["model_scale"] = round(float(shown_scale), 4)
                cases.append({"photo": path.name, "megapixels": round(width * height / 1e6, 2), "mask": mi,
                              "hole_pixels": int(hole.sum()), "crop": box.to_list(), "damage": level_name,
                              "truth_seam": truth_seam, "methods": rows})
        print(f"{path.name}: {width} x {height}, {args.masks} masks, {time.perf_counter() - t_all:.0f} s so far", flush=True)

    out = {"limit_px": LIMIT_PX, "seed": args.seed, "masks_per_photo": args.masks, "photos": [p.name for p in paths],
           "damage": DAMAGE, "methods": list(METHODS), "cases": cases}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(cases)} cases written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
