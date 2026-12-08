"""Two real removals with a public inpainting model (LaMa), each done the old way and with this pipeline.

    python tools/demo.py --photos /path/to/photos --weights /path/to/big-lama.pt --out media/ --report results/demo.json

The masks are ellipses written down here by hand, the way a brush stroke would cover the object with its
shadow and reflection. For each removal the script writes two pictures, each with three panels cut from the
same place: the photo with the brush outline, the old way (whole photo shrunk to the model's limit, soft-edged
paste), and this pipeline. The second picture is a detail at one screen pixel per photo pixel.

Both ways use the same model with the same pixel limit. The limit is LaMa's, not the 4 megapixels of a hosted
model: LaMa fills a large hole well only when the picture it is given is small. I set it to half a megapixel
after looking at these two removals at 4, 1, 0.5 and 0.25 megapixels.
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
from inpaintcomp.colour import seam  # noqa: E402
from inpaintcomp.crop import Box, grow  # noqa: E402
from inpaintcomp.files import load_photo  # noqa: E402
from inpaintcomp.inpainters import Lama  # noqa: E402
from inpaintcomp.pipeline import Settings, plan, remove  # noqa: E402

LIMIT_PX = 500_000

# photo file -> (what is removed, ellipses as centre x, centre y, radius x, radius y in pixels of the upright photo,
#                centre of the detail picture)
REMOVALS = {
    "room-a.jpg": ("a vase of flowers on a table", [(1366, 1030, 235, 180), (1380, 1390, 175, 260)], (1380, 1300)),
    "room-d.jpg": ("a tray with two jars on a table", [(3074, 2180, 225, 160)], (3074, 2180)),
}
DETAIL = (520, 400)   # width and height of the detail, in photo pixels


def brush(shape: tuple[int, int], ellipses) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    for cx, cy, rx, ry in ellipses:
        cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
    return canvas.astype(bool)


def panel(rgb: np.ndarray, view: Box, label: str, outline: np.ndarray | None, height: int) -> np.ndarray:
    cut = np.ascontiguousarray(view.cut(rgb))
    if outline is not None:
        contours, _ = cv2.findContours(view.cut(outline).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(cut, contours, -1, (255, 220, 0), max(2, cut.shape[0] // 250))
    scale = height / cut.shape[0]
    cut = cv2.resize(cut, (int(round(cut.shape[1] * scale)), height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    cv2.rectangle(cut, (0, 0), (cut.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(cut, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cut


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--panel-height", type=int, default=560)
    ap.add_argument("--match", default=Settings.match, choices=["fill-to-ring", "ring-to-ring", "none"])
    args = ap.parse_args()

    model = Lama(args.weights, args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings(limit_px=LIMIT_PX, match=args.match)
    report = {"limit_px": LIMIT_PX, "engine": "lama (big-lama, TorchScript)", "colour_match": args.match, "removals": {}}
    for name, (what, ellipses, centre) in REMOVALS.items():
        photo, info = load_photo(Path(args.photos) / name)
        mask = brush(photo.shape[:2], ellipses)
        hole, box = plan(mask, settings)

        t0 = time.perf_counter()
        old = remove_whole_photo(photo, hole, model, LIMIT_PX)
        seconds_old = time.perf_counter() - t0
        new, rep = remove(photo, mask, model, settings)
        plain, _ = remove(photo, mask, model, Settings(limit_px=LIMIT_PX, match="none", blend="paste"))

        outside = lambda img: int(np.count_nonzero((img != photo).any(axis=2) & ~hole))
        lap = lambda img: float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64), cv2.CV_64F)[hole].std())
        ring_sharp = float(cv2.Laplacian(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float64), cv2.CV_64F)[grow(hole, 40) & ~hole].std())
        report["removals"][name] = {
            "removed": what, "photo_megapixels": round(photo.shape[0] * photo.shape[1] / 1e6, 2),
            "hole_pixels": int(hole.sum()), "crop": box.to_list(), "crop_megapixels": rep.crop_megapixels,
            "old_way": {"model_scale": round(min(1.0, (LIMIT_PX / (photo.shape[0] * photo.shape[1])) ** 0.5), 4),
                        "seam": seam(box.cut(old), box.cut(hole)), "pixels_changed_outside_hole": outside(old),
                        "fine_detail_in_hole": round(lap(old), 3), "seconds": round(seconds_old, 2)},
            "crop_pasted": {"model_scale": rep.scale, "seam": seam(box.cut(plain), box.cut(hole)),
                            "pixels_changed_outside_hole": outside(plain), "fine_detail_in_hole": round(lap(plain), 3)},
            "this_pipeline": {"model_scale": rep.scale, "seam": rep.seam_result, "pixels_changed_outside_hole": outside(new),
                              "fine_detail_in_hole": round(lap(new), 3), "seconds": rep.seconds_total,
                              "seconds_model": rep.seconds_model, "colour": rep.colour},
            "fine_detail_around_hole": round(ring_sharp, 3),
        }
        panels = [panel(photo, box, "photo, with the brush outline", mask, args.panel_height),
                  panel(old, box, "old way: whole photo shrunk, soft paste", None, args.panel_height),
                  panel(new, box, "this pipeline", None, args.panel_height)]
        gap = np.full((args.panel_height, 8, 3), 255, dtype=np.uint8)
        strip = np.concatenate([panels[0], gap, panels[1], gap, panels[2]], axis=1)
        stem = Path(name).stem
        cv2.imwrite(str(out / f"demo_{stem}.jpg"), strip[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        x0 = int(np.clip(centre[0] - DETAIL[0] // 2, 0, photo.shape[1] - DETAIL[0]))
        y0 = int(np.clip(centre[1] - DETAIL[1] // 2, 0, photo.shape[0] - DETAIL[1]))
        view = Box(x0, y0, x0 + DETAIL[0], y0 + DETAIL[1])
        details = [panel(photo, view, "photo", None, DETAIL[1]), panel(old, view, "old way", None, DETAIL[1]),
                   panel(new, view, "this pipeline", None, DETAIL[1])]
        gap = np.full((DETAIL[1], 8, 3), 255, dtype=np.uint8)
        cv2.imwrite(str(out / f"demo_{stem}_detail.jpg"), np.concatenate([details[0], gap, details[1], gap, details[2]], axis=1)[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{name}: {what}; crop {rep.crop_megapixels} MP at scale {rep.scale}; seam old {report['removals'][name]['old_way']['seam']['mean']}, "
              f"pasted {report['removals'][name]['crop_pasted']['seam']['mean']}, pipeline {rep.seam_result['mean']}; "
              f"outside changed: old {outside(old)}, pipeline {outside(new)}", flush=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
