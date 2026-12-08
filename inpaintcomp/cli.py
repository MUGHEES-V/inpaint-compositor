"""Command line.

    inpaintcomp remove photo.jpg --mask mask.png --out edited.png [--engine telea|lama] [--report report.json]
    inpaintcomp check  photo.jpg edited.png --mask mask.png

Exit codes: 0 fine, 1 the request was refused or the check failed, 2 a file or an option could not be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .colour import seam
from .crop import grow
from .files import load_mask, load_photo, save_png
from .pipeline import RemovalError, Settings, remove


def _settings(args) -> Settings:
    return Settings(grow_px=args.grow, limit_px=int(args.limit_mp * 1_000_000), match=args.match, blend=args.blend)


def remove_cmd(args) -> int:
    from .inpainters import build
    photo, info = load_photo(args.photo)
    mask, used = load_mask(args.mask, info, args.mask_drawn_on)
    inpainter = build(args.engine, args.weights, args.threads)
    result, report = remove(photo, mask, inpainter, _settings(args))
    save_png(args.out, result)
    data = report.to_dict()
    data["engine"] = args.engine
    data["exif_orientation"] = info.orientation
    data["mask_read_as"] = used
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(data, indent=1), encoding="utf-8")
    how = "shrunk for the model" if report.shrunk else "at full resolution"
    print(f"crop {report.crop_megapixels} MP of a {info.size[0]} x {info.size[1]} photo, {how} "
          f"({report.model_input_size[0]} x {report.model_input_size[1]})")
    print(f"colour step on the seam: {report.seam_plain_paste['mean']} if pasted as it came, "
          f"{report.seam_result['mean']} in the result (mean CIE76)")
    print(f"pixels changed outside the mask: {report.pixels_changed_outside_mask}; written to {args.out}")
    return 0


def check_cmd(args) -> int:
    before, info = load_photo(args.before)
    after, _ = load_photo(args.after)
    if before.shape != after.shape:
        print(f"the two pictures differ in size: {before.shape[1]} x {before.shape[0]} and "
              f"{after.shape[1]} x {after.shape[0]}", file=sys.stderr)
        return 1
    mask, _ = load_mask(args.mask, info, args.mask_drawn_on)
    hole = grow(mask, args.grow)
    changed = (before != after).any(axis=2)
    outside = int(np.count_nonzero(changed & ~hole))
    inside = int(np.count_nonzero(changed & hole))
    s = seam(after, hole)
    print(f"pixels changed inside the mask: {inside} of {int(hole.sum())}")
    print(f"pixels changed outside the mask: {outside}")
    print(f"colour step on the seam: mean {s['mean']}, 95th percentile {s['p95']} (CIE76)")
    return 0 if outside == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="inpaintcomp", description="Remove a brushed object without leaving a patch.")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--mask", required=True, help="white where the object was brushed, black elsewhere")
        p.add_argument("--grow", type=int, default=Settings.grow_px, help="grow the brush mask by this many pixels")
        p.add_argument("--mask-drawn-on", choices=["auto", "upright", "raw"], default="auto",
                       help="whether the mask matches the upright photo or its stored pixels")

    r = sub.add_parser("remove", help="fill the brushed area")
    r.add_argument("photo")
    common(r)
    r.add_argument("--out", required=True, help="where to write the edited photo, as PNG")
    r.add_argument("--engine", choices=["telea", "lama"], default="telea")
    r.add_argument("--weights", help="path of big-lama.pt, for the lama engine")
    r.add_argument("--threads", type=int)
    r.add_argument("--limit-mp", type=float, default=4.0, help="the most megapixels the model accepts")
    r.add_argument("--match", choices=["fill-to-ring", "ring-to-ring", "none"], default=Settings.match)
    r.add_argument("--blend", choices=["seamless", "paste"], default=Settings.blend)
    r.add_argument("--report", help="write the report as JSON")
    r.set_defaults(fn=remove_cmd)

    c = sub.add_parser("check", help="confirm that an edit left everything outside the mask alone")
    c.add_argument("before")
    c.add_argument("after")
    common(c)
    c.set_defaults(fn=check_cmd)

    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    try:
        return args.fn(args)
    except RemovalError as e:
        print(f"refused ({e.code}): {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        print(f"could not run: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
