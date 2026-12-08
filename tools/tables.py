"""Print the tables and figures of the README from results/benchmark.json.

    python tools/tables.py [--results results/benchmark.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

DEFAULT = "crop, ring-to-ring, Poisson"
OLD = "whole photo, feathered"
PLAIN = "crop, pasted"


def med(rows, key):
    return median(r[key] for r in rows)


def table(data: dict, level: str | None) -> list[str]:
    cases = [c for c in data["cases"] if level is None or c["damage"] == level]
    lines = ["| Way of compositing | Colour step on the seam | Error inside the hole | Sharpness kept | Cases with pixels changed outside the hole |",
             "|---|--:|--:|--:|--:|"]
    for name in data["methods"]:
        rows = [c["methods"][name] for c in cases]
        touched = sum(1 for r in rows if r["changed_outside"] > 0)
        label = f"**{name}**" if name == DEFAULT else name
        lines.append(f"| {label} | {med(rows, 'seam'):.2f} | {med(rows, 'error'):.2f} | {med(rows, 'sharpness'):.2f} | {touched} of {len(rows)} |")
    lines.append(f"| the untouched photo, for reference | {median(c['truth_seam'] for c in cases):.2f} | 0.00 | 1.00 | |")
    return lines


def wins(data: dict, a: str, b: str, key: str, level: str | None = None, higher: bool = False) -> tuple[int, int]:
    cases = [c for c in data["cases"] if level is None or c["damage"] == level]
    if higher:
        return sum(1 for c in cases if c["methods"][a][key] > c["methods"][b][key]), len(cases)
    return sum(1 for c in cases if c["methods"][a][key] < c["methods"][b][key]), len(cases)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/benchmark.json")
    args = ap.parse_args()
    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    cases = data["cases"]
    photos = sorted({c["photo"] for c in cases})
    mps = sorted({c["megapixels"] for c in cases})
    holes = [c["hole_pixels"] for c in cases]
    print(f"{len(photos)} photos of {mps[0]} to {mps[-1]} megapixels, {data['masks_per_photo']} masks each, "
          f"{len(data['damage'])} levels of damage: {len(cases)} cases. Model limit {data['limit_px'] / 1e6:.0f} megapixels.")
    print(f"Hole sizes: median {median(holes):,.0f} pixels, from {min(holes):,} to {max(holes):,}.")
    scales_old = sorted({c["methods"][OLD]["model_scale"] for c in cases})
    scales_new = sorted({c["methods"][DEFAULT]["model_scale"] for c in cases})
    print(f"Scale the model worked at: whole photo {scales_old[0]} to {scales_old[-1]}; crop {scales_new[0]} to {scales_new[-1]}.")
    print()
    for level in data["damage"]:
        d = data["damage"][level]
        print(f"### Damage: {level} (brightness x{d['gain']} + {d['offset']:g}, contrast -{d['flatten'] * 100:.0f}%, blur sigma {d['blur']})")
        print()
        print("\n".join(table(data, level)))
        print()
    print("### All levels together")
    print()
    print("\n".join(table(data, None)))
    print()
    print("### Numbers for the text")
    for level in [None, *data["damage"]]:
        tag = level or "all levels"
        for a, b, key, higher in [
            (DEFAULT, OLD, "error", False), (DEFAULT, OLD, "sharpness", True), (DEFAULT, OLD, "seam", False),
            (DEFAULT, PLAIN, "seam", False), (DEFAULT, PLAIN, "error", False),
            ("crop, fill-to-ring, pasted", PLAIN, "error", False), ("crop, fill-to-ring, pasted", PLAIN, "seam", False),
            ("crop, ring-to-ring, pasted", PLAIN, "error", False),
            (DEFAULT, "crop, Poisson", "error", False), (DEFAULT, "crop, fill-to-ring, Poisson", "error", False),
            (DEFAULT, "crop, fill-to-ring, Poisson", "seam", False),
            ("crop, fill-to-ring, Poisson", DEFAULT, "sharpness", True),
        ]:
            n, total = wins(data, a, b, key, level, higher)
            word = "higher" if higher else "lower"
            print(f"  {tag}: '{a}' has {word} {key} than '{b}' in {n} of {total} cases")
    outside = [c["methods"][OLD]["changed_outside"] for c in cases]
    print(f"  the old way changed pixels outside the hole in {sum(1 for v in outside if v)} of {len(outside)} cases, "
          f"median {median(outside):,.0f} pixels, from {min(outside):,} to {max(outside):,}")
    crop_outside = max(c["methods"][m]["changed_outside"] for c in cases for m in data["methods"] if m != OLD)
    print(f"  the most pixels changed outside the hole by any crop method in any case: {crop_outside}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
