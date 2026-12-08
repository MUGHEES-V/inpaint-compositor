"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ("pipeline.py", "box.cut(result)[hole] = blended[hole]", "box.cut(result)[:] = blended",
     "the whole crop is written back, not only the masked pixels"),
    ("pipeline.py", "hole_full = grow(mask, settings.grow_px)", "hole_full = mask.copy()",
     "the brush mask is not grown"),
    ("pipeline.py", "if settings.blend == \"seamless\":", "if settings.blend == \"never\":",
     "Poisson blending is skipped"),
    ("pipeline.py", "matched, colour_info = match(fill, crop, hole, ring_mask, settings.match)",
     "matched, colour_info = match(fill, crop, hole, ring_mask, \"none\")", "colour matching is skipped"),
    ("pipeline.py", "mw, mh = size_within_limit(pw, ph, settings.limit_px, settings.multiple)", "mw, mh = pw, ph",
     "a crop over the pixel limit is sent as it is"),
    ("pipeline.py", "padded_img, padded_mask, (right, bottom) = pad_to_multiple(crop, hole, settings.multiple)",
     "padded_img, padded_mask, (right, bottom) = crop, hole, (0, 0)", "the crop is not padded to a multiple of 16"),
    ("pipeline.py", "or out.shape != model_img.shape or out.dtype != np.uint8", "",
     "the model's answer is not checked"),
    ("pipeline.py", "if mask.shape != photo.shape[:2]:", "if False:", "a mask of the wrong size is let through"),
    ("pipeline.py", "if not mask.any():", "if False:", "an empty mask is let through"),
    ("blend.py", "cv2.NORMAL_CLONE", "cv2.MIXED_CLONE", "mixed mode is used for the blend"),
    ("blend.py", "side = 2 * (_SOLVER_SHRINK + _EXTRA) + 1", "side = 1",
     "the solver is given the mask as it is, so a rim of the photo survives inside it"),
    ("blend.py", "_EXTRA = 1", "_EXTRA = 0",
     "the solver's own mask stops at the true edge, so the photo's step into the object is kept on two sides"),
    ("blend.py", "return paste(photo, cloned[m:-m, m:-m], mask)", "return cloned[m:-m, m:-m]",
     "the blend's output is used without the final cut to the mask"),
    ("blend.py", "centre = (b.x0 + b.width // 2, b.y0 + b.height // 2)", "centre = (b.x0 + b.width // 2 + 3, b.y0 + b.height // 2)",
     "the blended fill is shifted three pixels sideways"),
    ("blend.py", "return np.where(mask[..., None], fill, photo)", "return np.where(mask[..., None], photo, fill)",
     "paste swaps the photo and the fill"),
    ("colour.py", "return (lab - source.mean) * gain + target.mean", "return (lab - source.mean) + target.mean",
     "the spread is not matched, only the mean"),
    ("colour.py", "return (lab - source.mean) * gain + target.mean", "return (lab - source.mean) * gain + source.mean",
     "the mean is not matched, only the spread"),
    ("colour.py", "gain[ok] = np.clip(target.spread[ok] / source.spread[ok], *SPREAD_RANGE)",
     "gain[ok] = target.spread[ok] / source.spread[ok]", "the spread can be stretched without limit"),
    ("colour.py", "return grow(mask, gap + width) & ~grow(mask, gap)", "return grow(mask, gap + width)",
     "the colour ring includes the hole itself"),
    ("colour.py", "source = stats(fill_lab, mask if how == \"fill-to-ring\" else ring_mask)",
     "source = stats(fill_lab, mask)", "ring-to-ring measures the fill instead of the ring"),
    ("colour.py", "lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)", "lin = c",
     "the sRGB curve is left out of the LAB conversion"),
    ("colour.py", "outside = grow(mask, band) & ~mask", "outside = grow(mask, band)",
     "the seam measure compares the inside with itself"),
    ("crop.py", "want = int(math.ceil(length / multiple) * multiple)", "want = length",
     "the crop is not snapped to a multiple of 16"),
    ("crop.py", "x0, x1 = max(0, b.x0 - pad), min(width, b.x1 + pad)", "x0, x1 = max(0, b.x0), min(width, b.x1)",
     "the crop gets no surroundings left and right"),
    ("crop.py", "if width * height <= limit_px:", "if True:", "nothing is ever shrunk for the model"),
    ("crop.py", "w = max(multiple, int(width * scale) // multiple * multiple)", "w = max(multiple, int(width * scale))",
     "a shrunken crop's width is not a multiple of 16"),
    ("files.py", "grey = grey.transpose(_TURN[photo.orientation])", "pass",
     "a mask drawn on the raw pixels is not turned with the photo"),
    ("files.py", "upright = ImageOps.exif_transpose(im).convert(\"RGB\")", "upright = im.convert(\"RGB\")",
     "the photo is not turned upright"),
    ("files.py", "mask = np.array(grey, dtype=np.uint8) > 127", "mask = np.array(grey, dtype=np.uint8) < 127",
     "the mask is read inverted"),
    ("cli.py", "return 0 if outside == 0 else 1", "return 0", "the check command passes whatever it finds"),
    ("cli.py", "hole = grow(mask, args.grow)\n    changed", "hole = grow(mask, args.grow + 50)\n    changed",
     "the check command looks at a much larger mask than the edit used"),
    ("baseline.py", "return feather(photo, out, mask, feather_px)", "return np.where(mask[..., None], out, photo)",
     "the old way is given a hard edge, so it no longer shows what it did"),
]


def run_tests(package_parent: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(ROOT / "tests")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"),
                           "--rootdir", str(package_parent), "-c", os.devnull],
                          cwd=package_parent, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "inpaintcomp", clean / "inpaintcomp", ignore=shutil.ignore_patterns("__pycache__"))
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean / "inpaintcomp", work / "inpaintcomp", ignore=shutil.ignore_patterns("__pycache__"))
            path = work / "inpaintcomp" / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
