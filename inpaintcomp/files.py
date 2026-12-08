"""Reading the photo and the mask from files, and writing the result.

A phone photo is often stored on its side with an EXIF note saying which way is up. The photo is turned
upright here, once, and the mask is brought to the same orientation. A mask drawn on the raw pixels of such a
photo has its width and height swapped; sending the two on as they are is the mistake this module prevents.

The result is written as PNG, which is lossless, so the unchanged pixels stay unchanged on disk too.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .pipeline import RemovalError

_ORIENTATION_TAG = 0x0112
_TURN = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


@dataclass(frozen=True)
class PhotoInfo:
    size: tuple[int, int]        # width, height after turning upright
    raw_size: tuple[int, int]    # width, height as stored
    orientation: int             # the EXIF orientation, 1 when upright or absent


def load_photo(path: str | Path) -> tuple[np.ndarray, PhotoInfo]:
    with Image.open(path) as im:
        raw_size = im.size
        orientation = int(im.getexif().get(_ORIENTATION_TAG, 1) or 1)
        if orientation not in _TURN:
            orientation = 1
        upright = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.array(upright, dtype=np.uint8)
    return rgb, PhotoInfo((rgb.shape[1], rgb.shape[0]), raw_size, orientation)


def load_mask(path: str | Path, photo: PhotoInfo, drawn_on: str = "auto") -> tuple[np.ndarray, str]:
    """The mask as a boolean array in the upright photo's orientation, and which reading of it was used.

    drawn_on  "upright": the mask matches the photo as people see it.
              "raw": the mask matches the stored pixels and is turned the way the photo was.
              "auto": upright if the size fits, otherwise raw if that fits. When both fit (a square photo, or a
              photo stored upside down or mirrored) there is no way to tell, and upright is assumed.
    """
    if drawn_on not in ("auto", "upright", "raw"):
        raise RemovalError("bad_setting", f"unknown mask orientation: {drawn_on}")
    with Image.open(path) as im:
        grey = im.convert("L")
    fits_upright = grey.size == photo.size
    fits_raw = grey.size == photo.raw_size
    if drawn_on == "upright" or (drawn_on == "auto" and fits_upright):
        used = "upright"
    elif fits_raw:
        used = "raw"
        if photo.orientation in _TURN:
            grey = grey.transpose(_TURN[photo.orientation])
    else:
        used = "upright"
    mask = np.array(grey, dtype=np.uint8) > 127
    if (mask.shape[1], mask.shape[0]) != photo.size:
        raise RemovalError(
            "mask_size",
            f"the mask is {grey.size[0]} x {grey.size[1]}; the photo is {photo.size[0]} x {photo.size[1]} upright "
            f"and {photo.raw_size[0]} x {photo.raw_size[1]} as stored (EXIF orientation {photo.orientation})")
    return mask, used


def save_png(path: str | Path, rgb: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG")
