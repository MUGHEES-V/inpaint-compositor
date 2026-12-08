"""The way of working this repo replaces, kept for comparison.

The whole photo is shrunk to the model's pixel limit, the model fills the hole, the whole answer is enlarged
back to the photo's size and blended in with a soft edge. The filled area comes back at the shrunken
resolution, with whatever the model did to its colour, and the soft edge changes pixels outside the mask.
"""
from __future__ import annotations

import cv2
import numpy as np

from .blend import feather
from .crop import size_within_limit
from .pipeline import Inpainter, check_inputs


def remove_whole_photo(photo: np.ndarray, mask: np.ndarray, inpainter: Inpainter, limit_px: int = 4_000_000,
                       multiple: int = 16, feather_px: float = 6.0) -> np.ndarray:
    check_inputs(photo, mask)
    h, w = mask.shape
    mw, mh = size_within_limit(w, h, limit_px, multiple)
    mw, mh = max(multiple, mw // multiple * multiple), max(multiple, mh // multiple * multiple)
    if (mw, mh) != (w, h):
        small = cv2.resize(photo, (mw, mh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask.astype(np.uint8) * 255, (mw, mh), interpolation=cv2.INTER_AREA) > 0
    else:
        small, small_mask = photo, mask
    out = inpainter(np.ascontiguousarray(small), np.ascontiguousarray(small_mask))
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return feather(photo, out, mask, feather_px)
