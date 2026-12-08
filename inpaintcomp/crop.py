"""Where to cut the photo, and how much of it the model gets.

The model sees a crop around the brushed area at full resolution. The crop's sides are multiples of 16
where the photo allows it. Only a crop that is still over the model's pixel limit is shrunk, and only the
crop, never the photo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def pixels(self) -> int:
        return self.width * self.height

    def cut(self, array: np.ndarray) -> np.ndarray:
        return array[self.y0:self.y1, self.x0:self.x1]

    def to_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


def disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def grow(mask: np.ndarray, px: int) -> np.ndarray:
    """The mask made `px` pixels larger all round. A brush stroke rarely covers the edge of an object."""
    if px <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), disc(px)).astype(bool)


def shrink_mask(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.copy()
    return cv2.erode(mask.astype(np.uint8), disc(px), borderValue=1).astype(bool)


def bounds(mask: np.ndarray) -> Box:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("the mask is empty")
    return Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _snap(lo: int, hi: int, size: int, multiple: int) -> tuple[int, int]:
    """Widen [lo, hi) to a multiple of `multiple` inside [0, size). If the photo is too small for that,
    the span is returned as it is and the caller pads the crop instead."""
    length = hi - lo
    want = int(math.ceil(length / multiple) * multiple)
    if want > size:
        return lo, hi
    extra = want - length
    lo2 = lo - extra // 2
    hi2 = lo2 + want
    if lo2 < 0:
        lo2, hi2 = 0, want
    if hi2 > size:
        lo2, hi2 = size - want, size
    return lo2, hi2


def crop_box(mask: np.ndarray, pad: int, multiple: int = 16) -> Box:
    """A box around the mask with `pad` pixels of surroundings, inside the photo, with sides that are
    multiples of `multiple` wherever the photo is large enough."""
    height, width = mask.shape
    b = bounds(mask)
    x0, x1 = max(0, b.x0 - pad), min(width, b.x1 + pad)
    y0, y1 = max(0, b.y0 - pad), min(height, b.y1 + pad)
    x0, x1 = _snap(x0, x1, width, multiple)
    y0, y1 = _snap(y0, y1, height, multiple)
    return Box(x0, y0, x1, y1)


def pad_to_multiple(image: np.ndarray, mask: np.ndarray, multiple: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Mirror the right and bottom edges until both sides are multiples. Returns the padding added (right, bottom)."""
    h, w = mask.shape
    right = (-w) % multiple
    bottom = (-h) % multiple
    if right == 0 and bottom == 0:
        return image, mask, (0, 0)
    kind = cv2.BORDER_REFLECT_101 if min(h, w) > 1 else cv2.BORDER_REPLICATE
    image2 = cv2.copyMakeBorder(image, 0, bottom, 0, right, kind)
    mask2 = cv2.copyMakeBorder(mask.astype(np.uint8), 0, bottom, 0, right, kind).astype(bool)
    return image2, mask2, (right, bottom)


def size_within_limit(width: int, height: int, limit_px: int, multiple: int = 16) -> tuple[int, int]:
    """The size the model gets. Unchanged when it fits; otherwise scaled down, keeping the shape, to sides that
    are multiples of `multiple` and a pixel count within the limit."""
    if width * height <= limit_px:
        return width, height
    scale = math.sqrt(limit_px / (width * height))
    w = max(multiple, int(width * scale) // multiple * multiple)
    h = max(multiple, int(height * scale) // multiple * multiple)
    return w, h
