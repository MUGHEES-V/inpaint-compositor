"""Putting the fill back into the photo.

paste      the fill inside the mask, the photo outside. A hard edge.
seamless   OpenCV's Poisson cloning in normal mode, then the same hard cut: inside the mask the fill is shifted
           smoothly so that it meets the photo at the edge; outside the mask the photo is untouched.
feather    the old way: a soft-edged blend. It changes pixels outside the mask, and is here for comparison only.

Mixed mode is never used. It keeps the stronger of the two gradients at every pixel, so the edges of the
removed object come back through the fill.
"""
from __future__ import annotations

import cv2
import numpy as np

from .crop import bounds


def paste(photo: np.ndarray, fill: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask[..., None], fill, photo)


def feather(photo: np.ndarray, fill: np.ndarray, mask: np.ndarray, px: float = 6.0) -> np.ndarray:
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), px)[..., None]
    out = alpha * fill.astype(np.float32) + (1.0 - alpha) * photo.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# OpenCV shrinks the mask it is given by three pixels before it takes the fill's gradients, so the outer three
# pixels inside the mask would keep the photo's own detail: a rim of the removed object. It also takes the step
# from the last pixel outside its shrunken mask to the first one inside from the photo, on the left and top
# sides. The solver is therefore given a mask that is four pixels larger: its shrunken mask then reaches one
# pixel beyond the true one, every step that touches a masked pixel comes from the fill, and the result is cut
# back to the true mask afterwards.
_SOLVER_SHRINK = 3
_EXTRA = 1
_MARGIN = _SOLVER_SHRINK + _EXTRA + 2


def seamless(photo: np.ndarray, fill: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Poisson cloning of `fill` into `photo` inside `mask`, normal mode. All three have the same height and width.

    The solver needs known pixels all round the mask. Where the mask reaches the edge of the picture there are
    none, so the picture is extended by a small mirrored margin first. In that margin the mirrored fill stands
    in for the photo wherever the mirrored mask lies, so the removed object is not used as a boundary value.

    The fill's detail is used for every pixel of the mask, up to its edge (see _SOLVER_SHRINK above).
    """
    if not mask.any():
        return photo.copy()
    if mask.all():
        return fill.copy()
    kind = cv2.BORDER_REFLECT_101 if min(mask.shape) > _MARGIN else cv2.BORDER_REPLICATE
    m = _MARGIN
    composite = paste(photo, fill, mask)
    dst = cv2.copyMakeBorder(composite, m, m, m, m, kind)
    dst[m:-m, m:-m] = photo
    src = cv2.copyMakeBorder(fill, m, m, m, m, kind)
    big = np.zeros(dst.shape[:2], dtype=np.uint8)
    big[m:-m, m:-m] = mask.astype(np.uint8) * 255
    side = 2 * (_SOLVER_SHRINK + _EXTRA) + 1
    big = cv2.dilate(big, np.ones((side, side), dtype=np.uint8))
    big[:1, :] = big[-1:, :] = 0
    big[:, :1] = big[:, -1:] = 0
    b = bounds(big > 0)
    centre = (b.x0 + b.width // 2, b.y0 + b.height // 2)
    cloned = cv2.seamlessClone(np.ascontiguousarray(src), np.ascontiguousarray(dst), big, centre, cv2.NORMAL_CLONE)
    return paste(photo, cloned[m:-m, m:-m], mask)
