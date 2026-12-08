"""Colour: CIELAB conversion, matching a fill to its surroundings, and the colour step across the seam.

The conversion is written out in numpy on floats. OpenCV's 8-bit LAB rounds to whole levels, which is too
coarse for matching the spread of fine grain.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .crop import grow, shrink_mask

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_M_INV = np.linalg.inv(_M)
_WHITE = np.array([0.95047, 1.0, 1.08883])  # D65
_E = 216 / 24389
_K = 24389 / 27


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB, 8-bit or float 0..255, to CIELAB (D65). Shape (..., 3) in and out, float64."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > _E, np.cbrt(xyz), (_K * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB back to sRGB as float 0..255, clipped to the range but not rounded."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > _E, f ** 3, (116 * f - 16) / _K) * _WHITE
    lin = np.clip(xyz @ _M_INV.T, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(c * 255.0, 0.0, 255.0)


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Colour difference, CIE76: the straight-line distance in CIELAB. About 2 is the smallest step most people see."""
    return np.sqrt(((np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64)) ** 2).sum(axis=-1))


def ring(mask: np.ndarray, gap: int, width: int) -> np.ndarray:
    """A band of pixels just outside the mask: from `gap` pixels out to `gap + width` pixels out."""
    return grow(mask, gap + width) & ~grow(mask, gap)


@dataclass
class Stats:
    mean: np.ndarray
    spread: np.ndarray
    pixels: int

    def to_dict(self) -> dict:
        return {"mean_lab": [round(float(v), 3) for v in self.mean],
                "spread_lab": [round(float(v), 3) for v in self.spread], "pixels": self.pixels}


def stats(lab: np.ndarray, where: np.ndarray) -> Stats:
    values = lab[where]
    if len(values) == 0:
        return Stats(np.zeros(3), np.zeros(3), 0)
    return Stats(values.mean(axis=0), values.std(axis=0), int(len(values)))


# How far the spread may be stretched or squeezed. A flat fill next to a busy ring would otherwise have its
# rounding noise blown up into grain that was never there.
SPREAD_RANGE = (0.5, 2.0)


def transfer(lab: np.ndarray, source: Stats, target: Stats) -> np.ndarray:
    """Move `lab` so that pixels with the source mean and spread get the target mean and spread."""
    gain = np.ones(3)
    ok = source.spread > 1e-6
    gain[ok] = np.clip(target.spread[ok] / source.spread[ok], *SPREAD_RANGE)
    return (lab - source.mean) * gain + target.mean


def match(fill_rgb: np.ndarray, original_rgb: np.ndarray, mask: np.ndarray, ring_mask: np.ndarray,
          how: str = "ring-to-ring") -> tuple[np.ndarray, dict]:
    """Colour-match the model's picture to the photo. Returns the matched picture (float RGB) and what was measured.

    ring-to-ring   the mean and spread of the ring in the model's picture are matched to the same ring in the
                   photo, and that correction is applied to the fill. It measures what the model did to pixels
                   whose true colour is known. It does nothing for a model that returns the surroundings untouched.
    fill-to-ring   the mean and spread of the filled pixels are matched to those of the ring in the photo.
                   Works with any model, and brings more grain back. It assumes the hole should look like its
                   surroundings, which is wrong when the hole spans a wall and a table.
    none           no change.
    """
    if how not in ("fill-to-ring", "ring-to-ring", "none"):
        raise ValueError(f"unknown colour match: {how}")
    fill_lab = srgb_to_lab(fill_rgb)
    target = stats(srgb_to_lab(original_rgb), ring_mask)
    source = stats(fill_lab, mask if how == "fill-to-ring" else ring_mask)
    info = {"how": how, "target": target.to_dict(), "source": source.to_dict()}
    if how == "none" or target.pixels == 0 or source.pixels == 0:
        info["applied"] = False
        return np.asarray(fill_rgb, dtype=np.float64), info
    info["applied"] = True
    return lab_to_srgb(transfer(fill_lab, source, target)), info


def seam(rgb: np.ndarray, mask: np.ndarray, band: int = 3, window: int = 7) -> dict:
    """The colour step across the edge of the mask.

    For every mask pixel on the edge, the average colour of the nearby pixels in a thin band inside the mask is
    compared with the average of the nearby pixels in a thin band outside it. The result is the mean and the
    95th percentile of that difference (CIE76) along the edge. An edit that shows as a patch has a step all the
    way round; a clean one has a step only where the picture itself has an edge.
    """
    inside = mask & ~shrink_mask(mask, band)
    outside = grow(mask, band) & ~mask
    edge = mask & ~shrink_mask(mask, 1)
    if not inside.any() or not outside.any() or not edge.any():
        return {"mean": 0.0, "p95": 0.0, "pixels": 0}
    lab = srgb_to_lab(rgb)
    k = (window, window)

    def local_mean(where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = where.astype(np.float64)
        weight = cv2.boxFilter(w, -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
        total = cv2.boxFilter(lab * w[..., None], -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
        return total / np.maximum(weight, 1e-9)[..., None], weight

    mean_in, w_in = local_mean(inside)
    mean_out, w_out = local_mean(outside)
    usable = edge & (w_in > 0) & (w_out > 0)
    if not usable.any():
        return {"mean": 0.0, "p95": 0.0, "pixels": 0}
    d = delta_e(mean_in[usable], mean_out[usable])
    return {"mean": round(float(d.mean()), 3), "p95": round(float(np.percentile(d, 95)), 3), "pixels": int(usable.sum())}
