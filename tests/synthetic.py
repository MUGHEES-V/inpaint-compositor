"""Drawn pictures and stand-in models for the tests. Nothing here reads a file or needs a network."""
from __future__ import annotations

import cv2
import numpy as np


def photo(width: int = 320, height: int = 240, seed: int = 0, grain: float = 6.0) -> np.ndarray:
    """A picture with slow colour gradients, a few soft shapes and fine grain, like a wall and a floor."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    base = np.stack([
        110 + 60 * x / width + 20 * np.sin(y / 37.0),
        120 + 50 * y / height + 15 * np.cos(x / 53.0),
        100 + 40 * (x + y) / (width + height),
    ], axis=-1)
    for _ in range(4):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(20, 60)
        bump = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))[..., None]
        base += bump * rng.uniform(-30, 30, size=3)
    base += rng.normal(0, grain, size=base.shape)
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def blob(width: int, height: int, seed: int = 0, where: str = "middle") -> np.ndarray:
    """A brush-like mask: a few overlapping discs. `where` is "middle", "border" or "tiny"."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width), dtype=np.uint8)
    if where == "tiny":
        cv2.circle(canvas, (int(rng.uniform(20, width - 20)), int(rng.uniform(20, height - 20))), 2, 1, -1)
        return canvas.astype(bool)
    if where == "border":
        cx, cy = (0 if rng.random() < 0.5 else width - 1), int(rng.uniform(0, height))
    else:
        cx, cy = int(rng.uniform(0.3, 0.7) * width), int(rng.uniform(0.3, 0.7) * height)
    for _ in range(5):
        r = int(rng.uniform(0.04, 0.09) * min(width, height)) + 2
        cv2.circle(canvas, (int(cx + rng.uniform(-1.5, 1.5) * r), int(cy + rng.uniform(-1.5, 1.5) * r)), r, 1, -1)
    return canvas.astype(bool)


class Oracle:
    """A model that knows the truth and returns it, optionally damaged the way a real model damages a picture.

    gain, offset   a brightness change over the whole picture it returns
    flatten        0..1, how much contrast it loses around its own mean
    blur           Gaussian sigma, the softness
    """

    def __init__(self, truth: np.ndarray, gain: float = 1.0, offset: float = 0.0, flatten: float = 0.0, blur: float = 0.0):
        self.truth = truth
        self.gain, self.offset, self.flatten, self.blur = gain, offset, flatten, blur
        self.calls: list[tuple[tuple[int, ...], int]] = []
        self.box: tuple[int, int] | None = None  # set by the caller when the model is given a crop: x0, y0

    def damage(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb.astype(np.float64)
        if self.blur > 0:
            out = cv2.GaussianBlur(out, (0, 0), self.blur)
        if self.flatten > 0:
            mean = out.mean(axis=(0, 1), keepdims=True)
            out = mean + (out - mean) * (1.0 - self.flatten)
        out = out * self.gain + self.offset
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        self.calls.append((rgb.shape, int(mask.sum())))
        if rgb.shape == self.truth.shape:
            truth = self.truth
        else:
            truth = self._find(rgb, mask)
        return self.damage(truth)

    def _find(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """The part of the truth that this crop shows: found by matching the pixels outside the hole."""
        h, w = mask.shape
        th, tw = self.truth.shape[:2]
        if h > th or w > tw:
            return cv2.resize(self.truth, (w, h), interpolation=cv2.INTER_AREA)
        if (h, w) == (th, tw):
            return self.truth
        known = (~mask).astype(np.float32)
        score = cv2.matchTemplate(self.truth.astype(np.float32), rgb.astype(np.float32), cv2.TM_SQDIFF, mask=np.dstack([known] * 3))
        _, _, (x, y), _ = cv2.minMaxLoc(score)
        return self.truth[y:y + h, x:x + w]


def with_object(truth: np.ndarray, mask: np.ndarray, colour=(200, 40, 40)) -> np.ndarray:
    """The truth with an object painted where the mask is: what the user sees before the removal."""
    out = truth.copy()
    out[mask] = colour
    return out
