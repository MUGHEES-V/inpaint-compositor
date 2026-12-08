"""Models that fill a hole. The pipeline takes any function (RGB uint8 picture, boolean mask) -> RGB uint8 picture.

telea   OpenCV's Telea inpainting. No weights, no network, always available. It smears the surroundings into
        the hole, which is fine for small marks on plain surfaces and poor for anything else.
lama    LaMa (Suvorov et al. 2021), a public inpainting network. Needs torch and a weights file.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class Telea:
    name = "telea"

    def __init__(self, radius: float = 5.0):
        self.radius = radius

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(rgb, mask.astype(np.uint8) * 255, self.radius, cv2.INPAINT_TELEA)


class Lama:
    """The TorchScript export of big-lama. `weights` is the path of the `big-lama.pt` file."""
    name = "lama"

    def __init__(self, weights: str | Path, threads: int | None = None):
        import torch  # imported here so that the package works without torch
        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(f"LaMa weights not found: {path}")
        self.model = torch.jit.load(str(path), map_location="cpu")
        self.model.eval()

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = mask.shape
        bottom, right = (-h) % 8, (-w) % 8
        img = np.pad(rgb, ((0, bottom), (0, right), (0, 0)), mode="reflect") if bottom or right else rgb
        m = np.pad(mask, ((0, bottom), (0, right)), mode="reflect") if bottom or right else mask
        image = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        hole = torch.from_numpy(np.ascontiguousarray(m)).float().unsqueeze(0).unsqueeze(0)
        with torch.inference_mode():
            out = self.model(image, hole)
        out = out[0].permute(1, 2, 0).clamp(0.0, 1.0).mul(255.0).round().byte().numpy()
        return np.ascontiguousarray(out[:h, :w])


def build(name: str, weights: str | Path | None = None, threads: int | None = None):
    if name == "telea":
        return Telea()
    if name == "lama":
        if weights is None:
            raise ValueError("the lama engine needs --weights with the path of big-lama.pt")
        return Lama(weights, threads)
    raise ValueError(f"unknown engine: {name}")
