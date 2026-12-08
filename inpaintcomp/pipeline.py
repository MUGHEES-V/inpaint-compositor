"""One removal, from the photo and the brush mask to the edited photo and a report.

    grow the mask a little -> cut a crop around it at full resolution -> the model fills the hole
    -> colour-correct the fill from a ring outside the mask -> Poisson blend -> put the masked pixels back

Every pixel outside the grown mask comes back exactly as it went in. That is true by construction (the last
step copies masked pixels only) and it is checked on every call and written into the report.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import cv2
import numpy as np

from . import blend as blending
from .colour import match, ring, seam, to_uint8
from .crop import Box, crop_box, grow, pad_to_multiple, size_within_limit

Inpainter = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""(RGB uint8 picture, boolean mask of the hole) -> RGB uint8 picture of the same size with the hole filled."""


class RemovalError(ValueError):
    """A request that cannot be carried out. `code` is stable; the message is for people."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Settings:
    grow_px: int = 6             # the brush mask is made this much larger all round
    pad_px: int | None = None    # surroundings sent with the hole; None means half the hole's longer side, at least 64
    multiple: int = 16           # the model wants sides that are multiples of this
    limit_px: int = 4_000_000    # the most pixels the model accepts
    ring_gap: int = 2            # the colour ring starts this far outside the mask
    ring_width: int = 24         # and is this wide
    match: str = "ring-to-ring"  # "ring-to-ring", "fill-to-ring" or "none"
    blend: str = "seamless"      # "seamless" or "paste"

    def check(self) -> None:
        if self.match not in ("fill-to-ring", "ring-to-ring", "none"):
            raise RemovalError("bad_setting", f"unknown colour match: {self.match}")
        if self.blend not in ("seamless", "paste"):
            raise RemovalError("bad_setting", f"unknown blend: {self.blend}")
        if self.multiple < 1 or self.limit_px < self.multiple * self.multiple:
            raise RemovalError("bad_setting", "the pixel limit is smaller than one block")
        if min(self.grow_px, self.ring_gap) < 0 or self.ring_width < 1:
            raise RemovalError("bad_setting", "sizes cannot be negative and the ring needs a width")


@dataclass
class Report:
    photo_size: list[int]                 # width, height
    mask_pixels: int                      # the brush mask as given
    grown_mask_pixels: int                # the mask that was filled
    crop: list[int]                       # x0, y0, x1, y1 in the photo
    crop_megapixels: float
    model_input_size: list[int]           # width, height the model was given
    snapped: bool                         # the crop itself has sides that are multiples
    padded: list[int]                     # mirrored padding added for the model: right, bottom
    shrunk: bool                          # the crop was over the limit and was scaled down for the model
    scale: float                          # model pixels per photo pixel along one side
    colour: dict = field(default_factory=dict)
    blend: str = ""
    seam_plain_paste: dict = field(default_factory=dict)   # the colour step if the model's fill were pasted as it came
    seam_result: dict = field(default_factory=dict)        # the colour step in the result
    pixels_changed_outside_mask: int = 0
    seconds_model: float = 0.0
    seconds_total: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def check_inputs(photo: np.ndarray, mask: np.ndarray) -> None:
    if photo.ndim != 3 or photo.shape[2] != 3 or photo.dtype != np.uint8:
        raise RemovalError("bad_photo", "the photo must be an 8-bit RGB array of shape (height, width, 3)")
    if mask.ndim != 2 or mask.dtype != bool:
        raise RemovalError("bad_mask", "the mask must be a boolean array of shape (height, width)")
    if mask.shape != photo.shape[:2]:
        raise RemovalError(
            "mask_size",
            f"the mask is {mask.shape[1]} x {mask.shape[0]} and the photo is {photo.shape[1]} x {photo.shape[0]}. "
            "If the two are each other's width and height swapped, the photo was turned upright from its EXIF "
            "orientation and the mask was drawn on the raw pixels.")
    if not mask.any():
        raise RemovalError("empty_mask", "the mask is empty: nothing was brushed")


def _resize(image: np.ndarray, size: tuple[int, int], down: bool) -> np.ndarray:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if down else cv2.INTER_CUBIC)


def run_model(inpainter: Inpainter, crop: np.ndarray, hole: np.ndarray, settings: Settings) -> tuple[np.ndarray, dict, float]:
    """Give the crop to the model in a shape it accepts and bring the answer back to the crop's own size."""
    h, w = hole.shape
    padded_img, padded_mask, (right, bottom) = pad_to_multiple(crop, hole, settings.multiple)
    ph, pw = padded_mask.shape
    mw, mh = size_within_limit(pw, ph, settings.limit_px, settings.multiple)
    shrunk = (mw, mh) != (pw, ph)
    if shrunk:
        model_img = _resize(padded_img, (mw, mh), down=True)
        model_mask = _resize(padded_mask.astype(np.uint8) * 255, (mw, mh), down=True) > 0
    else:
        model_img, model_mask = padded_img, padded_mask
    t0 = time.perf_counter()
    out = inpainter(np.ascontiguousarray(model_img), np.ascontiguousarray(model_mask))
    seconds = time.perf_counter() - t0
    if not isinstance(out, np.ndarray) or out.shape != model_img.shape or out.dtype != np.uint8:
        got = getattr(out, "shape", type(out).__name__)
        raise RemovalError("bad_model_output", f"the model was given {model_img.shape} uint8 and returned {got}")
    if shrunk:
        out = _resize(out, (pw, ph), down=False)
    out = out[:h, :w]
    info = {"model_input_size": [mw, mh], "padded": [right, bottom], "shrunk": shrunk, "scale": round(mw / pw, 4)}
    return out, info, seconds


def plan(mask: np.ndarray, settings: Settings) -> tuple[np.ndarray, Box]:
    """The grown mask that will be filled, and the box of the photo that the model will be shown."""
    hole_full = grow(mask, settings.grow_px)
    if hole_full.all():
        raise RemovalError("mask_covers_photo", "the mask covers the whole photo, so there is nothing to match it to")
    ys, xs = np.nonzero(hole_full)
    longer = max(int(xs.max() - xs.min()), int(ys.max() - ys.min())) + 1
    pad = settings.pad_px if settings.pad_px is not None else max(64, longer // 2)
    pad = max(pad, settings.ring_gap + settings.ring_width + 1)
    return hole_full, crop_box(hole_full, pad, settings.multiple)


def remove(photo: np.ndarray, mask: np.ndarray, inpainter: Inpainter, settings: Settings | None = None) -> tuple[np.ndarray, Report]:
    """Fill the masked area of `photo`. Returns the edited photo and the report."""
    settings = settings or Settings()
    settings.check()
    check_inputs(photo, mask)
    t_start = time.perf_counter()
    height, width = mask.shape
    hole_full, box = plan(mask, settings)

    crop = np.ascontiguousarray(box.cut(photo))
    hole = np.ascontiguousarray(box.cut(hole_full))
    fill, model_info, seconds_model = run_model(inpainter, crop, hole, settings)

    ring_mask = ring(hole, settings.ring_gap, settings.ring_width)
    matched, colour_info = match(fill, crop, hole, ring_mask, settings.match)
    matched8 = to_uint8(matched)
    if settings.blend == "seamless":
        blended = blending.seamless(crop, matched8, hole)
    else:
        blended = blending.paste(crop, matched8, hole)

    result = photo.copy()
    box.cut(result)[hole] = blended[hole]

    changed_outside = int(np.count_nonzero((result != photo).any(axis=2) & ~hole_full))
    report = Report(
        photo_size=[width, height],
        mask_pixels=int(mask.sum()),
        grown_mask_pixels=int(hole_full.sum()),
        crop=box.to_list(),
        crop_megapixels=round(box.pixels / 1e6, 3),
        model_input_size=model_info["model_input_size"],
        snapped=box.width % settings.multiple == 0 and box.height % settings.multiple == 0,
        padded=model_info["padded"],
        shrunk=model_info["shrunk"],
        scale=model_info["scale"],
        colour=colour_info,
        blend=settings.blend,
        seam_plain_paste=seam(blending.paste(crop, fill, hole), hole),
        seam_result=seam(box.cut(result), hole),
        pixels_changed_outside_mask=changed_outside,
        seconds_model=round(seconds_model, 3),
        seconds_total=round(time.perf_counter() - t_start, 3),
    )
    if changed_outside:
        raise AssertionError(f"{changed_outside} pixels outside the mask changed; this is a bug")
    return result, report
