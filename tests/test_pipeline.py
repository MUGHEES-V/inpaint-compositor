import itertools

import cv2
import numpy as np
import pytest

from inpaintcomp import RemovalError, Settings, remove
from inpaintcomp.baseline import remove_whole_photo
from inpaintcomp.blend import feather, paste, seamless
from inpaintcomp.colour import seam
from inpaintcomp.crop import grow
from inpaintcomp.inpainters import Telea, build

from synthetic import Oracle, blob, photo, with_object

COMBOS = list(itertools.product(["fill-to-ring", "ring-to-ring", "none"], ["seamless", "paste"]))


def case(seed, where="middle", width=320, height=240):
    truth = photo(width, height, seed)
    mask = blob(width, height, seed, where)
    return truth, mask, with_object(truth, mask)


# ---------- the promise: nothing outside the mask changes ----------

@pytest.mark.parametrize("match,blend", COMBOS)
@pytest.mark.parametrize("seed,where", [(0, "middle"), (1, "border"), (2, "tiny"), (3, "middle"), (4, "border")])
def test_pixels_outside_the_grown_mask_are_identical(match, blend, seed, where):
    truth, mask, before = case(seed, where)
    settings = Settings(match=match, blend=blend)
    after, report = remove(before, mask, Oracle(truth, gain=1.08, offset=6, flatten=0.3, blur=1.2), settings)
    outside = ~grow(mask, settings.grow_px)
    assert np.array_equal(after[outside], before[outside])
    assert report.pixels_changed_outside_mask == 0
    assert after.tobytes() != before.tobytes()                 # and the hole did change
    assert after.dtype == np.uint8 and after.shape == before.shape


def test_the_input_arrays_are_not_modified():
    truth, mask, before = case(5)
    photo_copy, mask_copy = before.copy(), mask.copy()
    remove(before, mask, Telea())
    assert np.array_equal(before, photo_copy) and np.array_equal(mask, mask_copy)


def test_a_blend_that_misbehaves_still_cannot_touch_pixels_outside_the_mask(monkeypatch):
    """The promise is kept by the last step of the pipeline, not by trusting the blend."""
    import inpaintcomp.pipeline as pipeline
    truth, mask, before = case(17)
    monkeypatch.setattr(pipeline.blending, "seamless", lambda photo, fill, hole: 255 - photo)
    monkeypatch.setattr(pipeline.blending, "paste", lambda photo, fill, hole: 255 - photo)
    for blend in ("seamless", "paste"):
        after, report = remove(before, mask, Oracle(truth), Settings(blend=blend))
        outside = ~grow(mask, Settings().grow_px)
        assert np.array_equal(after[outside], before[outside])
        assert report.pixels_changed_outside_mask == 0


def test_the_old_way_does_change_pixels_outside_the_mask():
    truth, mask, before = case(6)
    after = remove_whole_photo(before, mask, Oracle(truth, gain=1.08, offset=6))
    assert not np.array_equal(after[~mask], before[~mask])


# ---------- what the model is given ----------

@pytest.mark.parametrize("seed", range(6))
def test_the_model_gets_multiples_of_16_within_the_limit(seed):
    rng = np.random.default_rng(seed)
    w, h = int(rng.integers(300, 700)), int(rng.integers(300, 700))
    truth, mask, before = case(seed, "border" if seed % 2 else "middle", w, h)
    model = Oracle(truth)
    limit = 40_000
    _, report = remove(before, mask, model, Settings(limit_px=limit))
    (shape, hole_pixels), = model.calls
    assert shape[0] % 16 == 0 and shape[1] % 16 == 0
    assert shape[0] * shape[1] <= limit
    assert hole_pixels > 0
    assert report.model_input_size == [shape[1], shape[0]]


def test_a_small_hole_in_a_large_photo_goes_at_full_resolution():
    truth = photo(1600, 1200, seed=7)
    mask = np.zeros((1200, 1600), dtype=bool)
    cv2.circle(mask.view(np.uint8), (800, 600), 40, 1, -1)
    model = Oracle(truth)
    _, report = remove(with_object(truth, mask), mask, model, Settings(limit_px=1_000_000))
    assert not report.shrunk and report.scale == 1.0 and report.snapped
    assert report.crop_megapixels < 0.2                         # a crop, not the 1.9 MP photo
    assert model.calls[0][0][0] * model.calls[0][0][1] == report.model_input_size[0] * report.model_input_size[1]


def test_only_the_crop_is_shrunk_when_it_is_over_the_limit():
    truth = photo(1200, 900, seed=8)
    mask = np.zeros((900, 1200), dtype=bool)
    cv2.circle(mask.view(np.uint8), (600, 450), 200, 1, -1)
    model = Oracle(truth)
    after, report = remove(with_object(truth, mask), mask, model, Settings(limit_px=100_000))
    assert report.shrunk and report.scale < 1.0
    assert report.model_input_size[0] * report.model_input_size[1] <= 100_000
    assert after.shape == truth.shape


def test_a_photo_whose_sides_are_not_multiples_is_padded_for_the_model():
    truth, mask, before = case(9, "middle", 250, 100)
    mask[:] = False
    mask[20:80, 10:240] = True
    before = with_object(truth, mask)
    model = Oracle(truth)
    after, report = remove(before, mask, model, Settings())
    assert not report.snapped and report.padded != [0, 0]
    assert model.calls[0][0][0] % 16 == 0 and model.calls[0][0][1] % 16 == 0
    assert np.array_equal(after[~grow(mask, 6)], before[~grow(mask, 6)])


# ---------- refusals ----------

def test_requests_that_are_refused():
    truth, mask, before = case(10)
    with pytest.raises(RemovalError) as e:
        remove(before, np.zeros_like(mask), Telea())
    assert e.value.code == "empty_mask"
    with pytest.raises(RemovalError) as e:
        remove(before, np.ones_like(mask), Telea())
    assert e.value.code == "mask_covers_photo"
    with pytest.raises(RemovalError) as e:
        remove(before, mask.T.copy(), Telea())
    assert e.value.code == "mask_size" and "EXIF" in str(e.value)
    with pytest.raises(RemovalError) as e:
        remove(before.astype(np.float32), mask, Telea())
    assert e.value.code == "bad_photo"
    with pytest.raises(RemovalError) as e:
        remove(before, mask.astype(np.uint8), Telea())
    assert e.value.code == "bad_mask"
    with pytest.raises(RemovalError) as e:
        remove(before, mask, Telea(), Settings(blend="mixed"))
    assert e.value.code == "bad_setting"


def test_a_model_that_returns_the_wrong_shape_is_reported():
    truth, mask, before = case(11)
    with pytest.raises(RemovalError) as e:
        remove(before, mask, lambda rgb, m: rgb[:-8])
    assert e.value.code == "bad_model_output"
    with pytest.raises(RemovalError) as e:
        remove(before, mask, lambda rgb, m: rgb.astype(np.float32))
    assert e.value.code == "bad_model_output"


# ---------- blending ----------

def test_seamless_with_the_photo_as_fill_gives_the_photo_back():
    truth, mask, _ = case(12)
    out = seamless(truth, truth.copy(), mask)
    assert np.abs(out.astype(int) - truth.astype(int)).max() <= 1


@pytest.mark.parametrize("where", ["middle", "border"])
def test_seamless_removes_a_brightness_offset_that_paste_keeps(where):
    truth, mask, _ = case(13, where)
    fill = np.clip(truth.astype(int) + 25, 0, 255).astype(np.uint8)
    pasted = paste(truth, fill, mask)
    cloned = seamless(truth, fill, mask)
    err = lambda img: np.abs(img.astype(float) - truth)[mask].mean()
    assert err(pasted) > 20
    if where == "middle":
        assert err(cloned) < 3
    else:
        # where the hole touches the edge of the photo there is nothing to blend to on that side
        assert err(cloned) < 0.6 * err(pasted)
    assert np.array_equal(cloned[~mask], truth[~mask])


def test_the_fill_reaches_the_edge_of_the_mask():
    """OpenCV's solver leaves the outer pixels of its mask to the photo. The blend must not."""
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, size=(200, 240, 3), dtype=np.uint8)
    flat = np.full_like(noisy, 128)
    mask = np.zeros((200, 240), dtype=bool)
    mask[60:140, 70:170] = True
    out = seamless(noisy, flat, mask)
    rim = mask & ~grow_inwards(mask, 3)
    assert out[rim].std() < 0.5 * noisy[rim].std()          # the rim is the flat fill, not the noisy photo
    assert np.array_equal(out[~mask], noisy[~mask])


def test_no_rim_of_the_object_is_left_when_the_mask_is_not_grown():
    truth, mask, before = case(18)
    after, _ = remove(before, mask, Oracle(truth), Settings(grow_px=0))
    rim = mask & ~grow_inwards(mask, 3)
    red = lambda img: (img[rim].astype(int)[:, 0] - img[rim].astype(int)[:, 1]).mean()
    assert red(before) > 100                                  # the object is red
    assert abs(red(after) - red(truth)) < 10                  # and none of it is left at the edge
    assert np.abs(after.astype(float) - truth)[rim].mean() < 8


def grow_inwards(mask, px):
    from inpaintcomp.crop import shrink_mask
    return shrink_mask(mask, px)


def test_feather_spills_outside_the_mask_and_paste_does_not():
    truth, mask, _ = case(14)
    fill = np.clip(truth.astype(int) + 25, 0, 255).astype(np.uint8)
    assert np.array_equal(paste(truth, fill, mask)[~mask], truth[~mask])
    assert not np.array_equal(feather(truth, fill, mask)[~mask], truth[~mask])


def test_normal_mode_is_the_only_mode_in_the_code():
    import inspect
    import inpaintcomp.blend as b
    source = inspect.getsource(b.seamless)
    assert "NORMAL_CLONE" in source and "MIXED_CLONE" not in source


# ---------- the point of it: the edit does not show as a patch ----------

@pytest.mark.parametrize("seed", range(5))
def test_matching_and_blending_beat_a_plain_paste_and_the_old_way(seed):
    truth, mask, before = case(seed, "middle", 640, 480)
    damage = dict(gain=1.06, offset=8, flatten=0.35, blur=1.5)
    hole = grow(mask, Settings().grow_px)

    plain, _ = remove(before, mask, Oracle(truth, **damage), Settings(match="none", blend="paste"))
    matched, _ = remove(before, mask, Oracle(truth, **damage), Settings(match="fill-to-ring", blend="paste"))
    full, report = remove(before, mask, Oracle(truth, **damage), Settings())
    blended, _ = remove(before, mask, Oracle(truth, **damage), Settings(match="none", blend="seamless"))
    old = remove_whole_photo(before, mask, Oracle(truth, **damage), limit_px=640 * 480 // 4)

    step = lambda img: seam(img, hole)["mean"]
    err = lambda img: np.abs(img.astype(float) - truth)[hole].mean()
    assert step(matched) < step(plain)                  # colour matching alone narrows the step
    assert step(blended) < 0.6 * step(plain)            # and so does blending alone
    assert step(full) < step(matched)                   # blending narrows it further
    assert step(full) < 0.5 * step(plain)
    assert err(full) < err(plain)                       # and the fill is closer to the truth, not only smoother at the edge
    assert err(full) < err(old)
    assert report.seam_result["mean"] == pytest.approx(step(full), abs=1e-6)
    assert report.seam_plain_paste["mean"] == pytest.approx(step(plain), abs=1e-6)


def test_matching_the_spread_brings_the_grain_back():
    truth, mask, before = case(15, "middle", 640, 480)
    hole = grow(mask, Settings().grow_px)
    model = lambda: Oracle(truth, flatten=0.5)
    flat, _ = remove(before, mask, model(), Settings(match="none", blend="paste"))
    matched, _ = remove(before, mask, model(), Settings(match="fill-to-ring", blend="paste"))
    grain = lambda img: cv2.Laplacian(img.astype(np.float64), cv2.CV_64F)[hole].std()
    assert grain(flat) < 0.7 * grain(truth)
    assert abs(grain(matched) - grain(truth)) < abs(grain(flat) - grain(truth))


# ---------- engines ----------

def test_telea_fills_the_hole_and_runs_through_the_pipeline():
    truth, mask, before = case(16)
    after, report = remove(before, mask, build("telea"))
    hole = grow(mask, 6)
    assert np.abs(after.astype(float) - truth)[hole].mean() < np.abs(before.astype(float) - truth)[hole].mean()
    assert report.blend == "seamless" and report.colour["how"] == "ring-to-ring"


def test_unknown_engine_and_lama_without_weights_are_refused():
    with pytest.raises(ValueError):
        build("diffusion")
    with pytest.raises(ValueError):
        build("lama")
