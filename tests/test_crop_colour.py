import numpy as np
import pytest

from inpaintcomp.colour import delta_e, lab_to_srgb, match, ring, seam, srgb_to_lab, stats, to_uint8, transfer
from inpaintcomp.crop import Box, bounds, crop_box, grow, pad_to_multiple, size_within_limit

from synthetic import blob, photo


def rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


# ---------- crop ----------

def test_the_box_holds_the_mask_with_its_padding():
    m = rect(600, 800, 200, 260, 300, 390)
    b = crop_box(m, pad=40)
    assert b.x0 <= 300 - 40 and b.x1 >= 390 + 40 and b.y0 <= 200 - 40 and b.y1 >= 260 + 40


@pytest.mark.parametrize("seed", range(12))
def test_the_box_is_inside_the_photo_and_snapped_to_16(seed):
    rng = np.random.default_rng(seed)
    h, w = int(rng.integers(200, 900)), int(rng.integers(200, 900))
    m = blob(w, h, seed, where="border" if seed % 3 == 0 else "middle")
    b = crop_box(m, pad=int(rng.integers(0, 120)))
    assert 0 <= b.x0 < b.x1 <= w and 0 <= b.y0 < b.y1 <= h
    assert b.width % 16 == 0 and b.height % 16 == 0
    assert b.cut(m).sum() == m.sum()


def test_a_photo_too_small_to_snap_is_padded_for_the_model_instead():
    m = rect(100, 250, 10, 90, 5, 245)          # nearly the whole of a photo whose sides are not multiples of 16
    b = crop_box(m, pad=30)
    assert (b.width, b.height) == (250, 100)     # cannot be snapped inside the photo
    img = np.zeros((100, 250, 3), dtype=np.uint8)
    img2, m2, (right, bottom) = pad_to_multiple(b.cut(img), b.cut(m), 16)
    assert m2.shape == (112, 256) and img2.shape == (112, 256, 3) and (right, bottom) == (6, 12)
    assert np.array_equal(m2[:100, :250], m)


def test_only_a_crop_over_the_limit_is_shrunk():
    assert size_within_limit(1600, 1200, 4_000_000) == (1600, 1200)
    w, h = size_within_limit(4000, 3008, 4_000_000)
    assert w % 16 == 0 and h % 16 == 0 and w * h <= 4_000_000
    assert abs(w / h - 4000 / 3008) < 0.02
    assert w * h > 0.95 * 4_000_000              # it is shrunk no further than it has to be


def test_grow_makes_the_mask_larger_all_round():
    m = rect(100, 100, 40, 60, 40, 60)
    g = grow(m, 5)
    assert bounds(g) == Box(35, 35, 65, 65)
    assert np.array_equal(grow(m, 0), m)


def test_an_empty_mask_has_no_bounds():
    with pytest.raises(ValueError):
        bounds(np.zeros((10, 10), dtype=bool))


# ---------- colour ----------

def test_lab_of_known_colours():
    assert np.allclose(srgb_to_lab(np.array([255, 255, 255])), [100, 0, 0], atol=0.01)
    assert np.allclose(srgb_to_lab(np.array([0, 0, 0])), [0, 0, 0], atol=0.01)
    assert np.allclose(srgb_to_lab(np.array([255, 0, 0])), [53.24, 80.09, 67.20], atol=0.05)
    assert np.allclose(srgb_to_lab(np.array([119, 119, 119]))[1:], [0, 0], atol=0.01)


def test_lab_round_trip_is_exact_to_rounding():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, size=(5000, 3), dtype=np.uint8)
    assert np.array_equal(to_uint8(lab_to_srgb(srgb_to_lab(rgb))), rgb)


def test_delta_e_is_the_distance_in_lab():
    assert delta_e(np.array([50.0, 0, 0]), np.array([50.0, 3, 4])) == pytest.approx(5.0)
    assert delta_e(np.array([[50.0, 0, 0]]), np.array([[50.0, 0, 0]]))[0] == 0


def test_the_ring_lies_just_outside_the_mask():
    m = rect(200, 200, 80, 120, 80, 120)
    r = ring(m, gap=2, width=10)
    assert not (r & m).any()
    assert not (r & grow(m, 2)).any()
    assert r.any() and (r & ~grow(m, 12)).sum() == 0


def test_transfer_gives_the_target_mean_and_spread():
    rng = np.random.default_rng(2)
    lab = rng.normal([60, 5, -3], [4, 2, 1], size=(4000, 3))
    where = np.ones(4000, dtype=bool)
    source = stats(lab, where)
    target = stats(rng.normal([52, 1, 6], [6, 3, 1.5], size=(4000, 3)), where)
    after = stats(transfer(lab, source, target), where)
    assert np.allclose(after.mean, target.mean, atol=1e-9)
    assert np.allclose(after.spread, target.spread, atol=1e-9)


def test_the_spread_is_not_stretched_beyond_its_limit():
    lab = np.zeros((100, 3))
    lab[:, 0] = np.linspace(49.9, 50.1, 100)     # an almost flat fill
    where = np.ones(100, dtype=bool)
    source = stats(lab, where)
    target = stats(np.random.default_rng(0).normal(50, 10, size=(100, 3)), where)
    out = transfer(lab, source, target)
    assert out[:, 0].std() <= 2.0 * lab[:, 0].std() + 1e-9


def test_fill_to_ring_brings_a_lighter_flatter_fill_back():
    truth = photo(seed=3)
    m = blob(320, 240, seed=3)
    r = ring(m, 2, 24)
    damaged = np.clip(128 + (truth.astype(float) - 128) * 0.6 + 18, 0, 255).astype(np.uint8)
    matched, info = match(damaged, truth, m, r, "fill-to-ring")
    assert info["applied"]
    err_before = np.abs(damaged.astype(float) - truth)[m].mean()
    err_after = np.abs(matched - truth)[m].mean()
    assert err_after < 0.5 * err_before


def test_ring_to_ring_does_nothing_when_the_model_left_the_surroundings_alone():
    truth = photo(seed=4)
    m = blob(320, 240, seed=4)
    fill = truth.copy()
    fill[m] = 90
    matched, _ = match(fill, truth, m, ring(m, 2, 24), "ring-to-ring")
    assert np.array_equal(to_uint8(matched), fill)


def test_match_none_changes_nothing_and_unknown_is_refused():
    truth = photo(seed=5)
    m = blob(320, 240, seed=5)
    out, info = match(truth, truth, m, ring(m, 2, 24), "none")
    assert not info["applied"] and np.array_equal(to_uint8(out), truth)
    with pytest.raises(ValueError):
        match(truth, truth, m, ring(m, 2, 24), "histogram")


def test_the_seam_measure_sees_a_patch_and_not_a_clean_fill():
    truth = photo(seed=6)
    m = blob(320, 240, seed=6)
    clean = seam(truth, m)
    patched = truth.copy()
    patched[m] = np.clip(patched[m].astype(int) + 20, 0, 255)
    patch = seam(patched, m)
    assert clean["pixels"] > 0 and patch["pixels"] == clean["pixels"]
    assert patch["mean"] > clean["mean"] + 4
    assert patch["p95"] >= patch["mean"]


def test_the_seam_of_a_mask_with_no_edge_is_zero():
    truth = photo(seed=7)
    assert seam(truth, np.zeros(truth.shape[:2], dtype=bool))["pixels"] == 0
    assert seam(truth, np.ones(truth.shape[:2], dtype=bool))["pixels"] == 0
