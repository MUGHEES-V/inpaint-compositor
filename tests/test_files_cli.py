import json

import numpy as np
import pytest
from PIL import Image

from inpaintcomp import RemovalError
from inpaintcomp.cli import main
from inpaintcomp.crop import grow
from inpaintcomp.files import PhotoInfo, load_mask, load_photo, save_png

from synthetic import blob, photo, with_object


def write_jpeg_on_its_side(path, upright: np.ndarray, orientation: int):
    """Store `upright` the way a phone does: pixels turned, with an EXIF note that undoes the turn."""
    undo = {6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270, 3: Image.Transpose.ROTATE_180}[orientation]
    stored = Image.fromarray(upright).transpose(undo)
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored.save(path, format="JPEG", quality=95, exif=exif)
    return stored.size


def save_mask(path, mask: np.ndarray):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def test_png_round_trip_keeps_every_pixel(tmp_path):
    rgb = photo(seed=1)
    save_png(tmp_path / "a.png", rgb)
    back, info = load_photo(tmp_path / "a.png")
    assert np.array_equal(back, rgb) and info.orientation == 1 and info.size == info.raw_size == (320, 240)


@pytest.mark.parametrize("orientation", [6, 8, 3])
def test_a_photo_stored_on_its_side_is_turned_upright(tmp_path, orientation):
    upright = photo(320, 240, seed=2, grain=0)
    raw_size = write_jpeg_on_its_side(tmp_path / "p.jpg", upright, orientation)
    rgb, info = load_photo(tmp_path / "p.jpg")
    assert info.orientation == orientation and info.raw_size == raw_size and info.size == (320, 240)
    assert np.abs(rgb.astype(int) - upright.astype(int)).mean() < 2.0      # JPEG, so close and not equal


@pytest.mark.parametrize("orientation", [6, 8])
def test_a_mask_drawn_on_the_raw_pixels_is_turned_with_the_photo(tmp_path, orientation):
    upright = photo(320, 240, seed=3, grain=0)
    mask_upright = blob(320, 240, seed=3)
    write_jpeg_on_its_side(tmp_path / "p.jpg", upright, orientation)
    undo = {6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270}[orientation]
    raw_mask = np.array(Image.fromarray(mask_upright.astype(np.uint8) * 255).transpose(undo)) > 0
    assert raw_mask.shape == (320, 240)
    save_mask(tmp_path / "m.png", raw_mask)
    _, info = load_photo(tmp_path / "p.jpg")
    mask, used = load_mask(tmp_path / "m.png", info)
    assert used == "raw" and np.array_equal(mask, mask_upright)
    with pytest.raises(RemovalError) as e:
        load_mask(tmp_path / "m.png", info, drawn_on="upright")
    assert e.value.code == "mask_size"


def test_an_upright_mask_is_used_as_it_is_and_a_wrong_size_is_refused(tmp_path):
    info = PhotoInfo((320, 240), (240, 320), 6)
    m = blob(320, 240, seed=4)
    save_mask(tmp_path / "m.png", m)
    mask, used = load_mask(tmp_path / "m.png", info)
    assert used == "upright" and np.array_equal(mask, m)
    save_mask(tmp_path / "small.png", m[:100, :100])
    with pytest.raises(RemovalError) as e:
        load_mask(tmp_path / "small.png", info)
    assert e.value.code == "mask_size" and "orientation 6" in str(e.value)


def make_case(tmp_path, seed=5):
    truth = photo(seed=seed)
    mask = blob(320, 240, seed=seed)
    before = with_object(truth, mask)
    save_png(tmp_path / "photo.png", before)
    save_mask(tmp_path / "mask.png", mask)
    return before, mask


def test_remove_from_the_command_line(tmp_path, capsys):
    before, mask = make_case(tmp_path)
    code = main(["remove", str(tmp_path / "photo.png"), "--mask", str(tmp_path / "mask.png"),
                 "--out", str(tmp_path / "out" / "edited.png"), "--report", str(tmp_path / "out" / "report.json")])
    assert code == 0
    after, _ = load_photo(tmp_path / "out" / "edited.png")
    outside = ~grow(mask, 6)
    assert np.array_equal(after[outside], before[outside]) and not np.array_equal(after, before)
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["pixels_changed_outside_mask"] == 0 and report["engine"] == "telea" and report["mask_read_as"] == "upright"
    assert "pixels changed outside the mask: 0" in capsys.readouterr().out


def test_check_passes_on_an_edit_and_fails_on_a_tampered_one(tmp_path, capsys):
    before, mask = make_case(tmp_path, seed=6)
    out = tmp_path / "edited.png"
    assert main(["remove", str(tmp_path / "photo.png"), "--mask", str(tmp_path / "mask.png"), "--out", str(out)]) == 0
    assert main(["check", str(tmp_path / "photo.png"), str(out), "--mask", str(tmp_path / "mask.png")]) == 0
    assert "outside the mask: 0" in capsys.readouterr().out
    after, _ = load_photo(out)
    after[0, 0] = (after[0, 0].astype(int) + 1) % 256
    save_png(tmp_path / "tampered.png", after)
    assert main(["check", str(tmp_path / "photo.png"), str(tmp_path / "tampered.png"), "--mask", str(tmp_path / "mask.png")]) == 1
    assert "outside the mask: 1" in capsys.readouterr().out
    # a change right next to the hole is caught too: the check uses the mask the edit used, grown by the same amount
    after, _ = load_photo(out)
    y, x = np.argwhere(grow(mask, 8) & ~grow(mask, 6))[0]
    after[y, x] = (after[y, x].astype(int) + 1) % 256
    save_png(tmp_path / "near.png", after)
    assert main(["check", str(tmp_path / "photo.png"), str(tmp_path / "near.png"), "--mask", str(tmp_path / "mask.png")]) == 1


def test_exit_codes(tmp_path, capsys):
    before, mask = make_case(tmp_path, seed=7)
    photo_path, mask_path = str(tmp_path / "photo.png"), str(tmp_path / "mask.png")
    save_mask(tmp_path / "empty.png", np.zeros_like(mask))
    assert main(["remove", photo_path, "--mask", str(tmp_path / "empty.png"), "--out", str(tmp_path / "o.png")]) == 1
    assert "refused (empty_mask)" in capsys.readouterr().err
    assert main(["remove", str(tmp_path / "missing.png"), "--mask", mask_path, "--out", str(tmp_path / "o.png")]) == 2
    assert main(["remove", photo_path, "--mask", mask_path, "--out", str(tmp_path / "o.png"), "--engine", "lama"]) == 2
    assert main(["remove", photo_path]) == 2
    assert main(["remove", photo_path, "--mask", mask_path, "--out", str(tmp_path / "o.png"), "--blend", "mixed"]) == 2
    assert not (tmp_path / "o.png").exists()
