# inpaint-compositor

[![tests](https://github.com/MUGHEES-V/inpaint-compositor/actions/workflows/test.yml/badge.svg)](https://github.com/MUGHEES-V/inpaint-compositor/actions/workflows/test.yml)

You brush over an object in a photo and a model fills the hole. This repo is everything around the model: what it is sent, and how its answer is put back so that the edit does not show as a patch. It works with any inpainting model, and it leaves every pixel outside the brushed area exactly as it was.

![A dining table with a vase of flowers outlined in yellow, then the same corner of the room with the vase removed twice: the old way and with this pipeline](media/demo_room-a.jpg)

![A close view of the same place in the photo, the old way and with this pipeline: the old way is blurred and blocky, the pipeline's fill is sharper and the join in the table top carries on through it](media/demo_room-a_detail.jpg)

Both removals above use the same public model (LaMa) with the same pixel limit. The only difference is the compositing. The lower picture is a detail at one screen pixel per photo pixel. Photo: "Interior, Duncan House, Polymath Park, Acme, PA" by w_lemay, CC BY-SA 2.0, cropped and edited by me.

On 180 test cases cut from ten photos of 10 to 24.5 megapixels, with a simulated model whose damage I control:

- the fill is closer to the truth than the old way's in **180 of 180** cases (median colour error 1.28 against 7.87) and sharper in 179 of 180;
- the colour step on the seam is **2.51**, where the untouched photos have 2.57 at the same places and a plain paste has 6.43;
- **no pixel outside the hole changes**, in any case. The old way changed some in all 180 (a median of 10,627 pixels per edit).

This is a public rebuild of a technique I used in client work, where the model was a hosted one. No client code or data is in it. The numbers here were measured in December 2026 on public photos.

## The problem

A hosted inpainting model accepts a few megapixels at most, and a property photo has 12 to 24. The simple way is to shrink the whole photo, send it, enlarge the answer and blend it in with a soft edge. Three things go wrong:

1. The filled area comes back at the shrunken resolution, so it is softer than the photo around it.
2. The model returns its own version of the colours, a little lighter and flatter, so the area shows as a rectangle.
3. The soft edge changes pixels that were never brushed.

## What this does

1. **Grow the brush mask** a little (6 pixels), because a stroke rarely covers the edge of an object.
2. **Cut a crop** around it at full resolution, with surroundings, with sides that are multiples of 16. Only a crop that is still over the model's limit is shrunk, and only the crop.
3. **The model fills the hole.** Any function that takes a picture and a mask and returns a picture.
4. **Correct the colour.** A ring of pixels just outside the hole exists both in the photo and in the model's answer, so it shows what the model did to colours whose true value is known. The mean and the spread of the answer's ring are matched to the photo's ring in CIELAB, and that correction is applied to the fill.
5. **Poisson blend** (OpenCV seamless cloning, normal mode), then copy back only the pixels inside the grown mask. OpenCV shrinks the mask it is given by three pixels, so it is handed a slightly larger one; see the bug below.

Mixed mode is never used for the blend: it keeps the stronger gradient at every pixel, so the edges of the removed object come back through the fill.

Every call returns a report: the crop, the size the model was given, what the colour step measured, the colour step on the seam before and after, and the number of pixels changed outside the mask. That number is zero by construction, and it is counted on every call anyway.

## The comparison

A real model cannot be scored, because nobody knows what was behind the vase. So the benchmark uses photos with nothing removed. A brush-shaped area is marked as the hole, and a simulated model returns the true pixels for it, damaged the way a hosted model damages a picture: lighter, flatter and softer, over the whole picture it returns. I fixed three levels of damage before the first run and did not tune them. Because the truth is known, every way of compositing can be scored against it.

Ten photos of 10 to 24.5 megapixels, six brush masks on each, three levels of damage: 180 cases. The holes run from 7,879 to 201,975 pixels (median 64,740), and the model's limit is 4 megapixels.

Three figures per case, as medians over the cases:

- **Colour step on the seam**: the colour difference (CIE76) between the pixels just inside the edge of the hole and those just outside, averaged along the edge. An edit that shows as a patch has a step all the way round. The last row gives the same measure on the untouched photo, which is what a perfect edit would score.
- **Error inside the hole**: the mean colour difference between the result and the truth.
- **Sharpness kept**: fine detail inside the hole (the spread of the Laplacian) as a share of the truth's.

| Way of compositing | Colour step on the seam | Error inside the hole | Sharpness kept | Cases with pixels changed outside the hole |
|---|--:|--:|--:|--:|
| whole photo, feathered | 2.73 | 7.87 | 0.24 | 180 of 180 |
| crop, pasted | 6.43 | 5.21 | 0.50 | 0 of 180 |
| crop, fill-to-ring, pasted | 5.47 | 3.91 | 0.55 | 0 of 180 |
| crop, ring-to-ring, pasted | 2.74 | 1.28 | 0.47 | 0 of 180 |
| crop, Poisson | 2.83 | 2.26 | 0.35 | 0 of 180 |
| crop, fill-to-ring, Poisson | 3.18 | 2.36 | 0.52 | 0 of 180 |
| **crop, ring-to-ring, Poisson** | 2.51 | 1.28 | 0.47 | 0 of 180 |
| the untouched photo, for reference | 2.57 | 0.00 | 1.00 | |

What the table says:

- **Sending a crop keeps the detail and the untouched pixels.** The old way works at 0.40 to 0.63 of the photo's scale on these photos, the crop at full scale. Sharpness kept goes from 0.24 to 0.47, and no pixel outside the hole changes.
- **Correcting colour from the ring removes most of the error.** With a plain paste the error is 5.21. With the ring correction it is 1.28, and it is lower in 180 of 180 cases. This is the largest gain in the table.
- **Poisson blending closes the seam.** A plain paste has a step of 6.43, and blending alone brings it to 2.83. On top of the ring correction it adds less: the step goes from 2.74 to 2.51 and the error stays at 1.28. The damage in this benchmark is the same everywhere in the picture, so the ring correction removes nearly all of it. The blend is there for what one mean and one spread cannot describe.
- **The old way has a low seam step too** (2.73, and lower than this pipeline's in 106 of 180 cases). A soft edge hides the seam; that is what it is for. It does so by changing pixels outside the hole, in 180 of 180 cases, and the fill behind that edge is the worst in the table.
- **A hard seam counts as detail** in the sharpness figure, so the pasted rows with a large step are flattered by it.

By level of damage:

**Mild** (brightness x1.02 + 2, contrast down 10%, blur sigma 0.6):

| Way of compositing | Colour step on the seam | Error inside the hole | Sharpness kept | Cases with pixels changed outside the hole |
|---|--:|--:|--:|--:|
| whole photo, feathered | 2.37 | 4.47 | 0.33 | 60 of 60 |
| crop, pasted | 4.00 | 2.40 | 0.60 | 0 of 60 |
| crop, fill-to-ring, pasted | 5.56 | 3.47 | 0.79 | 0 of 60 |
| crop, ring-to-ring, pasted | 2.71 | 0.81 | 0.68 | 0 of 60 |
| crop, Poisson | 2.44 | 1.40 | 0.60 | 0 of 60 |
| crop, fill-to-ring, Poisson | 3.44 | 2.13 | 0.77 | 0 of 60 |
| **crop, ring-to-ring, Poisson** | 2.59 | 0.86 | 0.68 | 0 of 60 |
| the untouched photo, for reference | 2.57 | 0.00 | 1.00 | |

**Medium** (brightness x1.04 + 5, contrast down 25%, blur sigma 1.0):

| Way of compositing | Colour step on the seam | Error inside the hole | Sharpness kept | Cases with pixels changed outside the hole |
|---|--:|--:|--:|--:|
| whole photo, feathered | 2.68 | 8.40 | 0.23 | 60 of 60 |
| crop, pasted | 6.35 | 5.56 | 0.40 | 0 of 60 |
| crop, fill-to-ring, pasted | 5.47 | 3.74 | 0.53 | 0 of 60 |
| crop, ring-to-ring, pasted | 2.70 | 1.38 | 0.46 | 0 of 60 |
| crop, Poisson | 2.70 | 3.24 | 0.34 | 0 of 60 |
| crop, fill-to-ring, Poisson | 3.21 | 2.43 | 0.52 | 0 of 60 |
| **crop, ring-to-ring, Poisson** | 2.50 | 1.39 | 0.46 | 0 of 60 |
| the untouched photo, for reference | 2.57 | 0.00 | 1.00 | |

**Strong** (brightness x1.07 + 9, contrast down 40%, blur sigma 1.6):

| Way of compositing | Colour step on the seam | Error inside the hole | Sharpness kept | Cases with pixels changed outside the hole |
|---|--:|--:|--:|--:|
| whole photo, feathered | 3.24 | 12.89 | 0.19 | 60 of 60 |
| crop, pasted | 9.37 | 9.34 | 0.43 | 0 of 60 |
| crop, fill-to-ring, pasted | 5.40 | 4.18 | 0.37 | 0 of 60 |
| crop, ring-to-ring, pasted | 2.74 | 2.14 | 0.31 | 0 of 60 |
| crop, Poisson | 3.08 | 5.03 | 0.23 | 0 of 60 |
| crop, fill-to-ring, Poisson | 2.89 | 2.90 | 0.33 | 0 of 60 |
| **crop, ring-to-ring, Poisson** | 2.38 | 2.06 | 0.31 | 0 of 60 |
| the untouched photo, for reference | 2.57 | 0.00 | 1.00 | |

### The bug the first run hid

The first run of the benchmark gave this pipeline a seam step of 2.58, level with the untouched photo. Then a removal with the Telea engine reported a larger step after blending than before it (1.05 against 0.41), which Poisson blending should not do. The cause is in OpenCV: its seamless cloning shrinks the mask it is given by three pixels before it uses the fill, so the outer three pixels inside my mask still held the photo's own detail. The seam measure was comparing the photo with itself there, and with a tight brush a rim of the object would have stayed in the picture.

The blend now hands the solver a mask four pixels larger and cuts the result back to the true mask. Two tests and two deliberate breaks cover it, and the same Telea removal now reports 0.46 against 0.41. I ran the benchmark again. For the default, the first run had a seam step of 2.58, an error of 1.20 and sharpness of 0.53; the second has 2.51, 1.28 and 0.47. The first run's sharpness and error were flattered by the rim of true pixels.

### The default I changed

I first built the colour step the other way: match the fill's own mean and spread to the ring in the photo (`fill-to-ring` in the tables). It works with any model, and matching the spread brings grain back, so it keeps more sharpness (0.52 against 0.47 with the blend). But it assumes the hole should look like its surroundings, and a hole often spans two surfaces. On these photos it has a higher error than the ring correction in 174 of 180 cases, and at the mild level it is worse than doing nothing (it beats a plain paste in 17 of 60 cases). So the default is the ring correction, and `--match fill-to-ring` is there for when grain matters more than colour.

The ring correction has its own limit: a model that returns the surroundings untouched gives it nothing to measure, and it does nothing. That is the right answer for such a model, since it did not shift the colours.

## Two real removals

The benchmark's model is simulated, so I also ran two real removals with LaMa, a public inpainting network, on a CPU. Both ways use the same model and the same pixel limit, half a megapixel. That limit is LaMa's and I chose it by eye: on the vase photo it filled the hole cleanly at a quarter and a half of a megapixel and smeared at one and four. The tray photo was fine at all four.

| | Vase of flowers (12.2 MP photo) | | Tray with two jars (10.1 MP photo) | |
|---|--:|--:|--:|--:|
| | old way | this pipeline | old way | this pipeline |
| Scale the model worked at | 0.20 | 0.48 | 0.22 | 0.78 |
| Fine detail in the hole (around it: 8.45 and 7.75) | 2.36 | 4.22 | 1.49 | 3.34 |
| Pixels changed outside the hole | 14,017 | 0 | 6,037 | 0 |
| Colour step on the seam | 1.40 | 1.76 | 0.98 | 1.24 |

The pipeline's fill has about twice the fine detail of the old way's (1.8 and 2.2 times), and 0.50 and 0.43 of that of the photo around it, so the fill is still smoother than a real table top. LaMa returns the surroundings nearly untouched, so the colour step had little to do here. The seam figure is again lower for the soft edge. Whether the model invents a believable table is the model's business, and I did not score it.

![A wooden table with a tray and two jars outlined in yellow, then the same table with the tray removed the old way and with this pipeline](media/demo_room-d.jpg)

Photo: "Sustainable Kitchen" by Jeremy Levine Design, CC BY 2.0, cropped and edited by me.

## Use it

```
pip install -e .
inpaintcomp remove photo.jpg --mask mask.png --out edited.png --report report.json
inpaintcomp check photo.jpg edited.png --mask mask.png
```

The mask is white where the object was brushed. `remove` prints the crop, the size the model worked at, the colour step on the seam and the count of pixels changed outside the mask. `check` compares two pictures and fails (exit code 1) if anything outside the mask differs, so it can guard any other tool's edits too. The result is written as PNG, which is lossless, so the unchanged pixels stay unchanged on disk.

The default engine is OpenCV's Telea inpainting, which needs no weights and is only good for small marks on plain surfaces. For LaMa, install torch, download `big-lama.pt` and pass `--engine lama --weights big-lama.pt --limit-mp 0.5`.

A phone photo is often stored on its side with an EXIF note saying which way is up. The photo is turned upright once, and a mask that was drawn on the raw pixels is turned with it. A mask that fits neither is refused with a message that names both sizes.

From Python, with your own model:

```python
from inpaintcomp import Settings, remove

def my_model(rgb, mask):          # uint8 (h, w, 3) and bool (h, w) in, uint8 (h, w, 3) out
    ...

edited, report = remove(photo, mask, my_model, Settings(limit_px=4_000_000))
assert report.pixels_changed_outside_mask == 0
```

## Tests

```
pip install -e ".[dev]"
pytest                      # 97 tests, a few seconds, no photo and no network
python tools/mutants.py     # breaks the code 32 ways and checks the tests notice
```

The tests draw their own pictures and use stand-in models. They check the promise about pixels outside the mask for every combination of colour step and blend, on masks in the middle, on the border and a few pixels wide, and once more with a blend that deliberately misbehaves. They check what the model is given (multiples of 16, within the limit, shrunk only when over it), the refusals, the EXIF cases, the command line and its exit codes.

`tools/mutants.py` makes 32 small wrong edits to a copy of the package, one at a time, such as using mixed mode, skipping the colour step, or writing the whole crop back. The tests catch 32 of 32. The first run caught 28 of 30, and the run after I changed the default caught 29 of 30; each time I added the missing test. The last two breaks came with the blend fix below.

## Run it again

```
python tools/fetch_photos.py --out photos/     # ten photos from Wikimedia Commons, checked against SHA-256
python tools/benchmark.py --photos photos/ --out results/benchmark.json     # about 20 minutes
python tools/tables.py                         # every table and figure of the comparison
python tools/demo.py --photos photos/ --weights big-lama.pt --out media/ --report results/demo.json
```

The photos are listed with their authors and licences in [`tools/photos.json`](tools/photos.json). They are not in this repo. The benchmark's masks come from a fixed seed, so a second run gives the same cases.

## What was run

December 2026, Windows 11, Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0, Pillow 13.0.0. LaMa ran on torch 2.15.0, CPU only.

- `pytest`: 97 passed.
- `inpaintcomp remove` and `inpaintcomp check` from the command line on one of the photos with the Telea engine: the edit was written, and the check found no changed pixel outside the mask.
- `python tools/mutants.py`: 32 of 32 caught.
- `tools/benchmark.py` twice on the ten photos, 180 cases each time, about 20 minutes a run. The first run showed that the ring correction was the better default, and I changed the default from it. Then I found the blend bug described above, fixed it and ran the benchmark again. Every figure on this page is from the second run, in [`results/benchmark.json`](results/benchmark.json). The first run's file is the earlier version of that file in the history. The seven ways of compositing were in both runs, and the damage levels and the masks did not change between them.
- `tools/demo.py` on two photos. Its first run used a 4 megapixel limit and narrower masks and came out smeared both ways. I widened the masks to cover the shadows and reflections and set the limit to LaMa's. After the blend fix I ran it once more, with the tray's mask made a little taller to cover the jars' reflections. The figures above are from that run, in [`results/demo.json`](results/demo.json).
- On GitHub Actions the first push ran the tests and the mutation script on Python 3.11 and on 3.13: 97 passed and 32 of 32 caught on both.

## Limits

- **The benchmark's model is simulated.** It returns the truth with damage that is the same everywhere in the picture. That is the case the ring correction is built for. A real model's colour shift can differ between the hole and its surroundings, and the benchmark cannot show that.
- **The simulated damage is not quite the same for the two ways.** The simulated model loses contrast around the mean of the picture it is given. The old way gives it the whole photo and the pipeline gives it a crop, so the same hole gets slightly different damage, and part of the old way's error comes from that.
- **Where the hole touches the edge of the photo** there is nothing to blend to on that side, so the fill keeps its own colours there.
- **No hosted model was run.** The 4 megapixel limit in the benchmark stands for one. The only real model here is LaMa, on two removals, judged by eye and by three figures.
- **The seam measure cannot tell a clean edit from a soft edge.** The old way scores well on it. It needs the count of changed pixels beside it.
- **Ten photos, nine by one photographer**, all daylight interiors and house fronts. No night scenes, no heavy noise.
- **The fill is not judged.** Nothing here scores whether what the model invented is believable.
- **Colour is matched by a mean and a spread per channel.** A colour cast that varies across the hole is left to the Poisson blend.
- **Poisson blending pulls the fill towards the photo at the edge.** If the brush cuts through the object, the object's colour at the edge is pulled into the fill. Brush generously.
- **8-bit sRGB only.** Transparency is dropped, and the EXIF orientation is applied and not written back.

## Credits and licence

The code is under the [MIT licence](LICENSE).

The photos used for the benchmark are from Wikimedia Commons: nine by w_lemay (CC BY-SA 2.0) and one by Jeremy Levine Design (CC BY 2.0). Titles, pages and licences are in [`tools/photos.json`](tools/photos.json). The pictures in `media/` are cut from two of them with my edits and labels, and stay under the licence of their photo: `demo_room-a.jpg` and `demo_room-a_detail.jpg` under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/), `demo_room-d.jpg` and `demo_room-d_detail.jpg` under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

LaMa: Suvorov, Logacheva, Mashikhin, Remizova, Ashukha, Silvestrov, Kong, Goka, Park and Lempitsky, "Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV 2022, [arXiv:2109.07161](https://arxiv.org/abs/2109.07161). Code and weights are Apache-2.0. I used the TorchScript export of `big-lama` published with the `simple-lama-inpainting` package.

Poisson blending: Pérez, Gangnet and Blake, "Poisson Image Editing", SIGGRAPH 2003. Telea inpainting: Telea, "An Image Inpainting Technique Based on the Fast Marching Method", Journal of Graphics Tools, 2004. Both through OpenCV.
