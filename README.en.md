# yukisarashi

A small finishing tool for banding and colour mottle in AI illustrations.
It barely changes how a picture looks — it makes the steps and blotches that
appear under level corrections, scaling, or compression much less visible.

![Sunset comparison (normal view and level correction)](images/dusk_hero.png)

Left: before. Right: after. They are indistinguishable at normal view, but
with a level correction applied, the streaky mottle in the sky is much less visible.

![Coat at 300% zoom](images/dusk_coat_300_labeled.png)

*The fine grain visible in the zoomed images is the dither that prevents
banding (it is not visible at 100% without correction).*

![Corridor comparison (normal view and level correction)](images/hallway_overview.png)

![Ceiling and wall at 300% zoom](images/hallway_ceiling_300_labeled.png)

*The fine grain visible in the zoomed images is the dither that prevents
banding (it is not visible at 100% without correction).*

## Usage

```bash
pip install numpy pillow scipy opencv-python
python merge_finish.py input.png
```

Python 3.10 or later is required. If you downloaded the ZIP, run it inside
the extracted folder (`blue_noise_128.npy` must sit next to
`merge_finish.py`).

This writes `input_merge.png`, finished with the recommended settings.
To adjust the strength or choose a method for a particular picture, see
"The three modes" below.

## The three modes

| Mode | What it does | Best for |
|---|---|---|
| `merge` (default) | The broad-mottle levelling method and the fine VAE-artefact method, chained in series | Most pictures. Start here |
| `broad` | Levels broad colour mottle and reconnects gradations with blue-noise dither | Skies, walls, dark backgrounds — wide flat areas |
| `fine` | Separates luma and chroma and removes fine colour grain while protecting edges | Pictures you want to change as little as possible |

```bash
python merge_finish.py input.png --mode broad
python merge_finish.py input.png --mode fine
```

The standalone scripts are included too: `finish.py` is the broad method,
`freq_clean.py` is the fine method.

## Options (merge_finish.py)

- `--black` / `--white`: level-correction black/white points (a number, or `auto`). Defaults `0` / `255` (no correction, mottle removal only). Using them also changes how bright the picture looks
- `-t` / `--chroma`: strength of chroma cleaning (default 4.5)
- `-l` / `--luma`: strength of luma cleaning (merge default 1.0, fine default 2.0)
- `-r` / `--radius`: window radius for the fine stage (merge default 2, fine default 3)
- `-g` / `--grain`: grain strength (default 0 = none; no grain also survives JPEG compression better)
- `-q` / `--quantize`: finish with a high-quality PNG-8 reduction (uses pngquant if installed, otherwise Pillow; pngquant is not bundled. It is looked up first in the script's folder, then on PATH)

## What it cannot do / notes

- Detailed areas (line art, eyes, faint cheek lines) are protected, so they barely change. This is not a redrawing tool.
- On pictures that are already very clean, the dither that reconnects gradations may add an extremely slight amount of grain (not visible at 100% zoom).
- Blotches that are part of the painting style itself (soft shading on a dress, for example) are not mottle, and are not removed.
- Metadata and the ICC colour profile are not carried over when saving. Pictures in a colour space other than sRGB may shift slightly in colour.
- A 16-bit grayscale PNG comes out all white. Convert it to an 8-bit colour PNG first.
- With some transparent images (palette transparency, for example), the transparent parts may be lost.

## Verification

Twelve actually generated illustrations (WAI, Anima, and Krea families) were
compared numerically and visually: original, each method alone, and the
combined pipeline. The combined version improved colour mottle on all twelve.
Compared with the originals, the mottle was reduced by roughly 20–70%
(median about 40%). Pictures that had little mottle to begin with improve
less. Detailed areas barely change.
At normal view the result is indistinguishable from the original (mean
difference under one level); the difference appears mainly under strong
level correction.

Reduction for the two pictures shown on this page (measured as the size of
the roughly 1.5–10px colour fluctuation in flat areas; the average colour
change is almost zero. Measurement script: `benchmark.py`):

| Picture | Reduction |
|---|---|
| WAI, dark corridor | 52% |
| Krea, sunset | 68% |

The other ten pictures were also measured and all improved (reduced by
roughly 20–70%, median about 40%).

Note: this tool combines existing methods (bilateral filter, guided filter,
blue-noise dither), tuned for AI illustrations. It is not a new principle.

## Planned additions

- An SNS export pipeline (resize, sharpen, grain)
- An automatic before/after check sheet
- A Windows drag-and-drop version

## Credits

- Implementation: Yukizakura
- Sumire: advice and joining the verification
- Grok / Gemini: method design discussions, measurement advice, before/after comparison images

## License

The code is under the MIT License.
The sample images in `images/` are not covered by the MIT License (they follow
the terms of the models used to generate them).
