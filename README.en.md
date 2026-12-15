# yukisarashi

A small finishing tool for banding and colour mottle in AI illustrations.
It barely changes how a picture looks — it makes the steps and blotches that
appear under level corrections, scaling, or compression much less visible.

![Sunset comparison (normal view and level correction)](images/dusk_hero.png)

Left: before. Right: after (images made with v0.1). They are indistinguishable at normal view, but
with a level correction applied, the streaky mottle in the sky is much less visible.

![Coat at 300% zoom](images/dusk_coat_300_labeled.png)

*The fine grain visible in the zoomed images is the dither that prevents
banding (it is not visible at 100% without correction).*

![Corridor comparison (normal view and level correction)](images/hallway_overview.png)

![Ceiling and wall at 300% zoom](images/hallway_ceiling_300_labeled.png)

## Usage

```bash
pip install numpy pillow scipy opencv-python
python merge_finish.py input.png
```

Python 3.10 or later is required. If you downloaded the ZIP, run it inside
the extracted folder (`freq_clean.py` and `blue_noise_128.npy` must sit next to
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
- `--preset`: strength preset, merge mode only (see "Presets" below)
- `--alpha-clean`: alpha cleanup for transparent PNGs (see "Transparent PNGs" below)
- `--dither`: finishing dither distribution (`uniform` default / `tri` legacy / `none`)
- `-t` / `--chroma`: fine-stage chroma strength (standard/fine default 4.5, strong/chroma preset 6.5, max 8.5). This is separate from the `chroma` preset
- `-l` / `--luma`: strength of luma cleaning (merge default 1.0, strong 1.5, max 2.0, chroma preset 0.0, fine default 2.0)
- `-r` / `--radius`: window radius for the fine stage (merge default 2, chroma preset 3, fine default 3)
- `-g` / `--grain`: grain strength (default 0 = none; no grain also survives JPEG compression better)
- `-q` / `--quantize`: finish with a high-quality PNG-8 reduction (uses pngquant if installed, otherwise Pillow; pngquant is not bundled. It is looked up first in the script's folder, then on PATH)

## Presets (merge mode only)

| Preset | What it does | Best for |
|---|---|---|
| `standard` (default) | The same balance as the v0.1 merge | Most pictures. Start here |
| `strong` | Two-stage design: colour mottle levelled strongly, luma adjusted only over a narrow range to protect outlines | Pictures with both fine B/W grain and broad colour mottle |
| `max` | One step above strong | Dark, wide flat areas. Faint shadows and lines may thin slightly, so use it only when strong is not enough |
| `chroma` | Removes colour mottle only, barely touching luma | Pictures whose brightness gradations should change as little as possible |

```bash
python merge_finish.py input.png --preset strong
```

Presets are merge-only. Specifying one with `broad` / `fine` prints a one-line notice and is ignored.
The recommended order is standard, then strong, then max. With a preset, the output name carries the preset, like `input_merge_strong.png`. Note that max may thin faint shadows and lines slightly.

![strong preset comparison (full view and level-lifted skirt crop)](images/compare_longhair_strong.png)

*A transparent standing illustration processed with strong. At normal view it looks almost unchanged; level-lifting the flat skirt area shows the fine blotches smoothed out. File size went from about 5.4 MB to about 1.3 MB.*

## Transparent PNGs

For transparent PNGs, stray near-invisible alpha specks (alpha 1-15) floating away from the outline are cleaned up. This addresses AI-generated transparent character art where outline or shadow effects would otherwise pick up the specks.

- `auto` (default): removes specks beyond 1.45px from the outline. The number of removed pixels is printed in the save log
- `soft`: 2.0px protection width
- `off`: alpha values are untouched; only the hidden colour under fully transparent pixels is cleaned

Pictures with wide soft shadows, glow, or smoke may lose a little of their faintest edges, since those are indistinguishable from specks. Use `off` for such pictures.
For pictures without alpha, this cleanup does nothing.


![Alpha cleanup comparison (with white outline and shadow)](images/compare_twintail_alpha_outline.png)

*With a white outline and shadow added, floating alpha garbage in the margins shows up in the original. After strong + alpha-clean, only the garbage is gone and the fine hair tips remain intact. File size went from about 6.8 MB to about 1.9 MB.*

## Changes from v0.1

- The dither distribution changed from triangular to uniform, suppressing added colour grain on already-clean flat areas. `--dither tri` restores the legacy distribution.
- The `standard` merge keeps the same filter stage and white/black-end fade as v0.1; the only difference is the dither distribution (for opaque pictures with OpenCV available. Without OpenCV, a SciPy approximation is used; broad levelling becomes weaker, results differ, and processing is slower. OpenCV is recommended).
- The `broad` mode output changes by the new default dither; `--dither tri` brings it close to v0.1.
- The `fine` mode finishing dither is now the shared blue-noise dither. For exact agreement with the v0.1 white-noise method, use the standalone `freq_clean.py`.
- Merge-only presets (standard / strong / max / chroma) were added.
- Alpha cleanup for transparent PNGs (`--alpha-clean`) was added.
- ICC profiles are carried over only when they are RGB profiles. 16-bit grayscale, palette transparency, single-colour transparency, and EXIF rotation are handled.


## What it cannot do / notes

- Detailed areas (line art, eyes, faint cheek lines) are protected, so they barely change. This is not a redrawing tool.
- On pictures that are already very clean, the dither that reconnects gradations may add an extremely slight amount of grain (not visible at 100% zoom).
- Blotches that are part of the painting style itself (soft shading on a dress, for example) are not mottle, and are not removed.
- Metadata is not carried over. ICC profiles are carried over only when they are RGB profiles. With `-q` (quantized save), the ICC profile is not carried over and the alpha-clean pixel count is not printed. The finishing dither is also skipped, so `-g` and `--dither` have no effect.
- Older Pillow versions may open 16-bit grayscale differently. A recent Pillow is recommended. 16-bit grayscale is saved as 8-bit RGB, and palette or single-colour transparency pictures are saved as RGBA.
- If large blotches in dark areas bother you, tightening the black point slightly with `--black 5` to `8` often helps without changing the picture's intent, rather than using a stronger preset.

## Verification

Twelve actually generated illustrations (WAI, Anima, and Krea families) were, at the v0.1 stage,
compared numerically and visually: original, each method alone, and the
combined pipeline. The combined version improved colour mottle on all twelve.
Compared with the originals, the mottle was reduced by roughly 20–70%
(median about 40%). Pictures that had little mottle to begin with improve
less. Detailed areas barely change.
With standard, the result is indistinguishable from the original at normal view (mean difference under one level); the difference appears mainly under strong level correction. These verification figures were measured with v0.1 and have not been re-measured for v0.2.

Reduction for the two pictures shown on this page (measured as the size of
the roughly 1.5–10px colour fluctuation in flat areas; the average colour
change is almost zero. Measurement script: `benchmark.py`):

| Picture | Reduction |
|---|---|
| WAI, dark corridor | 52% |
| Krea, sunset | 68% |

The other ten pictures were also measured and all improved (reduced by
roughly 20–60%).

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
