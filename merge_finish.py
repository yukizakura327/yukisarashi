# merge_finish.py - two finishing engines and their combined pipeline.
#
# Modes:
#   broad    : wide colour-mottle levelling (bilateral, sigmaColor 4.5 /
#              sigmaSpace 45) + monochrome blue-noise dither. (finish.py v7)
#   fine     : YCbCr guided cleaning of fine VAE artefacts with an edge map
#              that watches chroma variance x3. (freq_clean.py, unchanged)
#   merge    : broad stage (no dither yet) -> fine stage with a small
#              radius and gentle luma -> one single blue-noise dither at the
#              very end. Stages are chained in float32; quantising to 8 bit
#              happens exactly once, at the end.
#
# Benchmark: benchmark.py.
# Requires: numpy, Pillow, scipy, opencv (for the broad/merge stages).
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import freq_clean as fc  # The freq_clean engine, used as a module.


# ---------- Broad stage (from finish.py v7, split before the dither) ----

def broad_stage(rgb_f32, black=0.0, white=255.0):
    """Levels (optional) + wide bilateral, in the 16-bit domain.
    Input/output: float32 RGB in 0..255 scale. No grain, no dither."""
    a = rgb_f32 * 257.0
    if black == "auto" or white == "auto":
        lum_in = (rgb_f32 * np.array([0.299, 0.587, 0.114], dtype=np.float32)).sum(axis=2)
        if black == "auto":
            black = float(np.percentile(lum_in, 0.1))
        if white == "auto":
            white = float(np.percentile(lum_in, 99.9))
        if white - black < 10.0:
            black, white = 0.0, 255.0
    lo, hi = float(black) * 257.0, float(white) * 257.0
    a = np.clip((a - lo) / max(hi - lo, 1.0) * 65535.0, 0.0, 65535.0)
    import cv2
    f8 = a / 257.0
    try:
        sm = cv2.bilateralFilter(f8, d=0, sigmaColor=4.5, sigmaSpace=45.0)
    except Exception:
        sm = cv2.bilateralFilter(np.clip(f8, 0, 255).astype(np.uint8), d=0,
                                 sigmaColor=4.5, sigmaSpace=45.0).astype(np.float32)
    return sm  # back to 0..255 float scale


def blue_noise_dither(rgb_f32, grain_sigma=0.0, seed=42):
    """Monochrome blue-noise triangular dither with fade near white/black,
    then one single rounding to 8 bit. (finish.py v7's final step.)"""
    a = rgb_f32 * 257.0
    if grain_sigma > 0.0:
        lum = (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114) / 257.0
        lum8 = np.clip(lum, 0, 255).astype(np.uint8)
        from PIL import ImageFilter
        mean = np.asarray(Image.fromarray(lum8).filter(ImageFilter.GaussianBlur(6))).astype(np.float32)
        sq8 = np.clip(lum * lum / 255.0, 0, 255).astype(np.uint8)
        mean_sq = np.asarray(Image.fromarray(sq8).filter(ImageFilter.GaussianBlur(6))).astype(np.float32) * 255.0
        std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
        w = np.clip(1.0 - std / 6.0, 0.25, 1.0)
        rng = np.random.default_rng(seed)
        grain = rng.standard_normal(a.shape[:2]).astype(np.float32) * (grain_sigma * 257.0) * w
        a = a + grain[..., None]
    tile = np.load(HERE / "blue_noise_128.npy")
    r = 2.0 * tile.astype(np.float32) - 1.0
    tri = np.sign(r) * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - np.abs(r))))
    H, W = a.shape[:2]
    rep = np.tile(tri, ((H + 127) // 128, (W + 127) // 128))[:H, :W]
    lum8v = (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114) / 257.0
    s_white = np.clip((254.5 - lum8v) / (254.5 - 248.0), 0.0, 1.0)
    s_black = np.clip((lum8v - 0.5) / (7.0 - 0.5), 0.0, 1.0)
    strength = np.minimum(s_white, s_black)
    out = np.clip(np.round((a + (rep * strength * 257.0)[..., None]) / 257.0), 0, 255).astype(np.uint8)
    return out



def _levels_only(rgb_f32, black, white):
    """Level remap only (no smoothing): percentiles for 'auto' sides,
    then a linear stretch in the 0..255 float domain."""
    if black == "auto" or white == "auto":
        lum_in = (rgb_f32 * np.array([0.299, 0.587, 0.114], dtype=np.float32)).sum(axis=2)
        if black == "auto":
            black = float(np.percentile(lum_in, 0.1))
        if white == "auto":
            white = float(np.percentile(lum_in, 99.9))
        if white - black < 10.0:
            black, white = 0.0, 255.0
    lo, hi = float(black), float(white)
    return np.clip((rgb_f32 - lo) / max(hi - lo, 1.0) * 255.0, 0.0, 255.0)

# ---------- Fine stage (freq_clean's guided cleaning, float in/out) -----

def fine_stage(rgb_f32, radius=3, chroma=4.5, luma=2.0):
    y, cb, cr = fc.rgb_to_ycbcr(rgb_f32)
    y, cb, cr = fc.clean_ycbcr_step(y=y, cb=cb, cr=cr, radius=radius,
                                    chroma_strength=chroma, luma_strength=luma)
    return np.clip(fc.ycbcr_to_rgb(y, cb, cr), 0.0, 255.0)


# ---------- Pipelines -------------------------------------------------------

def run(rgb_u8, mode, black=0.0, white=255.0, chroma=4.5, luma=None,
        radius=None, grain=0.0):
    """Returns float32 RGB (0..255), not yet rounded/dithered, except in
    fine mode, which returns uint8 exactly like freq_clean.py.
    In fine mode the -t/-l/-r/-g options are passed to freq_clean, and
    --black/--white levels are applied first (freq_clean has no levels).
    With levels, the fine cleaning runs in float so the 8-bit rounding
    happens only once, at the very end."""
    a = rgb_u8.astype(np.float32)
    if mode == "fine":
        r = 3 if radius is None else radius
        l = 2.0 if luma is None else luma
        if black == 0.0 and white == 255.0:
            return fc.clean_frequency(rgb_u8, radius=r, threshold=chroma,
                                      luma=l, grain=grain)
        a = _levels_only(a, black, white)
        y, cb, cr = fc.rgb_to_ycbcr(a)
        y, cb, cr = fc.clean_ycbcr_step(y=y, cb=cb, cr=cr, radius=r,
                                        chroma_strength=chroma, luma_strength=l)
        out = np.clip(fc.ycbcr_to_rgb(y, cb, cr), 0.0, 255.0)
        rng = np.random.default_rng(42)
        u1 = rng.uniform(-0.5, 0.5, size=(out.shape[0], out.shape[1], 1)).astype(np.float32)
        u2 = rng.uniform(-0.5, 0.5, size=(out.shape[0], out.shape[1], 1)).astype(np.float32)
        out = out + (u1 + u2)
        if grain > 0.0:
            out = out + rng.normal(0.0, grain, size=(out.shape[0], out.shape[1], 1)).astype(np.float32)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    if mode == "broad":
        return broad_stage(a, black, white)
    if mode == "merge":
        a = broad_stage(a, black, white)
        a = fine_stage(a,
                          radius=2 if radius is None else radius,
                          chroma=chroma,
                          luma=1.0 if luma is None else luma)
        return a
    raise ValueError(mode)


def main() -> int:
    ap = argparse.ArgumentParser(description="Combined illustration finishing tool")
    ap.add_argument("inputs", nargs="+", help="input PNG files")
    ap.add_argument("-o", "--output", default=None, help="output file (single input only)")
    ap.add_argument("--mode", choices=["merge", "broad", "fine"], default="merge")
    ap.add_argument("--black", default="0", help="level black point, number or 'auto'")
    ap.add_argument("--white", default="255", help="level white point, number or 'auto'")
    ap.add_argument("-t", "--chroma", type=float, default=4.5)
    ap.add_argument("-l", "--luma", type=float, default=None,
                    help="defaults: merge 1.0, fine 2.0")
    ap.add_argument("-r", "--radius", type=int, default=None,
                    help="defaults: merge 2, fine 3")
    ap.add_argument("-g", "--grain", type=float, default=0.0)
    ap.add_argument("-q", "--quantize", action="store_true")
    ap.add_argument("-c", "--colors", type=int, default=256)
    args = ap.parse_args()

    black = "auto" if args.black == "auto" else float(args.black)
    white = "auto" if args.white == "auto" else float(args.white)
    pngquant = fc.find_pngquant() if args.quantize else None

    skipped = 0
    for src in args.inputs:
        src_p = Path(src)
        if src_p.is_dir():
            print(f"エラー: フォルダは処理できません: {src_p}")
            skipped += 1
            continue
        if not src_p.is_file():
            print(f"エラー: ファイルが見つかりません: {src_p}")
            skipped += 1
            continue
        try:
            im = Image.open(src_p)
        except Exception:
            print(f"エラー: 画像として開けませんでした: {src_p}")
            skipped += 1
            continue
        alpha = None
        if im.mode == "RGBA":
            alpha = np.asarray(im)[..., 3]
            im = im.convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")
        rgb = np.asarray(im)

        out = run(rgb, args.mode, black, white, args.chroma, args.luma,
                  args.radius, args.grain)
        if args.mode == "fine":
            rgb_u8 = out
        elif args.quantize:
            # No dither before quantising: the quantiser's own dither rules.
            rgb_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
        else:
            rgb_u8 = blue_noise_dither(out, args.grain)

        if args.output and len(args.inputs) == 1:
            dst = Path(args.output)
        else:
            dst = src_p.with_name(f"{src_p.stem}_{args.mode}.png")
        if dst.resolve() == src_p.resolve():
            print(f"skip: output would overwrite the input itself: {src_p}")
            skipped += 1
            continue

        out_im = Image.fromarray(rgb_u8, "RGB")
        if alpha is not None:
            out_im = out_im.convert("RGBA")
            out_im.putalpha(Image.fromarray(alpha))
        if args.quantize:
            info = fc.save_quantized_png(out_im, dst, args.colors, pngquant)
            print(f"{dst} ({info})")
        else:
            out_im.save(dst)
            print(f"{dst}")
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
