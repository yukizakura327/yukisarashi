# merge_finish.py - combined finishing tool: broad color-mottle removal plus fine VAE-grain cleanup.
# v0.2: merge presets, transparent-PNG alpha cleanup, uniform blue-noise dither, ICC/16-bit handling.
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import freq_clean as fc  # reuse freq_clean's YCbCr engine as a module

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

_WARNED_NO_CV2 = False



def load_image_safe(src_path: Path) -> tuple[np.ndarray, np.ndarray | None, bytes | None]:
    with Image.open(src_path) as im:
        icc_profile = im.info.get("icc_profile")
        if icc_profile and not (len(icc_profile) >= 40 and icc_profile[16:20] == b"RGB " and icc_profile[36:40] == b"acsp"):
            icc_profile = None
        im = ImageOps.exif_transpose(im)

        if im.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N"):
            arr16 = np.asarray(im, dtype=np.float32)
            max_v = float(arr16.max()) if arr16.size else 255.0
            scale = 65535.0 if im.mode != "I" else (65535.0 if max_v > 255.0 else 255.0)
            gray8 = np.clip(np.round(arr16 / max(scale, 1.0) * 255.0), 0, 255).astype(np.uint8)
            rgb = np.stack([gray8, gray8, gray8], axis=2)
            return rgb, None, icc_profile

        has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        if has_alpha:
            rgba = np.asarray(im.convert("RGBA"))
            return rgba[..., :3].copy(), rgba[..., 3].copy(), icc_profile

        rgb = np.asarray(im.convert("RGB")).copy()
        return rgb, None, icc_profile


def clean_alpha_and_prepare_bleed(
    rgb_f32: np.ndarray,
    alpha: np.ndarray | None,
    protect_radius: float = 1.45,
    alpha_cut: int = 15,
    seed_threshold: int = 32,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if alpha is None:
        return rgb_f32, None, None

    al_clean = alpha.copy()
    if protect_radius > 0.0:
        core = al_clean > alpha_cut
        if bool(np.any(core)) and not bool(np.all(core)):
            dist_core = distance_transform_edt(~core)
            stray = (al_clean > 0) & (al_clean <= alpha_cut) & (dist_core > protect_radius)
            al_clean[stray] = 0

    seed = al_clean >= seed_threshold
    if not bool(np.any(seed)) or bool(np.all(seed)):
        return rgb_f32, al_clean, None

    dist_seed, idx = distance_transform_edt(~seed, return_indices=True)
    bleed_rgb = rgb_f32[idx[0], idx[1]]
    prepared_rgb = np.where((al_clean == 0)[..., None], bleed_rgb, rgb_f32)
    return prepared_rgb, al_clean, dist_seed


def finalize_transparent_rgb(
    rgb_u8: np.ndarray,
    alpha_clean: np.ndarray | None,
    dist_seed: np.ndarray | None,
    keep_bleed_px: float = 2.0,
) -> np.ndarray:
    if alpha_clean is None or dist_seed is None:
        return rgb_u8
    out = rgb_u8.copy()
    far_transparent = (alpha_clean == 0) & (dist_seed > keep_bleed_px)
    out[far_transparent] = 0
    return out



def _bilateral_scipy_l1(rgb_f32: np.ndarray, sigma_color: float, sigma_space: float) -> np.ndarray:
    global _WARNED_NO_CV2
    if not _WARNED_NO_CV2:
        print("注意: opencv-python が未導入のため、SciPyバイラテラルへフォールバックして実行します", file=sys.stderr)
        _WARNED_NO_CV2 = True

    h, w, _ = rgb_f32.shape
    raw_radius = max(2, min(24, int(round(sigma_space * 1.2))))
    stride = 1 if raw_radius <= 5 else (2 if raw_radius <= 12 else 3)
    radius = max(stride, (raw_radius // stride) * stride)

    inv_2ss = np.float32(-0.5 / max(sigma_space * sigma_space, 1e-6))
    inv_2sc = np.float32(-0.5 / max(sigma_color * sigma_color, 1e-6))

    padded = np.pad(rgb_f32, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    acc = np.zeros_like(rgb_f32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)

    offs = range(-radius, radius + 1, stride)
    r2_limit = radius * radius
    for dy in offs:
        for dx in offs:
            dist2 = dy * dy + dx * dx
            if dist2 > r2_limit:
                continue
            ws = np.float32(np.exp(dist2 * inv_2ss))
            nb = padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w, :]
            diff = np.abs(nb - rgb_f32)
            cd = (diff[..., 0] + diff[..., 1] + diff[..., 2])[..., None]
            wt = ws * np.exp((cd * cd) * inv_2sc)
            acc += nb * wt
            wsum += wt
    return acc / np.maximum(wsum, 1e-6)


def bilateral_rgb(rgb_f32: np.ndarray, sigma_color: float, sigma_space: float) -> np.ndarray:
    if _cv2 is not None:
        try:
            return _cv2.bilateralFilter(rgb_f32.astype(np.float32), d=0, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
        except Exception:
            u8 = np.clip(rgb_f32, 0, 255).astype(np.uint8)
            return _cv2.bilateralFilter(u8, d=0, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space)).astype(np.float32)
    return _bilateral_scipy_l1(rgb_f32, sigma_color=sigma_color, sigma_space=sigma_space)



def _levels_only(rgb_f32: np.ndarray, black, white) -> np.ndarray:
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


def broad_stage(rgb_f32: np.ndarray, black=0.0, white=255.0, preset: str = "standard") -> np.ndarray:
    f8 = _levels_only(rgb_f32, black, white)

    if preset == "standard":
        return bilateral_rgb(f8, sigma_color=4.5, sigma_space=45.0)

    if preset == "strong":
        broad_c = bilateral_rgb(f8, sigma_color=14.0, sigma_space=22.0)
        narrow_y = bilateral_rgb(f8, sigma_color=6.0, sigma_space=5.0)
        y_n, _, _ = fc.rgb_to_ycbcr(narrow_y)
        _, cb_b, cr_b = fc.rgb_to_ycbcr(broad_c)
        return np.clip(fc.ycbcr_to_rgb(y_n, cb_b, cr_b), 0.0, 255.0)

    if preset == "max":
        broad_c = bilateral_rgb(f8, sigma_color=20.0, sigma_space=30.0)
        narrow_y = bilateral_rgb(f8, sigma_color=8.0, sigma_space=6.0)
        y_n, _, _ = fc.rgb_to_ycbcr(narrow_y)
        _, cb_b, cr_b = fc.rgb_to_ycbcr(broad_c)
        return np.clip(fc.ycbcr_to_rgb(y_n, cb_b, cr_b), 0.0, 255.0)

    if preset == "chroma":
        broad_c = bilateral_rgb(f8, sigma_color=14.0, sigma_space=24.0)
        y_orig, _, _ = fc.rgb_to_ycbcr(f8)
        _, cb_b, cr_b = fc.rgb_to_ycbcr(broad_c)
        return np.clip(fc.ycbcr_to_rgb(y_orig, cb_b, cr_b), 0.0, 255.0)

    raise ValueError(f"未対応のプリセットです: {preset}")



def blue_noise_dither(
    rgb_f32: np.ndarray,
    grain_sigma: float = 0.0,
    seed: int = 42,
    dither_mode: str = "uniform",
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    a = rgb_f32.astype(np.float32)
    if grain_sigma > 0.0:
        lum = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
        lum8 = np.clip(lum, 0, 255).astype(np.uint8)
        from PIL import ImageFilter
        mean = np.asarray(Image.fromarray(lum8).filter(ImageFilter.GaussianBlur(6))).astype(np.float32)
        sq8 = np.clip(lum * lum / 255.0, 0, 255).astype(np.uint8)
        mean_sq = np.asarray(Image.fromarray(sq8).filter(ImageFilter.GaussianBlur(6))).astype(np.float32) * 255.0
        std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
        w = np.clip(1.0 - std / 6.0, 0.25, 1.0)
        rng = np.random.default_rng(seed)
        grain = rng.standard_normal(a.shape[:2]).astype(np.float32) * float(grain_sigma) * w
        a = a + grain[..., None]

    if dither_mode == "none":
        return np.clip(np.round(a), 0, 255).astype(np.uint8)

    tile = np.load(HERE / "blue_noise_128.npy").astype(np.float32)
    if dither_mode == "tri":
        r = 2.0 * tile - 1.0
        noise_tile = np.sign(r) * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - np.abs(r))))
    else:
        noise_tile = tile - 0.5

    h, w = a.shape[:2]
    rep = np.tile(noise_tile, ((h + 127) // 128, (w + 127) // 128))[:h, :w]

    lumv = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    s_white = np.clip((254.5 - lumv) / (254.5 - 248.0), 0.0, 1.0)
    s_black = np.clip((lumv - 0.5) / (7.0 - 0.5), 0.0, 1.0)
    strength = np.minimum(s_white, s_black)
    if alpha is not None:
        strength = strength * (alpha.astype(np.float32) / 255.0)

    out = np.clip(np.round(a + (rep * strength)[..., None]), 0, 255).astype(np.uint8)
    return out



def fine_stage(rgb_f32: np.ndarray, radius: int = 3, chroma: float = 4.5, luma: float = 2.0) -> np.ndarray:
    y, cb, cr = fc.rgb_to_ycbcr(rgb_f32)
    y, cb, cr = fc.clean_ycbcr_step(
        y=y,
        cb=cb,
        cr=cr,
        radius=radius,
        chroma_strength=chroma,
        luma_strength=luma,
    )
    return np.clip(fc.ycbcr_to_rgb(y, cb, cr), 0.0, 255.0)



PRESET_FINE_DEFAULTS = {
    "standard": {"radius": 2, "chroma": 4.5, "luma": 1.0},
    "strong": {"radius": 2, "chroma": 6.5, "luma": 1.5},
    "max": {"radius": 2, "chroma": 8.5, "luma": 2.0},
    "chroma": {"radius": 3, "chroma": 6.5, "luma": 0.0},
}


def run(
    rgb_u8: np.ndarray,
    mode: str,
    black=0.0,
    white=255.0,
    chroma: float | None = None,
    luma: float | None = None,
    radius: int | None = None,
    grain: float = 0.0,
    preset: str = "standard",
    alpha: np.ndarray | None = None,
    alpha_clean: str = "auto",
):
    protect = {"auto": 1.45, "soft": 2.0, "off": 0.0}[alpha_clean]
    a, al_clean, dist_seed = clean_alpha_and_prepare_bleed(
        rgb_u8.astype(np.float32), alpha, protect_radius=protect
    )

    if mode == "fine":
        r = 3 if radius is None else radius
        c = 4.5 if chroma is None else chroma
        l = 2.0 if luma is None else luma
        a = _levels_only(a, black, white)
        return fine_stage(a, radius=r, chroma=c, luma=l), al_clean, dist_seed

    if mode == "broad":
        return broad_stage(a, black, white, preset="standard"), al_clean, dist_seed

    if mode == "merge":
        p_def = PRESET_FINE_DEFAULTS[preset]
        r = p_def["radius"] if radius is None else radius
        c = p_def["chroma"] if chroma is None else chroma
        l = p_def["luma"] if luma is None else luma
        a = broad_stage(a, black, white, preset=preset)
        a = fine_stage(a, radius=r, chroma=c, luma=l)
        return a, al_clean, dist_seed

    raise ValueError(mode)


def main() -> int:
    ap = argparse.ArgumentParser(description="Combined illustration finishing tool")
    ap.add_argument("inputs", nargs="+", help="input PNG files")
    ap.add_argument("-o", "--output", default=None, help="output file (single input only)")
    ap.add_argument("--mode", choices=["merge", "broad", "fine"], default="merge")
    ap.add_argument(
        "--preset",
        choices=["standard", "strong", "max", "chroma"],
        default="standard",
        help="merge モード専用の強さ設定 / standard: 従来の標準バランス / strong: 細かい白黒ザラつき＋広め色ムラ向け / max: strong の一段上（暗い・広い面向け） / chroma: 明るさほぼそのまま・色ムラ特化",
    )
    ap.add_argument(
        "--alpha-clean",
        choices=["auto", "soft", "off"],
        default="auto",
        help="透過PNGのアルファ掃除 / auto: 輪郭1.45px外の極薄ゴミ(alpha 1-15)を除去（既定・立ち絵向け） / soft: 保護幅2.0px / off: alphaは触らずalpha=0の隠れRGBのみ掃除（広いぼかし影・光・煙のある絵はoff推奨）",
    )
    ap.add_argument(
        "--dither",
        choices=["uniform", "tri", "none"],
        default="uniform",
        help="uniform: 一様分布ブルーノイズ（新既定・色粒増加を抑制） / tri: 従来の三角分布 / none: ディザなし",
    )
    ap.add_argument("--black", default="0", help="level black point, number or 'auto'")
    ap.add_argument("--white", default="255", help="level white point, number or 'auto'")
    ap.add_argument("-t", "--chroma", type=float, default=None, help="defaults: standard/fine 4.5, strong/chroma 6.5, max 8.5")
    ap.add_argument("-l", "--luma", type=float, default=None, help="defaults: merge 1.0 (strong 1.5, max 2.0, chroma 0.0), fine 2.0")
    ap.add_argument("-r", "--radius", type=int, default=None, help="defaults: merge 2 (chroma preset 3), fine 3")
    ap.add_argument("-g", "--grain", type=float, default=0.0)
    ap.add_argument("-q", "--quantize", action="store_true")
    ap.add_argument("-c", "--colors", type=int, default=256)
    args = ap.parse_args()

    if args.output and len(args.inputs) > 1:
        print("注意: 複数入力のため -o は使われません。各入力の隣に保存します")
    if args.mode != "merge" and args.preset != "standard":
        print(f"注意: --preset は merge モード専用のため、{args.mode} モードでは使われません")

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
            rgb, alpha, icc_profile = load_image_safe(src_p)
        except Exception:
            print(f"エラー: 画像として開けませんでした: {src_p}")
            skipped += 1
            continue

        out, al_clean, dist_seed = run(
            rgb,
            args.mode,
            black,
            white,
            args.chroma,
            args.luma,
            args.radius,
            args.grain,
            preset=args.preset,
            alpha=alpha,
            alpha_clean=args.alpha_clean,
        )

        if args.quantize:
            rgb_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
        else:
            rgb_u8 = blue_noise_dither(out, args.grain, dither_mode=args.dither, alpha=al_clean)

        rgb_u8 = finalize_transparent_rgb(rgb_u8, al_clean, dist_seed)

        if args.output and len(args.inputs) == 1:
            dst = Path(args.output)
        else:
            suffix = args.mode if (args.preset == "standard" or args.mode != "merge") else f"{args.mode}_{args.preset}"
            dst = src_p.with_name(f"{src_p.stem}_{suffix}.png")

        if dst.resolve() == src_p.resolve():
            print(f"スキップ: 出力先が入力と同じため、上書きを避けて飛ばします: {src_p}")
            skipped += 1
            continue

        out_im = Image.fromarray(rgb_u8, "RGB")
        if al_clean is not None:
            out_im = out_im.convert("RGBA")
            out_im.putalpha(Image.fromarray(al_clean))

        if args.quantize:
            info = fc.save_quantized_png(out_im, dst, args.colors, pngquant)
            print(f"{dst} ({info})")
        else:
            save_kwargs = {"icc_profile": icc_profile} if icc_profile else {}
            out_im.save(dst, **save_kwargs)
            removed = int(np.count_nonzero((alpha > 0) & (al_clean == 0))) if alpha is not None and al_clean is not None else 0
            print(f"{dst} (alpha-clean: {removed}px removed)" if removed else f"{dst}")
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
