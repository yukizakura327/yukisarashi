# Removes the haze typical of VAE output from AI illustrations while keeping
# line art, highlights and gradients intact. Optional high-quality colour
# reduction with pngquant (falls back to Pillow when it is not installed).

import argparse
import io
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

# Supported image extensions, kept together as a constant.
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def find_pngquant() -> Path | None:
    # Look for pngquant next to this script first, then on PATH.
    script_dir = Path(__file__).resolve().parent
    for name in ("pngquant.exe", "pngquant"):
        local_bin = script_dir / name
        if local_bin.is_file():
            return local_bin
    found = shutil.which("pngquant")
    return Path(found) if found else None


def make_highfreq_preview(high: np.ndarray, black_pct: float = 49.0, white_pct: float = 51.0) -> np.ndarray:
    # Build a preview of the high-frequency part, shown the same way as a
    # levels squeeze to 49-51: centred on 50% grey (128), tiny fluctuations
    # are stretched until they become visible.
    centered = 128.0 + high
    low_val = 255.0 * (black_pct / 100.0)
    high_val = 255.0 * (white_pct / 100.0)
    stretched = (centered - low_val) / max(high_val - low_val, 1e-6) * 255.0
    return np.clip(np.round(stretched), 0, 255).astype(np.uint8)


def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Convert RGB into brightness (Y) and the blue/red colour differences (Cb, Cr).
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2990 * r + 0.5870 * g + 0.1140 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5000 * b
    cr = 0.5000 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    # The inverse conversion, back to RGB.
    r = y + 1.4020 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.7720 * cb
    return np.stack([r, g, b], axis=2)


def local_mean_var(ch: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    # Local mean and variance inside the window; the basis of edge detection.
    mean = uniform_filter(ch, size=win)
    var = np.maximum(uniform_filter(ch * ch, size=win) - mean * mean, 0.0)
    return mean, var


def clean_ycbcr_step(
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    radius: int,
    chroma_strength: float,
    luma_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Edges are watched in both brightness and colour, so a blue ribbon or
    # the faint blush lines on a cheek do not bleed.
    win = max(1, int(radius)) * 2 + 1
    my, vy = local_mean_var(y, win)
    mcb, vcb = local_mean_var(cb, win)
    mcr, vcr = local_mean_var(cr, win)

    # Chroma variance is weighted so colour-only changes, like the red diagonal
    # lines of a blush, are not missed by the edge test.
    v_edge = np.maximum(vy, np.maximum(vcb * 3.0, vcr * 3.0))

    # First smooth the red/green/purple colour mottle typical of VAE output
    # (Cb, Cr), protecting the edges.
    if chroma_strength > 0.0:
        eps_c = chroma_strength * chroma_strength
        a_c = v_edge / (v_edge + eps_c)
        mean_a_c = uniform_filter(a_c, size=win)
        cb = mean_a_c * cb + uniform_filter((1.0 - a_c) * mcb, size=win)
        cr = mean_a_c * cr + uniform_filter((1.0 - a_c) * mcr, size=win)

    # Then tidy the fine unevenness on the brightness side, still protecting edges.
    if luma_strength > 0.0:
        eps_y = luma_strength * luma_strength
        a_y = v_edge / (v_edge + eps_y)
        mean_a_y = uniform_filter(a_y, size=win)
        y = mean_a_y * y + uniform_filter((1.0 - a_y) * my, size=win)

    return y, cb, cr


def clean_frequency(
    rgb_u8: np.ndarray,
    radius: int = 3,
    threshold: float = 4.5,
    luma: float = 2.0,
    passes: int = 1,
    dither: bool = True,
    grain: float = 0.0,
    no_clean: bool = False,
    seed: int = 42,
) -> np.ndarray:
    # Compute in float32 so rounding errors do not break the gradations.
    orig = rgb_u8.astype(np.float32)

    if no_clean:
        current = orig.copy()
    else:
        y, cb, cr = rgb_to_ycbcr(orig)
        for _ in range(max(1, passes)):
            y, cb, cr = clean_ycbcr_step(
                y=y,
                cb=cb,
                cr=cr,
                radius=radius,
                chroma_strength=threshold,
                luma_strength=luma,
            )
        current = ycbcr_to_rgb(y, cb, cr)

    rng = np.random.default_rng(seed)

    # TPDF triangular dither (range -1.0 to +1.0); prevents banding on the way back to 8-bit.
    if dither and not no_clean:
        u1 = rng.uniform(-0.5, 0.5, size=(orig.shape[0], orig.shape[1], 1)).astype(np.float32)
        u2 = rng.uniform(-0.5, 0.5, size=(orig.shape[0], orig.shape[1], 1)).astype(np.float32)
        current = current + (u1 + u2)

    # Optional uniform monochrome grain, for a more natural texture.
    if grain > 0.0:
        mono_noise = rng.normal(0.0, grain, size=(orig.shape[0], orig.shape[1], 1)).astype(np.float32)
        current = current + mono_noise

    # Round back to an 8-bit image (0-255) to finish.
    return np.clip(np.round(current), 0, 255).astype(np.uint8)


def save_quantized_png(
    im: Image.Image,
    dst_path: Path,
    colors: int,
    pngquant_bin: Path | None,
) -> str:
    # Clamp the colour count to the PNG-8 limit of 256.
    n_colors = max(2, min(256, int(colors)))

    # If pngquant is available, pipe the image through it to reduce the colours.
    if pngquant_bin is not None:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        try:
            proc = subprocess.run(
                [str(pngquant_bin), str(n_colors), "--speed", "1", "--strip", "-"],
                input=buf.getvalue(),
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                dst_path.write_bytes(proc.stdout)
                return f"pngquant ({n_colors}色)"
            print(
                f"  [注意] pngquantがコード {proc.returncode} で終了したため Pillow へフォールバックします",
                file=sys.stderr,
            )
        except OSError as exc:
            print(f"  [注意] pngquantの起動に失敗したため Pillow へフォールバックします ({exc})", file=sys.stderr)

    # Without pngquant, fall back to Pillow's error-diffusion quantisation.
    if im.mode == "RGBA":
        # For RGBA with translucency, FASTOCTREE reduces to 256 colours without
        # breaking the transparent parts.
        q_im = im.quantize(
            colors=n_colors,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.FLOYDSTEINBERG,
        )
    else:
        q_im = im.convert("RGB").quantize(
            colors=n_colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.FLOYDSTEINBERG,
        )
    q_im.save(dst_path, format="PNG", optimize=True)
    return f"Pillowフォールバック ({n_colors}色)"


def process_image(
    src_path: Path,
    dst_path: Path,
    radius: int,
    threshold: float,
    luma: float,
    passes: int,
    dither: bool,
    grain: float,
    no_clean: bool,
    quantize: bool,
    colors: int,
    pngquant_bin: Path | None,
    debug: bool,
) -> None:
    # Split the alpha channel off first, so the transparent parts of a PNG
    # are not damaged.
    with Image.open(src_path) as im:
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = im.convert("RGBA")
            arr = np.array(rgba)
            rgb_u8 = arr[:, :, :3]
            alpha_u8 = arr[:, :, 3]
        else:
            rgb_u8 = np.array(im.convert("RGB"))
            alpha_u8 = None

    cleaned_rgb = clean_frequency(
        rgb_u8=rgb_u8,
        radius=radius,
        threshold=threshold,
        luma=luma,
        passes=passes,
        dither=dither,
        grain=grain,
        no_clean=no_clean,
    )

    if alpha_u8 is not None:
        out_im = Image.fromarray(np.dstack([cleaned_rgb, alpha_u8]), mode="RGBA")
    else:
        out_im = Image.fromarray(cleaned_rgb, mode="RGB")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if quantize:
        engine_label = save_quantized_png(out_im, dst_path, colors=colors, pngquant_bin=pngquant_bin)
        src_kb = src_path.stat().st_size / 1024.0
        dst_kb = dst_path.stat().st_size / 1024.0
        diff_pct = (1.0 - dst_kb / max(src_kb, 1e-6)) * 100.0
        change_text = f"{diff_pct:.1f}% 削減" if diff_pct >= 0 else f"{-diff_pct:.1f}% 増加"
        print(f"  減色完了 [{engine_label}] {src_kb:.1f} KB -> {dst_kb:.1f} KB ({change_text})")
    else:
        out_im.save(dst_path, format="PNG", optimize=True)

    # In debug mode, reload the saved PNG and compare at the 49/51 levels equivalent.
    if debug:
        preview_sigma = 2.0
        before_f = rgb_u8.astype(np.float32)
        before_high = before_f - gaussian_filter(before_f, sigma=(preview_sigma, preview_sigma, 0.0))

        with Image.open(dst_path) as saved_im:
            after_f = np.array(saved_im.convert("RGB"), dtype=np.float32)
        after_high = after_f - gaussian_filter(after_f, sigma=(preview_sigma, preview_sigma, 0.0))

        prev_before = make_highfreq_preview(before_high)
        prev_after = make_highfreq_preview(after_high)
        # Join the two previews with a 2px divider in the middle.
        divider = np.full((prev_before.shape[0], 2, 3), 255, dtype=np.uint8)
        compare = np.concatenate([prev_before, divider, prev_after], axis=1)
        debug_path = dst_path.with_name(f"{dst_path.stem}_highfreq_compare.png")
        Image.fromarray(compare, mode="RGB").save(debug_path, format="PNG")
        print(f"  比較画像も保存しました -> {debug_path}")


def collect_targets(inputs: list[str], output_arg: str | None) -> list[tuple[Path, Path]]:
    # Resolve input/output pairs, accepting both files and folders.
    tasks: list[tuple[Path, Path]] = []
    out_base = Path(output_arg) if output_arg else None

    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            print(f"[スキップ] 見つからないパスです: {p}", file=sys.stderr)
            continue

        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS)
            target_dir = out_base if out_base else p / "cleaned"
            for f in files:
                tasks.append((f, target_dir / f"{f.stem}_cleaned.png"))
        elif p.is_file():
            if p.suffix.lower() not in SUPPORTED_EXTS:
                print(f"[スキップ] 非対応の形式です: {p}", file=sys.stderr)
                continue
            if out_base:
                # A single .png output path is used as-is; a folder output goes inside it.
                if len(inputs) == 1 and out_base.suffix.lower() == ".png":
                    dst = out_base
                else:
                    dst = out_base / f"{p.stem}_cleaned.png"
            else:
                dst = p.with_name(f"{p.stem}_cleaned.png")
            tasks.append((p, dst))

    return tasks


def main() -> int:
    # Build the command-line parser. (The help text itself is in Japanese.)
    parser = argparse.ArgumentParser(
        description="線画・ハイライト・グラデを保ったまま面のVAEノイズを消し、オプションで高品質減色もできるツール"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="処理したい画像ファイル、またはフォルダのパス（複数指定OK）",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="出力先のファイルまたはフォルダ（省略時は自動で *_cleaned.png / cleaned フォルダを作成）",
    )
    parser.add_argument(
        "-r",
        "--radius",
        type=int,
        default=3,
        help="ノイズをならす範囲の半径（整数ピクセル、デフォルト: 3）",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=4.5,
        help="色ノイズ（赤・緑・紫のまだら）を消す強さ（デフォルト: 4.5）",
    )
    parser.add_argument(
        "-l",
        "--luma",
        type=float,
        default=2.0,
        help="明るさノイズを消す強さ（デフォルト: 2.0。0 にすると明るさは一切触らず色ノイズだけ除去）",
    )
    parser.add_argument(
        "-p",
        "--passes",
        type=int,
        default=1,
        help="処理を繰り返す回数（デフォルト: 1）",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="VAEノイズ除去をスキップする（--quantize と組み合わせて手描きイラストの減色だけしたいときに便利）",
    )
    parser.add_argument(
        "-q",
        "--quantize",
        action="store_true",
        help="仕上げに PNG-8（インデックスカラー）へ高品質減色して容量を軽くする（省略時はフルカラーPNGのまま）",
    )
    parser.add_argument(
        "-c",
        "--colors",
        type=int,
        default=256,
        help="--quantize 時の最大色数（2〜256、デフォルト: 256）",
    )
    parser.add_argument(
        "--dither",
        action="store_true",
        help="8bitの横シマ防止ディザを強制オンにする（通常はフルカラー出力かつ --luma > 0 のとき自動オン）",
    )
    parser.add_argument(
        "--no-dither",
        action="store_true",
        help="8bitの横シマ防止ディザを強制オフにする",
    )
    parser.add_argument(
        "-g",
        "--grain",
        type=float,
        default=0.0,
        help="仕上げに足す均一な白黒粒子の強さ（デフォルト: 0.0。自然な質感にしたいときは 0.5〜1.0）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="処理前後の高周波比較画像（レベル49/51相当）も一緒に保存する",
    )

    args = parser.parse_args()
    tasks = collect_targets(args.inputs, args.output)

    if not tasks:
        print("処理できる画像が見つかりませんでした。", file=sys.stderr)
        return 1

    # With quantisation on, the quantiser's own error diffusion does the
    # dithering, so the pre-dither turns off automatically.
    if args.no_dither:
        use_dither = False
    elif args.dither:
        use_dither = True
    else:
        use_dither = (args.luma > 0.0) and (not args.quantize)

    pngquant_bin = find_pngquant() if args.quantize else None
    if args.quantize:
        q_info = f"ON ({'pngquant' if pngquant_bin else 'Pillowフォールバック'}, {args.colors}色)"
    else:
        q_info = "OFF (フルカラーPNG)"

    print(
        f"処理を開始します。対象: {len(tasks)}枚 "
        f"(clean={'OFF' if args.no_clean else 'ON'}, luma={args.luma}, dither={use_dither}, quantize={q_info})"
    )
    failed = 0
    for idx, (src, dst) in enumerate(tasks, start=1):
        if dst.resolve() == src.resolve():
            print(f"[スキップ] 出力先が入力と同じため、上書きを避けて飛ばします: {src}", file=sys.stderr)
            continue
        print(f"[{idx}/{len(tasks)}] {src.name} -> {dst}")
        try:
            process_image(
            src_path=src,
            dst_path=dst,
            radius=args.radius,
            threshold=args.threshold,
            luma=args.luma,
            passes=args.passes,
            dither=use_dither,
            grain=args.grain,
            no_clean=args.no_clean,
            quantize=args.quantize,
            colors=args.colors,
            pngquant_bin=pngquant_bin,
            debug=args.debug,
            )
        except Exception:
            print(f"[エラー] 画像として開けませんでした: {src}", file=sys.stderr)
            failed += 1
            continue

    if failed:
        print(f"{failed}件の画像を処理できませんでした。", file=sys.stderr)
        return 1
    print("全部完了しました。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
