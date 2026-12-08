# Banding finish (standard decided 2026-12-07):
# optional 16-bit levels -> whole-image gentle bilateral -> blue-noise
# triangular dither with fade near white/black. Grain defaults to 0
# (grain-free won: cleaner and more compression-robust).
# Default levels are NONE (black 0 / white 255): the tool's job is a base
# that survives any later correction. "auto" sets that point from the
# image histogram (0.1% cut at each end); each side is independent. Numbers are manual points;
# 10/245 and 5/250 are kept as recommended presets.
# Usage: finish.py <in.png> <out.png> <black|auto> <white|auto> <grain_sigma> <seed> <smooth 0/1>
import os
import sys
import numpy as np
from PIL import Image, ImageFilter

if len(sys.argv) < 3:
    sys.exit("使い方: finish.py <入力PNG> <出力PNG> [黒点|auto] [白点|auto] [グレイン量] [シード] [平滑 0/1]")
src, dst = sys.argv[1], sys.argv[2]
if os.path.abspath(src) == os.path.abspath(dst):
    sys.exit("エラー: 出力先が入力と同じため、上書きを避けて止めます")
black_s = sys.argv[3] if len(sys.argv) > 3 else "0"
white_s = sys.argv[4] if len(sys.argv) > 4 else "255"
sigma = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 42
smooth = (sys.argv[7] != "0") if len(sys.argv) > 7 else True

rng = np.random.default_rng(seed)
if os.path.isdir(src):
    print(f"エラー: フォルダは処理できません: {src}")
    sys.exit(1)
if not os.path.isfile(src):
    print(f"エラー: ファイルが見つかりません: {src}")
    sys.exit(1)
try:
    img = Image.open(src).convert("RGB")
except Exception:
    print(f"エラー: 画像として開けませんでした: {src}")
    sys.exit(1)
a = np.asarray(img).astype(np.float32) * 257.0  # 16-bit domain

if black_s == "auto" or white_s == "auto":
    lum_in = (np.asarray(img).astype(np.float32) * np.array([0.299, 0.587, 0.114])).sum(axis=2)
    black = float(np.percentile(lum_in, 0.1)) if black_s == "auto" else float(black_s)
    white = float(np.percentile(lum_in, 99.9)) if white_s == "auto" else float(white_s)
    if white - black < 10.0:
        black, white = 0.0, 255.0
    print(f"levels: black={black:.1f} white={white:.1f}")
else:
    black, white = float(black_s), float(white_s)

# --- level correction in 16-bit domain ---
lo, hi = black * 257.0, white * 257.0
a = np.clip((a - lo) / max(hi - lo, 1.0) * 65535.0, 0.0, 65535.0)

# --- local luminance variance (weight for the grain) ---
lum = (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114) / 257.0
lum8 = np.clip(lum, 0, 255).astype(np.uint8)
mean = np.asarray(Image.fromarray(lum8).filter(ImageFilter.GaussianBlur(6))).astype(np.float32)
sq8 = np.clip(lum * lum / 255.0, 0, 255).astype(np.uint8)
mean_sq = np.asarray(Image.fromarray(sq8).filter(ImageFilter.GaussianBlur(6))).astype(np.float32) * 255.0
std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
w = np.clip(1.0 - std / 6.0, 0.25, 1.0)          # for grain

# --- edge-preserving smoothing (whole image, gentle) ---
if smooth:
    import cv2
    f8 = a / 257.0  # 8-bit scale float
    try:
        sm = cv2.bilateralFilter(f8, d=0, sigmaColor=4.5, sigmaSpace=45.0)
    except Exception:
        sm = cv2.bilateralFilter(np.clip(f8, 0, 255).astype(np.uint8), d=0,
                                 sigmaColor=4.5, sigmaSpace=45.0).astype(np.float32)
    a = sm * 257.0  # whole-image gentle bilateral, no mask blend

# --- monochrome grain, weighted ---
grain = rng.standard_normal(a.shape[:2]).astype(np.float32) * (sigma * 257.0) * w
a = a + grain[..., None]

# --- blue-noise dither: tile remapped (order-preserving) to triangular +-1 step ---
tile = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blue_noise_128.npy"))
r = 2.0 * tile.astype(np.float32) - 1.0
tri = np.sign(r) * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - np.abs(r))))  # [-1, 1] triangular
H, W = a.shape[:2]
rep = np.tile(tri, ((H + 127) // 128, (W + 127) // 128))[:H, :W]
# fade dither near white/black so the blue-noise lattice never shows there
lum8v = (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114) / 257.0
s_white = np.clip((254.5 - lum8v) / (254.5 - 248.0), 0.0, 1.0)
s_black = np.clip((lum8v - 0.5) / (7.0 - 0.5), 0.0, 1.0)
strength = np.minimum(s_white, s_black)
out = np.clip(np.round((a + (rep * strength * 257.0)[..., None]) / 257.0), 0, 255).astype(np.uint8)
Image.fromarray(out, "RGB").save(dst)
print("saved", dst)
