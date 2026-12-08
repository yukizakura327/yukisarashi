# Benchmark for the finishing tools (2026-12-08, Yukizakura).
# Test set: the 12 pictures listed in BASES.
# Measures mottle-scale (≈1.5-10px band) RMS of chroma and luma inside flat
# areas (local luma std < 2.0) of the ORIGINAL image, for each processed
# variant. Pixel-scale dither grain and broad shading are excluded.
# Usage: benchmark.py <dir-with-images> <suffix1> <suffix2> ...
# Files are named <base>.png (originals) and <base>_<suffix>.png (variants).
import sys, os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

BASES = ["wai_gradbg", "wai_nightwall", "anima_gradbg", "anima_bright",
         "krea_twilight", "wai_classroom", "anima_classroom", "krea_classroom",
         "wai_corridor", "wai_face", "anima_sky", "krea_sunset"]

def load(p): return np.asarray(Image.open(p).convert("RGB")).astype(np.float32)

def band(ch): return gaussian_filter(ch, 1.5) - gaussian_filter(ch, 10)

def metrics(a, flat):
    lum = a[...,0]*0.299 + a[...,1]*0.587 + a[...,2]*0.114
    cb = a[...,2] - lum; cr = a[...,0] - lum
    def rms(ch): return float(np.sqrt(np.mean(band(ch)[flat]**2)))
    return (rms(cb)+rms(cr))/2, rms(lum)

def flat_mask(a):
    lum = a[...,0]*0.299 + a[...,1]*0.587 + a[...,2]*0.114
    mean = gaussian_filter(lum, 6); msq = gaussian_filter(lum*lum, 6)
    return np.sqrt(np.maximum(msq - mean*mean, 0)) < 2.0

d = sys.argv[1]; suffixes = sys.argv[2:]
for base in BASES:
    orig = load(os.path.join(d, base + ".png"))
    flat = flat_mask(orig)
    oc, ol = metrics(orig, flat)
    line = f"{base:28s} chroma {oc:.3f} luma {ol:.3f} |"
    for s in suffixes:
        p = os.path.join(d, f"{base}_{s}.png")
        if not os.path.exists(p): line += f" {s}: --"; continue
        c, l = metrics(load(p), flat)
        line += f" {s}: chroma {(c/oc-1)*100:+.0f}% luma {(l/ol-1)*100:+.0f}% |"
    print(line)
