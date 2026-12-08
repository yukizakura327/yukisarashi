# Void-and-Cluster blue noise tile generator (Ulichney), tileable via FFT
# periodic blur. Generates blue_noise_128.npy used by finish.py.
# Note: the shipped blue_noise_128.npy was made with this method
# (128x128, sigma 1.9) in December 2026, but its exact seed was not
# recorded, so regenerating gives a different tile with the same
# properties. The tools only need a blue-noise tile; any seed works.
# Usage: gen_bluenoise.py <out.npy> <size> <seed>
import sys
import numpy as np

out_path = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
rng = np.random.default_rng(seed)
n = N * N

# Gaussian kernel with wrap distance, sigma 1.9 (periodic via FFT)
yy, xx = np.mgrid[0:N, 0:N]
dy = np.minimum(yy, N - yy).astype(np.float64)
dx = np.minimum(xx, N - xx).astype(np.float64)
kern = np.exp(-(dx ** 2 + dy ** 2) / (2 * 1.9 ** 2))
KF = np.fft.fft2(kern)


def energy(pat):
    return np.real(np.fft.ifft2(np.fft.fft2(pat) * KF))


D = n // 10
pat = np.zeros((N, N), dtype=np.float64)
idx = rng.choice(n, size=D, replace=False)
pat.flat[idx] = 1.0

# Phase 1: homogenize the binary pattern (swap tightest cluster <-> largest void)
for it in range(20000):
    e = energy(pat)
    c = int(np.argmax(np.where(pat > 0.5, e, -np.inf)))
    v = int(np.argmin(np.where(pat < 0.5, e, np.inf)))
    if c == v:
        break
    pat.flat[c] = 0.0
    pat.flat[v] = 1.0

rank = np.zeros((N, N), dtype=np.int32)
# Phase 2: rank the ones (remove tightest cluster first)
cur = pat.copy()
for r in range(D, 0, -1):
    e = energy(cur)
    c = int(np.argmax(np.where(cur > 0.5, e, -np.inf)))
    rank.flat[c] = r - 1
    cur.flat[c] = 0.0
# Phase 3: rank the zeros (fill largest void first)
for r in range(D, n):
    e = energy(cur)
    v = int(np.argmin(np.where(cur < 0.5, e, np.inf)))
    rank.flat[v] = r
    cur.flat[v] = 1.0

tile = rank.astype(np.float32) / float(n)
np.save(out_path, tile)
print("saved", out_path, tile.shape)
