# Stage 2: DCT of residuals (Assignment 1 prediction, qstep=8, lam=12) and energy compaction
import os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config, motion, io_yuv, dct4
from codec2 import *

os.makedirs("out/hw2", exist_ok=True)
NF, QS, LAM = 10, 8, 12
res = motion.encode_sequence(config.INPUT_PATH, NF, config.B, 'fs', LAM, QS)
np.savez_compressed("out/hw2/a1_residuals_q8.npz",
    resid=np.array([f['residual'] for f in res]), pred=np.array([f['pred'] for f in res]),
    orig=np.array([f['Y_orig'] for f in res]))

def compaction(frames, transform=True):
    """cumulative energy fraction vs k (zig-zag order), aggregated over all blocks."""
    E = np.zeros(16)
    for F in frames:
        Bk = to_blocks(np.asarray(F, dtype=np.float64))
        if transform:
            Bk = dct4.dct2(Bk)
        v = Bk.reshape(len(Bk), 16)[:, ZZ_IDX]
        E += (v ** 2).sum(0)
    return np.cumsum(E) / E.sum(), E.sum()

sets = {
  "orig pixels (all 10 frames)":   [f['Y_orig'] for f in res],
  "intra residual (frame 0)":      [res[0]['residual']],
  "inter residual (frames 1-9)":   [f['residual'] for f in res[1:]],
}
out = {}
plt.figure(figsize=(7,4.5))
print("Parseval check (energy of pixels vs DCT coeffs):")
for name, fr in sets.items():
    cD, eD = compaction(fr, True); cS, eS = compaction(fr, False)
    assert abs(eD - eS) / eS < 1e-9
    out[name] = (cD, cS)
    print(f"  {name}: total energy {eS:.4e} (DCT {eD:.4e})")
    plt.plot(range(1,17), cD*100, 'o-', label=name + " – DCT")
    plt.plot(range(1,17), cS*100, 'x--', alpha=.5, label=name + " – no transform")
plt.xlabel("k (first k coefficients in zig-zag order)"); plt.ylabel("% of total energy")
plt.grid(alpha=.3); plt.legend(fontsize=6); plt.title("Energy compaction, bus, 4x4")
plt.tight_layout(); plt.savefig("out/hw2/energy_compaction.png", dpi=150)

print("\n   k | " + " | ".join(f"{n[:22]:>22}" for n in sets))
for k in (1, 2, 3, 4, 6, 8, 10, 16):
    print(f"{k:4d} | " + " | ".join(f"{out[n][0][k-1]*100:9.2f}% (px {out[n][1][k-1]*100:5.1f}%)" for n in sets))

# mean energy per sample, to show residual has far less energy than pixels
for name, fr in sets.items():
    print(f"mean energy/sample {name}: {np.mean([np.mean(np.asarray(F,float)**2) for F in fr]):.1f}")
