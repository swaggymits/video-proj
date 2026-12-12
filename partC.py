# partC.py — Part C experiments: motion estimation, compensation, and RDO
# Assumptions:
#   - Uses foreman_cif.yuv (10 synthetic frames). Results with real foreman
#     will differ but the code is sequence-agnostic.
#   - Matplotlib config dir set to /tmp/matplotlib to avoid permission issues.
#   - E1 fair-timing loop runs the first 3 inter frames only (frames 1-3)
#     using Python-loop FS and TSS for fair comparison (slow; kept ≤ 3 frames).
#   - "Common reference" for E1-E3: frames[t-1]['recon'] from the FS/lam=0
#     closed-loop chain (chain_fs_lam0).
#   - 1 Mbit = 10^6 bits (SI, consistent with the rest of the project).
#   - All pixel arithmetic is in int32; uint8 only for imshow/imsave.

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import sys
import json
import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import io_yuv
import quant
import intra
from expgolomb import se_len, se_len_table
from motion import (pad_reference, sad_map_full, tss_block,
                    full_search_block, full_search_block_loop,
                    estimate_motion_frame, motion_compensate,
                    encode_inter_frame, decode_inter_frame, encode_sequence)
from config import (INPUT_PATH, N_FRAMES, WIDTH, HEIGHT, B,
                    SEARCH_RANGE, QSTEP, LAMBDAS, TSS_STEPS, OUT_DIR)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Part C experiments")
parser.add_argument("--input", default=INPUT_PATH,
                    help=f"Path to input YUV file (default: {INPUT_PATH})")
parser.add_argument("--frames", type=int, default=N_FRAMES,
                    help=f"Number of frames to process (default: {N_FRAMES})")
parser.add_argument("--frame", type=int, default=min(5, N_FRAMES - 1),
                    help="Frame index to use for visualisation experiments (default: min(5, N-1))")
parser.add_argument("--out", default=OUT_DIR,
                    help=f"Output directory (default: {OUT_DIR})")
args = parser.parse_args()

INPUT_PATH = args.input
N_FRAMES = args.frames
OUT_DIR = args.out
FRAME_IDX = args.frame

os.makedirs(OUT_DIR, exist_ok=True)

assert 1 <= FRAME_IDX < N_FRAMES, \
    f"--frame must be in [1, {N_FRAMES-1}], got {FRAME_IDX}"

print(f"Part C  |  B={B}  QSTEP={QSTEP}  LAMBDAS={LAMBDAS}  N={N_FRAMES}")
print(f"Visualisation frame index: {FRAME_IDX}")

# ---------------------------------------------------------------------------
# Load all frames (Y plane, int32)
# ---------------------------------------------------------------------------

print("\n[0] Loading frames...")
frames_Y = [io_yuv.read_frame_y(INPUT_PATH, t).astype(np.int32)
            for t in range(N_FRAMES)]
print(f"    Loaded {N_FRAMES} frames, shape {frames_Y[0].shape}")

n_rows = HEIGHT // B
n_cols = WIDTH // B

# ---------------------------------------------------------------------------
# Build closed-loop FS / lam=0 chain (used as common reference)
# ---------------------------------------------------------------------------

print("\n[0b] Building FS / lam=0 closed-loop chain...")
t_start = time.perf_counter()
chain_fs_lam0 = encode_sequence(INPUT_PATH, N_FRAMES, B,
                                method='fs', lam=0, qstep=QSTEP)
print(f"    Done in {time.perf_counter() - t_start:.1f}s")

# Common reference frames: reconstructed frames from the FS/lam=0 chain
common_refs = [chain_fs_lam0[t]['recon'] for t in range(N_FRAMES)]


# ---------------------------------------------------------------------------
# Helper: field smoothness
# ---------------------------------------------------------------------------

def field_smoothness(mv: np.ndarray) -> float:
    """Mean absolute difference of adjacent MV components.

    Parameters
    ----------
    mv : np.ndarray, shape (n_rows, n_cols, 2), dtype int32

    Returns
    -------
    float — mean (|Δdx|+|Δdy|) over all horizontal+vertical adjacent pairs
    """
    h_diff = np.abs(mv[:, 1:, :] - mv[:, :-1, :]).sum(axis=2)  # (nr, nc-1)
    v_diff = np.abs(mv[1:, :, :] - mv[:-1, :, :]).sum(axis=2)  # (nr-1, nc)
    total = float(h_diff.sum()) + float(v_diff.sum())
    n_pairs = h_diff.size + v_diff.size
    return total / n_pairs if n_pairs > 0 else 0.0


# ---------------------------------------------------------------------------
# E1: Common reference — FS vs TSS, lam=0
# ---------------------------------------------------------------------------

print("\n[E1] FS vs TSS comparison (common reference, lam=0)...")

e1_rows = []          # one entry per inter frame t=1..N-1
e1_sad_gaps = []      # (frame_idx, by, bx, sad_tss - sad_fs) for E3

for t in range(1, N_FRAMES):
    cur = frames_Y[t]
    ref = common_refs[t - 1]

    me_fs = estimate_motion_frame(cur, ref, B, method='fs', lam=0)
    me_tss = estimate_motion_frame(cur, ref, B, method='tss', lam=0)

    pred_fs = motion_compensate(ref, me_fs['mv'], B)
    pred_tss = motion_compensate(ref, me_tss['mv'], B)
    pred_zero = ref.copy()   # zero-motion prediction

    psnr_fs = io_yuv.psnr(cur, pred_fs)
    psnr_tss = io_yuv.psnr(cur, pred_tss)
    psnr_zero = io_yuv.psnr(cur, pred_zero)

    # Count blocks where TSS SAD > FS SAD
    n_tss_worse = int(np.sum(me_tss['sad'] > me_fs['sad']))

    # Collect SAD gaps for E3
    for by in range(n_rows):
        for bx in range(n_cols):
            gap = int(me_tss['sad'][by, bx]) - int(me_fs['sad'][by, bx])
            if gap > 0:
                e1_sad_gaps.append((t, by, bx, gap))

    row = {
        'frame': t,
        'mean_n_evals_fs': float(me_fs['n_evals'].mean()),
        'mean_n_evals_tss': float(me_tss['n_evals'].mean()),
        'time_fs': me_fs['time_s'],
        'time_tss': me_tss['time_s'],
        'psnr_pred_fs': psnr_fs,
        'psnr_pred_tss': psnr_tss,
        'psnr_pred_zero': psnr_zero,
        'mean_sad_fs': float(me_fs['sad'].mean()),
        'mean_sad_tss': float(me_tss['sad'].mean()),
        'n_tss_worse': n_tss_worse,
    }
    e1_rows.append(row)
    print(f"  t={t:2d}  FS evals={row['mean_n_evals_fs']:.0f}  "
          f"TSS evals={row['mean_n_evals_tss']:.1f}  "
          f"PSNR_FS={psnr_fs:.2f}  PSNR_TSS={psnr_tss:.2f}  "
          f"TSS_worse={n_tss_worse}")

# -- Fair timing: Python-loop FS and TSS on first 3 inter frames --
print("\n[E1] Fair timing (Python loops, frames 1-3)...")
n_timing_frames = min(3, N_FRAMES - 1)
timing_rows = []
for t in range(1, n_timing_frames + 1):
    cur = frames_Y[t]
    ref = common_refs[t - 1]
    padded_ref = pad_reference(ref)

    # FS loop
    t0 = time.perf_counter()
    for by in range(n_rows):
        for bx in range(n_cols):
            y, x = by * B, bx * B
            cb = cur[y: y + B, x: x + B].astype(np.int32)
            full_search_block_loop(cb, padded_ref, y, x, B, mvp=(0, 0), lam=0)
    t_fs_loop = time.perf_counter() - t0

    # TSS loop
    t0 = time.perf_counter()
    for by in range(n_rows):
        for bx in range(n_cols):
            y, x = by * B, bx * B
            cb = cur[y: y + B, x: x + B].astype(np.int32)
            tss_block(cb, padded_ref, y, x, B, mvp=(0, 0), lam=0)
    t_tss_loop = time.perf_counter() - t0

    n_blocks = n_rows * n_cols
    ratio = t_fs_loop / t_tss_loop if t_tss_loop > 0 else float('nan')
    print(f"  t={t}  FS={t_fs_loop*1000:.0f}ms  "
          f"TSS={t_tss_loop*1000:.0f}ms  ratio={ratio:.2f}x  "
          f"FS/block={t_fs_loop/n_blocks*1000:.2f}ms  "
          f"TSS/block={t_tss_loop/n_blocks*1000:.2f}ms")
    timing_rows.append({'frame': t, 't_fs_ms': t_fs_loop * 1000,
                        't_tss_ms': t_tss_loop * 1000, 'ratio': ratio})

# -- Save E1 CSV --
e1_csv = os.path.join(OUT_DIR, "E1_fs_vs_tss.csv")
with open(e1_csv, "w") as fh:
    header = ("frame,mean_nevals_fs,mean_nevals_tss,time_fs,time_tss,"
               "psnr_pred_fs,psnr_pred_tss,psnr_pred_zero,"
               "mean_sad_fs,mean_sad_tss,n_tss_worse\n")
    fh.write(header)
    for row in e1_rows:
        fh.write(f"{row['frame']},{row['mean_n_evals_fs']:.1f},"
                 f"{row['mean_n_evals_tss']:.2f},{row['time_fs']:.4f},"
                 f"{row['time_tss']:.4f},{row['psnr_pred_fs']:.4f},"
                 f"{row['psnr_pred_tss']:.4f},{row['psnr_pred_zero']:.4f},"
                 f"{row['mean_sad_fs']:.2f},{row['mean_sad_tss']:.2f},"
                 f"{row['n_tss_worse']}\n")
print(f"  Saved {e1_csv}")

# -- E1 PSNR line plot --
fig, ax = plt.subplots(figsize=(8, 4))
frame_indices = [r['frame'] for r in e1_rows]
ax.plot(frame_indices, [r['psnr_pred_fs'] for r in e1_rows],
        'b-o', label='FS pred PSNR')
ax.plot(frame_indices, [r['psnr_pred_tss'] for r in e1_rows],
        'r--s', label='TSS pred PSNR')
ax.plot(frame_indices, [r['psnr_pred_zero'] for r in e1_rows],
        'k:^', label='Zero-MV pred PSNR')
ax.set_xlabel("Frame index")
ax.set_ylabel("PSNR (dB)")
ax.set_title(f"E1: Prediction PSNR — FS vs TSS (common reference, lam=0, N={N_FRAMES}, B={B})")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
e1_fig = os.path.join(OUT_DIR, "E1_psnr.png")
fig.savefig(e1_fig, dpi=150)
plt.close(fig)
print(f"  Saved {e1_fig}")


# ---------------------------------------------------------------------------
# E2: Motion vector quiver for FRAME_IDX
# ---------------------------------------------------------------------------

print(f"\n[E2] Motion vector quiver for frame {FRAME_IDX}...")

cur = frames_Y[FRAME_IDX]
ref = common_refs[FRAME_IDX - 1]

me_fs_viz = estimate_motion_frame(cur, ref, B, method='fs', lam=0)
me_tss_viz = estimate_motion_frame(cur, ref, B, method='tss', lam=0)

# Block centres
bx_centres = np.arange(n_cols) * B + B // 2   # (n_cols,)
by_centres = np.arange(n_rows) * B + B // 2   # (n_rows,)
X, Y_grid = np.meshgrid(bx_centres, by_centres)  # each (n_rows, n_cols)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax_idx, (ax, me, label) in enumerate(
        zip(axes, [me_fs_viz, me_tss_viz], ['FS', 'TSS'])):
    dx = me['mv'][:, :, 0].astype(float)
    dy = me['mv'][:, :, 1].astype(float)
    zero_mask = (me['mv'][:, :, 0] == 0) & (me['mv'][:, :, 1] == 0)
    nonzero_mask = ~zero_mask

    # Background: original frame (grey)
    ax.imshow(cur.clip(0, 255).astype(np.uint8), cmap='gray',
              origin='upper', vmin=0, vmax=255,
              extent=(0, WIDTH, HEIGHT, 0))

    if nonzero_mask.any():
        ax.quiver(X[nonzero_mask], Y_grid[nonzero_mask],
                  dx[nonzero_mask], dy[nonzero_mask],
                  angles='xy', scale_units='xy', scale=1,
                  color='cyan', width=0.003)
    if zero_mask.any():
        ax.scatter(X[zero_mask], Y_grid[zero_mask],
                   s=4, c='red', marker='.', zorder=5)

    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)   # origin='upper'
    ax.set_title(f"{label} MVs — frame {FRAME_IDX}")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")

fig.suptitle(f"E2: Motion Fields — frame {FRAME_IDX} (B={B}, SR={SEARCH_RANGE}, lam=0)", fontsize=12)
fig.tight_layout()
e2_fig = os.path.join(OUT_DIR, f"E2_quiver_frame{FRAME_IDX:03d}.png")
fig.savefig(e2_fig, dpi=150)
plt.close(fig)
print(f"  Saved {e2_fig}")


# ---------------------------------------------------------------------------
# E3: TSS local minimum analysis
# ---------------------------------------------------------------------------

print("\n[E3] TSS local minimum analysis...")

# Sort gaps descending; take top 5
e1_sad_gaps.sort(key=lambda x: -x[3])
top5 = e1_sad_gaps[:5]
print("  Top-5 blocks with TSS SAD > FS SAD:")
for t, by, bx, gap in top5:
    print(f"    frame={t} by={by} bx={bx} gap={gap}")

if top5:
    # Analyse the worst block
    t_w, by_w, bx_w, _ = top5[0]
    cur_w = frames_Y[t_w]
    ref_w = common_refs[t_w - 1]
    padded_ref_w = pad_reference(ref_w)
    y_w, x_w = by_w * B, bx_w * B
    cur_block_w = cur_w[y_w: y_w + B, x_w: x_w + B].astype(np.int32)

    sad_full = sad_map_full(cur_block_w, padded_ref_w, y_w, x_w, B)
    res_tss_w = tss_block(cur_block_w, padded_ref_w, y_w, x_w, B,
                          mvp=(0, 0), lam=0)
    res_fs_w = full_search_block(cur_block_w, padded_ref_w, y_w, x_w, B,
                                 mvp=(0, 0), lam=0)

    # Candidates from TSS in visited order
    visited = res_tss_w['visited']  # list of (dx, dy, sad, cost)

    # Figure: SAD heatmap + FS minimum + TSS visited path
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    # Panel 0: SAD map
    ax0 = axes[0]
    im = ax0.imshow(sad_full, origin='upper',
                    extent=(-SEARCH_RANGE - 0.5, SEARCH_RANGE + 0.5,
                            SEARCH_RANGE + 0.5, -SEARCH_RANGE - 0.5),
                    cmap='hot_r', interpolation='nearest')
    plt.colorbar(im, ax=ax0, shrink=0.7)
    # FS best: white star
    fs_dx, fs_dy = res_fs_w['mv']
    ax0.plot(fs_dx, fs_dy, '*', color='white', markersize=14,
             markeredgecolor='black', markeredgewidth=0.8, label='FS best')
    # TSS visited: numbered circles
    for i, (vdx, vdy, vs, vc) in enumerate(visited):
        ax0.plot(vdx, vdy, 'o', color='cyan', markersize=6, alpha=0.8)
        ax0.text(vdx + 0.3, vdy - 0.3, str(i), fontsize=5, color='cyan')
    # TSS final: green diamond
    tss_dx, tss_dy = res_tss_w['mv']
    ax0.plot(tss_dx, tss_dy, 'D', color='lime', markersize=10,
             label='TSS best', markeredgecolor='black')
    ax0.set_title(f"SAD map (frame={t_w} by={by_w} bx={bx_w})")
    ax0.set_xlabel("dx"); ax0.set_ylabel("dy")
    ax0.legend(fontsize=7)

    SR = SEARCH_RANGE
    # Panel 1: current block
    ax1 = axes[1]
    ax1.imshow(cur_block_w.clip(0, 255).astype(np.uint8),
               cmap='gray', vmin=0, vmax=255)
    ax1.set_title("Current block")
    ax1.axis('off')

    # Panel 2: FS candidate patch
    ax2 = axes[2]
    fs_patch = padded_ref_w[y_w + SR + fs_dy: y_w + SR + fs_dy + B,
                            x_w + SR + fs_dx: x_w + SR + fs_dx + B]
    ax2.imshow(fs_patch.clip(0, 255).astype(np.uint8),
               cmap='gray', vmin=0, vmax=255)
    ax2.set_title(f"FS candidate MV=({fs_dx},{fs_dy})\nSAD={res_fs_w['sad']}")
    ax2.axis('off')

    # Panel 3: TSS candidate patch
    ax3 = axes[3]
    tss_patch = padded_ref_w[y_w + SR + tss_dy: y_w + SR + tss_dy + B,
                             x_w + SR + tss_dx: x_w + SR + tss_dx + B]
    ax3.imshow(tss_patch.clip(0, 255).astype(np.uint8),
               cmap='gray', vmin=0, vmax=255)
    ax3.set_title(f"TSS candidate MV=({tss_dx},{tss_dy})\nSAD={res_tss_w['sad']}")
    ax3.axis('off')

    fig.suptitle(f"E3: TSS Local Minimum — frame {t_w} block (by={by_w}, bx={bx_w}) (B={B})")
    fig.tight_layout()
    e3_fig = os.path.join(OUT_DIR, "E3_tss_local_min.png")
    fig.savefig(e3_fig, dpi=150)
    plt.close(fig)
    print(f"  Saved {e3_fig}")
else:
    print("  No TSS local minima found (TSS always equals FS for this sequence).")
    e3_fig = None


# ---------------------------------------------------------------------------
# E4: RDO closed-loop experiment
# ---------------------------------------------------------------------------

print("\n[E4] RDO closed-loop experiment...")

# Encode one chain per lambda (FS) + one TSS/lam=0 chain
chains = {}
for lam in LAMBDAS:
    print(f"  Encoding FS lam={lam}...")
    chains[('fs', lam)] = encode_sequence(INPUT_PATH, N_FRAMES, B,
                                          method='fs', lam=lam, qstep=QSTEP)
print("  Encoding TSS lam=0...")
chains[('tss', 0)] = encode_sequence(INPUT_PATH, N_FRAMES, B,
                                     method='tss', lam=0, qstep=QSTEP)

e4_table = []

def chain_stats(chain_key, label):
    """Compute per-chain statistics over all inter frames."""
    ch = chains[chain_key]
    all_mv = []
    all_mvd_bits = []
    all_sad = []
    all_psnr_pred = []
    all_psnr_recon = []
    smoothness_vals = []

    for t in range(1, N_FRAMES):
        fd = ch[t]
        Y_orig = fd['Y_orig']

        mv = fd['mv']          # (n_rows, n_cols, 2) int32
        mvp = fd['mvp']        # (n_rows, n_cols, 2) int32
        mvd = mv - mvp         # MVD per block
        sad = fd['sad']        # (n_rows, n_cols) int32

        # Rate in bits (MVD only)
        mvd_x = mvd[:, :, 0].ravel()
        mvd_y = mvd[:, :, 1].ravel()
        bits = np.array([se_len(int(dx)) + se_len(int(dy))
                         for dx, dy in zip(mvd_x, mvd_y)], dtype=np.int32)
        all_mvd_bits.append(bits)
        all_mv.append(mv)
        all_sad.append(sad.ravel())

        # PSNR of prediction and reconstruction
        pred = fd['pred']
        recon = fd['recon']
        psnr_pred = io_yuv.psnr(Y_orig, pred)
        psnr_recon = io_yuv.psnr(Y_orig, recon)
        all_psnr_pred.append(psnr_pred)
        all_psnr_recon.append(psnr_recon)

        smoothness_vals.append(field_smoothness(mv))

    all_mvd_bits_cat = np.concatenate(all_mvd_bits)
    all_sad_cat = np.concatenate(all_sad)
    all_mv_cat = np.concatenate([m.reshape(-1, 2) for m in all_mv], axis=0)

    pct_zero_mvd = float(np.mean(all_mvd_bits_cat == 2) * 100)  # (0,0)→2bits
    mean_l1 = float(np.abs(all_mv_cat).sum(axis=1).mean())

    row = {
        'label': label,
        'mean_mvd_bits': float(all_mvd_bits_cat.mean()),
        'total_mv_bits_per_frame': float(all_mvd_bits_cat.sum()) / (N_FRAMES - 1),
        'pct_zero_mvd': pct_zero_mvd,
        'mean_l1_mv': mean_l1,
        'mean_sad': float(all_sad_cat.mean()),
        'mean_psnr_pred': float(np.mean(all_psnr_pred)),
        'mean_psnr_recon': float(np.mean(all_psnr_recon)),
        'mean_smoothness': float(np.mean(smoothness_vals)),
    }
    return row

for lam in LAMBDAS:
    r = chain_stats(('fs', lam), f"FS lam={lam}")
    e4_table.append(r)

r_tss = chain_stats(('tss', 0), "TSS lam=0")
e4_table.append(r_tss)

# Print E4 table
header = (f"{'Config':<14} {'MeanR':>7} {'R/fr':>8} {'%0MVD':>7} "
          f"{'|MVD|_1':>8} {'SAD':>8} {'PSNR_p':>8} {'PSNR_r':>8} {'Smooth':>8}")
print(f"\n  {header}")
print("  " + "-" * len(header))
for row in e4_table:
    print(f"  {row['label']:<14} {row['mean_mvd_bits']:7.2f} "
          f"{row['total_mv_bits_per_frame']:8.1f} "
          f"{row['pct_zero_mvd']:7.1f} {row['mean_l1_mv']:8.2f} "
          f"{row['mean_sad']:8.2f} {row['mean_psnr_pred']:8.4f} "
          f"{row['mean_psnr_recon']:8.4f} {row['mean_smoothness']:8.3f}")

# -- E4 common-reference quiver (one panel per lambda, same frame) --
print(f"\n[E4] Common-reference quiver for frame {FRAME_IDX}...")
cur_viz = frames_Y[FRAME_IDX]
ref_viz = common_refs[FRAME_IDX - 1]

fig, axes = plt.subplots(1, len(LAMBDAS), figsize=(5 * len(LAMBDAS), 5))
if len(LAMBDAS) == 1:
    axes = [axes]

me_per_lam = {}
for ax, lam in zip(axes, LAMBDAS):
    me = estimate_motion_frame(cur_viz, ref_viz, B, method='fs', lam=lam)
    me_per_lam[lam] = me
    dx = me['mv'][:, :, 0].astype(float)
    dy = me['mv'][:, :, 1].astype(float)
    zero_mask = (me['mv'][:, :, 0] == 0) & (me['mv'][:, :, 1] == 0)
    nonzero_mask = ~zero_mask

    ax.imshow(cur_viz.clip(0, 255).astype(np.uint8), cmap='gray',
              origin='upper', vmin=0, vmax=255,
              extent=(0, WIDTH, HEIGHT, 0))
    if nonzero_mask.any():
        ax.quiver(X[nonzero_mask], Y_grid[nonzero_mask],
                  dx[nonzero_mask], dy[nonzero_mask],
                  angles='xy', scale_units='xy', scale=1,
                  color='cyan', width=0.003)
    if zero_mask.any():
        ax.scatter(X[zero_mask], Y_grid[zero_mask],
                   s=4, c='red', marker='.', zorder=5)
    ax.set_xlim(0, WIDTH); ax.set_ylim(HEIGHT, 0)
    ax.set_title(f"FS lam={lam}")
    ax.set_xlabel("x"); ax.set_ylabel("y")

fig.suptitle(f"E4: Common-ref MVs frame {FRAME_IDX} — FS various λ (B={B}, Qstep={QSTEP})", fontsize=11)
fig.tight_layout()
e4_quiver_fig = os.path.join(OUT_DIR, f"E4_quiver_frame{FRAME_IDX:03d}.png")
fig.savefig(e4_quiver_fig, dpi=150)
plt.close(fig)
print(f"  Saved {e4_quiver_fig}")

# -- Find 3×3 neighbourhood with largest smoothness decrease (lam=0 vs lam_max) --
lam_max = max(LAMBDAS)
mv_lam0 = me_per_lam[LAMBDAS[0]]['mv']        # lam=0 (or closest available)
mv_lammax = me_per_lam[lam_max]['mv']

best_decrease = -1
best_by0, best_bx0 = 0, 0
for by0 in range(n_rows - 2):
    for bx0 in range(n_cols - 2):
        patch0 = mv_lam0[by0: by0 + 3, bx0: bx0 + 3, :]
        patchM = mv_lammax[by0: by0 + 3, bx0: bx0 + 3, :]
        s0 = field_smoothness(patch0)
        sM = field_smoothness(patchM)
        decrease = s0 - sM
        if decrease > best_decrease:
            best_decrease = decrease
            best_by0, best_bx0 = by0, bx0

by0, bx0 = best_by0, best_bx0
print(f"\n  3×3 neighbourhood with largest smoothness decrease: "
      f"by0={by0} bx0={bx0}  decrease={best_decrease:.3f}")
print("  Block MVs (lam=0 → lam_max):")
e4_smoothness_region = []
for by in range(by0, by0 + 3):
    for bx in range(bx0, bx0 + 3):
        dx0, dy0 = int(mv_lam0[by, bx, 0]), int(mv_lam0[by, bx, 1])
        dxM, dyM = int(mv_lammax[by, bx, 0]), int(mv_lammax[by, bx, 1])
        # SAD and rate from chains
        sad0 = int(chains[('fs', LAMBDAS[0])][FRAME_IDX]['sad'][by, bx]) \
               if FRAME_IDX > 0 else 0
        sadM = int(chains[('fs', lam_max)][FRAME_IDX]['sad'][by, bx]) \
               if FRAME_IDX > 0 else 0
        mvd_bits_0 = se_len(dx0) + se_len(dy0)
        mvd_bits_M = se_len(dxM) + se_len(dyM)
        print(f"    by={by} bx={bx}  "
              f"MV0=({dx0},{dy0}) SAD0={sad0} R0={mvd_bits_0}  |  "
              f"MV_max=({dxM},{dyM}) SAD_max={sadM} R_max={mvd_bits_M}")
        e4_smoothness_region.append({
            "by": by, "bx": bx,
            "mv0": [dx0, dy0], "sad0": sad0, "r0": mvd_bits_0,
            "mv_max": [dxM, dyM], "sad_max": sadM, "r_max": mvd_bits_M,
        })

# Zoomed quiver for the 3×3 neighbourhood
fig2, axes2 = plt.subplots(1, 2, figsize=(10, 5))
for ax2, (lam_v, mv_v, label_v) in zip(axes2,
        [(LAMBDAS[0], mv_lam0, f"lam={LAMBDAS[0]}"),
         (lam_max, mv_lammax, f"lam={lam_max}")]):
    y0_px = by0 * B; x0_px = bx0 * B
    patch_H = 3 * B; patch_W = 3 * B
    im_patch = cur_viz[y0_px: y0_px + patch_H, x0_px: x0_px + patch_W]
    ax2.imshow(im_patch.clip(0, 255).astype(np.uint8), cmap='gray',
               vmin=0, vmax=255,
               extent=(x0_px, x0_px + patch_W, y0_px + patch_H, y0_px),
               origin='upper')
    for by in range(by0, by0 + 3):
        for bx in range(bx0, bx0 + 3):
            cx = bx * B + B // 2; cy = by * B + B // 2
            dx_v = int(mv_v[by, bx, 0]); dy_v = int(mv_v[by, bx, 1])
            if dx_v == 0 and dy_v == 0:
                ax2.plot(cx, cy, 'r.', markersize=6)
            else:
                ax2.quiver(cx, cy, dx_v, dy_v, angles='xy',
                           scale_units='xy', scale=1, color='cyan', width=0.015)
    ax2.set_xlim(x0_px, x0_px + patch_W)
    ax2.set_ylim(y0_px + patch_H, y0_px)
    ax2.set_title(f"{label_v}")
fig2.suptitle(f"E4: 3×3 Smoothness Zoom — frame {FRAME_IDX} (by0={by0}, bx0={bx0}, B={B})")
fig2.tight_layout()
e4_zoom_fig = os.path.join(OUT_DIR, "E4_smoothness_zoom.png")
fig2.savefig(e4_zoom_fig, dpi=150)
plt.close(fig2)
print(f"  Saved {e4_zoom_fig}")

# -- R-D scatter: mean MVD bits vs mean SAD --
fig3, ax3 = plt.subplots(figsize=(7, 5))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(LAMBDAS)))
for i, (lam, row) in enumerate(zip(LAMBDAS, e4_table[:len(LAMBDAS)])):
    ax3.scatter(row['mean_mvd_bits'], row['mean_sad'],
                s=100, color=colors[i], label=f"FS lam={lam}", zorder=5)
    ax3.annotate(f"λ={lam}", (row['mean_mvd_bits'], row['mean_sad']),
                 textcoords="offset points", xytext=(5, 5), fontsize=8)
# TSS point
row_tss = e4_table[-1]
ax3.scatter(row_tss['mean_mvd_bits'], row_tss['mean_sad'],
            s=120, color='red', marker='D', label='TSS lam=0', zorder=6)
ax3.annotate("TSS", (row_tss['mean_mvd_bits'], row_tss['mean_sad']),
             textcoords="offset points", xytext=(5, -12), fontsize=8)
ax3.set_xlabel("Mean MVD bits per block")
ax3.set_ylabel("Mean SAD per block")
ax3.set_title(f"E4: Rate-Distortion scatter — MVD bits vs SAD (B={B}, Qstep={QSTEP})")
ax3.legend(); ax3.grid(True, alpha=0.3)
fig3.tight_layout()
e4_rd_fig = os.path.join(OUT_DIR, "E4_rd_scatter.png")
fig3.savefig(e4_rd_fig, dpi=150)
plt.close(fig3)
print(f"  Saved {e4_rd_fig}")


# ---------------------------------------------------------------------------
# Save JSON results
# ---------------------------------------------------------------------------

def _to_python(obj):
    """Recursively convert numpy scalars/arrays to Python native types."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_python(v) for v in obj]
    return obj

results_json = {
    'config': {
        'INPUT_PATH': INPUT_PATH, 'N_FRAMES': N_FRAMES,
        'WIDTH': WIDTH, 'HEIGHT': HEIGHT, 'B': B,
        'SEARCH_RANGE': SEARCH_RANGE, 'QSTEP': QSTEP,
        'LAMBDAS': LAMBDAS, 'TSS_STEPS': list(TSS_STEPS),
    },
    'E1': _to_python(e1_rows),
    'E1_timing': _to_python(timing_rows),
    'E3_top5': _to_python(top5),
    'E4': _to_python(e4_table),
    'E4_smoothness_region': {
        'by0': int(by0),
        'bx0': int(bx0),
        'decrease': float(best_decrease),
        'blocks': _to_python(e4_smoothness_region),
    },
}

json_path = os.path.join(OUT_DIR, "partC_results.json")
with open(json_path, "w") as fh:
    json.dump(results_json, fh, indent=2)
print(f"\n  Saved {json_path}")

# ---------------------------------------------------------------------------
# Summary of saved files
# ---------------------------------------------------------------------------

saved_files = [
    e1_csv, e1_fig, e2_fig,
    e4_quiver_fig, e4_zoom_fig, e4_rd_fig,
    json_path,
]
if e3_fig:
    saved_files.insert(3, e3_fig)

print("\n" + "=" * 60)
print("Part C complete. Files saved:")
for f in saved_files:
    print(f"  {f}")
print("=" * 60)

