# partB.py
# ---------------------------------------------------------------------------
# Assumptions / ambiguities resolved:
#   1. Input paths, frame indices, and parameters default to config.py values
#      and can be overridden via --input, --frame, --frames, --qstep, --out.
#   2. FRAME_IDX (default min(5, N_FRAMES-1)) is the "one more frame of choice".
#      If FRAME_IDX == 0 the second run is skipped.
#   3. All experiments default to qstep = 8.
#   4. Figures are saved to the 'out/' subdirectory with dpi = 150.
#   5. E_orig and E_res are accumulated as int64.
#      E_mean_removed uses float64 (block mean is not integer-valued).
#   6. The 16×16 zoom crop is centred on the worst block, clamped to frame.
#   7. 1 Mbit = 10^6 bits  (matches partA_sizes.py convention).
#   8. Results are saved to out/partB_results.json.
# ---------------------------------------------------------------------------

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_yuv
import intra
import quant
import config

BS = intra.BLOCK_SIZE      # 4


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ensure_outdir(out_dir: str) -> None:
    """Create output directory if it does not exist."""
    os.makedirs(out_dir, exist_ok=True)


def _frame_label(frame_idx: int) -> str:
    """Short label used in figure filenames and titles."""
    return f"frame{frame_idx:03d}"


# ---------------------------------------------------------------------------
# 1.  Mode map
# ---------------------------------------------------------------------------

def plot_mode_map(
    Y: np.ndarray,
    modes: np.ndarray,
    frame_idx: int,
    qstep: int,
    out_dir: str,
) -> str:
    """Save side-by-side figure: original Y frame  |  mode map.

    Mode map is upscaled 4× (block → pixels) to match the frame scale.

    Parameters
    ----------
    Y        : (H, W) int32 or uint8 – original luma frame
    modes    : (nby, nbx) int32      – chosen mode per block
    frame_idx: int                   – used in filename and title
    qstep    : int                   – quantization step parameter
    out_dir  : str                   – output directory

    Returns
    -------
    str : saved file path
    """
    # Up-scale mode map to frame resolution (each block → 4×4 pixels)
    mode_up = np.repeat(np.repeat(modes, BS, axis=0), BS, axis=1)

    # Discrete colormap: Vertical=blue, Horizontal=orange, DC=green
    cmap_mode = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c"])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))

    ax0.imshow(Y.astype(np.uint8), cmap="gray", vmin=0, vmax=255,
               interpolation="nearest")
    ax0.set_title(f"Original Y – {_frame_label(frame_idx)}", fontsize=11)
    ax0.axis("off")

    im = ax1.imshow(mode_up, cmap=cmap_mode, vmin=0, vmax=2,
                    interpolation="nearest")
    ax1.set_title(f"Intra Mode Map – {_frame_label(frame_idx)} (4×4 blocks, Qstep={qstep})", fontsize=11)
    ax1.axis("off")

    legend_handles = [
        mpatches.Patch(facecolor="#1f77b4", label="0: Vertical"),
        mpatches.Patch(facecolor="#ff7f0e", label="1: Horizontal"),
        mpatches.Patch(facecolor="#2ca02c", label="2: DC"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right",
               fontsize=9, framealpha=0.8)

    fig.tight_layout()
    fname = os.path.join(out_dir, f"{_frame_label(frame_idx)}_mode_map.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {fname}")
    return fname


def compute_mode_percentages(modes: np.ndarray) -> dict:
    """Compute and print percentage of blocks for each intra mode.

    Parameters
    ----------
    modes : (nby, nbx) int32 – mode array

    Returns
    -------
    dict of mode stats
    """
    n_total = modes.size
    stats = {}
    for m_idx, m_name in [(0, "Vertical"), (1, "Horizontal"), (2, "DC")]:
        count = int(np.sum(modes == m_idx))
        pct   = float(100.0 * count / n_total)
        print(f"    {m_name:12s}: {count:6d} / {n_total}  ({pct:6.2f}%)")
        stats[m_name] = {"index": m_idx, "count": count, "total": n_total, "pct": pct}
    return stats


# ---------------------------------------------------------------------------
# 2.  Energy analysis
# ---------------------------------------------------------------------------

def compute_energies(
    Y: np.ndarray,
    residual: np.ndarray,
) -> dict:
    """Compute E_orig, E_mean_removed, E_res as described in Part B §2.

    E_orig        = sum(Y^2)                                     [int64]
    E_mean_removed= sum over blocks of sum((block - mean(block))^2)  [float64]
                    NOTE: uses the block's own float mean – a quantity the
                    decoder does NOT know, so this is an oracle lower bound.
                    It measures within-block AC energy only.
    E_res         = sum(residual^2)   where residual = orig - pred [int64]

    Parameters
    ----------
    Y        : (H, W) int32 – original frame
    residual : (H, W) int32 – unquantized residual from encoder

    Returns
    -------
    dict with keys: 'E_orig', 'E_mean_removed', 'E_res'
    """
    H, W   = Y.shape
    Y64    = Y.astype(np.int64)
    E_orig = int(np.sum(Y64 ** 2))

    # E_res: cast residual to int64 before squaring to avoid int32 overflow
    R64   = residual.astype(np.int64)
    E_res = int(np.sum(R64 ** 2))

    # E_mean_removed: iterate over 4×4 blocks; float64 mean per block.
    # Comparison (b) uses the block's own mean, which the decoder does not
    # have; it represents the within-block AC energy only and is therefore
    # a tighter lower bound than E_orig.
    nby         = H // BS
    nbx         = W // BS
    E_mean_rem  = 0.0
    Yf          = Y.astype(np.float64)
    for by in range(nby):
        for bx in range(nbx):
            block = Yf[by * BS:(by + 1) * BS, bx * BS:(bx + 1) * BS]
            mu    = block.mean()                # true float mean
            E_mean_rem += float(np.sum((block - mu) ** 2))

    return {
        "E_orig": E_orig,
        "E_mean_removed": float(E_mean_rem),
        "E_res": E_res,
        "E_res_over_E_orig": float(E_res / E_orig),
        "E_res_over_E_mean_rem": float(E_res / E_mean_rem),
        "E_orig_per_pixel": float(E_orig / (H * W)),
        "E_mean_rem_per_pixel": float(E_mean_rem / (H * W)),
        "E_res_per_pixel": float(E_res / (H * W)),
    }


def print_energies(energies: dict, frame_shape: tuple) -> None:
    """Pretty-print energy values and ratios.

    Parameters
    ----------
    energies    : dict – from compute_energies()
    frame_shape : (H, W) tuple
    """
    H, W   = frame_shape
    n_pix  = H * W
    E_o    = energies["E_orig"]
    E_m    = energies["E_mean_removed"]
    E_r    = energies["E_res"]

    print(f"    E_orig             = {E_o:>18,}  (sum Y^2, int64)")
    print(f"    E_mean_removed     = {E_m:>22.1f}  (oracle AC energy, float64)")
    print(f"    E_res              = {E_r:>18,}  (sum r^2, int64)")
    print(f"    E_res / E_orig     = {energies['E_res_over_E_orig']:.6f}")
    print(f"    E_res / E_mean_rem = {energies['E_res_over_E_mean_rem']:.6f}")
    print(f"    per-pixel means:")
    print(f"      E_orig / pixel   = {energies['E_orig_per_pixel']:>14.4f}")
    print(f"      E_mean / pixel   = {energies['E_mean_rem_per_pixel']:>14.4f}")
    print(f"      E_res  / pixel   = {energies['E_res_per_pixel']:>14.4f}")


# ---------------------------------------------------------------------------
# 3.  Worst block analysis
# ---------------------------------------------------------------------------

def _top5_worst(sad_best: np.ndarray) -> list:
    """Return top-5 (by_bx, sad) sorted descending by SAD.

    Parameters
    ----------
    sad_best : (nby, nbx) int32

    Returns
    -------
    list of ((by, bx), sad_value) tuples, length ≤ 5
    """
    flat      = sad_best.ravel()
    top5_flat = np.argsort(flat)[::-1][:5]
    result    = []
    for fi in top5_flat:
        by, bx = divmod(int(fi), sad_best.shape[1])
        result.append(((by, bx), int(flat[fi])))
    return result


def analyze_worst_block(
    Y: np.ndarray,
    result: dict,
    frame_idx: int,
    qstep: int,
) -> tuple:
    """Analyze and print analysis of the block with the highest best-SAD.

    Returns
    -------
    ((by_w, bx_w), worst_dict)
    """
    sad_best = result["sad_best"]
    modes    = result["modes"]
    recon    = result["recon"]
    nby, nbx = sad_best.shape

    top5 = _top5_worst(sad_best)
    print(f"\n  Top-5 blocks by best-SAD ({_frame_label(frame_idx)}, qstep={qstep}):")
    print(f"  {'Rank':<5} {'(by,bx)':<12} {'(x,y) pixels':<16} {'SAD':>6}")
    print("  " + "-" * 44)
    top5_dicts = []
    for rank, ((by, bx), sad_val) in enumerate(top5, 1):
        px, py = bx * BS, by * BS
        print(f"  {rank:<5} ({by:>3},{bx:>3})    ({px:>4},{py:>4})         {sad_val:>6}")
        top5_dicts.append({
            "rank": rank, "by": by, "bx": bx, "px": px, "py": py, "sad": sad_val
        })

    # Worst block
    (by_w, bx_w), sad_w = top5[0]
    y_w, x_w = by_w * BS, bx_w * BS

    orig_blk  = Y[y_w:y_w + BS, x_w:x_w + BS].astype(np.int32)

    top_nb  = recon[y_w - 1, x_w:x_w + BS].copy() if y_w > 0 else np.full(BS, 128, np.int32)
    left_nb = recon[y_w:y_w + BS, x_w - 1].copy() if x_w > 0 else np.full(BS, 128, np.int32)

    # Three predictions and their SADs
    preds_sad = []
    mode_sads = {}
    for m_idx, m_name in [(0, "Vertical"), (1, "Horizontal"), (2, "DC")]:
        p   = intra.make_prediction(m_idx, top_nb, left_nb)
        s   = int(np.sum(np.abs(orig_blk - p)))
        preds_sad.append((m_name, p, s))
        mode_sads[m_name] = s

    chosen_mode_idx = int(modes[by_w, bx_w])
    chosen_name = ["Vertical", "Horizontal", "DC"][chosen_mode_idx]

    print(f"\n  Worst block: (bx={bx_w}, by={by_w}) → pixel (x={x_w}, y={y_w})"
          f"  SAD={sad_w}")
    print(f"  Original 4×4 block:\n{orig_blk}")
    print(f"  Reconstructed top row:  {top_nb}")
    print(f"  Reconstructed left col: {left_nb}")
    for m_name, p, s in preds_sad:
        marker = " ← CHOSEN" if m_name == chosen_name else ""
        print(f"\n  {m_name} prediction (SAD={s}){marker}:")
        print(f"{p}")

    worst_dict = {
        "by": by_w,
        "bx": bx_w,
        "px": x_w,
        "py": y_w,
        "sad": sad_w,
        "chosen_mode": chosen_name,
        "chosen_mode_idx": chosen_mode_idx,
        "original_block": orig_blk.tolist(),
        "reconstructed_top": top_nb.tolist(),
        "reconstructed_left": left_nb.tolist(),
        "mode_sads": mode_sads,
        "top5": top5_dicts,
    }

    return (by_w, bx_w), worst_dict


def plot_worst_block(
    Y: np.ndarray,
    by_w: int,
    bx_w: int,
    frame_idx: int,
    qstep: int,
    out_dir: str,
) -> str:
    """Save figure: full frame with highlighted worst block + 16×16 zoom.

    Parameters
    ----------
    Y         : (H, W) int32 – original luma frame
    by_w, bx_w: int – block indices of the worst block
    frame_idx : int – used in filename and title
    qstep     : int – quantization step
    out_dir   : str – output directory

    Returns
    -------
    str : saved file path
    """
    H, W    = Y.shape
    y_w     = by_w * BS
    x_w     = bx_w * BS

    # 16×16 crop centred on the worst block (clamped to frame boundaries)
    cy, cx   = y_w + BS // 2, x_w + BS // 2
    r0       = max(0, cy - 8);   r1 = min(H, r0 + 16);  r0 = r1 - 16
    c0       = max(0, cx - 8);   c1 = min(W, c0 + 16);  c0 = c1 - 16
    r0, c0   = max(0, r0), max(0, c0)
    crop     = Y[r0:r0 + 16, c0:c0 + 16].astype(np.uint8)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5))

    # Full frame with rectangle
    ax0.imshow(Y.astype(np.uint8), cmap="gray", vmin=0, vmax=255,
               interpolation="nearest")
    rect = mpatches.FancyBboxPatch(
        (x_w - 0.5, y_w - 0.5), BS, BS,
        boxstyle="square,pad=0", linewidth=1.5,
        edgecolor="red", facecolor="none",
    )
    ax0.add_patch(rect)
    ax0.set_title(
        f"Original Y – {_frame_label(frame_idx)} (Qstep={qstep})\n"
        f"Worst block: (bx={bx_w}, by={by_w}) / pixel ({x_w},{y_w})",
        fontsize=10,
    )
    ax0.axis("off")

    # 16×16 zoom
    ax1.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    # Highlight the 4×4 block within the crop
    rrel = y_w - r0;  crel = x_w - c0
    rect2 = mpatches.FancyBboxPatch(
        (crel - 0.5, rrel - 0.5), BS, BS,
        boxstyle="square,pad=0", linewidth=1.5,
        edgecolor="red", facecolor="none",
    )
    ax1.add_patch(rect2)
    ax1.set_title(f"16×16 zoom – {_frame_label(frame_idx)} (rows {r0}–{r0+15}, cols {c0}–{c0+15})",
                  fontsize=10)
    ax1.axis("off")

    fig.tight_layout()
    fname = os.path.join(out_dir, f"{_frame_label(frame_idx)}_worst_block.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved → {fname}")
    return fname


# ---------------------------------------------------------------------------
# Main experiment function (runs all 4 sub-tasks for one frame)
# ---------------------------------------------------------------------------

def run_experiments(Y: np.ndarray, frame_idx: int, qstep: int, out_dir: str) -> dict:
    """Run all Part B experiments for one frame.

    Parameters
    ----------
    Y         : (H, W) uint8 – original luma frame
    frame_idx : int           – frame index (for labels / filenames)
    qstep     : int           – quantization step
    out_dir   : str           – output directory for figures

    Returns
    -------
    dict of results for this frame
    """
    label = _frame_label(frame_idx)
    print(f"\n{'=' * 65}")
    print(f"  Part B experiments  –  {label}  –  qstep={qstep}")
    print(f"{'=' * 65}")

    Y32    = Y.astype(np.int32)
    H, W   = Y.shape
    result = intra.encode_intra_frame(Y, qstep)

    psnr_v = io_yuv.psnr(Y32, result["recon"])
    avg_sad = float(result["sad_best"].mean())
    print(f"\n  PSNR of reconstruction : {psnr_v:.4f} dB")
    print(f"  Average best-SAD/block : {avg_sad:.2f}")

    # ── 1. Mode map ──────────────────────────────────────────────────────────
    print(f"\n── 1. Mode map ──")
    mode_stats = compute_mode_percentages(result["modes"])
    mode_map_file = plot_mode_map(Y, result["modes"], frame_idx, qstep, out_dir)

    # ── 2. Energies ──────────────────────────────────────────────────────────
    print(f"\n── 2. Energies ──")
    energies = compute_energies(Y32, result["residual"])
    print_energies(energies, (H, W))

    # ── 3. Worst block ───────────────────────────────────────────────────────
    print(f"\n── 3. Worst block ──")
    (by_w, bx_w), worst_dict = analyze_worst_block(Y32, result, frame_idx, qstep)
    worst_block_file = plot_worst_block(Y32, by_w, bx_w, frame_idx, qstep, out_dir)

    return {
        "frame": frame_idx,
        "qstep": qstep,
        "psnr_recon": float(psnr_v),
        "avg_sad": float(avg_sad),
        "mode_stats": mode_stats,
        "energies": energies,
        "worst_block": worst_dict,
        "mode_map_file": mode_map_file,
        "worst_block_file": worst_block_file,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part B: Intra prediction and energy analysis")
    parser.add_argument("--input", default=config.INPUT_PATH, help=f"Path to input YUV file (default: {config.INPUT_PATH})")
    parser.add_argument("--frame", type=int, default=min(5, config.N_FRAMES - 1), help=f"Second frame index to process (default: min(5, {config.N_FRAMES-1}))")
    parser.add_argument("--frames", type=int, default=config.N_FRAMES, help=f"Total frames parameter (default: {config.N_FRAMES})")
    parser.add_argument("--qstep", type=int, default=config.QSTEP, help=f"Quantization step (default: {config.QSTEP})")
    parser.add_argument("--out", default="out", help="Directory to save figures and JSON results (default: out)")
    args = parser.parse_args()

    yuv_path = args.input
    frame_choice = args.frame
    qstep = args.qstep
    out_dir = args.out
    _ensure_outdir(out_dir)

    total_frames = io_yuv.count_frames(yuv_path)
    print(f"File: {yuv_path}  ({total_frames} frames)")

    all_results = {}

    # Always process frame 0
    Y_f0 = io_yuv.read_frame_y(yuv_path, 0)
    all_results["frame000"] = run_experiments(Y_f0, frame_idx=0, qstep=qstep, out_dir=out_dir)

    # Process a second frame if frame_choice differs from 0
    if frame_choice != 0:
        if frame_choice >= total_frames:
            print(f"\nWARNING: frame={frame_choice} >= total frames={total_frames}."
                  f"  Skipping second frame.")
        else:
            Y_fn = io_yuv.read_frame_y(yuv_path, frame_choice)
            all_results[_frame_label(frame_choice)] = run_experiments(Y_fn, frame_idx=frame_choice, qstep=qstep, out_dir=out_dir)
    else:
        print("\n  (frame == 0: second-frame run skipped – set --frame to"
              " a different value to process an additional frame.)")

    # Save results to JSON
    json_path = os.path.join(out_dir, "partB_results.json")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nSaved results to {json_path}")

    print(f"\nAll figures written to '{out_dir}/'.")
    print("Done.")
