# partA_chroma.py
# ---------------------------------------------------------------------------
# Assumptions / ambiguities resolved:
#   1. Input paths and frame indices default to config.py values and can be
#      overridden via --input, --frame, --frames, --out arguments.
#   2. The bilinear upsample is applied separably: horizontal first, then
#      vertical. Rounding (np.floor(x+0.5)) and clipping are done ONCE at
#      the very end, after both passes, on the float64 intermediate result.
#   3. The 1D bilinear kernel for output index 2i   is 0.75*C[i] + 0.25*C[i-1]
#      and for output index 2i+1 is 0.75*C[i] + 0.25*C[i+1],
#      with clamped (replicate) border: i-1 → max(0,i-1), i+1 → min(N-1,i+1).
#   4. downsample_mean uses np.floor(mean+0.5) which for integer-valued inputs
#      equals (sum+2)//4 — both are implemented; the floor form is used.
#   5. The figure is saved in out/ as partA_chroma_U_bilinear_mean.png.
#   6. All intermediate chroma processing is done in float64 / int32; the
#      final clipped/rounded plane is returned as int32 (not uint8) so that
#      PSNR and difference arithmetic stay in int32 as required.
# ---------------------------------------------------------------------------

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend; safe on all systems
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_yuv
import config


# ---------------------------------------------------------------------------
# Upsampling functions
# ---------------------------------------------------------------------------

def upsample_nearest(C: np.ndarray) -> np.ndarray:
    """2× nearest-neighbour upsampling by pixel replication in both axes.

    Each input sample is replicated into a 2×2 block in the output.

    Parameters
    ----------
    C : np.ndarray, shape (H, W), any integer dtype

    Returns
    -------
    np.ndarray, shape (2H, 2W), dtype int32
    """
    C32 = np.asarray(C, dtype=np.int32)
    # np.repeat is equivalent to pixel replication; no data-type promotion risk
    out = np.repeat(np.repeat(C32, 2, axis=0), 2, axis=1)   # shape (2H, 2W)
    return out                                                 # int32


def _bilinear_upsample_1d(arr: np.ndarray, axis: int) -> np.ndarray:
    """Separable 1D step of bilinear upsampling along one axis.

    For output index 2i  : 0.75*arr[i] + 0.25*arr[max(i-1, 0)]  (clamped)
    For output index 2i+1: 0.75*arr[i] + 0.25*arr[min(i+1, N-1)](clamped)

    Parameters
    ----------
    arr  : np.ndarray, any shape, dtype float64
    axis : int – axis to upsample (0 = rows, 1 = columns)

    Returns
    -------
    np.ndarray, same shape except the chosen axis is doubled, dtype float64
    """
    # Move the target axis to position 0 for uniform indexing, then restore
    arr = np.moveaxis(arr, axis, 0)          # shape (N, ...)
    N   = arr.shape[0]

    # Clamped left/right (or up/down) neighbours using slicing + concat
    left  = np.concatenate([arr[:1],   arr[:-1]], axis=0)   # arr[max(i-1,0)]
    right = np.concatenate([arr[1:],   arr[-1:]], axis=0)   # arr[min(i+1,N-1)]

    even = 0.75 * arr + 0.25 * left    # output at 2i   (shape N, ...)
    odd  = 0.75 * arr + 0.25 * right   # output at 2i+1 (shape N, ...)

    # Interleave even and odd rows/cols: stack → (2, N, ...) → (2N, ...)
    out = np.empty((2 * N,) + arr.shape[1:], dtype=np.float64)
    out[0::2] = even
    out[1::2] = odd

    return np.moveaxis(out, 0, axis)    # restore original axis order


def upsample_bilinear(C: np.ndarray) -> np.ndarray:
    """2× bilinear upsampling with replicated-border edge clamping.

    Applied separably: horizontal pass first, then vertical pass.
    A single round-to-nearest (np.floor(x+0.5)) and clip to [0, 255]
    is applied at the end on the float64 result.

    Parameters
    ----------
    C : np.ndarray, shape (H, W), any integer dtype

    Returns
    -------
    np.ndarray, shape (2H, 2W), dtype int32
    """
    Cf  = np.asarray(C, dtype=np.float64)

    # Horizontal upsample: (H, W) -> (H, 2W)
    tmp = _bilinear_upsample_1d(Cf,  axis=1)

    # Vertical upsample: (H, 2W) -> (2H, 2W)
    out = _bilinear_upsample_1d(tmp, axis=0)

    # Round to nearest integer (floor(x+0.5)), then clip to [0,255]
    out = np.floor(out + 0.5)
    out = np.clip(out, 0, 255)
    return out.astype(np.int32)


# ---------------------------------------------------------------------------
# Downsampling functions
# ---------------------------------------------------------------------------

def downsample_mean(C444: np.ndarray) -> np.ndarray:
    """Average each 2×2 block, rounded to nearest integer.

    Rounding: np.floor(mean + 0.5), equivalent to (sum+2)//4 for
    non-negative integers. All arithmetic is done in float64 / int32.

    Parameters
    ----------
    C444 : np.ndarray, shape (2H, 2W), any integer dtype

    Returns
    -------
    np.ndarray, shape (H, W), dtype int32
    """
    C = np.asarray(C444, dtype=np.float64)

    # Sum the four samples in each 2×2 block without a Python loop
    block_sum = (C[0::2, 0::2] + C[0::2, 1::2]
               + C[1::2, 0::2] + C[1::2, 1::2])    # shape (H, W), float64

    out = np.floor(block_sum / 4.0 + 0.5)           # round to nearest
    return out.astype(np.int32)


def downsample_decimate(C444: np.ndarray) -> np.ndarray:
    """Take the top-left sample of each 2×2 block (decimation / sub-sampling).

    Parameters
    ----------
    C444 : np.ndarray, shape (2H, 2W), any integer dtype

    Returns
    -------
    np.ndarray, shape (H, W), dtype int32
    """
    return np.asarray(C444, dtype=np.int32)[::2, ::2]


# ---------------------------------------------------------------------------
# Round-trip experiment
# ---------------------------------------------------------------------------

def run_roundtrip(
    C_orig: np.ndarray,
    upsample_fn,
    downsample_fn,
    plane_name: str,
    up_name: str,
    dn_name: str,
) -> tuple:
    """Perform one 4:2:0 → 4:4:4 → 4:2:0 round-trip and print statistics.

    Parameters
    ----------
    C_orig       : np.ndarray, shape (H, W), dtype uint8 – original chroma plane
    upsample_fn  : callable  – upsample_nearest or upsample_bilinear
    downsample_fn: callable  – downsample_mean or downsample_decimate
    plane_name   : str       – 'U' or 'V'
    up_name      : str       – label for the upsample function
    dn_name      : str       – label for the downsample function

    Returns
    -------
    (C_rt, stats_dict)
    """
    C32   = np.asarray(C_orig, dtype=np.int32)   # work in int32 throughout
    C444  = upsample_fn(C32)                      # 4:2:0 → 4:4:4
    C_rt  = downsample_fn(C444)                   # 4:4:4 → 4:2:0  (int32)

    snr       = io_yuv.psnr(C32, C_rt)
    diff      = np.abs(C32 - C_rt)               # int32 subtraction, no overflow
    n_differ  = int(np.sum(diff > 0))
    pct       = 100.0 * n_differ / C32.size
    max_diff  = int(diff.max())

    psnr_str  = f"{snr:.4f} dB" if snr != float("inf") else "inf (identical)"
    print(f"  ({up_name:>8}, {dn_name:<9}) {plane_name}:  "
          f"PSNR={psnr_str:>22}   "
          f"differ={n_differ:>6} ({pct:5.2f}%)   "
          f"max|Δ|={max_diff}")

    stats = {
        "plane": plane_name,
        "upsample": up_name,
        "downsample": dn_name,
        "psnr": float(snr) if snr != float("inf") else "inf",
        "differing_pixels": int(n_differ),
        "pct_differing": float(pct),
        "max_diff": int(max_diff),
    }

    return C_rt, stats


# ---------------------------------------------------------------------------
# Figure: (bilinear, mean) on U
# ---------------------------------------------------------------------------

def save_figure_bilinear_mean_U(U_orig: np.ndarray, U_rt: np.ndarray, out_path: str, frame_idx: int = 0) -> list:
    """Save a 3-panel figure for the (bilinear, mean) round-trip on U.

    Panels: original U | round-tripped U | |diff| × 10 clipped to 255.
    Also prints the (row, col) positions of the 5 largest absolute differences.

    Parameters
    ----------
    U_orig    : np.ndarray, shape (H, W), dtype uint8  – original U plane
    U_rt      : np.ndarray, shape (H, W), dtype int32  – round-tripped U plane
    out_path  : str – destination file path
    frame_idx : int – frame index for title

    Returns
    -------
    list of top-5 diff dicts
    """
    U32   = np.asarray(U_orig, dtype=np.int32)
    diff  = np.abs(U32 - U_rt)                     # int32, no overflow

    # Amplified difference for visualisation (×10, clipped to 255)
    diff_vis = np.clip(diff * 10, 0, 255).astype(np.uint8)

    # ── 3-panel figure ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(f"4:2:0 → 4:4:4 → 4:2:0 round-trip (bilinear up, mean down) — U plane (frame {frame_idx})",
                 fontsize=11)

    im0 = axes[0].imshow(U_orig.astype(np.uint8), cmap="gray",
                          vmin=0, vmax=255, interpolation="nearest")
    axes[0].set_title(f"Original U (frame {frame_idx})")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(np.clip(U_rt, 0, 255).astype(np.uint8), cmap="gray",
                          vmin=0, vmax=255, interpolation="nearest")
    axes[1].set_title(f"Round-tripped U (frame {frame_idx})")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(diff_vis, cmap="hot", vmin=0, vmax=255,
                          interpolation="nearest")
    axes[2].set_title("|diff| × 10 (clipped to 255)")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Figure saved → {os.path.abspath(out_path)}")

    # ── Top-5 largest differences ─────────────────────────────────────────────
    flat_idx   = np.argsort(diff.ravel())[::-1][:5]   # descending
    rows, cols = np.unravel_index(flat_idx, diff.shape)

    top5 = []
    print(f"\n  Top-5 largest |differences| (bilinear, mean) on U (frame {frame_idx}):")
    print(f"  {'(row,col)':<14}  {'original':>8}  {'round-trip':>10}  {'|diff|':>7}")
    print("  " + "-" * 46)
    for r, c in zip(rows, cols):
        orig_val = int(U32[r, c])
        rt_val   = int(U_rt[r, c])
        d        = abs(orig_val - rt_val)
        print(f"  ({r:>3},{c:>4})       {orig_val:>8}  {rt_val:>10}  {d:>7}")
        top5.append({"row": int(r), "col": int(c), "original": orig_val, "round_trip": rt_val, "diff": d})

    return top5


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part A: Chroma 4:2:0 / 4:4:4 subsampling and interpolation")
    parser.add_argument("--input", default=config.INPUT_PATH, help=f"Path to input YUV file (default: {config.INPUT_PATH})")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to process (default: 0)")
    parser.add_argument("--frames", type=int, default=config.N_FRAMES, help=f"Total frames parameter (default: {config.N_FRAMES})")
    parser.add_argument("--out", default="out", help="Directory to save figures and JSON results (default: out)")
    args = parser.parse_args()

    yuv_path = args.input
    frame_idx = args.frame
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    # ── Load requested frame ──────────────────────────────────────────────────
    Y0, U0, V0 = io_yuv.read_frame_yuv(yuv_path, frame_idx)
    print(f"Loaded frame {frame_idx} from '{yuv_path}'")
    print(f"  Y: {Y0.shape} {Y0.dtype}  "
          f"U: {U0.shape} {U0.dtype}  "
          f"V: {V0.shape} {V0.dtype}")

    COMBINATIONS = [
        ("nearest",  "mean",     upsample_nearest,  downsample_mean),
        ("nearest",  "decimate", upsample_nearest,  downsample_decimate),
        ("bilinear", "mean",     upsample_bilinear, downsample_mean),
        ("bilinear", "decimate", upsample_bilinear, downsample_decimate),
    ]

    print()
    print("=" * 80)
    print(f"  Round-trip experiments: 4:2:0 → 4:4:4 → 4:2:0  (frame {frame_idx})")
    print("=" * 80)

    # Store results for the assertions, figure, and JSON
    results_U: dict = {}
    results_V: dict = {}
    json_results_list = []

    for up_name, dn_name, up_fn, dn_fn in COMBINATIONS:
        key = (up_name, dn_name)
        rt_U, s_U = run_roundtrip(U0, up_fn, dn_fn, "U", up_name, dn_name)
        rt_V, s_V = run_roundtrip(V0, up_fn, dn_fn, "V", up_name, dn_name)
        results_U[key] = rt_U
        results_V[key] = rt_V
        json_results_list.append(s_U)
        json_results_list.append(s_V)

    print("=" * 80)

    # ── Sanity assertions ────────────────────────────────────────────────────
    # Nearest-upsample then mean-downsample: all 4 values in each 2×2 block
    # are identical (= original sample), so the mean equals the original exactly.
    # Nearest-upsample then decimate: top-left of each 2×2 block is the
    # original sample, so decimation recovers it exactly.
    for dn_name in ("mean", "decimate"):
        key = ("nearest", dn_name)
        psnr_U = io_yuv.psnr(
            np.asarray(U0, dtype=np.int32), results_U[key]
        )
        psnr_V = io_yuv.psnr(
            np.asarray(V0, dtype=np.int32), results_V[key]
        )
        assert psnr_U == float("inf"), (
            f"(nearest, {dn_name}) U: expected PSNR=inf, got {psnr_U:.4f} dB"
        )
        assert psnr_V == float("inf"), (
            f"(nearest, {dn_name}) V: expected PSNR=inf, got {psnr_V:.4f} dB"
        )
    print("\n  ✓ Assertions passed: (nearest,mean) and (nearest,decimate) "
          "both give PSNR = inf  (perfect round-trip)")

    # ── Figure for (bilinear, mean) on U ────────────────────────────────────
    fig_out = os.path.join(out_dir, "partA_chroma_U_bilinear_mean.png")
    top5_diffs = save_figure_bilinear_mean_U(U0, results_U[("bilinear", "mean")], fig_out, frame_idx)

    # Save JSON results
    json_path = os.path.join(out_dir, "partA_chroma_results.json")
    with open(json_path, "w") as fh:
        json.dump({
            "frame": frame_idx,
            "results": json_results_list,
            "top5_diffs_U_bilinear_mean": top5_diffs,
        }, fh, indent=2)
    print(f"Saved results to {json_path}")

    print("\nDone.")
