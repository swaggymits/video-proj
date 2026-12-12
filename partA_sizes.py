# partA_sizes.py
# ---------------------------------------------------------------------------
# Assumptions / ambiguities resolved:
#   1. Input paths and frame counts default to config.py values and can be
#      overridden via --input and --frames arguments.
#   2. 1 Mbit = 10^6 bits  (SI definition, not 2^20).
#      Bit-rate formula: bytes_per_frame * 8 * fps / 1_000_000  [Mbit/s]
#   3. The .y4m frame header is exactly 6 bytes: b'FRAME\n' (no per-frame
#      parameters). The second FRAME marker is verified at the expected byte
#      offset; a warning is printed if it differs instead of hard-crashing.
#   4. File paths default to INPUT_PATH from config.py and companion .y4m.
#   5. Results are saved to out/partA_sizes_results.json.
# ---------------------------------------------------------------------------

import os
import sys
import json
import argparse
import numpy as np

# ── make io_yuv importable from the same directory ──────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io_yuv
import config

WIDTH  = config.WIDTH
HEIGHT = config.HEIGHT
FPS    = 30


# ---------------------------------------------------------------------------
# 1.  Chroma-format table
# ---------------------------------------------------------------------------

def compute_format_stats(
    width: int,
    height: int,
    n_frames: int,
    fps: int,
) -> dict:
    """Compute storage and bit-rate stats for 4:2:0, 4:2:2 and 4:4:4.

    Parameters
    ----------
    width, height : int – luma dimensions
    n_frames      : int – number of frames
    fps           : int – frames per second

    Returns
    -------
    dict mapping chroma_label -> dict with keys:
        'bytes_per_frame', 'total_bytes', 'mbit_per_sec'
    """
    luma = width * height                     # Y plane always W*H

    formats = {
        "4:2:0": (width // 2) * (height // 2),   # each U/V plane
        "4:2:2": (width // 2) * height,
        "4:4:4": width * height,
    }

    stats = {}
    for label, uv_plane in formats.items():
        bpf   = luma + 2 * uv_plane                      # bytes/frame
        total = bpf * n_frames                            # total bytes for N frames
        # 1 Mbit = 10^6 bits  (comment required by spec)
        mbps  = bpf * 8 * fps / 1_000_000                # Mbit/s
        stats[label] = {
            "bytes_per_frame": int(bpf),
            "total_bytes":     int(total),
            "mbit_per_sec":    float(mbps),
        }
    return stats


def print_format_table(stats: dict, n_frames: int, fps: int) -> None:
    """Pretty-print the chroma-format comparison table.

    Parameters
    ----------
    stats    : dict – output of compute_format_stats()
    n_frames : int  – number of frames
    fps      : int  – frames per second
    """
    print()
    print("=" * 65)
    print(f"  Chroma-format storage comparison  "
          f"(N={n_frames} frames, {fps} fps, {WIDTH}×{HEIGHT})")
    print("=" * 65)
    hdr = f"{'Format':<8}  {'bytes/frame':>14}  {'total bytes':>14}  {'Mbit/s':>10}"
    print(hdr)
    print("-" * 65)
    for label, s in stats.items():
        print(f"{label:<8}  {s['bytes_per_frame']:>14,}  "
              f"{s['total_bytes']:>14,}  {s['mbit_per_sec']:>10.4f}")
    print("=" * 65)

    # Sanity-check the known expected values (assert loudly if wrong)
    assert stats["4:2:0"]["bytes_per_frame"] == 152_064, \
        f"4:2:0 bytes/frame mismatch: {stats['4:2:0']['bytes_per_frame']}"
    assert stats["4:2:2"]["bytes_per_frame"] == 202_752, \
        f"4:2:2 bytes/frame mismatch: {stats['4:2:2']['bytes_per_frame']}"
    assert stats["4:4:4"]["bytes_per_frame"] == 304_128, \
        f"4:4:4 bytes/frame mismatch: {stats['4:4:4']['bytes_per_frame']}"
    print("  ✓ Sanity-check: 4:2:0=152064, 4:2:2=202752, 4:4:4=304128  OK")
    print("=" * 65)


# ---------------------------------------------------------------------------
# 2.  Verify against the real .yuv file
# ---------------------------------------------------------------------------

def verify_yuv_file(yuv_path: str, stats: dict) -> dict:
    """Check that file size == total_frames * 152064.

    Parameters
    ----------
    yuv_path : str  – path to the raw .yuv file
    stats    : dict – output of compute_format_stats() (used for 4:2:0 entry)

    Returns
    -------
    dict with verification data and total_frames
    """
    print()
    print("── YUV file verification ──────────────────────────────────────")
    total_frames = io_yuv.count_frames(yuv_path)   # raises if not exact multiple
    bpf          = stats["4:2:0"]["bytes_per_frame"]
    file_size    = os.path.getsize(yuv_path)
    expected     = total_frames * bpf

    print(f"  File            : {yuv_path}")
    print(f"  File size       : {file_size:,} bytes")
    print(f"  Total frames    : {total_frames}")
    print(f"  bytes/frame     : {bpf:,}")
    print(f"  Expected size   : {expected:,} bytes  (frames × bytes/frame)")

    assert file_size == expected, (
        f"File size {file_size} ≠ {total_frames} × {bpf} = {expected}"
    )
    print("  ✓ File size is an exact multiple of 152 064  OK")
    print("──────────────────────────────────────────────────────────────")
    return {
        "file": yuv_path,
        "file_size": file_size,
        "total_frames": total_frames,
        "bytes_per_frame": bpf,
        "expected_size": expected,
    }


# ---------------------------------------------------------------------------
# 3.  Compare with the .y4m file
# ---------------------------------------------------------------------------

def analyze_y4m(y4m_path: str, yuv_path: str, total_frames: int) -> dict:
    """Compare the .y4m file size with the companion raw .yuv file.

    Parameters
    ----------
    y4m_path     : str – path to the .y4m file
    yuv_path     : str – path to the raw .yuv file
    total_frames : int – number of frames (from count_frames on the .yuv)

    Returns
    -------
    dict with y4m comparison data
    """
    FRAME_SIZE    = 152_064          # bytes of raw YUV 4:2:0 data per frame
    FRAME_HDR_LEN = 6                # len(b'FRAME\n')

    print()
    print("── Y4M file analysis ──────────────────────────────────────────")

    if not os.path.exists(y4m_path):
        print(f"  Note: y4m file '{y4m_path}' not found, skipping analysis.")
        return {}

    # --- read the y4m stream header (everything up to and including first \n)
    with open(y4m_path, "rb") as fh:
        header_bytes = fh.read(1024)              # read a chunk; header << 1024 B

    newline_pos = header_bytes.index(b"\n")       # first \n position (0-based)
    header_len  = newline_pos + 1                 # include the \n itself
    header_line = header_bytes[:header_len]

    print(f"  Y4M header line : {header_line!r}")
    print(f"  Header length   : {header_len} bytes  (including '\\n')")

    # --- verify the second FRAME marker ─────────────────────────────────────
    # Layout: [header][FRAME\n][frame0_data][FRAME\n][frame1_data]...
    second_marker_offset = header_len + FRAME_HDR_LEN + FRAME_SIZE
    with open(y4m_path, "rb") as fh:
        fh.seek(second_marker_offset)
        second_marker = fh.read(FRAME_HDR_LEN)

    print(f"  Second FRAME marker at offset {second_marker_offset}: "
          f"{second_marker!r}", end="")
    if second_marker == b"FRAME\n":
        print("  ✓")
    else:
        print(f"  ← WARNING: expected b'FRAME\\n'")

    # --- size arithmetic ─────────────────────────────────────────────────────
    expected_y4m_size = header_len + total_frames * (FRAME_HDR_LEN + FRAME_SIZE)
    actual_y4m_size   = os.path.getsize(y4m_path)
    actual_yuv_size   = os.path.getsize(yuv_path)

    overhead          = header_len + FRAME_HDR_LEN * total_frames

    print()
    print(f"  Expected y4m size    : {expected_y4m_size:,} bytes")
    print(f"  Actual   y4m size    : {actual_y4m_size:,} bytes")

    if actual_y4m_size != expected_y4m_size:
        print(f"  ⚠  Mismatch: {actual_y4m_size - expected_y4m_size:+,} bytes "
              f"(frame params or extra data present)")
    else:
        print("  ✓ y4m size matches expected formula")

    diff = actual_y4m_size - actual_yuv_size
    print()
    print(f"  y4m size − yuv size  : {diff:,} bytes")
    print(f"  = header_len + 6 × frames")
    print(f"  = {header_len} + 6 × {total_frames}")
    print(f"  = {overhead:,} bytes")

    if diff == overhead:
        print("  ✓ Difference equals header + per-frame markers  OK")
    else:
        print(f"  ⚠  Difference {diff:,} ≠ overhead {overhead:,}  "
              f"(delta = {diff - overhead:+,})")
    print("──────────────────────────────────────────────────────────────")

    return {
        "file": y4m_path,
        "header_line": header_line.decode("ascii", errors="replace"),
        "header_len": int(header_len),
        "actual_y4m_size": int(actual_y4m_size),
        "expected_y4m_size": int(expected_y4m_size),
        "diff_y4m_yuv": int(diff),
        "overhead": int(overhead),
        "matches": bool(diff == overhead),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part A: Video size and format calculations")
    parser.add_argument("--input", default=config.INPUT_PATH, help=f"Path to input YUV file (default: {config.INPUT_PATH})")
    parser.add_argument("--frames", type=int, default=config.N_FRAMES, help=f"Number of frames to compute total bytes for (default: {config.N_FRAMES})")
    parser.add_argument("--y4m", default=None, help="Path to companion Y4M file (default: derived from --input)")
    parser.add_argument("--out", default="out", help="Directory to save JSON results (default: out)")
    args = parser.parse_args()

    yuv_path = args.input
    n_frames = args.frames
    y4m_path = args.y4m if args.y4m is not None else os.path.splitext(yuv_path)[0] + ".y4m"
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    # 1. Chroma-format table
    stats = compute_format_stats(WIDTH, HEIGHT, n_frames, FPS)
    print_format_table(stats, n_frames, FPS)

    # 2. Verify .yuv file
    yuv_info = verify_yuv_file(yuv_path, stats)

    # 3. Analyse .y4m file
    y4m_info = analyze_y4m(y4m_path, yuv_path, yuv_info["total_frames"])

    # Save results to JSON
    json_path = os.path.join(out_dir, "partA_sizes_results.json")
    results = {
        "formats": stats,
        "yuv": yuv_info,
        "y4m": y4m_info,
        "params": {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "n_frames": n_frames,
        }
    }
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved results to {json_path}")

    print()
    print("Done.")
