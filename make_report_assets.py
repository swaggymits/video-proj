# make_report_assets.py — Generates report tables and figure index from experiment results
# Assumptions:
#   - Reads JSON and CSV output files from out/ and out/partC/.
#   - Writes report/results_tables.md with pure quantitative tables (numbers only, no interpretation).
#   - Writes report/figures_index.md listing every PNG in out/ with a neutral factual caption.
#   - All paths are relative and self-contained.

import os
import glob
import json
import csv
import sys


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as fh:
        return json.load(fh)


def generate_tables(out_dir="out", report_dir="report"):
    os.makedirs(report_dir, exist_ok=True)
    tables_path = os.path.join(report_dir, "results_tables.md")

    # Load data
    partA_sizes = load_json(os.path.join(out_dir, "partA_sizes_results.json"))
    partA_chroma = load_json(os.path.join(out_dir, "partA_chroma_results.json"))
    partB = load_json(os.path.join(out_dir, "partB_results.json"))
    partC = load_json(os.path.join(out_dir, "partC", "partC_results.json"))

    lines = []
    lines.append("# Experimental Results Tables")
    lines.append("")
    lines.append("This document contains all numerical results produced by the experimental pipeline. Numbers only, no interpretation.")
    lines.append("")

    # =========================================================================
    # Part A Tables
    # =========================================================================
    lines.append("## Part A: Video Sizes, Container Overhead, and Chroma Subsampling")
    lines.append("")

    # Table A1: Format sizes
    lines.append("### Table A.1: Chroma Format Storage and Bit-rate Comparison (CIF 352×288, 30 fps)")
    lines.append("")
    lines.append("| Format | Bytes / Frame | Total Bytes (N frames) | Bit Rate (Mbit/s at 30 fps) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    if partA_sizes and "formats" in partA_sizes:
        for fmt, s in partA_sizes["formats"].items():
            lines.append(f"| **{fmt}** | {s['bytes_per_frame']:,} | {s['total_bytes']:,} | {s['mbit_per_sec']:.4f} |")
    else:
        lines.append("| *Data not found* | | | |")
    lines.append("")

    # Table A2: Y4M vs YUV
    lines.append("### Table A.2: Container Overhead — Raw YUV 4:2:0 vs Y4M")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :---: |")
    if partA_sizes and "yuv" in partA_sizes and "y4m" in partA_sizes:
        yuv = partA_sizes["yuv"]
        y4m = partA_sizes["y4m"]
        lines.append(f"| Sequence File | `{yuv.get('file', '')}` |")
        lines.append(f"| Total Frames in File | {yuv.get('total_frames', 0)} |")
        lines.append(f"| Raw YUV File Size | {yuv.get('file_size', 0):,} bytes |")
        lines.append(f"| Y4M File Size | {y4m.get('actual_y4m_size', 0):,} bytes |")
        lines.append(f"| Y4M Header Length | {y4m.get('header_len', 0)} bytes |")
        lines.append(f"| Expected Y4M Size | {y4m.get('expected_y4m_size', 0):,} bytes |")
        lines.append(f"| Difference (Y4M − YUV) | {y4m.get('diff_y4m_yuv', 0):,} bytes |")
        lines.append(f"| Overhead Formula (`header_len + 6 × frames`) | {y4m.get('overhead', 0):,} bytes |")
        lines.append(f"| Exact Match (`diff == overhead`) | {y4m.get('matches', False)} |")
    else:
        lines.append("| *Data not found* | |")
    lines.append("")

    # Table A3: Chroma round-trip
    lines.append("### Table A.3: 4:2:0 → 4:4:4 → 4:2:0 Chroma Round-Trip Evaluation (Frame 0)")
    lines.append("")
    lines.append("| Upsample Method | Downsample Method | Plane | PSNR (dB) | Differing Pixels | Differing % | Max |Δ| |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    if partA_chroma and "results" in partA_chroma:
        for r in partA_chroma["results"]:
            psnr_val = f"{r['psnr']:.4f}" if isinstance(r['psnr'], (int, float)) else str(r['psnr'])
            lines.append(f"| {r['upsample']} | {r['downsample']} | {r['plane']} | {psnr_val} | {r['differing_pixels']:,} | {r['pct_differing']:.2f}% | {r['max_diff']} |")
    else:
        lines.append("| *Data not found* | | | | | | |")
    lines.append("")

    # Table A4: Top-5 differences U plane
    lines.append("### Table A.4: Top-5 Largest Differences for (Bilinear, Mean) on U (Frame 0)")
    lines.append("")
    lines.append("| Rank | Position (Row, Col) | Original Sample | Round-Tripped Sample | |Δ| |")
    lines.append("| :---: | :---: | :---: | :---: | :---: |")
    if partA_chroma and "top5_diffs_U_bilinear_mean" in partA_chroma:
        for rank, diff_item in enumerate(partA_chroma["top5_diffs_U_bilinear_mean"], 1):
            lines.append(f"| {rank} | ({diff_item['row']}, {diff_item['col']}) | {diff_item['original']} | {diff_item['round_trip']} | {diff_item['diff']} |")
    else:
        lines.append("| *Data not found* | | | | |")
    lines.append("")

    # =========================================================================
    # Part B Tables
    # =========================================================================
    lines.append("## Part B: Intra Prediction and Energy Analysis (4×4 Blocks, Qstep=8)")
    lines.append("")

    # Table B1: Mode distribution
    lines.append("### Table B.1: Intra Prediction Mode Distribution")
    lines.append("")
    lines.append("| Frame | Vertical % (count) | Horizontal % (count) | DC % (count) | Total Blocks |")
    lines.append("| :---: | :---: | :---: | :---: | :---: |")
    if partB:
        for fkey, fdict in partB.items():
            m = fdict["mode_stats"]
            fnum = fdict["frame"]
            v_str = f"{m['Vertical']['pct']:.2f}% ({m['Vertical']['count']})"
            h_str = f"{m['Horizontal']['pct']:.2f}% ({m['Horizontal']['count']})"
            dc_str = f"{m['DC']['pct']:.2f}% ({m['DC']['count']})"
            lines.append(f"| Frame {fnum} | {v_str} | {h_str} | {dc_str} | {m['Vertical']['total']} |")
    else:
        lines.append("| *Data not found* | | | | |")
    lines.append("")

    # Table B2: Energies and Ratios
    lines.append("### Table B.2: Energy Analysis, Ratios, and Quality")
    lines.append("")
    lines.append("| Frame | $E_{orig}$ | $E_{mean\\_removed}$ | $E_{res}$ | $E_{res} / E_{orig}$ | $E_{res} / E_{mean\\_rem}$ | Recon PSNR (dB) | Avg Best SAD |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    if partB:
        for fkey, fdict in partB.items():
            e = fdict["energies"]
            lines.append(f"| Frame {fdict['frame']} | {e['E_orig']:,} | {e['E_mean_removed']:,.1f} | {e['E_res']:,} | {e['E_res_over_E_orig']:.6f} | {e['E_res_over_E_mean_rem']:.6f} | {fdict['psnr_recon']:.4f} | {fdict['avg_sad']:.2f} |")
    else:
        lines.append("| *Data not found* | | | | | | | |")
    lines.append("")

    # Table B3: Worst blocks
    lines.append("### Table B.3: Worst Block Analysis (Highest Best-SAD)")
    lines.append("")
    lines.append("| Frame | Block (by, bx) | Pixel (x, y) | Chosen Mode | Best SAD | Vertical SAD | Horizontal SAD | DC SAD |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    if partB:
        for fkey, fdict in partB.items():
            wb = fdict["worst_block"]
            ms = wb["mode_sads"]
            lines.append(f"| Frame {fdict['frame']} | ({wb['by']}, {wb['bx']}) | ({wb['px']}, {wb['py']}) | {wb['chosen_mode']} | {wb['sad']} | {ms.get('Vertical', '-')} | {ms.get('Horizontal', '-')} | {ms.get('DC', '-')} |")
    else:
        lines.append("| *Data not found* | | | | | | | |")
    lines.append("")

    # =========================================================================
    # Part C Tables
    # =========================================================================
    lines.append("## Part C: Motion Estimation, Compensation, and Rate-Distortion Optimization")
    lines.append("")

    # Table C1: E1 Comparison Table
    lines.append("### Table C.1: E1 Motion Estimation Comparison — Full Search vs Three-Step Search (Common Reference, $\\lambda=0$)")
    lines.append("")
    lines.append("| Frame | FS Evals/Blk | TSS Evals/Blk | PSNR Pred FS (dB) | PSNR Pred TSS (dB) | PSNR Pred Zero (dB) | Mean SAD FS | Mean SAD TSS | TSS Worse Blocks |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    if partC and "E1" in partC:
        for row in partC["E1"]:
            lines.append(f"| Frame {row['frame']} | {row['mean_n_evals_fs']:.0f} | {row['mean_n_evals_tss']:.1f} | {row['psnr_pred_fs']:.4f} | {row['psnr_pred_tss']:.4f} | {row['psnr_pred_zero']:.4f} | {row['mean_sad_fs']:.2f} | {row['mean_sad_tss']:.2f} | {row['n_tss_worse']} |")
    else:
        lines.append("| *Data not found* | | | | | | | | |")
    lines.append("")

    # Table C2: Timing comparison
    lines.append("### Table C.2: E1 Fair Timing Comparison (Python Loops, Frames 1–3)")
    lines.append("")
    lines.append("| Frame | FS Loop Time (ms) | TSS Loop Time (ms) | Speedup Ratio | FS Time/Block (ms) | TSS Time/Block (ms) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    if partC and "E1_timing" in partC:
        B = partC.get("config", {}).get("B", 8)
        n_blocks = (288 // B) * (352 // B)
        for row in partC["E1_timing"]:
            fs_blk = row['t_fs_ms'] / n_blocks
            tss_blk = row['t_tss_ms'] / n_blocks
            lines.append(f"| Frame {row['frame']} | {row['t_fs_ms']:.1f} | {row['t_tss_ms']:.1f} | {row['ratio']:.2f}× | {fs_blk:.2f} | {tss_blk:.2f} |")
    else:
        lines.append("| *Data not found* | | | | | |")
    lines.append("")

    # Table C3: E4 Lambda Table
    lines.append("### Table C.3: E4 Rate-Distortion Optimization (RDO) Summary across Lambdas (Closed-Loop)")
    lines.append("")
    lines.append("| Configuration | Mean R(MVD) (bits) | Total MV bits/frame | % Zero MVD | Mean $|\\text{MVD}|_1$ | Mean SAD | PSNR Pred (dB) | PSNR Recon (dB) | Field Smoothness |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    if partC and "E4" in partC:
        for row in partC["E4"]:
            lines.append(f"| **{row['label']}** | {row['mean_mvd_bits']:.2f} | {row['total_mv_bits_per_frame']:.1f} | {row['pct_zero_mvd']:.1f}% | {row['mean_l1_mv']:.2f} | {row['mean_sad']:.2f} | {row['mean_psnr_pred']:.4f} | {row['mean_psnr_recon']:.4f} | {row['mean_smoothness']:.3f} |")
    else:
        lines.append("| *Data not found* | | | | | | | | |")
    lines.append("")

    # Table C4: TSS Local Minima Traps
    lines.append("### Table C.4: E3 Top TSS Local Minimum Trap Blocks (Highest $\\text{SAD}_{\\text{TSS}} - \\text{SAD}_{\\text{FS}}$)")
    lines.append("")
    lines.append("| Rank | Frame | Block Row (`by`) | Block Col (`bx`) | Pixel Position $(x, y)$ | SAD Gap (TSS − FS) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    if partC and "E3_top5" in partC:
        B = partC.get("config", {}).get("B", 16)
        for rank, trap in enumerate(partC["E3_top5"], 1):
            t_fr, by_t, bx_t, gap = trap
            lines.append(f"| {rank} | Frame {t_fr} | {by_t} | {bx_t} | ({bx_t * B}, {by_t * B}) | {gap:,} |")
    else:
        lines.append("| *Data not found* | | | | | |")
    lines.append("")

    # Table C5: 3x3 Smoothness Region
    lam_max_val = 48
    if partC and "config" in partC and "LAMBDAS" in partC["config"]:
        lam_max_val = max(partC["config"]["LAMBDAS"])
    lines.append(f"### Table C.5: E4 3×3 Neighborhood with Largest Smoothness Decrease ($\\lambda=0 \\to \\lambda={lam_max_val}$)")
    lines.append("")
    lines.append(f"| Block (`by`, `bx`) | Pixel Position $(x, y)$ | MV ($\\lambda=0$) | SAD ($\\lambda=0$) | Bits ($\\lambda=0$) | MV ($\\lambda={lam_max_val}$) | SAD ($\\lambda={lam_max_val}$) | Bits ($\\lambda={lam_max_val}$) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    if partC and "E4_smoothness_region" in partC:
        B = partC.get("config", {}).get("B", 16)
        region = partC["E4_smoothness_region"]
        lines.append(f"*(Top-left corner at block `by0={region['by0']}, bx0={region['bx0']}`; smoothness decrease = {region['decrease']:.3f})*")
        lines.append("")
        for b in region.get("blocks", []):
            px, py = b["bx"] * B, b["by"] * B
            mv0_str = f"({b['mv0'][0]}, {b['mv0'][1]})"
            mvM_str = f"({b['mv_max'][0]}, {b['mv_max'][1]})"
            lines.append(f"| ({b['by']}, {b['bx']}) | ({px}, {py}) | {mv0_str} | {b['sad0']} | {b['r0']} | {mvM_str} | {b['sad_max']} | {b['r_max']} |")
    else:
        lines.append("| *Data not found* | | | | | | | |")
    lines.append("")

    with open(tables_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"Generated {tables_path}")


def generate_figures_index(out_dir="out", report_dir="report"):
    os.makedirs(report_dir, exist_ok=True)
    index_path = os.path.join(report_dir, "figures_index.md")

    png_files = sorted(glob.glob(os.path.join(out_dir, "**", "*.png"), recursive=True))

    lines = []
    lines.append("# Index of Output Figures")
    lines.append("")
    lines.append("This document catalogs every visualization PNG generated during the experiments, stating its relative path, the part of the assignment it belongs to, and a factual caption.")
    lines.append("")
    lines.append("| Figure File Path | Part | Neutral Factual Caption |")
    lines.append("| :--- | :---: | :--- |")

    captions = {
        "partA_chroma_U_bilinear_mean.png": (
            "Part A",
            "4:2:0 → 4:4:4 → 4:2:0 chroma round-trip evaluation on U plane (frame 0) using separable bilinear interpolation and 2×2 block averaging; panels show original U, round-tripped U, and absolute pixel difference magnified by 10× (clipped to 255)."
        ),
        "frame000_mode_map.png": (
            "Part B",
            "Intra prediction mode map for frame 0 using 4×4 blocks and quantization step Qstep=8, shown alongside original luma frame; modes: Vertical (0, blue), Horizontal (1, orange), DC (2, green)."
        ),
        "frame000_worst_block.png": (
            "Part B",
            "Full frame and 16×16 zoom crop of the worst intra-predicted block (by=52, bx=13, pixel position (52,208), SAD=1763) for frame 0 with Qstep=8."
        ),
        "frame005_mode_map.png": (
            "Part B",
            "Intra prediction mode map for frame 5 using 4×4 blocks and quantization step Qstep=8, shown alongside original luma frame; modes: Vertical (0, blue), Horizontal (1, orange), DC (2, green)."
        ),
        "frame005_worst_block.png": (
            "Part B",
            "Full frame and 16×16 zoom crop of the worst intra-predicted block (by=51, bx=23, pixel position (92,204), SAD=1596) for frame 5 with Qstep=8."
        ),
        "E1_psnr.png": (
            "Part C",
            "Prediction PSNR (dB) per frame across inter frames t=1..9 under common reference (lambda=0), comparing Full Search (FS), Three-Step Search (TSS), and Zero-Motion-Vector reference."
        ),
        "E2_quiver_frame005.png": (
            "Part C",
            "Motion vector fields for frame 5 under common reference (lambda=0, B=8, search range ±16) comparing Full Search (FS, left) and Three-Step Search (TSS, right); arrows indicate displacement vectors (dx, dy), red dots denote zero motion."
        ),
        "E3_tss_local_min.png": (
            "Part C",
            "SAD error surface heatmap and search trajectories of FS (global minimum star) vs TSS (numbered candidate evaluation sequence) for the worst local minimum block (frame 7, by=10, bx=29, pixel (232, 80), SAD gap 2914), including original and candidate patches."
        ),
        "E4_quiver_frame005.png": (
            "Part C",
            "Motion vector fields for frame 5 under common reference across RDO lambda values (0, 3, 12, 48) with B=8 and Qstep=8, demonstrating field regularization with increasing lambda."
        ),
        "E4_smoothness_zoom.png": (
            "Part C",
            "Zoomed 3×3 block motion vector comparison around block (by0=33, bx0=38) between lambda=0 and lambda=48 on frame 1, showing elimination of outlier motion vectors and field regularization."
        ),
        "E4_rd_scatter.png": (
            "Part C",
            "Rate-Distortion scatter plot showing mean MVD bits per block versus mean SAD per block across lambda values (0, 3, 12, 48) for Full Search and Three-Step Search (lambda=0)."
        ),
    }

    for p in png_files:
        basename = os.path.basename(p)
        part, caption = captions.get(basename, ("Part C" if "partC" in p else "Part A/B", f"Visualisation asset: {basename}"))
        lines.append(f"| `{p}` | {part} | {caption} |")

    lines.append("")
    with open(index_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"Generated {index_path}")


if __name__ == "__main__":
    generate_tables()
    generate_figures_index()

