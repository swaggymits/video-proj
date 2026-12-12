# Hybrid Video Encoder (Luma Only) — University Assignment

This repository implements a lightweight hybrid video encoder in Python 3 using only **NumPy** and **Matplotlib**. No video codec libraries (no OpenCV, no ffmpeg bindings, no x264) are used for any image processing, transform, prediction, or compression tasks.

---

## 1. Requirements

- **Python**: 3.9+ (tested with Python 3.9.6)
- **Libraries**:
  - `numpy>=1.20` (requires `numpy.lib.stride_tricks.sliding_window_view`)
  - `matplotlib` (used with headless `Agg` backend)
- **ffmpeg** CLI: Used strictly and exclusively for one-time offline container demuxing (`.y4m` to `.yuv`). No runtime ffmpeg bindings exist in the code.

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 2. Input Data Preparation

The input format expected by the encoder is raw planar YUV 4:2:0, 8-bit, CIF resolution ($352 \times 288$), with no file header.  
Each frame comprises $352 \times 288 = 101{,}376$ bytes of luma ($Y$), followed by $176 \times 144 = 25{,}344$ bytes of chroma $U$, and $25{,}344$ bytes of chroma $V$, totaling exactly **$152{,}064$ bytes per frame**.

To convert an original `.y4m` video into the raw `.yuv` file, use the following exact command:
```bash
ffmpeg -i <seq>_cif.y4m -f rawvideo -pix_fmt yuv420p <seq>_cif.yuv
```
> **Note:** This command-line invocation of `ffmpeg` is the **only** permitted use of ffmpeg in the entire project. All subsequent decoding, processing, interpolation, intra prediction, motion estimation, and reconstruction algorithms are implemented purely in Python and NumPy.

For the assigned sequence (`bus`):
```bash
ffmpeg -i bus_cif.y4m -f rawvideo -pix_fmt yuv420p bus_cif.yuv
```

---

## 3. Assignment Parameters (from `config.py`)

All global parameters are consolidated in [`config.py`](config.py):

| Parameter | Symbol / Key | Value | Description |
| :--- | :---: | :---: | :--- |
| **Registration Number** | `AM` | `2122211` | Student registration number |
| **Alpha parameter** | `ALPHA` | `1` | Last digit of AM: $\alpha = 1 \implies$ sequence `bus` |
| **Beta parameter** | `BETA` | `1` | Penultimate digit of AM: $\beta = 1$ (odd) $\implies B = 8$ |
| **Sequence Name** | `SEQ_NAME` | `bus` | Raw video file base name |
| **Input Path** | `INPUT_PATH` | `bus_cif.yuv` | Path to raw planar YUV 4:2:0 file |
| **Number of Frames** | `N_FRAMES` | `10` | Number of frames processed |
| **Resolution** | `WIDTH` × `HEIGHT` | `352` × `288` | Standard CIF luma resolution |
| **Motion Block Size** | `B` | `8` | $8 \times 8$ block size for motion estimation ($\beta=1$ odd) |
| **Quantization Step** | `QSTEP` | `8` | Uniform residual quantization step |
| **Full Search Half-Range** | `SEARCH_RANGE` | `16` | Maximum displacement: $[-16, +16]$ |
| **Base RDO Lambda** | `LAMBDA_1` | `3` | Base multiplier: $\lambda_1 = 1 + ((1+1) \bmod 4) = 3$ |
| **RDO Lambda Set** | `LAMBDAS` | `[0, 3, 12, 48]` | Evaluated multipliers: $[0, \lambda_1, 4\lambda_1, 16\lambda_1]$ |
| **TSS Step Schedule** | `TSS_STEPS` | `(8, 4, 2, 1)` | Step displacements for Three-Step Search |

---

## 4. Folder Layout

```text
.
├── config.py             # Global configuration parameters
├── io_yuv.py             # Raw YUV I/O and PSNR calculation (NumPy)
├── quant.py              # Uniform quantization and reconstruction helpers
├── intra.py              # 4×4 spatial intra prediction (V, H, DC)
├── expgolomb.py          # Order-0 unsigned (ue) and signed (se) Exp-Golomb codec
├── motion.py             # Full Search & TSS motion estimation, MC, and inter coding
├── partA_sizes.py        # Part A: Chroma format calculations & Y4M container overhead
├── partA_chroma.py       # Part A: 4:2:0 ↔ 4:4:4 chroma subsampling and upsampling
├── partB.py              # Part B: Intra prediction mode maps and energy analysis
├── partC.py              # Part C: Motion estimation, compensation, and RDO experiments
├── test_intra.py         # Unit test suite for intra prediction and quantization
├── test_motion.py        # Unit test suite for Exp-Golomb and motion estimation
├── run_all.py            # Master pipeline orchestrator (runs tests + parts A, B, C)
├── make_report_assets.py # Compiles raw JSON/CSV data into Markdown tables
├── check_deliverables.py # Automated pre-submission verification script
├── make_zip.py           # Clean zip packager for submission
├── oral_prep.md          # Architectural walkthrough and oral exam preparation
├── requirements.txt      # Dependency specification (numpy, matplotlib)
├── out/                  # Output directory for plots, CSVs, and JSON results
│   ├── partA_sizes_results.json
│   ├── partA_chroma_results.json
│   ├── partA_chroma_U_bilinear_mean.png
│   ├── frame000_mode_map.png
│   ├── frame000_worst_block.png
│   ├── frame005_mode_map.png
│   ├── frame005_worst_block.png
│   ├── partB_results.json
│   └── partC/
│       ├── E1_fs_vs_tss.csv
│       ├── E1_psnr.png
│       ├── E2_quiver_frame005.png
│       ├── E3_tss_local_min.png
│       ├── E4_quiver_frame005.png
│       ├── E4_rd_scatter.png
│       ├── E4_smoothness_zoom.png
│       └── partC_results.json
└── report/               # Report assets
    ├── results_tables.md # Generated quantitative tables (pure numbers)
    ├── figures_index.md  # Index of generated plots with factual captions
    ├── report_skeleton.md# 7-page assignment report outline
    └── ai_log.md         # Template log of AI tool usage
```

---

## 5. Execution Guide

### Running Individual Parts

Each script supports `--input` (default `config.INPUT_PATH`) and `--frames` (default `config.N_FRAMES`):

1. **Unit Tests**:
   ```bash
   python test_intra.py
   python test_motion.py
   ```
2. **Part A (Sizes, Overhead, Chroma Subsampling)**:
   ```bash
   python partA_sizes.py
   python partA_chroma.py
   ```
3. **Part B (Intra Prediction & Energies)**:
   ```bash
   python partB.py
   ```
4. **Part C (Motion Estimation & RDO Experiments)**:
   ```bash
   python partC.py
   ```
5. **Generate Report Tables and Figure Index**:
   ```bash
   python make_report_assets.py
   ```
6. **Verify Deliverable Compliance**:
   ```bash
   python check_deliverables.py
   ```

### Running the Entire Suite

To execute all tests and parts sequentially with timing logs:
```bash
python run_all.py
```
To run only the experimental parts (skipping unit tests):
```bash
python run_all.py --skip-tests
```

### Approximate Runtime

The following measured execution times were recorded on macOS (Apple Silicon M-series, Python 3.9):
- `test_intra.py`: ~1.0 s
- `test_motion.py`: ~3.5 s (evaluates synthetic shifts, decoder equivalence, loop parity)
- `partA_sizes.py`: < 0.1 s
- `partA_chroma.py`: ~0.5 s
- `partB.py`: ~1.5 s
- `partC.py`: ~35–40 s (dominated by unvectorized Python loop timing in E1; vectorized FS takes ~0.15 s/frame)
- **Total `run_all.py` pipeline**: **~45–50 seconds**.

All outputs are written to `out/` and `report/`.

---

## 6. Assumptions and Conventions

Every convention below was verified directly against the code implementation:

1. **Rounding Half Away from Zero (`quant.py`)**:
   Residual quantization uses `round_half_away(x) = sign(x) * floor(|x| + 0.5)`. Standard `np.round` (which implements round-half-to-even) is explicitly avoided to ensure deterministic quantization of symmetrical residuals.
2. **Deterministic 32-bit Integer Arithmetic**:
   All image computations, pixel subtraction, spatial prediction, motion compensation, and residual operations are performed in `np.int32` (or `np.int64` for squared energy sums) to prevent silent integer underflow or modulo wraparound. Conversion to `uint8` occurs only for saving/plotting.
3. **Missing Intra Neighbors Default to 128 (`intra.py`)**:
   Boundary blocks missing causal reconstructed neighbors (top boundary $y=0$ or left boundary $x=0$) substitute an array of four 128 samples, as required by the assignment specification.
4. **DC Prediction Rounding (`intra.py`)**:
   DC mode calculates the average of 8 neighbor samples using integer arithmetic: `(sum(top) + sum(left) + 4) // 8`, equivalent to `round_half_away(sum / 8.0)`.
5. **Intra Mode Tie-Breaking Order (`intra.py`)**:
   Candidate intra modes are evaluated in fixed index order: `0: Vertical`, `1: Horizontal`, `2: DC`. A candidate mode replaces the incumbent only if its SAD is strictly lower (`sad < best_sad`), deterministically favoring Vertical on equal costs.
6. **Motion Vector Coordinate Convention (`motion.py`)**:
   Motion vectors are represented as $(dx, dy)$ tuples where $dx$ denotes horizontal column displacement and $dy$ denotes vertical row displacement. A block at pixel $(y, x)$ is predicted from the reference frame as $\text{ref}[y + dy : y + dy + B, x + dx : x + dx + B]$.
7. **Reference Frame Edge Padding (`motion.py`)**:
   Before motion estimation or compensation, reference frames are padded with `SEARCH_RANGE = 16` pixels on all four borders using edge-replication (`np.pad(ref, 16, mode='edge')`). Candidate search positions outside the original frame boundaries read border-clamped pixel values.
8. **Motion Vector Predictor ($\text{MVP}$) Median Rule (`motion.py`)**:
   Component-wise median of three causal neighbors: left (`by, bx-1`), top (`by-1, bx`), and top-right (`by-1, bx+1`). Missing neighbors (at image boundaries) default to $(0, 0)$. Top-right neighbor of the rightmost column (`bx == n_cols - 1`) defaults to $(0, 0)$.
9. **Three-Step Search (TSS) Schedule and Reach (`motion.py`)**:
   TSS executes step sequence $(8, 4, 2, 1)$. The maximum possible displacement along either coordinate axis is $8 + 4 + 2 + 1 = 15$ pixels, ensuring all TSS motion vectors strictly lie within $[-15, +15]$.
10. **Cost Tie-Breaking Rule (`motion.py`)**:
    When two candidate motion vectors produce identical RDO cost $J = \text{SAD} + \lambda R(\text{MVD})$, ties are broken in ascending order of the tuple $(|dx| + |dy|, dy, dx)$, favoring zero motion, then smaller vertical displacement, then smaller horizontal displacement. In vectorized Full Search, this is computed via `np.lexsort((dx, dy, l1, cost))`.
11. **SAD Evaluation Counting (`motion.py`)**:
    - **Full Search (FS)**: Evaluates all $33 \times 33 = 1089$ candidate grid positions for every block (`n_evals = 1089`).
    - **Three-Step Search (TSS)**: Candidate positions are memoized in an evaluation cache. `n_evals` counts unique positions actually computed (`len(cache)`), bounded between 9 and 33.
12. **Vectorization vs Loop Timing (`partC.py`)**:
    - Production Full Search in `estimate_motion_frame` is vectorized across the search window using `numpy.lib.stride_tricks.sliding_window_view`, taking ~0.15 s per frame.
    - Experiment E1 includes a separate Python loop timing test (`full_search_block_loop` vs `tss_block`) evaluating one block at a time to provide an algorithmic comparison free of vectorization disparities.

