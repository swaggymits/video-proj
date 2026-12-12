# Oral Examination Preparation & Codebase Walkthrough

This document provides a technical walkthrough of every Python source file in the hybrid video encoder. It is organized to serve as a reference for oral defense and code inspection.

---

## 1. `config.py`

- **Purpose:** Centralized source of truth for global configuration parameters, sequence paths, block dimensions, quantization parameters, search ranges, and RDO multipliers.
- **Key Variables:**
  - `SEQ_NAME`, `INPUT_PATH`: Base name and file path of raw planar YUV sequence.
  - `N_FRAMES`, `WIDTH`, `HEIGHT`: Video length (10 frames) and CIF spatial resolution ($352 \times 288$).
  - `B`: Macroblock/motion estimation block size ($8 \times 8$, since $\beta=1$ is odd).
  - `SEARCH_RANGE`: Full-search half-range ($\pm 16$ pixels).
  - `QSTEP`: Quantization step size ($8$).
  - `LAMBDAS`: Rate-distortion multipliers $[0, 3, 12, 48]$ ($\lambda_1 = 3$).
  - `TSS_STEPS`: Step sequence for Three-Step Search $(8, 4, 2, 1)$.
- **3 Key Invariants / Conventions:**
  1. *Constants only:* Contains no executable logic or function definitions; safely imported by all other modules.
  2. *Dimension divisibility:* $B=8$ and intra block size $4$ cleanly divide both CIF dimensions ($352 / 8 = 44$, $288 / 8 = 36$; $352 / 4 = 88$, $288 / 4 = 72$).
  3. *Bitrate definition:* Adheres to SI metric $1\text{ Mbit} = 10^6\text{ bits}$ consistently across all scripts.
- **Personalized Parameters:**
  - `AM = "2122211"`, `ALPHA = 1` (`bus`), `BETA = 1` ($B=8$), `LAMBDA_1 = 3`, HW2 loop $\lambda = 12$.

---

## 2. `io_yuv.py`

- **Purpose:** Low-level file I/O for uncompressed planar YUV 4:2:0 files and PSNR quality measurement.
- **Key Functions:**
  - `read_frame_yuv(path, n, width=352, height=288) -> (Y, U, V)`: Reads frame $n$ from raw binary file by byte offset and returns a tuple of 3 uint8 NumPy arrays (`Y` shape $(H, W)$, `U` and `V` shapes $(H/2, W/2)$).
  - `read_frame_y(path, n, width=352, height=288) -> Y`: Reads only the luma plane ($W \times H$ bytes) at offset $n \times 152064$, returning uint8 array of shape $(H, W)$.
  - `count_frames(path, width=352, height=288) -> int`: Divides file size by $152{,}064$ bytes; asserts exact divisibility and returns total integer frame count.
  - `psnr(orig, recon) -> float`: Computes $10 \log_{10}(255^2 / \text{MSE})$ using `int32` difference arithmetic; returns `float('inf')` if MSE is identically zero.
- **3 Key Invariants / Conventions:**
  1. *Exact planar layout:* Frame size is fixed at $W \cdot H + 2 \cdot (W/2 \cdot H/2) = 1.5 \cdot W \cdot H = 152{,}064$ bytes; frame $n$ begins at byte offset $n \cdot 152{,}064$.
  2. *Int32 MSE:* Pixel differences in PSNR calculation are cast to `np.int32` before squaring to prevent 8-bit unsigned overflow.
  3. *Zero MSE boundary:* Identical frames return positive infinity (`float('inf')`) rather than throwing a divide-by-zero exception.
- **Notable / Flagged Items:**
  - Standard `count_frames` enforces strict file size validation; any truncated file raises a `ValueError`.

---

## 3. `quant.py`

- **Purpose:** Scalar uniform deadzone-free residual quantization, integer dequantization, and clipped pixel reconstruction.
- **Key Functions:**
  - `round_half_away(x) -> int / np.ndarray`: Computes $\text{sign}(x) \cdot \lfloor |x| + 0.5 \rfloor$ as `int32`, implementing symmetrical rounding half away from zero.
  - `quantize_residual(r, qstep) -> np.ndarray`: Quantizes `int32` residual array $r$ into $\hat{r} = qstep \cdot \text{round\_half\_away}(r / qstep)$ using exact floating-point division; with $qstep=1$, returns $r$ unchanged.
  - `reconstruct(pred, r_hat) -> np.ndarray`: Computes $\text{clip}(pred + \hat{r}, 0, 255)$ as `int32`.
- **3 Key Invariants / Conventions:**
  1. *Round half away from zero:* Explicitly avoids `np.round` (which rounds half to even, e.g. $0.5 \to 0$), ensuring symmetrical quantization behavior for positive and negative residuals.
  2. *Lossless identity:* When $qstep=1$, residual quantization is mathematical identity ($\hat{r} \equiv r$) and reconstructed pixel values exactly equal input pixels.
  3. *Clipped dynamic range:* Reconstructed values are strictly clipped to the valid 8-bit pixel interval $[0, 255]$ in `int32`.
- **Notable / Flagged Items:**
  - Maximum reconstruction error per pixel is strictly bounded by $\lfloor qstep / 2 \rfloor$ (e.g. $\le 4$ for $Qstep=8$). Clipping can only reduce or maintain this error, never increase it.

---

## 4. `intra.py`

- **Purpose:** Spatial intra frame encoder and decoder using $4 \times 4$ blocks and causal reconstructed neighbors.
- **Key Functions:**
  - `make_prediction(mode, top, left) -> np.ndarray`: Takes mode index $(0, 1, 2)$ and 4-sample neighbor vectors; returns predicted $4 \times 4$ block (`Vertical`: row replication; `Horizontal`: column replication; `DC`: scalar mean rounded half away).
  - `encode_intra_frame(Y, qstep) -> dict`: Processes frame in raster order of $4 \times 4$ blocks, maintaining a running causal reconstructed frame buffer, and returns dictionary containing `'recon'`, `'modes'`, `'sad_best'`, `'residual'`, `'pred'`, and `'r_hat'`.
  - `decode_intra_frame(modes, r_hat_frame, shape) -> np.ndarray`: Reconstructs the luma frame given only transmitted mode indices and quantized residuals by following identical raster-scan neighbor causality.
- **3 Key Invariants / Conventions:**
  1. *Causal reconstructed neighbors only:* Prediction never reads from original image pixels $Y$; it reads strictly from previously reconstructed pixels (`recon`), eliminating encoder-decoder drift.
  2. *Boundary substitution with 128:* When top ($y=0$) or left ($x=0$) neighbors are unavailable, an array of four 128 samples is substituted.
  3. *Deterministic tie-breaking:* Mode search checks `Vertical (0)`, then `Horizontal (1)`, then `DC (2)`; ties are broken in favor of the earliest tested mode (`Vertical`).
- **Notable / Flagged Items:**
  - Raster-scan causality forces sequential block-by-block processing within an intra frame.

---

## 5. `expgolomb.py`

- **Purpose:** Order-0 Exp-Golomb entropy coding for unsigned integers (`ue`) and signed integers (`se`), as specified in H.264.
- **Key Functions:**
  - `ue_len(k) -> int`: Returns bit length $2 \cdot \lfloor \log_2(k+1) \rfloor + 1 = 2 \cdot (k+1).\text{bit\_length}() - 1$.
  - `se_to_ue(v) -> int`: Maps signed integer to unsigned index ($v > 0 \implies 2v-1$; $v \le 0 \implies -2v$).
  - `se_len(v) -> int`: Returns $ue\_len(se\_to\_ue(v))$.
  - `ue_encode(k) / ue_decode(str, pos) -> str / (int, int)`: Binary string encoder and parser for unsigned values.
  - `se_encode(v) / se_decode(str, pos) -> str / (int, int)`: Binary string encoder and parser for signed values.
  - `se_len_table(vmin, vmax) -> np.ndarray`: Fast precomputed vector lookup table of `se_len` over a specified integer range.
- **3 Key Invariants / Conventions:**
  1. *Prefix-free property:* Codewords consist of $M$ leading zeros followed by a `1` and an $M$-bit suffix.
  2. *Zero is 1 bit:* $k=0$ encodes as `'1'` (1 bit); $v=0 \implies se\_to\_ue(0)=0 \implies 1\text{ bit}$.
  3. *Symmetric length:* Negative and positive values of equal magnitude have identical or near-identical length ($se\_len(+1) = 3$, $se\_len(-1) = 3$).
- **Notable / Flagged Items:**
  - `se_len_table` provides substantial vectorization speedup during motion estimation cost map evaluation.

---

## 6. `motion.py`

- **Purpose:** Core inter-frame motion estimation, motion compensation, and sequence-level predictive coding.
- **Key Functions:**
  - `pad_reference(ref) -> np.ndarray`: Pads $(H, W)$ reference by 16 pixels with edge replication, producing $(H+32, W+32)$.
  - `sad_map_full(cur_block, padded_ref, y, x, B) -> np.ndarray`: Vectorized $(33, 33)$ SAD surface computation using `sliding_window_view`.
  - `full_search_block(cur_block, padded_ref, y, x, B, mvp, lam) -> dict`: Evaluates all 1089 candidate vectors; applies tie-breaking via `lexsort` on $(cost, L_1, dy, dx)$.
  - `tss_block(cur_block, padded_ref, y, x, B, mvp, lam, steps) -> dict`: Three-Step Search using step sequence $(8, 4, 2, 1)$ with memoized candidate evaluation.
  - `median_mvp(mv_field, by, bx) -> (mvp_dx, mvp_dy)`: Component-wise median of left, top, and top-right neighbors; missing neighbors yield $(0,0)$.
  - `motion_compensate(ref, mv_field, B) -> np.ndarray`: Synthesizes predicted frame from reference using displacement vectors.
  - `encode_sequence(path, n_frames, B, method, lam, qstep) -> list`: Encodes sequence with Frame 0 as Intra and subsequent frames as Inter ($P$).
- **3 Key Invariants / Conventions:**
  1. *Original block SAD:* Distortion (SAD) is computed strictly between the *original* current block and the *reconstructed* candidate reference block.
  2. *Cost minimization:* Evaluates Lagrangian cost $J = \text{SAD} + \lambda \cdot (se\_len(dx - mvp_x) + se\_len(dy - mvp_y))$.
  3. *TSS coordinate range:* Because steps sum to $8+4+2+1=15$, TSS displacements never exceed $[-15, +15]$, staying strictly within the search range.
- **Notable / Flagged Items:**
  - TSS is greedy and can be trapped in shallow local minima when high-frequency texture or aperture effects mislead step 8.

---

## 7. `partA_sizes.py`

- **Purpose:** Computes theoretical uncompressed storage and bitrates for 4:2:0, 4:2:2, and 4:4:4 chroma formats, verifies raw `.yuv` file sizes, and analyzes `.y4m` container overhead.
- **Key Functions:**
  - `compute_format_stats(width, height, n_frames, fps) -> dict`: Computes bytes per frame, total bytes, and Mbit/s at 30 fps.
  - `verify_yuv_file(yuv_path, stats) -> dict`: Asserts exact match between file size on disk and $N \times 152064$.
  - `analyze_y4m(y4m_path, yuv_path, total_frames) -> dict`: Parses 39-byte ASCII stream header, verifies `FRAME\n` marker at expected byte offset, and computes header and framing overhead.
- **3 Key Invariants / Conventions:**
  1. *SI unit bitrate:* $1\text{ Mbit} = 10^6\text{ bits}$ (not $2^{20}$).
  2. *Exact framing overhead:* Overhead formula is exactly $\text{header\_len} + 6 \times \text{frames}$ bytes.
  3. *Sanity values:* Validates standard CIF frame sizes: 4:2:0 = 152,064 bytes; 4:2:2 = 202,752 bytes; 4:4:4 = 304,128 bytes.
- **Notable / Flagged Items:**
  - Assumes standard Y4M headers without per-frame variable tags.

---

## 8. `partA_chroma.py`

- **Purpose:** Evaluates 4:2:0 $\leftrightarrow$ 4:4:4 chroma conversion loss across 4 combinations: (Nearest/Bilinear upsampling $\times$ Mean/Decimation downsampling).
- **Key Functions:**
  - `upsample_nearest(C)`: $2\times$ replication of each chroma sample into $2 \times 2$ block.
  - `upsample_bilinear(C)`: Separable 1D filter (weights 0.75, 0.25) applied horizontally then vertically, rounded and clipped once at the end.
  - `downsample_mean(C444)`: Averages each $2 \times 2$ quad with rounding $\lfloor \mu + 0.5 \rfloor$.
  - `downsample_decimate(C444)`: Subsamples top-left pixel (`[::2, ::2]`).
  - `run_roundtrip(...)`: Measures PSNR and counts differing pixels between original and round-tripped planes.
- **3 Key Invariants / Conventions:**
  1. *Perfect nearest round-trips:* (Nearest, Mean) and (Nearest, Decimate) both give mathematically exact round-trips ($\text{PSNR} = \infty$).
  2. *Separable bilinear filtering:* Boundary extrapolation replicates edge samples (`clamp`).
  3. *Int32 / Float64 precision:* All filtering runs in `float64` before single final rounding to `int32`.
- **Notable / Flagged Items:**
  - On synthetic test files where chroma planes are flat constant 128, all round-trips yield $\text{PSNR} = \infty$. On natural video, bilinear+mean acts as a spatial low-pass filter, causing subtle edge blurring.

---

## 9. `partB.py`

- **Purpose:** Analyzes $4 \times 4$ intra prediction mode distribution, energy reduction ($E_{orig}$, $E_{mean\_removed}$, $E_{res}$), and worst-predicted block characteristics.
- **Key Functions:**
  - `compute_mode_percentages(modes) -> dict`: Tallies usage of Vertical, Horizontal, and DC modes across all 6,336 blocks.
  - `compute_energies(Y, residual) -> dict`: Accumulates $E_{orig} = \sum Y^2$ (`int64`), $E_{res} = \sum r^2$ (`int64`), and $E_{mean\_rem} = \sum (Y - \mu_{block})^2$ (`float64`).
  - `analyze_worst_block(Y, result, frame_idx, qstep) -> tuple`: Locates block with highest best-SAD and inspects causal neighbor predictions.
- **3 Key Invariants / Conventions:**
  1. *Oracle AC energy:* $E_{mean\_removed}$ subtracts the unquantized float mean of each block, providing an oracle lower bound on spatial prediction.
  2. *Int64 energy accumulation:* Pixel squares are cast to 64-bit integer before summation to prevent 32-bit overflow.
  3. *16×16 zoom clamping:* Worst block visualization clamps the $16 \times 16$ bounding box to image boundaries.
- **Notable / Flagged Items:**
  - $E_{res} / E_{orig}$ measures total signal energy reduction, whereas $E_{res} / E_{mean\_rem}$ measures prediction efficiency relative to block variance.

---

## 10. `partC.py`

- **Purpose:** Executes Part C motion estimation experiments (E1: FS vs TSS, E2: MV quivers, E3: TSS local minimum analysis, E4: RDO closed-loop comparison).
- **Key Functions:**
  - `field_smoothness(mv) -> float`: Computes mean $L_1$ difference of adjacent horizontal and vertical motion vectors.
  - `run_experiments()`: Executes common-reference and closed-loop encoding runs across $\lambda \in [0, 3, 12, 48]$ and TSS.
- **3 Key Invariants / Conventions:**
  1. *Common reference for E1–E3:* Uses the reconstructed frames from closed-loop FS $\lambda=0$ as reference for all methods to ensure identical reference inputs.
  2. *Closed loop for E4:* Each $\lambda$ runs its own independent closed-loop reconstruction chain.
  3. *Unvectorized fair timing:* Measures Python-loop execution time for the first 3 inter frames to provide an algorithmic comparison independent of SIMD/NumPy vectorization.
- **Notable / Flagged Items:**
  - Increasing $\lambda$ trades a small increase in prediction SAD for a large reduction in transmitted MVD bits and produces a regularized motion field.

---

## 11. Test & Support Scripts

- `test_intra.py`: Validates lossless $Qstep=1$, quantization error bound $\le 4$ for $Qstep=8$, decoder equivalence, rounding behavior, and neighbor boundary handling.
- `test_motion.py`: Tests Exp-Golomb codecs, synthetic displacement recovery, vector-loop equivalence, search range limits, and large-$\lambda$ zero-motion collapse.
- `run_all.py`: Orchestrates execution of tests and parts A, B, C; terminates at first failure.
- `make_report_assets.py`: Parses all generated JSON and CSV files and compiles pure-numerical Markdown tables and figure catalogs.
- `check_deliverables.py`: Validates absence of unapproved data files, file existence, configuration consistency, asset integrity, and compilation clean status.
- `make_zip.py`: Archives strictly the code and markdown files into `submission_code.zip`.

