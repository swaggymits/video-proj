# Experimental Results Tables

This document contains all numerical results produced by the experimental pipeline. Numbers only, no interpretation.

## Part A: Video Sizes, Container Overhead, and Chroma Subsampling

### Table A.1: Chroma Format Storage and Bit-rate Comparison (CIF 352×288, 30 fps)

| Format | Bytes / Frame | Total Bytes (N frames) | Bit Rate (Mbit/s at 30 fps) |
| :--- | :---: | :---: | :---: |
| **4:2:0** | 152,064 | 1,520,640 | 36.4954 |
| **4:2:2** | 202,752 | 2,027,520 | 48.6605 |
| **4:4:4** | 304,128 | 3,041,280 | 72.9907 |

### Table A.2: Container Overhead — Raw YUV 4:2:0 vs Y4M

| Metric | Value |
| :--- | :---: |
| Sequence File | `bus_cif.yuv` |
| Total Frames in File | 150 |
| Raw YUV File Size | 22,809,600 bytes |
| Y4M File Size | 22,810,538 bytes |
| Y4M Header Length | 38 bytes |
| Expected Y4M Size | 22,810,538 bytes |
| Difference (Y4M − YUV) | 938 bytes |
| Overhead Formula (`header_len + 6 × frames`) | 938 bytes |
| Exact Match (`diff == overhead`) | True |

### Table A.3: 4:2:0 → 4:4:4 → 4:2:0 Chroma Round-Trip Evaluation (Frame 0)

| Upsample Method | Downsample Method | Plane | PSNR (dB) | Differing Pixels | Differing % | Max |Δ| |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| nearest | mean | U | inf | 0 | 0.00% | 0 |
| nearest | mean | V | inf | 0 | 0.00% | 0 |
| nearest | decimate | U | inf | 0 | 0.00% | 0 |
| nearest | decimate | V | inf | 0 | 0.00% | 0 |
| bilinear | mean | U | 50.3297 | 9,006 | 35.54% | 9 |
| bilinear | mean | V | 49.5770 | 6,692 | 26.40% | 12 |
| bilinear | decimate | U | 47.4963 | 11,537 | 45.52% | 15 |
| bilinear | decimate | V | 46.5483 | 7,656 | 30.21% | 19 |

### Table A.4: Top-5 Largest Differences for (Bilinear, Mean) on U (Frame 0)

| Rank | Position (Row, Col) | Original Sample | Round-Tripped Sample | |Δ| |
| :---: | :---: | :---: | :---: | :---: |
| 1 | (120, 151) | 188 | 179 | 9 |
| 2 | (117, 149) | 81 | 90 | 9 |
| 3 | (116, 149) | 86 | 95 | 9 |
| 4 | (115, 151) | 186 | 177 | 9 |
| 5 | (122, 151) | 185 | 176 | 9 |

## Part B: Intra Prediction and Energy Analysis (4×4 Blocks, Qstep=8)

### Table B.1: Intra Prediction Mode Distribution

| Frame | Vertical % (count) | Horizontal % (count) | DC % (count) | Total Blocks |
| :---: | :---: | :---: | :---: | :---: |
| Frame 0 | 34.42% (2181) | 35.76% (2266) | 29.81% (1889) | 6336 |
| Frame 5 | 34.25% (2170) | 35.89% (2274) | 29.86% (1892) | 6336 |

### Table B.2: Energy Analysis, Ratios, and Quality

| Frame | $E_{orig}$ | $E_{mean\_removed}$ | $E_{res}$ | $E_{res} / E_{orig}$ | $E_{res} / E_{mean\_rem}$ | Recon PSNR (dB) | Avg Best SAD |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frame 0 | 722,139,889 | 48,784,426.9 | 34,203,569 | 0.047364 | 0.701117 | 40.9489 | 164.35 |
| Frame 5 | 715,843,172 | 50,038,013.8 | 35,444,258 | 0.049514 | 0.708347 | 40.9734 | 165.96 |

### Table B.3: Worst Block Analysis (Highest Best-SAD)

| Frame | Block (by, bx) | Pixel (x, y) | Chosen Mode | Best SAD | Vertical SAD | Horizontal SAD | DC SAD |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frame 0 | (52, 13) | (52, 208) | Vertical | 1763 | 1763 | 2379 | 2115 |
| Frame 5 | (51, 23) | (92, 204) | Horizontal | 1596 | 2200 | 1596 | 1844 |

## Part C: Motion Estimation, Compensation, and Rate-Distortion Optimization

### Table C.1: E1 Motion Estimation Comparison — Full Search vs Three-Step Search (Common Reference, $\lambda=0$)

| Frame | FS Evals/Blk | TSS Evals/Blk | PSNR Pred FS (dB) | PSNR Pred TSS (dB) | PSNR Pred Zero (dB) | Mean SAD FS | Mean SAD TSS | TSS Worse Blocks |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frame 1 | 1089 | 33.0 | 27.5737 | 24.8347 | 17.7510 | 398.28 | 545.67 | 749 |
| Frame 2 | 1089 | 33.0 | 27.4211 | 24.5530 | 17.7217 | 394.15 | 547.27 | 787 |
| Frame 3 | 1089 | 33.0 | 27.1843 | 24.2842 | 17.5018 | 400.92 | 559.76 | 778 |
| Frame 4 | 1089 | 33.0 | 26.9731 | 23.9075 | 17.3843 | 406.79 | 583.93 | 827 |
| Frame 5 | 1089 | 33.0 | 27.0433 | 23.9185 | 17.3097 | 405.71 | 586.49 | 842 |
| Frame 6 | 1089 | 33.0 | 26.9870 | 23.8820 | 17.2251 | 401.96 | 580.86 | 822 |
| Frame 7 | 1089 | 33.0 | 27.1374 | 24.1143 | 17.1408 | 398.70 | 570.50 | 788 |
| Frame 8 | 1089 | 33.0 | 27.4888 | 24.1691 | 17.0884 | 392.53 | 569.52 | 827 |
| Frame 9 | 1089 | 33.0 | 26.2295 | 23.5426 | 16.7918 | 409.12 | 590.25 | 837 |

### Table C.2: E1 Fair Timing Comparison (Python Loops, Frames 1–3)

| Frame | FS Loop Time (ms) | TSS Loop Time (ms) | Speedup Ratio | FS Time/Block (ms) | TSS Time/Block (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Frame 1 | 4650.6 | 164.1 | 28.33× | 2.94 | 0.10 |
| Frame 2 | 4529.1 | 164.6 | 27.51× | 2.86 | 0.10 |
| Frame 3 | 4632.1 | 166.3 | 27.86× | 2.92 | 0.10 |

### Table C.3: E4 Rate-Distortion Optimization (RDO) Summary across Lambdas (Closed-Loop)

| Configuration | Mean R(MVD) (bits) | Total MV bits/frame | % Zero MVD | Mean $|\text{MVD}|_1$ | Mean SAD | PSNR Pred (dB) | PSNR Recon (dB) | Field Smoothness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FS lam=0** | 4.92 | 7797.1 | 56.5% | 7.65 | 400.91 | 27.1154 | 40.9752 | 3.702 |
| **FS lam=3** | 4.25 | 6728.0 | 62.8% | 7.39 | 401.97 | 27.0947 | 40.9526 | 2.801 |
| **FS lam=12** | 3.64 | 5758.2 | 71.6% | 7.12 | 406.91 | 27.0088 | 40.9062 | 2.008 |
| **FS lam=48** | 2.92 | 4622.4 | 81.4% | 6.55 | 434.65 | 26.4327 | 40.8647 | 1.157 |
| **TSS lam=0** | 8.63 | 13673.6 | 24.5% | 8.85 | 571.41 | 24.1311 | 40.9479 | 8.183 |

### Table C.4: E3 Top TSS Local Minimum Trap Blocks (Highest $\text{SAD}_{\text{TSS}} - \text{SAD}_{\text{FS}}$)

| Rank | Frame | Block Row (`by`) | Block Col (`bx`) | Pixel Position $(x, y)$ | SAD Gap (TSS − FS) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Frame 7 | 10 | 29 | (232, 80) | 2,914 |
| 2 | Frame 3 | 31 | 7 | (56, 248) | 2,529 |
| 3 | Frame 9 | 21 | 27 | (216, 168) | 2,423 |
| 4 | Frame 4 | 31 | 8 | (64, 248) | 2,362 |
| 5 | Frame 2 | 31 | 6 | (48, 248) | 2,345 |

### Table C.5: E4 3×3 Neighborhood with Largest Smoothness Decrease ($\lambda=0 \to \lambda=48$)

| Block (`by`, `bx`) | Pixel Position $(x, y)$ | MV ($\lambda=0$) | SAD ($\lambda=0$) | Bits ($\lambda=0$) | MV ($\lambda=48$) | SAD ($\lambda=48$) | Bits ($\lambda=48$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
*(Top-left corner at block `by0=33, bx0=38`; smoothness decrease = 17.833)*

| (33, 38) | (304, 264) | (-6, 1) | 329 | 10 | (-6, 1) | 313 | 10 |
| (33, 39) | (312, 264) | (13, 0) | 344 | 10 | (-5, 1) | 460 | 10 |
| (33, 40) | (320, 264) | (-5, 1) | 175 | 10 | (-5, 1) | 171 | 10 |
| (34, 38) | (304, 272) | (13, 0) | 222 | 10 | (-5, 1) | 228 | 10 |
| (34, 39) | (312, 272) | (14, 15) | 338 | 18 | (-5, 1) | 692 | 10 |
| (34, 40) | (320, 272) | (-5, 2) | 139 | 12 | (-5, 1) | 153 | 10 |
| (35, 38) | (304, 280) | (10, 7) | 189 | 16 | (-5, 1) | 243 | 10 |
| (35, 39) | (312, 280) | (13, -8) | 397 | 18 | (-5, 1) | 711 | 10 |
| (35, 40) | (320, 280) | (-7, 6) | 160 | 14 | (-5, 1) | 180 | 10 |
