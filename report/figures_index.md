# Index of Output Figures

This document catalogs every visualization PNG generated during the experiments, stating its relative path, the part of the assignment it belongs to, and a factual caption.

| Figure File Path | Part | Neutral Factual Caption |
| :--- | :---: | :--- |
| `out/frame000_mode_map.png` | Part B | Intra prediction mode map for frame 0 using 4×4 blocks and quantization step Qstep=8, shown alongside original luma frame; modes: Vertical (0, blue), Horizontal (1, orange), DC (2, green). |
| `out/frame000_worst_block.png` | Part B | Full frame and 16×16 zoom crop of the worst intra-predicted block (by=52, bx=13, pixel position (52,208), SAD=1763) for frame 0 with Qstep=8. |
| `out/frame005_mode_map.png` | Part B | Intra prediction mode map for frame 5 using 4×4 blocks and quantization step Qstep=8, shown alongside original luma frame; modes: Vertical (0, blue), Horizontal (1, orange), DC (2, green). |
| `out/frame005_worst_block.png` | Part B | Full frame and 16×16 zoom crop of the worst intra-predicted block (by=51, bx=23, pixel position (92,204), SAD=1596) for frame 5 with Qstep=8. |
| `out/partA_chroma_U_bilinear_mean.png` | Part A | 4:2:0 → 4:4:4 → 4:2:0 chroma round-trip evaluation on U plane (frame 0) using separable bilinear interpolation and 2×2 block averaging; panels show original U, round-tripped U, and absolute pixel difference magnified by 10× (clipped to 255). |
| `out/partC/E1_psnr.png` | Part C | Prediction PSNR (dB) per frame across inter frames t=1..9 under common reference (lambda=0), comparing Full Search (FS), Three-Step Search (TSS), and Zero-Motion-Vector reference. |
| `out/partC/E2_quiver_frame005.png` | Part C | Motion vector fields for frame 5 under common reference (lambda=0, B=8, search range ±16) comparing Full Search (FS, left) and Three-Step Search (TSS, right); arrows indicate displacement vectors (dx, dy), red dots denote zero motion. |
| `out/partC/E3_tss_local_min.png` | Part C | SAD error surface heatmap and search trajectories of FS (global minimum star) vs TSS (numbered candidate evaluation sequence) for the worst local minimum block (frame 7, by=10, bx=29, pixel (232, 80), SAD gap 2914), including original and candidate patches. |
| `out/partC/E4_quiver_frame005.png` | Part C | Motion vector fields for frame 5 under common reference across RDO lambda values (0, 3, 12, 48) with B=8 and Qstep=8, demonstrating field regularization with increasing lambda. |
| `out/partC/E4_rd_scatter.png` | Part C | Rate-Distortion scatter plot showing mean MVD bits per block versus mean SAD per block across lambda values (0, 3, 12, 48) for Full Search and Three-Step Search (lambda=0). |
| `out/partC/E4_smoothness_zoom.png` | Part C | Zoomed 3×3 block motion vector comparison around block (by0=33, bx0=38) between lambda=0 and lambda=48 on frame 1, showing elimination of outlier motion vectors and field regularization. |
