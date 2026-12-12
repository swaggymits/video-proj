# Assignment 2 (branch hw2) — AM 2122211: bus, B=8, λ₁=3, loop λ=12, block 4×4
Reuses Assignment 1 prediction unchanged (intra.py, motion.py, io_yuv.py, expgolomb.py, quant.py).
Python: `.venv/bin/python <script>` (numpy, matplotlib, scipy[only stage 1]).

| Stage | Script | What |
|---|---|---|
| 1 | stage1_check_A.py | matrix A, A·Aᵀ=I, vs scipy DCT |
| 2 | stage2_energy.py | energy compaction (residuals vs pixels) |
| 3 | stage3_check.py | quantisation, zig-zag, run-level-last, example block |
| 4 | stage4_entropy.py | entropy, Huffman, Exp-Golomb |
| 5 | stage5_rd.py | PSNR–bits, DCT vs pixel quantiser |
| 6 | stage6_decoder_check.py | decoder from bits, bit-identical |
| 7 | stage7_drift.py | open vs closed loop |
| 8 | stage8_block_trace.py | one block, all intermediate values (Part F) |

Library: dct4.py, codec2.py (zig-zag), hybrid.py (encoder), decoder.py, entropy2.py, runs.py (cache).
Bitstream: intra frame = per block [ue(mode)][cbf][triples]; inter frame = all MVDs (se,se vs median MVP) then all residual blocks [cbf][triples];
triple = ue(run) se(level) 1-bit last. Residual bits = cbf+triples; side = modes/MVDs. Outputs in out/hw2/.
