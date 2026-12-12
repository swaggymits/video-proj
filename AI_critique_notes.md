# Notes for the AI-critique section (kept honestly, as things happened)

Tool: Antigravity agent (Claude) — code for stages 1–8, experiments; explanations/report text still to be written by me.

## What went wrong / was misleading (to be completed with my own words before submission)
1. **Wrong prediction (mine, written in predictions.md, not the agent's code)** — I wrote "DCT vs pixel
   quantiser: PSNR should be about equal at the same Qstep, gap shrinks at Qstep 32". Measured (stage5):
   DCT is 0.3 dB (Q4) → 1.0 dB (Q32) *higher* PSNR at the same Qstep and uses 16–25 % fewer bits
   (Q4: 417.7k vs 507.4k; Q32: 89.1k vs 119.4k bits/frame). The gap does *not* shrink at Q32.
   Reason to check/explain: many DCT coefficients fall in the dead zone (|c|<Q/2) where the error is
   smaller than Q²/12, and energy compaction concentrates the nonzero levels.
2. **Drift magnitude under-predicted**: predicted "a few dB" at Q4; measured -10 dB by frame 9
   (46.9 → 36.9). MSE grows ≈ linearly with frame index (10·log10(t+1) = 10 dB at t=9) = random-walk
   accumulation of independent quantisation errors. At Q32: -8 dB (31.8 → 23.8).
3. **Existing Assignment-1 API is not enough for entropy coding**: `quant.quantize_residual` returns the
   *dequantised* residual (Qstep·round(r/Qstep)), not the integer levels. Reusing it directly would
   have made the run-level-last symbols multiples of Qstep (wrong alphabet, inflated Exp-Golomb lengths).
   Fix: new `hybrid.quant_blocks` returns levels, de-quantised residual is derived from levels.
4. **Float-rounding risk (checked, did not occur)**: encoder and decoder both use the *same* function
   `hybrid.idct_round` (float64 A^T·Y·A, then floor(x+0.5)). Decoder rebuilt only from the bitstream gives
   identical frames (stage 6, sha256 equal, 6 configs). If I had written a separate inverse in the decoder
   a 1-LSB mismatch could appear and then propagate through prediction.
5. Environment: scipy was missing; installed it (only for the DCT comparison in stage 1).

## Still to do
- Add one case where I verified an agent claim against a measurement (e.g. the agent's first version of
  an explanation) — fill in during report writing; do not invent.
