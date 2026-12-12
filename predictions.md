# Predictions (written BEFORE running the Part D / Part E experiments)

AM 2122211 → α=1, β=1, sequence bus, B=8, λ₁=3, loop λ=12. Blocks 4×4, Qstep ∈ {4, 8, 16, 32}.
Written 2026-12-12, before any energy-compaction / rate / drift measurement.

## Part D
1. **Does the DCT reduce residual energy?** No. The transform is orthonormal, so total energy
   (Parseval) is unchanged: sum(Y²) = sum(X²). It only *redistributes* energy.
2. **Energy compaction.** I expect the first 3–6 zig-zag coefficients of a 4×4 block to hold
   about 90–95 % of the energy for original pixels (smooth content, big DC), and noticeably
   less compaction (~60–80 % in the first 6) for inter residuals, which are close to noise
   with some edges. Intra residuals are in between. Compaction is relatively *better* for pixels
   in absolute %, since the DC dominates; but the residual has far less total energy to begin with.
3. **DCT vs temporary (pixel-domain) quantiser.** I expect the DCT curve to be better
   (higher PSNR at equal bits) at small/medium Qstep (4, 8, 16), because many high-frequency
   coefficients quantise to zero and form long zero runs. At Qstep=32 I expect the gap to
   shrink or even reverse slightly, because the residual is already small and almost everything
   becomes zero in both domains. (Note: with an orthonormal DCT the quantisation error energy is the same
   in both domains for the same Qstep, so PSNR for the same Qstep should be similar; the gain is in bits.)
4. **Entropy.** Huffman avg length ≥ entropy, within 1 bit (expect +0.02..0.1 bit/symbol over entropy).
   Huffman < Exp-Golomb on this sequence, since the symbol distribution is skewed but not exactly the
   geometric-like law that Exp-Golomb is optimal for (e.g. the (run=0, level=±1, last=0) symbol is very frequent).
5. **Bits per frame** drop roughly 2× each time Qstep doubles at the small end, with diminishing returns later.

## Part E
1. **Decoder bit-identical** to the encoder reconstruction: yes, if all arithmetic in the loop is
   deterministic (I will use integer-valued rounding checks; risk: floating point differences in the
   inverse DCT between encoder and decoder → must share exactly the same function).
2. **Drift experiment** (prediction from ORIGINAL frames, decoder uses reconstructed):
   PSNR starts equal to the closed-loop version at frame 0 (intra) and then *decays* with frame number
   because the quantisation error accumulates (decoder prediction differs from encoder prediction).
   Closed-loop stays flat. Qstep effect: small Qstep (4) → slow, small drift (a few dB over 10 frames);
   large Qstep (32) → much faster and larger loss (several dB, possibly >5 dB by frame 9).
