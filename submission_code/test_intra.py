# test_intra.py
# ---------------------------------------------------------------------------
# Assumption: the YUV file is in the current working directory and SEQ_NAME
# below is set to the correct sequence name before running.
# All six test groups are independent; every PASS/FAIL is printed.
# Exit code = number of failed tests (0 = all pass).
# ---------------------------------------------------------------------------

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import numpy as np
import io_yuv
import quant
import intra
import config

parser = argparse.ArgumentParser(description="Tests for intra prediction")
parser.add_argument("--input", default=config.INPUT_PATH, help=f"Path to input YUV file (default: {config.INPUT_PATH})")
parser.add_argument("--frames", type=int, default=config.N_FRAMES, help=f"Total frames parameter (default: {config.N_FRAMES})")
args, unknown = parser.parse_known_args()

YUV_PATH = args.input

failures = 0


def report(name: str, passed: bool, detail: str = "") -> None:
    """Print a PASS/FAIL line and increment the failure counter."""
    global failures
    status = "PASS" if passed else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{status}] {name}{suffix}")
    if not passed:
        failures += 1


# ===========================================================================
# Test 1 – qstep = 1 → lossless reconstruction
# ===========================================================================
print("\n── Test 1: qstep=1 (lossless) ─────────────────────────────────────")

Y0  = io_yuv.read_frame_y(YUV_PATH, 0)
res = intra.encode_intra_frame(Y0, qstep=1)

equal   = np.array_equal(res["recon"], Y0.astype(np.int32))
psnr_v  = io_yuv.psnr(Y0, res["recon"])
is_inf  = psnr_v == float("inf")

report("recon == Y (int32)", equal,
       f"max|diff|={int(np.max(np.abs(res['recon'] - Y0.astype(np.int32))))}")
report("PSNR == inf",        is_inf, f"PSNR={psnr_v}")


# ===========================================================================
# Test 2 – qstep = 8 → max pixel error ≤ 4
# ===========================================================================
print("\n── Test 2: qstep=8 (max pixel error ≤ 4) ──────────────────────────")

res8    = intra.encode_intra_frame(Y0, qstep=8)
diff8   = np.abs(Y0.astype(np.int32) - res8["recon"])
max_err = int(diff8.max())
psnr8   = io_yuv.psnr(Y0, res8["recon"])

print(f"  max |orig - recon| = {max_err}  (must be ≤ 4)")
# Mathematical proof: r = orig - pred, |r - r_hat| ≤ qstep/2 = 4.
# pred + r_hat = orig - (r - r_hat). After clipping:
#   if in [0,255]: error = |r - r_hat| ≤ 4
#   if clipped below 0: orig ≤ 3, error = orig ≤ 3 ≤ 4
#   if clipped above 255: orig ≥ 252, error = 255-orig ≤ 3 ≤ 4
report("max pixel error ≤ 4", max_err <= 4, f"got {max_err}")
print(f"  PSNR(qstep=8) = {psnr8:.4f} dB  (expected roughly 38–39 dB)")


# ===========================================================================
# Test 3 – Decoder consistency
# ===========================================================================
print("\n── Test 3: decoder consistency ─────────────────────────────────────")

for qs, r in [(1, res), (8, res8)]:
    dec = intra.decode_intra_frame(r["modes"], r["r_hat"], Y0.shape)
    ok  = np.array_equal(dec, r["recon"])
    report(f"decode == encode recon (qstep={qs})", ok,
           f"max|diff|={int(np.max(np.abs(dec - r['recon'])))}")


# ===========================================================================
# Test 4 – round_half_away unit tests
# ===========================================================================
print("\n── Test 4: round_half_away ─────────────────────────────────────────")

# Test cases: (input_ratio, expected_int_result)
# r/qstep → round_half_away(r/qstep)
cases = [
    ( 0.50,  1),   # half → round away from zero
    (-0.50, -1),   # negative half → round away (not toward zero)
    ( 1.50,  2),
    ( 2.50,  3),
    (-2.50, -3),
    ( 0.49,  0),   # just below half → round toward zero
]
for val, expected in cases:
    result = int(quant.round_half_away(np.array([val], dtype=np.float64))[0])
    ok     = result == expected
    report(f"round_half_away({val}) == {expected}", ok, f"got {result}")


# ===========================================================================
# Test 5 – Synthetic 8×8 predictor tests
# ===========================================================================
print("\n── Test 5: synthetic 8×8 predictor tests ───────────────────────────")

# ── 5a: Vertical stripe image ──────────────────────────────────────────────
# Columns are constant; rows all look the same.
# Column pattern: [10, 50, 100, 200, 10, 50, 100, 200]
# After encoding row 0, top of block (by=1,bx=0) = recon[3, 0:4] = [10,50,100,200].
# Left = 128 (no left neighbour at bx=0).
# V prediction = [[10,50,100,200], ...] → SAD = 0 (unique minimum).
# H and DC predictions have SAD > 0.

col_vals = np.array([10, 50, 100, 200, 10, 50, 100, 200], dtype=np.uint8)
Y_v = np.zeros((8, 8), dtype=np.uint8)
for j in range(8):
    Y_v[:, j] = col_vals[j]

res_v = intra.encode_intra_frame(Y_v, qstep=1)

# Expected: block (by=1, bx=0) → Vertical mode, SAD = 0
# Expected V prediction for that block (written by hand):
# top = [10, 50, 100, 200]  (row 3 of the encoded first-row block)
expected_v_pred = np.array([
    [ 10,  50, 100, 200],
    [ 10,  50, 100, 200],
    [ 10,  50, 100, 200],
    [ 10,  50, 100, 200],
], dtype=np.int32)

by_test, bx_test = 1, 0
pred_block_v = res_v["pred"][4:8, 0:4]   # pred frame slice for that block

report("vstripe: mode (by=1,bx=0) == V",
       int(res_v["modes"][by_test, bx_test]) == intra.MODE_VERTICAL)
report("vstripe: SAD (by=1,bx=0) == 0",
       int(res_v["sad_best"][by_test, bx_test]) == 0)
report("vstripe: prediction matches expected (by hand)",
       np.array_equal(pred_block_v, expected_v_pred),
       f"\ngot:\n{pred_block_v}\nexpected:\n{expected_v_pred}")

# ── 5b: Horizontal stripe image ────────────────────────────────────────────
# Rows are constant; columns all look the same.
# Row pattern: [10, 50, 100, 200, 10, 50, 100, 200]
# Block (by=0, bx=1): top = [128,128,128,128], left = recon[0:4, 3].
# After encoding block (by=0,bx=0) with qstep=1: recon[0:4, 3] = [10,50,100,200].
# H prediction = [[10,10,10,10],[50,50,50,50],[100,100,100,100],[200,200,200,200]] → SAD=0.
# V and DC predictions have SAD > 0.

row_vals = np.array([10, 50, 100, 200, 10, 50, 100, 200], dtype=np.uint8)
Y_h = np.zeros((8, 8), dtype=np.uint8)
for i in range(8):
    Y_h[i, :] = row_vals[i]

res_h = intra.encode_intra_frame(Y_h, qstep=1)

# Expected: block (by=0, bx=1) → Horizontal mode, SAD = 0
# Expected H prediction for that block (written by hand):
# left = [10, 50, 100, 200]  (column 3 of block (by=0,bx=0) after encoding)
expected_h_pred = np.array([
    [ 10,  10,  10,  10],
    [ 50,  50,  50,  50],
    [100, 100, 100, 100],
    [200, 200, 200, 200],
], dtype=np.int32)

by_test2, bx_test2 = 0, 1
pred_block_h = res_h["pred"][0:4, 4:8]   # pred frame slice for that block

report("hstripe: mode (by=0,bx=1) == H",
       int(res_h["modes"][by_test2, bx_test2]) == intra.MODE_HORIZONTAL)
report("hstripe: SAD (by=0,bx=1) == 0",
       int(res_h["sad_best"][by_test2, bx_test2]) == 0)
report("hstripe: prediction matches expected (by hand)",
       np.array_equal(pred_block_h, expected_h_pred),
       f"\ngot:\n{pred_block_h}\nexpected:\n{expected_h_pred}")

# ── 5c: Constant-200 image ─────────────────────────────────────────────────
# For this 8×8 image every pixel = 200.
#
# Top-left block (by=0,bx=0): top=left=128 → V=H=DC=128 → all SADs identical
#   → TIE → Vertical chosen (lowest mode index = 0).
#
# Interior block (by=1,bx=1): top=left=[200,200,200,200]
#   → V=H=DC=200 → all SADs = 0 → TIE → Vertical chosen (tie rule).
#
# CONCLUSION: for a constant image, the tie rule (lowest mode index)
# selects Vertical on ALL blocks, with SAD = 0 everywhere except the
# top-left block (which has SAD > 0 because neighbours are 128, not 200).

Y_c = np.full((8, 8), 200, dtype=np.uint8)
res_c = intra.encode_intra_frame(Y_c, qstep=1)

report("const200: (by=0,bx=0) mode == V  [tie, all preds=128]",
       int(res_c["modes"][0, 0]) == intra.MODE_VERTICAL)
report("const200: (by=1,bx=1) mode == V  [tie rule, all SADs=0]",
       int(res_c["modes"][1, 1]) == intra.MODE_VERTICAL)
report("const200: (by=1,bx=1) SAD == 0",
       int(res_c["sad_best"][1, 1]) == 0)


# ===========================================================================
# Test 6 – Boundary block at (x=0, y=0)
# ===========================================================================
print("\n── Test 6: boundary block (x=0, y=0) uses 128 for all neighbours ──")

# Independently verify via make_prediction:
top128  = np.full(4, 128, dtype=np.int32)
left128 = np.full(4, 128, dtype=np.int32)

pred_v  = intra.make_prediction(intra.MODE_VERTICAL,   top128, left128)
pred_h  = intra.make_prediction(intra.MODE_HORIZONTAL, top128, left128)
pred_dc = intra.make_prediction(intra.MODE_DC,         top128, left128)

expected_128 = np.full((4, 4), 128, dtype=np.int32)
# DC = (4*128 + 4*128 + 4) // 8 = 1028 // 8 = 128  ✓

report("V  pred at (0,0) == all 128", np.array_equal(pred_v,  expected_128))
report("H  pred at (0,0) == all 128", np.array_equal(pred_h,  expected_128))
report("DC pred at (0,0) == all 128", np.array_equal(pred_dc, expected_128))

# Also verify on the actual encoded frame (using any image)
top_used  = np.full(4, 128, dtype=np.int32)   # no top at y=0
left_used = np.full(4, 128, dtype=np.int32)   # no left at x=0
top_in_frame  = None if Y0.shape[0] == 0 else True   # just check shapes
# Confirm the encoded prediction for frame (0,0) block is consistent
pred_actual = res["pred"][0:4, 0:4]   # from the qstep=1 encode of Y0
# All three modes produce 128 when both neighbours are 128; whichever
# was chosen, the block pred must be all 128.
# (The top-left block of a natural image with top/left = 128 may choose
# any mode; the prediction itself must equal 128 regardless of mode.)
top_ok, left_ok = intra._get_neighbours(np.zeros_like(res["recon"]), 0, 0)
report("_get_neighbours returns [128]*4 for top at y=0",
       np.array_equal(top_ok,  np.full(4, 128, np.int32)))
report("_get_neighbours returns [128]*4 for left at x=0",
       np.array_equal(left_ok, np.full(4, 128, np.int32)))
report("encoded pred[0:4,0:4] == all 128  (all modes give 128)",
       np.array_equal(pred_actual, expected_128),
       f"\ngot:\n{pred_actual}")


# ===========================================================================
# Summary
# ===========================================================================
print()
print("=" * 60)
if failures == 0:
    print("  All tests PASSED.")
else:
    print(f"  {failures} test(s) FAILED.")
print("=" * 60)

sys.exit(failures)

