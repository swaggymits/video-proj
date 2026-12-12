# test_motion.py — Tests for Part C (motion estimation + Exp-Golomb)
# Assumptions:
#   Uses the synthetic foreman_cif.yuv (10 frames, luma only meaningful).
#   All test groups are deterministic (rng seed = 0).
#   Tests T2–T9 require config.py and motion.py in the same directory.
#   Test uses .venv/bin/python; ensure numpy >= 1.20 for sliding_window_view.

import sys
import numpy as np

import io_yuv
import quant
from expgolomb import (ue_encode, ue_decode, ue_len,
                       se_to_ue, se_len, se_encode, se_decode,
                       se_len_table)
from motion import (pad_reference, sad_map_full, sad_single,
                    full_search_block, full_search_block_loop, tss_block,
                    median_mvp, estimate_motion_frame,
                    motion_compensate, encode_inter_frame, decode_inter_frame,
                    encode_sequence)
from config import INPUT_PATH as DEFAULT_INPUT_PATH, N_FRAMES as DEFAULT_N_FRAMES, B, SEARCH_RANGE, QSTEP, TSS_STEPS
import argparse

parser = argparse.ArgumentParser(description="Tests for Part C (motion estimation + Exp-Golomb)")
parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help=f"Path to input YUV file (default: {DEFAULT_INPUT_PATH})")
parser.add_argument("--frames", type=int, default=DEFAULT_N_FRAMES, help=f"Total frames parameter (default: {DEFAULT_N_FRAMES})")
args, unknown = parser.parse_known_args()

INPUT_PATH = args.input
N_FRAMES = args.frames

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS_COUNT = 0
FAIL_COUNT = 0


def check(cond: bool, msg: str):
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
    else:
        FAIL_COUNT += 1
        print(f"  FAIL: {msg}")


def section(name: str):
    print(f"\n--- {name} ---")


# ---------------------------------------------------------------------------
# T1: Exp-Golomb encoding, decoding, and length functions
# ---------------------------------------------------------------------------
section("T1: Exp-Golomb")

# ue_encode expected codewords
expected_ue = {0: '1', 1: '010', 2: '011', 3: '00100', 4: '00101', 7: '0001000'}
for k, exp in expected_ue.items():
    got = ue_encode(k)
    check(got == exp, f"ue_encode({k}): expected {exp!r}, got {got!r}")

# ue_len matches codeword length
for k in range(50):
    code = ue_encode(k)
    check(ue_len(k) == len(code),
          f"ue_len({k})={ue_len(k)} != len(code)={len(code)}")

# se_to_ue mapping
expected_se = {0: 0, 1: 1, -1: 2, 2: 3, -2: 4}
for v, exp in expected_se.items():
    got = se_to_ue(v)
    check(got == exp, f"se_to_ue({v}): expected {exp}, got {got}")

# Round-trip ue
for k in range(100):
    code = ue_encode(k)
    k2, pos = ue_decode(code)
    check(k2 == k and pos == len(code),
          f"ue round-trip k={k}: got k2={k2}, pos={pos}, len={len(code)}")

# Round-trip se
for v in range(-64, 65):
    code = se_encode(v)
    v2, _ = se_decode(code)
    check(v2 == v, f"se round-trip v={v}: got {v2}")

# se_len_table matches se_len
tbl = se_len_table(-64, 64)
for i, v in enumerate(range(-64, 65)):
    exp = se_len(v)
    check(tbl[i] == exp,
          f"se_len_table[{v}]: expected {exp}, got {tbl[i]}")

print(f"T1 done. ({PASS_COUNT} checks so far)")

# ---------------------------------------------------------------------------
# T2: Synthetic shift test — DX=3, DY=-5
# ---------------------------------------------------------------------------
section("T2: Synthetic shift (DX=3, DY=-5)")

DX, DY = 3, -5
Y0 = io_yuv.read_frame_y(INPUT_PATH, 0).astype(np.int32)
padded_Y0 = np.pad(Y0, 16, mode='edge')   # shape (320, 384)
# cur is the frame shifted by (DX, DY) in pixel space:
#   cur[r,c] = Y0[r+DY, c+DX]  (for interior pixels)
# In padded coordinates: row 16+DY = 16+(-5)=11, col 16+DX = 16+3=19
cur_shifted = padded_Y0[16 + DY: 16 + DY + 288, 16 + DX: 16 + DX + 352].copy()
check(cur_shifted.shape == (288, 352),
      f"cur_shifted shape {cur_shifted.shape} != (288,352)")

# Test an interior block: by=1, bx=1 → y=16, x=16
by_t, bx_t = 1, 1
y_t, x_t = by_t * B, bx_t * B
cur_block = cur_shifted[y_t: y_t + B, x_t: x_t + B].astype(np.int32)
padded_ref = pad_reference(Y0)

res_fs = full_search_block(cur_block, padded_ref, y_t, x_t, B, mvp=(0, 0), lam=0)
check(res_fs['mv'] == (DX, DY),
      f"FS MV for interior block: expected ({DX},{DY}), got {res_fs['mv']}")
check(res_fs['sad'] == 0,
      f"FS SAD for interior block: expected 0, got {res_fs['sad']}")

res_tss = tss_block(cur_block, padded_ref, y_t, x_t, B, mvp=(0, 0), lam=0)
# Note: TSS is a heuristic — it may NOT find the global optimum.
# We only verify that it returns a valid MV within the search range and that
# its SAD is >= the FS SAD (global minimum).
check(abs(res_tss['mv'][0]) <= SEARCH_RANGE and abs(res_tss['mv'][1]) <= SEARCH_RANGE,
      f"TSS MV {res_tss['mv']} out of search range")
check(res_tss['sad'] >= res_fs['sad'],
      f"TSS SAD {res_tss['sad']} < FS SAD {res_fs['sad']} (TSS beat global min — impossible)")

# Full frame motion compensate reproduces cur_shifted
me_res = estimate_motion_frame(cur_shifted, Y0, B, method='fs', lam=0)
pred_frame = motion_compensate(Y0, me_res['mv'], B)
# Interior blocks should reconstruct exactly; boundary blocks may differ due
# to padding edge effects.  Check interior region (strip 1 block from edge).
interior = np.s_[B: 288 - B, B: 352 - B]
check(np.array_equal(pred_frame[interior], cur_shifted[interior]),
      "motion_compensate does not reproduce cur_shifted in interior")

print(f"T2 done.")

# ---------------------------------------------------------------------------
# T3: Vectorised FS == loop FS for 20 blocks
# ---------------------------------------------------------------------------
section("T3: Vectorised FS == loop FS")

rng = np.random.default_rng(0)
Y0 = io_yuv.read_frame_y(INPUT_PATH, 0).astype(np.int32)
Y1 = io_yuv.read_frame_y(INPUT_PATH, min(1, N_FRAMES - 1)).astype(np.int32)
n_rows = 288 // B
n_cols = 352 // B
padded_ref0 = pad_reference(Y0)
padded_ref1 = pad_reference(Y1)

# 4 corners + 4 edges + 12 random block positions
corners = [(0, 0), (0, n_cols - 1), (n_rows - 1, 0), (n_rows - 1, n_cols - 1)]
edges = [(0, n_cols // 2), (n_rows // 2, 0),
         (n_rows - 1, n_cols // 2), (n_rows // 2, n_cols - 1)]
rand_bys = rng.integers(0, n_rows, 12).tolist()
rand_bxs = rng.integers(0, n_cols, 12).tolist()
random_blocks = list(zip(rand_bys, rand_bxs))
test_blocks = corners + edges + random_blocks  # 20 blocks

for frame_pair, (fr_Y, fr_ref) in enumerate([(Y1, Y0), (Y0, Y1)]):
    padded = pad_reference(fr_ref)
    for lam in [0, 4]:
        for by, bx in test_blocks:
            y, x = by * B, bx * B
            cb = fr_Y[y: y + B, x: x + B].astype(np.int32)
            r_vec = full_search_block(cb, padded, y, x, B, mvp=(0, 0), lam=lam)
            r_loop = full_search_block_loop(cb, padded, y, x, B, mvp=(0, 0), lam=lam)
            check(r_vec['mv'] == r_loop['mv'],
                  f"frame_pair={frame_pair} lam={lam} by={by} bx={bx}: "
                  f"MV mismatch vec={r_vec['mv']} loop={r_loop['mv']}")
            check(r_vec['sad'] == r_loop['sad'],
                  f"frame_pair={frame_pair} lam={lam} by={by} bx={bx}: "
                  f"SAD mismatch vec={r_vec['sad']} loop={r_loop['sad']}")
            check(r_vec['cost'] == r_loop['cost'],
                  f"frame_pair={frame_pair} lam={lam} by={by} bx={bx}: "
                  f"cost mismatch vec={r_vec['cost']} loop={r_loop['cost']}")

print(f"T3 done.")

# ---------------------------------------------------------------------------
# T4: n_evals, TSS SAD >= FS SAD; cur==ref → MV=(0,0), SAD=0
# ---------------------------------------------------------------------------
section("T4: n_evals and SAD bounds")

Y0 = io_yuv.read_frame_y(INPUT_PATH, 0).astype(np.int32)
Y1 = io_yuv.read_frame_y(INPUT_PATH, min(1, N_FRAMES - 1)).astype(np.int32)
padded_ref = pad_reference(Y0)

# Test a few blocks for n_evals
for by in [0, 2, n_rows - 1]:
    for bx in [0, 3, n_cols - 1]:
        y, x = by * B, bx * B
        cb = Y1[y: y + B, x: x + B].astype(np.int32)
        r_fs = full_search_block(cb, padded_ref, y, x, B, mvp=(0, 0), lam=0)
        r_tss = tss_block(cb, padded_ref, y, x, B, mvp=(0, 0), lam=0)
        check(r_fs['n'] == 1089,
              f"FS n_evals by={by} bx={bx}: expected 1089, got {r_fs['n']}")
        check(9 <= r_tss['n'] <= 33,
              f"TSS n by={by} bx={bx}: {r_tss['n']} not in [9,33]")
        check(r_tss['sad'] >= r_fs['sad'],
              f"TSS SAD {r_tss['sad']} < FS SAD {r_fs['sad']} at by={by} bx={bx}")

# cur == ref → SAD = 0, MV = (0,0) for both methods
padded_ref_self = pad_reference(Y0)
for by, bx in [(0, 0), (n_rows // 2, n_cols // 2)]:
    y, x = by * B, bx * B
    cb = Y0[y: y + B, x: x + B].astype(np.int32)
    for method_fn in [full_search_block, tss_block]:
        r = method_fn(cb, padded_ref_self, y, x, B, mvp=(0, 0), lam=0)
        check(r['mv'] == (0, 0),
              f"{method_fn.__name__} cur==ref: MV={r['mv']} != (0,0)")
        check(r['sad'] == 0,
              f"{method_fn.__name__} cur==ref: SAD={r['sad']} != 0")

print(f"T4 done.")

# ---------------------------------------------------------------------------
# T5: lam=0 gives same result as plain SAD; lam=10^6 → all MVs=(0,0)
# ---------------------------------------------------------------------------
section("T5: lam=0 same as SAD; huge lam → zero MVs")

Y0 = io_yuv.read_frame_y(INPUT_PATH, 0).astype(np.int32)
Y1 = io_yuv.read_frame_y(INPUT_PATH, min(1, N_FRAMES - 1)).astype(np.int32)
padded_ref = pad_reference(Y0)

# lam=0 FS == loop FS (already covered by T3; spot-check here with mvp≠0)
by, bx = 2, 3
y, x = by * B, bx * B
cb = Y1[y: y + B, x: x + B].astype(np.int32)
r_vec = full_search_block(cb, padded_ref, y, x, B, mvp=(1, -1), lam=0)
r_loop = full_search_block_loop(cb, padded_ref, y, x, B, mvp=(1, -1), lam=0)
check(r_vec['mv'] == r_loop['mv'],
      f"T5 lam=0 MV mismatch: vec={r_vec['mv']} loop={r_loop['mv']}")

# Large lambda: all MVs should be (0,0) for both FS and TSS
LAM_HUGE = 1_000_000
me_fs_big = estimate_motion_frame(Y1, Y0, B, method='fs', lam=LAM_HUGE)
me_tss_big = estimate_motion_frame(Y1, Y0, B, method='tss', lam=LAM_HUGE)
check(np.all(me_fs_big['mv'] == 0),
      f"FS lam=10^6: not all MVs zero; nonzero count={np.sum(me_fs_big['mv']!=0)}")
check(np.all(me_tss_big['mv'] == 0),
      f"TSS lam=10^6: not all MVs zero; nonzero count={np.sum(me_tss_big['mv']!=0)}")

print(f"T5 done.")

# ---------------------------------------------------------------------------
# T6: median_mvp hand-crafted cases
# ---------------------------------------------------------------------------
section("T6: median_mvp")

n_rows_t, n_cols_t = 4, 4
mvf = np.zeros((n_rows_t, n_cols_t, 2), dtype=np.int32)

# First block → (0,0) since all neighbours are missing
check(median_mvp(mvf, 0, 0) == (0, 0),
      f"first block: expected (0,0), got {median_mvp(mvf, 0, 0)}")

# Set up specific neighbours for block (1, 2):
# left = mvf[1,1], top = mvf[0,2], top-right = mvf[0,3]
mvf[1, 1] = [1, 2]    # left
mvf[0, 2] = [3, -4]   # top
mvf[0, 3] = [-5, 6]   # top-right
expected_mvp = (1, 2)   # median(1,3,-5)=1, median(2,-4,6)=2
got_mvp = median_mvp(mvf, 1, 2)
check(got_mvp == expected_mvp,
      f"hand case: expected {expected_mvp}, got {got_mvp}")

# Last column: top-right → (0,0)
mvf2 = np.zeros((4, 4, 2), dtype=np.int32)
mvf2[1, 2] = [2, 3]   # left
mvf2[0, 3] = [4, 5]   # top
# top-right of bx=3 (last col) → (0,0)
# median(2,4,0)=2, median(3,5,0)=3
expected_last = (2, 3)
got_last = median_mvp(mvf2, 1, 3)
check(got_last == expected_last,
      f"last column: expected {expected_last}, got {got_last}")

# First row: top and top-right both → (0,0)
mvf3 = np.zeros((4, 4, 2), dtype=np.int32)
mvf3[0, 1] = [7, 9]   # left
# top=(0,0) top-right=(0,0) → median(7,0,0)=0, median(9,0,0)=0
expected_first_row = (0, 0)
got_first_row = median_mvp(mvf3, 0, 2)
check(got_first_row == expected_first_row,
      f"first row: expected {expected_first_row}, got {got_first_row}")

print(f"T6 done.")

# ---------------------------------------------------------------------------
# T7: qstep=1 → perfect reconstruction (recon == Y, PSNR == inf)
# ---------------------------------------------------------------------------
section("T7: qstep=1 lossless")

n_test = min(4, N_FRAMES)
chain_q1 = encode_sequence(INPUT_PATH, n_test, B, method='fs', lam=0, qstep=1)
for t, fd in enumerate(chain_q1):
    Y_orig = fd['Y_orig']
    recon = fd['recon']
    equal = np.array_equal(recon, Y_orig)
    check(equal, f"qstep=1 frame {t}: recon != Y_orig "
                 f"(max_diff={np.max(np.abs(recon - Y_orig))})")
    p = io_yuv.psnr(Y_orig, recon)
    check(np.isinf(p), f"qstep=1 frame {t}: PSNR={p} not inf")

# Also test with lam=4 and qstep=1
chain_q1_lam4 = encode_sequence(INPUT_PATH, n_test, B, method='fs', lam=4, qstep=1)
for t, fd in enumerate(chain_q1_lam4):
    Y_orig = fd['Y_orig']
    recon = fd['recon']
    check(np.array_equal(recon, Y_orig),
          f"qstep=1 lam=4 frame {t}: recon != Y_orig")

print(f"T7 done.")

# ---------------------------------------------------------------------------
# T8: decode_inter_frame == encoder recon exactly
# ---------------------------------------------------------------------------
section("T8: decoder == encoder recon")

n_test = min(4, N_FRAMES)
for method, lam in [('fs', 0), ('tss', 0), ('fs', 64)]:
    chain = encode_sequence(INPUT_PATH, n_test, B, method=method,
                            lam=lam, qstep=QSTEP)
    for t in range(1, n_test):
        fd = chain[t]
        ref = chain[t - 1]['recon']
        dec = decode_inter_frame(ref, fd['mv'], fd['r_hat'], B)
        check(np.array_equal(dec, fd['recon']),
              f"method={method} lam={lam} frame {t}: "
              f"decoder recon != encoder recon "
              f"(max_diff={np.max(np.abs(dec - fd['recon']))})")

print(f"T8 done.")

# ---------------------------------------------------------------------------
# T9: MV range bounds
# ---------------------------------------------------------------------------
section("T9: MV range bounds")

Y0 = io_yuv.read_frame_y(INPUT_PATH, 0).astype(np.int32)
Y1 = io_yuv.read_frame_y(INPUT_PATH, min(1, N_FRAMES - 1)).astype(np.int32)

me_fs = estimate_motion_frame(Y1, Y0, B, method='fs', lam=0)
me_tss = estimate_motion_frame(Y1, Y0, B, method='tss', lam=0)

fs_max = int(np.max(np.abs(me_fs['mv'])))
tss_max = int(np.max(np.abs(me_tss['mv'])))

check(fs_max <= SEARCH_RANGE,
      f"FS MV max abs = {fs_max} > SEARCH_RANGE={SEARCH_RANGE}")

# TSS max per component = sum of all steps = 8+4+2+1 = 15
max_tss = sum(TSS_STEPS)  # 15
check(tss_max <= max_tss,
      f"TSS MV max abs = {tss_max} > {max_tss}")

# Check all individual components
check(np.all(np.abs(me_fs['mv']) <= SEARCH_RANGE),
      "FS: some MV component outside [-16,16]")
check(np.all(np.abs(me_tss['mv']) <= max_tss),
      f"TSS: some MV component outside [-{max_tss},{max_tss}]")

print(f"T9 done.")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'='*50}")
print(f"TOTAL: {PASS_COUNT} passed, {FAIL_COUNT} failed")
if FAIL_COUNT > 0:
    sys.exit(1)
else:
    print("ALL TESTS PASSED")
    sys.exit(0)
