# Stage 3: quantisation, zig-zag, run-level-last — round-trip checks + example block
import numpy as np
import hybrid
from codec2 import *
rng = np.random.default_rng(1)
# run-level-last round trip, incl. edge cases
tests = [np.zeros(16, int), np.eye(1, 16, 0, int)[0], np.eye(1, 16, 15, int)[0]*-3, rng.integers(-3, 4, 16)]
for _ in range(2000):
    tests.append(rng.integers(-2, 3, 16) * (rng.random(16) < 0.2))
for v in tests:
    tr = hybrid.run_level_last(v); v2 = hybrid.inv_run_level_last(tr)
    assert np.array_equal(v, v2)
    assert all(l != 0 for _, l, _ in tr) and (not tr or tr[-1][2] == 1 and sum(t[2] for t in tr) == 1)
# zig-zag round trip
b = rng.integers(-9, 9, (4, 4)); assert np.array_equal(inv_zigzag(zigzag(b)), b)
# dct vs pixel quantiser reconstruction error bounds
r = rng.integers(-40, 41, (500, 4, 4))
for q in (4, 8, 16, 32):
    _, lev, rhat = hybrid.quant_blocks(r, q, 'dct')
    assert np.array_equal(hybrid.dequant_blocks(lev, q, 'dct'), rhat)
    mse = ((r - rhat) ** 2).mean(); print(f"q={q}: DCT-domain recon MSE {mse:.2f} (uniform theory q^2/12={q*q/12:.2f})")
print("STAGE 3 primitives OK")

# real block from frame 5 (inter), qstep 8
fr = hybrid.encode_sequence(6, 8, 'dct')
f = fr[5]; nbx = 352 // 4
for (bx, by) in [(40, 20)]:
    i = by * nbx + bx
    print(f"\nFrame 5 block (x={4*bx}, y={4*by}) qstep=8")
    print("residual\n", f['residual'][4*by:4*by+4, 4*bx:4*bx+4])
    print("DCT coefs\n", np.round(f['coef'][i], 1))
    print("quantised levels\n", f['lev'][i])
    print("zig-zag before quant:", np.round(zigzag(f['coef'][i]), 1))
    print("zig-zag after quant :", zigzag(f['lev'][i]))
    print("triples:", f['triples'][i], " bits:", hybrid.block_bits(f['triples'][i]))
print("zero levels (fraction) frame5:", (f['lev'] == 0).mean())
