# Stage 1: matrix A, A·A^T = I, comparison with scipy DCT library
import numpy as np
try:
    from scipy.fft import dctn
except ImportError:
    dctn = None
import dct4

A = dct4.A
np.set_printoptions(precision=5, suppress=True)
print("A =\n", A)
err_orth = np.abs(A @ A.T - np.eye(4)).max()
print("max |A A^T - I| =", err_orth)
assert err_orth < 1e-14

rng = np.random.default_rng(0)
worst = 0.0
for _ in range(10000):
    X = rng.integers(-255, 256, (4, 4)).astype(np.float64)
    Y = dct4.dct2(X)
    if dctn is not None:
        Yref = dctn(X, type=2, norm='ortho')
        worst = max(worst, np.abs(Y - Yref).max())
    assert np.abs(dct4.idct2(Y) - X).max() < 1e-10
    assert abs((Y**2).sum() - (X**2).sum()) < 1e-6   # Parseval
if dctn is not None:
    print("max |A X A^T - scipy.dctn(norm='ortho')| over 10000 random blocks =", worst)
    assert worst < 1e-10
else:
    print("scipy not installed; skipped scipy.dctn comparison (A·A^T=I, IDCT, Parseval verified)")
print("STAGE 1 OK")
