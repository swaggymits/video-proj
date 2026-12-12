# Open-loop check on fixed residuals (Assignment-1 residuals, frames 1-9, q8 loop): quantisation MSE and zeros, DCT vs pixel
import numpy as np, hybrid
from codec2 import to_blocks
d = np.load("out/hw2/a1_residuals_q8.npz"); R = np.concatenate([to_blocks(r) for r in d['resid'][1:]])
print("residual mean energy/sample", (R.astype(float)**2).mean().round(1))
for q in (4, 8, 16, 32):
    out = []
    for dom in ('dct', 'pixel'):
        coef, lev, rhat = hybrid.quant_blocks(R, q, dom)
        mse = ((R - rhat) ** 2).mean(); z = (lev == 0).mean()
        zero_err = (coef[lev == 0] ** 2).sum() / (R.size * 1.0) ; 
        out.append(f"{dom}: MSE {mse:6.2f} (theory q²/12={q*q/12:6.2f}) zeros {z*100:5.1f}%  MSE share from zeroed coefs {zero_err/mse*100:4.0f}%")
    print(f"q={q:2d} | " + " | ".join(out))
