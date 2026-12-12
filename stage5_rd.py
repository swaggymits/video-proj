# Stage 5: PSNR–bits curves, DCT vs temporary pixel-domain quantiser (same zig-zag/RLL/Exp-Golomb)
import numpy as np, json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import runs, io_yuv
QS = (4, 8, 16, 32)
R = {}
for dom in ('dct', 'pixel'):
    R[dom] = []
    for q in QS:
        fr = runs.get_run(q, dom)
        psnr = np.mean([io_yuv.psnr(f['orig'], f['recon']) for f in fr])
        bits_res = np.mean([f['bits_res'] for f in fr]); bits_all = np.mean([f['bits_res'] + f['bits_side'] for f in fr])
        bits_P = np.mean([f['bits_res'] for f in fr[1:]]); psnr_P = np.mean([io_yuv.psnr(f['orig'], f['recon']) for f in fr[1:]])
        R[dom].append(dict(q=q, psnr=psnr, bits_res=bits_res, bits_total=bits_all, bits_res_P=bits_P, psnr_P=psnr_P))
        print(f"{dom:5s} q={q:2d}  PSNR {psnr:6.2f} dB  residual bits/frame {bits_res:9.0f}  (+side {bits_all-bits_res:7.0f})  | P-frames only: {bits_P:9.0f} bits, {psnr_P:6.2f} dB")
json.dump(R, open("out/hw2/stage5_rd.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for a, key, title in ((ax[0], 'bits_res', 'all 10 frames (I+P), residual bits/frame'), (ax[1], 'bits_res_P', 'P-frames only, residual bits/frame')):
    for dom, mk in (('dct', 'o-'), ('pixel', 's--')):
        x = [r[key] for r in R[dom]]; y = [r['psnr' if key == 'bits_res' else 'psnr_P'] for r in R[dom]]
        a.plot(x, y, mk, label={'dct': 'DCT + quant', 'pixel': 'pixel-domain quant (temporary)'}[dom])
        for r, xx, yy in zip(R[dom], x, y): a.annotate(f"Q{r['q']}", (xx, yy), fontsize=7, xytext=(3, 3), textcoords='offset points')
    a.set_xlabel('bits per frame'); a.set_ylabel('PSNR-Y (dB)'); a.set_title(title, fontsize=9); a.grid(alpha=.3); a.legend()
plt.tight_layout(); plt.savefig("out/hw2/rd_curves.png", dpi=150)
