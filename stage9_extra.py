# Stage 9: extra measurements used in the report
#  (a) zero-coefficient % in the closed loop, DCT vs pixel (same runs as the RD curves)
#  (b) RD with TOTAL bits per frame (residual + modes/MVDs)
#  (c) drift anatomy (open loop): e_t = MC(e_{t-1}) + q_t  ->  MSE(e_t) = MSE(MC e_{t-1}) + MSE(q_t) + 2<MC e_{t-1}, q_t>
#      A negative cross term means the new quantisation error partly cancels the accumulated one.
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import runs, decoder, motion, io_yuv, config
from codec2 import from_blocks

QS = (4, 8, 16, 32)
out = {}

# (a) zeros in the closed loop
out['zeros_closed'] = {}
for q in QS:
    row = {}
    for dom in ('dct', 'pixel'):
        fr = runs.get_run(q, dom)
        row[dom] = float(np.mean([(f['lev'] == 0).mean() for f in fr]) * 100)
    out['zeros_closed'][q] = row
    print(f"q={q:2d} zeros closed loop: DCT {row['dct']:.1f}%  pixel {row['pixel']:.1f}%")

# (b) RD with total bits
rd = json.load(open("out/hw2/stage5_rd.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for a, key, title in ((ax[0], 'bits_res', 'residual bits / frame (cbf + triples)'),
                      (ax[1], 'bits_total', 'TOTAL bits / frame (residual + modes/MVDs)')):
    for dom, mk in (('dct', 'o-'), ('pixel', 's--')):
        x = [r[key] / 1000 for r in rd[dom]]; y = [r['psnr'] for r in rd[dom]]
        a.plot(x, y, mk, label={'dct': 'DCT 4x4 + quantiser', 'pixel': 'pixel-domain quantiser (HW1)'}[dom])
        for r, xx, yy in zip(rd[dom], x, y):
            a.annotate(f"Q{r['q']}", (xx, yy), fontsize=7, xytext=(3, -9), textcoords='offset points')
    a.set_xlabel('kbits per frame (mean of 10 frames)'); a.set_ylabel('PSNR-Y (dB)')
    a.set_title(title, fontsize=9); a.grid(alpha=.3); a.legend(fontsize=8)
plt.suptitle('bus CIF, 10 frames, closed loop, λ=12, B=8', fontsize=9)
plt.tight_layout(); plt.savefig("out/hw2/rd_curves.png", dpi=150)

def interp_psnr(R, bits, key):
    xs = [r[key] for r in R]; ys = [r['psnr'] for r in R]
    return float(np.interp(bits, xs[::-1], ys[::-1]))
out['rd_equal_rate'] = {}
for r in rd['pixel']:
    p = interp_psnr(rd['dct'], r['bits_total'], 'bits_total') if rd['dct'][-1]['bits_total'] <= r['bits_total'] <= rd['dct'][0]['bits_total'] else None
    out['rd_equal_rate'][r['q']] = dict(pixel_bits_total=r['bits_total'], pixel_psnr=r['psnr'], dct_psnr_same_rate=p)
    print(f"pixel q={r['q']:2d}: {r['bits_total']:.0f} total bits, {r['psnr']:.2f} dB | DCT at same rate:",
          'n/a (outside range)' if p is None else f"{p:.2f} dB (+{p - r['psnr']:.2f})")

# (c) drift anatomy
out['drift_anatomy'] = {}
for q in (4, 32):
    fr = runs.get_run(q, 'dct', drift=True)
    dec = decoder.decode_sequence([f['stream'] for f in fr], q, 'dct')
    e_prev = dec[0] - fr[0]['orig']
    rows = []
    for t in range(1, len(fr)):
        f = fr[t]
        e_t = (dec[t] - f['orig']).astype(float)
        mc_e = (motion.motion_compensate(dec[t - 1], f['mv'], config.B).astype(float)
                - motion.motion_compensate(fr[t - 1]['orig'], f['mv'], config.B))
        q_t = e_t - mc_e                                   # new error added at frame t (incl. clipping)
        rows.append(dict(t=t, mse_e=float((e_t ** 2).mean()), mse_mc_prev=float((mc_e ** 2).mean()),
                         mse_q=float((q_t ** 2).mean()), cross=float(2 * (mc_e * q_t).mean()),
                         corr=float((mc_e * q_t).mean() / np.sqrt((mc_e ** 2).mean() * (q_t ** 2).mean()))))
    out['drift_anatomy'][q] = rows
    print(f"q={q}: t  MSE(e_t) = MSE(MC e_t-1) + MSE(q_t) + cross   corr")
    for r in rows:
        print(f"   {r['t']}  {r['mse_e']:8.2f} = {r['mse_mc_prev']:8.2f} + {r['mse_q']:7.2f} + {r['cross']:8.2f}   {r['corr']:+.3f}")

json.dump(out, open("out/hw2/stage9_extra.json", "w"), indent=1)
print("STAGE 9 OK")

