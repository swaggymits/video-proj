# Stage 7: drift experiment. Closed loop (predict from recon) vs open loop (predict from ORIGINAL previous frame).
# Both streams are decoded with the SAME decoder.
import numpy as np, json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import runs, decoder, io_yuv
NF = 10
res = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, q in zip(ax, (4, 32)):
    row = {}
    for drift in (False, True):
        fr = runs.get_run(q, 'dct', drift=drift)
        dec = decoder.decode_sequence([f['stream'] for f in fr], q, 'dct')
        ps = [io_yuv.psnr(f['orig'], d) for f, d in zip(fr, dec)]
        enc_ps = [io_yuv.psnr(f['orig'], f['recon']) for f in fr]       # what the open-loop ENCODER believes
        bits = np.mean([f['bits_res'] + f['bits_side'] for f in fr])
        row['open' if drift else 'closed'] = dict(psnr_decoded=ps, psnr_encoder_view=enc_ps, bits_per_frame=bits)
        a.plot(range(NF), ps, 'o-' if not drift else 's-', label=('open loop (predict from originals)' if drift else 'closed loop') + ' – decoded')
        if drift: a.plot(range(NF), enc_ps, 'x:', color='gray', label='open loop – encoder-side view')
        print(f"q={q:2d} {'OPEN  ' if drift else 'CLOSED'} bits/frame {bits:9.0f}  PSNR/frame:", np.round(ps, 2))
    a.set_title(f"Qstep = {q}"); a.set_xlabel("frame"); a.set_ylabel("PSNR-Y (dB)"); a.grid(alpha=.3); a.legend(fontsize=7)
    res[q] = row
plt.tight_layout(); plt.savefig("out/hw2/drift.png", dpi=150)
json.dump(res, open("out/hw2/stage7_drift.json", "w"), indent=1)
# drift anatomy: mean error energy decomposition at frame 9, q=32
