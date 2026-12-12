# Stage 8: follow ONE 4x4 block from raw pixels to bits and back (for Part F)
import numpy as np, json
import runs, decoder, hybrid
from codec2 import zigzag, inv_zigzag
Q, T = 8, 5
fr = runs.get_run(Q, 'dct'); f = fr[T]; prev = fr[T - 1]
nbx = 352 // 4
# pick a representative block: 4 triples, interior of frame, not touching the 0/255 clip
cands = []
for i, tr in enumerate(f['triples']):
    by, bx = divmod(i, nbx); y, x = 4 * by, 4 * bx
    if len(tr) == 4 and 60 < x < 280 and 60 < y < 220:
        o = f['orig'][y:y+4, x:x+4]; 
        if 20 < o.min() and o.max() < 235 and np.abs(f['residual'][y:y+4, x:x+4]).max() < 25:
            cands.append(i)
i = cands[len(cands) // 2]; by, bx = divmod(i, nbx); y, x = 4 * by, 4 * bx
sl = (slice(y, y + 4), slice(x, x + 4))
B = 8; mv = f['mv'][y // B, x // B]
orig, pred, resid = f['orig'][sl], f['pred'][sl], f['residual'][sl]
coef, lev = f['coef'][i], f['lev'][i]
zz_c, zz_l = zigzag(coef), zigzag(lev)
tr = f['triples'][i]; bits = hybrid.block_bits(tr)
deq = lev * Q
rhat = hybrid.idct_round(deq.astype(float)); recon = np.clip(pred + rhat, 0, 255)
# decode the same bits independently
zz_dec, pos = decoder._read_block(bits, 0); assert pos == len(bits) and np.array_equal(zz_dec, zz_l)
assert np.array_equal(recon, f['recon'][sl])
# and the block must be present in the decoder output of the full stream
dec = decoder.decode_sequence([g['stream'] for g in fr[:T + 1]], Q, 'dct')
assert np.array_equal(dec[T][sl], recon)
np.set_printoptions(linewidth=120, precision=2, suppress=True)
info = dict(frame=T, x=x, y=y, qstep=Q, mv_dx_dy=[int(mv[0]), int(mv[1])], block_in_8x8_MB=[y // B * B, x // B * B],
            orig=orig.tolist(), pred=pred.tolist(), residual=resid.tolist(), dct_coef=np.round(coef, 2).tolist(),
            levels=lev.tolist(), zigzag_coef=np.round(zz_c, 2).tolist(), zigzag_levels=zz_l.tolist(),
            triples=[list(t) for t in tr], bits=bits, n_bits=len(bits), dequantised=deq.tolist(),
            idct_rounded_residual=rhat.tolist(), recon=recon.tolist(), recon_error=(orig - recon).tolist(),
            sse_pixel=int(((orig - recon) ** 2).sum()), energy_residual=int((resid ** 2).sum()),
            energy_coef=round(float((coef ** 2).sum()), 2),
            code_parts=[dict(triple=list(t), run_ue=hybrid.ue_encode(t[0]), level_se=hybrid.se_encode(t[1]), last=str(t[2])) for t in tr])
json.dump(info, open("out/hw2/block_trace.json", "w"), indent=1)
for k, v in info.items(): print(k, ":", v)
