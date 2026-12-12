# hybrid.py — Assignment 2 encoder (residual coding + closed loop).
# Reuses Assignment 1 prediction code unchanged: intra._get_neighbours/_select_mode/make_prediction,
# motion.estimate_motion_frame/motion_compensate/median_mvp, io_yuv, expgolomb.
import numpy as np
import config, intra, motion, io_yuv
import dct4
from quant import round_half_away
from expgolomb import ue_encode, se_encode, ue_len, se_len
from codec2 import to_blocks, from_blocks, zigzag, inv_zigzag, ZZ_IDX

H, W = config.HEIGHT, config.WIDTH


# ----------------------------------------------------------------- block coding
def idct_round(Yhat):
    """Inverse DCT + rounding to int. The ONLY inverse transform: shared by encoder & decoder."""
    return np.floor(dct4.idct2(Yhat) + 0.5).astype(np.int32)


def quant_blocks(res_blocks, qstep, domain):
    """res_blocks (n,4,4) int -> (coef float (n,4,4), lev int (n,4,4), rhat int (n,4,4))."""
    r = res_blocks.astype(np.float64)
    if domain == 'dct':
        coef = dct4.dct2(r)
        lev = round_half_away(coef / qstep)
        rhat = idct_round(lev * qstep)
    elif domain == 'pixel':                      # temporary quantiser of Assignment 1
        coef = r
        lev = round_half_away(r / qstep)
        rhat = (lev * qstep).astype(np.int32)
    else:
        raise ValueError(domain)
    return coef, lev.astype(np.int32), rhat


def dequant_blocks(lev, qstep, domain):
    if domain == 'dct':
        return idct_round(lev.astype(np.float64) * qstep)
    return (lev * qstep).astype(np.int32)


# ------------------------------------------------------------ run-level-last
def run_level_last(lev_zz):
    """16 zig-zag-ordered levels -> list of (run, level, last). [] if all zero."""
    nz = np.flatnonzero(lev_zz)
    out, prev = [], -1
    for j, i in enumerate(nz):
        out.append((int(i - prev - 1), int(lev_zz[i]), 1 if j == len(nz) - 1 else 0))
        prev = i
    return out


def inv_run_level_last(triples):
    v = np.zeros(16, dtype=np.int32)
    pos = -1
    for run, level, last in triples:
        pos += run + 1
        v[pos] = level
    return v


def block_bits(triples):
    """Bitstring of one block: 1 coded-block-flag bit, then (ue(run) se(level) last-bit) per triple."""
    if not triples:
        return '0'
    return '1' + ''.join(ue_encode(r) + se_encode(l) + str(la) for r, l, la in triples)


# --------------------------------------------------------------------- frames
def _pack(res_blocks, qstep, domain):
    coef, lev, rhat = quant_blocks(res_blocks, qstep, domain)
    triples = [run_level_last(zigzag(b)) for b in lev]
    return coef, lev, rhat, triples


def encode_intra(Y, qstep, domain):
    """Intra frame, block by block (closed loop inside the frame)."""
    nby, nbx = H // 4, W // 4
    recon = np.zeros((H, W), np.int32); pred_f = np.zeros((H, W), np.int32)
    modes = np.zeros((nby, nbx), np.int32)
    coefs, levs, trip, bits_res, bits_side = [], [], [], [], []
    for by in range(nby):
        for bx in range(nbx):
            y, x = 4 * by, 4 * bx
            blk = Y[y:y+4, x:x+4]
            top, left = intra._get_neighbours(recon, y, x)
            mode, pred, _ = intra._select_mode(blk, top, left)
            coef, lev, rhat, tr = _pack((blk - pred)[None], qstep, domain)
            recon[y:y+4, x:x+4] = np.clip(pred + rhat[0], 0, 255)
            pred_f[y:y+4, x:x+4] = pred; modes[by, bx] = mode
            coefs.append(coef[0]); levs.append(lev[0]); trip.append(tr[0])
            bits_side.append(ue_encode(mode)); bits_res.append(block_bits(tr[0]))
    # bitstream: per block [mode][cbf+triples]
    stream = ''.join(s + r for s, r in zip(bits_side, bits_res))
    return dict(type='I', recon=recon, pred=pred_f, residual=Y - pred_f, modes=modes, mv=None,
                coef=np.array(coefs), lev=np.array(levs), triples=trip, stream=stream,
                bits_res=sum(map(len, bits_res)), bits_side=sum(map(len, bits_side)))


def encode_inter(Y, ref, qstep, domain, lam, B):
    me = motion.estimate_motion_frame(Y, ref, B, method='fs', lam=lam)
    mv = me['mv']
    pred = motion.motion_compensate(ref, mv, B)
    resid = (Y - pred).astype(np.int32)
    coef, lev, rhat, trip = _pack(to_blocks(resid), qstep, domain)
    recon = np.clip(pred + from_blocks(rhat, H, W), 0, 255).astype(np.int32)
    side = []
    for by in range(H // B):
        for bx in range(W // B):
            px, py = motion.median_mvp(mv, by, bx)
            side.append(se_encode(int(mv[by, bx, 0]) - px) + se_encode(int(mv[by, bx, 1]) - py))
    res = [block_bits(t) for t in trip]
    stream = ''.join(side) + ''.join(res)           # all MVDs first, then all residual blocks
    return dict(type='P', recon=recon, pred=pred, residual=resid, modes=None, mv=mv,
                coef=coef, lev=lev, triples=trip, stream=stream,
                bits_res=sum(map(len, res)), bits_side=sum(map(len, side)))


def encode_sequence(nf, qstep, domain='dct', lam=4 * config.LAMBDA_1, drift=False,
                    path=config.INPUT_PATH, B=config.B):
    """drift=False: closed loop (predict from reconstructed frames).
       drift=True : open loop (predict from ORIGINAL previous frame; frame 0 identical)."""
    frames, prev_orig = [], None
    for t in range(nf):
        Y = io_yuv.read_frame_y(path, t).astype(np.int32)
        if t == 0:
            f = encode_intra(Y, qstep, domain)
        else:
            ref = prev_orig if drift else frames[-1]['recon']
            f = encode_inter(Y, ref, qstep, domain, lam, B)
        f['orig'] = Y
        frames.append(f); prev_orig = Y
    return frames
