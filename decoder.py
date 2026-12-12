# decoder.py — Assignment 2 decoder. Input: ONLY the bitstrings + (qstep, domain, B). No encoder state.
import numpy as np
import config, intra, motion
from expgolomb import ue_decode, se_decode
import hybrid
from codec2 import to_blocks, from_blocks, inv_zigzag

H, W = config.HEIGHT, config.WIDTH


def _read_block(s, pos):
    """-> (16 zig-zag levels, new_pos)"""
    cbf = s[pos]; pos += 1
    if cbf == '0':
        return np.zeros(16, np.int32), pos
    triples = []
    while True:
        run, pos = ue_decode(s, pos)
        level, pos = se_decode(s, pos)
        last = int(s[pos]); pos += 1
        triples.append((run, level, last))
        if last:
            break
    return hybrid.inv_run_level_last(triples), pos


def decode_intra(s, qstep, domain):
    nby, nbx = H // 4, W // 4
    recon = np.zeros((H, W), np.int32); pos = 0
    for by in range(nby):
        for bx in range(nbx):
            y, x = 4 * by, 4 * bx
            mode, pos = ue_decode(s, pos)
            zz, pos = _read_block(s, pos)
            lev = inv_zigzag(zz)[None]
            rhat = hybrid.dequant_blocks(lev, qstep, domain)[0]
            top, left = intra._get_neighbours(recon, y, x)
            pred = intra.make_prediction(mode, top, left)
            recon[y:y+4, x:x+4] = np.clip(pred + rhat, 0, 255)
    assert pos == len(s), "trailing bits"
    return recon


def decode_inter(s, ref, qstep, domain, B):
    nr, nc = H // B, W // B
    mv = np.zeros((nr, nc, 2), np.int32); pos = 0
    for by in range(nr):
        for bx in range(nc):
            px, py = motion.median_mvp(mv, by, bx)
            dx, pos = se_decode(s, pos); dy, pos = se_decode(s, pos)
            mv[by, bx] = (px + dx, py + dy)
    lev = []
    for _ in range((H // 4) * (W // 4)):
        zz, pos = _read_block(s, pos); lev.append(inv_zigzag(zz))
    rhat = from_blocks(hybrid.dequant_blocks(np.array(lev), qstep, domain), H, W)
    pred = motion.motion_compensate(ref, mv, B)
    assert pos == len(s), "trailing bits"
    return np.clip(pred + rhat, 0, 255).astype(np.int32)


def decode_sequence(streams, qstep, domain='dct', B=config.B):
    out = []
    for t, s in enumerate(streams):
        out.append(decode_intra(s, qstep, domain) if t == 0 else decode_inter(s, out[-1], qstep, domain, B))
    return out
