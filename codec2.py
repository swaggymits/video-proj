# codec2.py — shared tools for Assignment 2 (zig-zag, quantisation, run-level-last, helpers)
import numpy as np

def _zigzag_order(n=4):
    order = []
    for s in range(2 * n - 1):
        rows = range(min(s, n - 1), max(0, s - n + 1) - 1, -1)  # descending row
        cells = [(r, s - r) for r in rows]
        if s % 2 == 1:
            cells = cells[::-1]  # odd diagonals: start at top (row 0, col s)
        order += cells
    return order

ZZ = _zigzag_order()
ZZ_IDX = np.array([r * 4 + c for r, c in ZZ])          # flat index of k-th scanned coeff
assert sorted(ZZ_IDX.tolist()) == list(range(16))

def to_blocks(F, bs=4):
    """(H,W) -> (nby*nbx, bs, bs) in raster block order."""
    H, W = F.shape
    return F.reshape(H // bs, bs, W // bs, bs).swapaxes(1, 2).reshape(-1, bs, bs)

def from_blocks(Bk, H, W, bs=4):
    return Bk.reshape(H // bs, W // bs, bs, bs).swapaxes(1, 2).reshape(H, W)

def zigzag(block):
    return np.asarray(block).reshape(-1)[ZZ_IDX]

def inv_zigzag(vec):
    out = np.zeros(16, dtype=np.asarray(vec).dtype)
    out[ZZ_IDX] = vec
    return out.reshape(4, 4)
