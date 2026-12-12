# motion.py — Motion estimation and compensation for Part C
# Assumptions:
#   - Luma only (Y plane, int32, shape (288,352)).
#   - Block size B divides both WIDTH (352) and HEIGHT (288).
#   - MV convention: (dx, dy) = (horizontal, vertical) displacement.
#     Prediction of block at pixel (x,y): ref[y+dy : y+dy+B, x+dx : x+dx+B].
#   - MV field array shape: (n_rows_blocks, n_cols_blocks, 2),
#     [..., 0] = dx,  [..., 1] = dy.
#   - Reference frame is padded with SEARCH_RANGE=16 pixels (edge-replication)
#     before any SAD computation, so MVs from full-search lie in [-16, +16].
#   - TSS uses steps (8,4,2,1); max displacement per component = 15, so TSS
#     MVs lie in [-15, +15].
#   - Tie-breaking key (ascending): (abs(dx)+abs(dy), dy, dx).
#     Full RDO cost key: (cost_J, abs(dx)+abs(dy), dy, dx).
#   - MVp (predictor): component-wise median of left, top, top-right neighbours;
#     missing neighbours contribute (0,0); top-right of last column → (0,0).
#   - Rate R(MVD) = se_len(mvd_x) + se_len(mvd_y), where MVD = MV - MVp.
#   - J = SAD + lambda * R  (integer, using int64 internally to avoid overflow
#     for large lambda values used in tests such as 10^6).
#   - 1 Mbit = 10^6 bits (SI, consistent with the rest of the project).

import time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import io_yuv
import quant
import intra
from expgolomb import se_len, se_len_table
from config import SEARCH_RANGE, TSS_STEPS


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------

def pad_reference(ref: np.ndarray) -> np.ndarray:
    """Pad a reference frame with SEARCH_RANGE pixels on every side.

    Uses edge-replication so that candidates at the boundary are well-defined.

    Parameters
    ----------
    ref : np.ndarray, shape (H, W), dtype int32

    Returns
    -------
    np.ndarray, shape (H + 2*SEARCH_RANGE, W + 2*SEARCH_RANGE), dtype int32
    """
    return np.pad(ref.astype(np.int32), SEARCH_RANGE, mode='edge')


# ---------------------------------------------------------------------------
# SAD helpers
# ---------------------------------------------------------------------------

def sad_map_full(cur_block: np.ndarray, padded_ref: np.ndarray,
                 y: int, x: int, B: int) -> np.ndarray:
    """Compute a (33,33) SAD map for all candidate MVs in [-16,+16].

    The entry at [dy+16, dx+16] is the SAD between cur_block and the
    candidate patch ref[y+dy : y+dy+B, x+dx : x+dx+B].

    Parameters
    ----------
    cur_block   : np.ndarray, shape (B, B), dtype int32
    padded_ref  : np.ndarray, shape (H+32, W+32), dtype int32
                  (produced by pad_reference)
    y           : int  — block top-left row in the ORIGINAL (unpadded) frame
    x           : int  — block top-left col in the ORIGINAL (unpadded) frame
    B           : int  — block size

    Returns
    -------
    np.ndarray, shape (33, 33), dtype int32
        sad_map[dy+16, dx+16] = SAD for displacement (dx, dy)
    """
    SR = SEARCH_RANGE  # 16
    # Extract the (B+2*SR) × (B+2*SR) region from padded reference.
    # In padded coordinates, pixel (y,x) of the original is at (y+SR, x+SR).
    # Candidates for dy in [-SR, SR] and dx in [-SR, SR] correspond to
    # the slice padded_ref[y : y+B+2*SR, x : x+B+2*SR].
    region = padded_ref[y: y + B + 2 * SR, x: x + B + 2 * SR]  # (B+32, B+32)

    # sliding_window_view gives shape (33, 33, B, B)
    windows = sliding_window_view(region, (B, B))  # (33, 33, B, B)
    assert windows.shape[:2] == (2 * SR + 1, 2 * SR + 1), \
        f"Expected (33,33) windows, got {windows.shape[:2]}"

    # Absolute difference summed over block pixels → int32 SAD map
    sad = np.abs(windows.astype(np.int32) - cur_block).sum(axis=(2, 3))
    return sad.astype(np.int32)


def sad_single(cur_block: np.ndarray, padded_ref: np.ndarray,
               y: int, x: int, dx: int, dy: int, B: int) -> int:
    """Compute SAD for a single candidate MV (dx, dy).

    Parameters
    ----------
    cur_block   : np.ndarray, shape (B, B), dtype int32
    padded_ref  : np.ndarray, shape (H+32, W+32), dtype int32
    y, x        : int — block top-left in original frame
    dx, dy      : int — motion vector components
    B           : int — block size

    Returns
    -------
    int — sum of absolute differences
    """
    SR = SEARCH_RANGE
    cand = padded_ref[y + SR + dy: y + SR + dy + B,
                      x + SR + dx: x + SR + dx + B]
    return int(np.sum(np.abs(cur_block - cand)))


# ---------------------------------------------------------------------------
# Tie-breaking key
# ---------------------------------------------------------------------------

def _tie_key(dx: int, dy: int):
    """Return the tie-breaking sort key for a motion vector (dx, dy).

    Ascending key: (L1 norm, dy, dx) — prefer zero-motion, then small dy.
    """
    return (abs(dx) + abs(dy), dy, dx)


# ---------------------------------------------------------------------------
# MVP (Motion Vector Predictor)
# ---------------------------------------------------------------------------

def median_mvp(mv_field: np.ndarray, by: int, bx: int) -> tuple:
    """Compute the component-wise median MV predictor for block (by, bx).

    Neighbours:
      left     = mv_field[by,   bx-1] if bx > 0           else (0,0)
      top      = mv_field[by-1, bx  ] if by > 0           else (0,0)
      top-right= mv_field[by-1, bx+1] if by>0 and bx+1<ncols else (0,0)

    The predictor is the component-wise median of the three neighbours.

    Parameters
    ----------
    mv_field : np.ndarray, shape (n_rows, n_cols, 2), dtype int32
               mv_field[...,0]=dx, mv_field[...,1]=dy; (0,0) for future blocks
    by, bx   : int — block row and column index

    Returns
    -------
    (mvp_dx, mvp_dy) : tuple of int
    """
    n_rows, n_cols = mv_field.shape[:2]

    left = (int(mv_field[by, bx - 1, 0]), int(mv_field[by, bx - 1, 1])) \
        if bx > 0 else (0, 0)
    top = (int(mv_field[by - 1, bx, 0]), int(mv_field[by - 1, bx, 1])) \
        if by > 0 else (0, 0)
    top_right = (int(mv_field[by - 1, bx + 1, 0]),
                 int(mv_field[by - 1, bx + 1, 1])) \
        if (by > 0 and bx + 1 < n_cols) else (0, 0)

    mvp_dx = sorted([left[0], top[0], top_right[0]])[1]
    mvp_dy = sorted([left[1], top[1], top_right[1]])[1]
    return mvp_dx, mvp_dy


# ---------------------------------------------------------------------------
# Full Search (vectorised)
# ---------------------------------------------------------------------------

def full_search_block(cur_block: np.ndarray, padded_ref: np.ndarray,
                      y: int, x: int, B: int,
                      mvp: tuple = (0, 0), lam: int = 0) -> dict:
    """Find the best MV for one block using exhaustive full search.

    Evaluates all 33×33 = 1089 candidates with MVs in [-16,+16].
    Uses a vectorised SAD map (sliding_window_view).

    Parameters
    ----------
    cur_block   : np.ndarray, shape (B, B), dtype int32
    padded_ref  : np.ndarray, shape (H+32, W+32), dtype int32
    y, x        : int — block top-left in original frame
    B           : int — block size
    mvp         : (mvp_dx, mvp_dy) int tuple — MV predictor
    lam         : int — lambda for J = SAD + lam * R

    Returns
    -------
    dict with keys:
        'mv'   : (dx, dy) int tuple
        'sad'  : int — SAD of the winning candidate
        'cost' : int — J = SAD + lam*R of the winning candidate
        'n'    : int — number of candidates evaluated (always 1089)
        'visited' : None (not tracked for full search)
    """
    SR = SEARCH_RANGE  # 16
    sad_map = sad_map_full(cur_block, padded_ref, y, x, B)  # (33,33) int32

    # Rate map: se_len of MVD for each candidate
    # MVD_x = dx - mvp_dx, MVD_y = dy - mvp_dy
    # Candidates: dx/dy in [-SR, SR]
    mvp_dx, mvp_dy = mvp
    # Build 1-D rate tables for x and y independently
    # Candidate dx values: -SR, ..., +SR  (length 2*SR+1 = 33)
    dx_arr = np.arange(-SR, SR + 1, dtype=np.int32)
    dy_arr = np.arange(-SR, SR + 1, dtype=np.int32)
    mvd_x = dx_arr - mvp_dx
    mvd_y = dy_arr - mvp_dy

    # se_len for each MVD value — use scalar se_len via vectorised mapping
    # MVD range: [-SR-max|mvp|, SR+max|mvp|]; mvp can be at most SR=16
    # so MVD ∈ [-32, 32].  Use se_len_table for speed.
    _vmin = -SR - SR
    _vmax = SR + SR
    _tbl = se_len_table(_vmin, _vmax)  # length 2*(2*SR)+1

    def _rate_arr(mvd_1d):
        idx = mvd_1d - _vmin  # index into table
        return _tbl[idx]

    rate_x = _rate_arr(mvd_x)         # shape (33,)
    rate_y = _rate_arr(mvd_y)         # shape (33,)
    rate_map = (rate_y[:, None] + rate_x[None, :]).astype(np.int32)  # (33,33)

    # Cost map: use int64 to handle large lambda safely
    cost_map = sad_map.astype(np.int64) + np.int64(lam) * rate_map.astype(np.int64)

    # --- Tie-breaking with lexsort ---
    # We want: argmin of (cost, L1_norm, dy, dx)
    # np.lexsort sorts by last key first → put primary key last.
    # Flatten everything.
    n = 2 * SR + 1  # 33
    dy_grid = np.repeat(dy_arr, n).reshape(n, n)   # (33,33)
    dx_grid = np.tile(dx_arr, n).reshape(n, n)      # (33,33)
    l1_grid = (np.abs(dx_grid) + np.abs(dy_grid)).astype(np.int32)

    cost_flat = cost_map.ravel()
    l1_flat = l1_grid.ravel()
    dy_flat = dy_grid.ravel().astype(np.int32)
    dx_flat = dx_grid.ravel().astype(np.int32)

    # lexsort: rightmost key is primary; we want primary=cost, secondary=l1,
    # tertiary=dy, quaternary=dx.
    order = np.lexsort((dx_flat, dy_flat, l1_flat, cost_flat))
    best_idx = int(order[0])

    best_dx = int(dx_flat[best_idx])
    best_dy = int(dy_flat[best_idx])
    best_sad = int(sad_map.ravel()[best_idx])
    best_cost = int(cost_flat[best_idx])

    return {
        'mv': (best_dx, best_dy),
        'sad': best_sad,
        'cost': best_cost,
        'n': 1089,
        'visited': None,
    }


def full_search_block_loop(cur_block: np.ndarray, padded_ref: np.ndarray,
                           y: int, x: int, B: int,
                           mvp: tuple = (0, 0), lam: int = 0) -> dict:
    """Find the best MV using an explicit Python loop over all candidates.

    Identical result to full_search_block; used only for reference timing.

    Parameters
    ----------
    cur_block   : np.ndarray, shape (B, B), dtype int32
    padded_ref  : np.ndarray, shape (H+32, W+32), dtype int32
    y, x        : int — block top-left in original frame
    B           : int — block size
    mvp         : (mvp_dx, mvp_dy) int tuple
    lam         : int

    Returns
    -------
    dict — same keys as full_search_block
    """
    SR = SEARCH_RANGE
    mvp_dx, mvp_dy = mvp
    best_cost = float('inf')
    best_mv = (0, 0)
    best_sad = 0

    for dy in range(-SR, SR + 1):
        for dx in range(-SR, SR + 1):
            s = sad_single(cur_block, padded_ref, y, x, dx, dy, B)
            mvd_x = dx - mvp_dx
            mvd_y = dy - mvp_dy
            r = se_len(mvd_x) + se_len(mvd_y)
            cost = s + lam * r
            key = (cost, abs(dx) + abs(dy), dy, dx)
            best_key = (best_cost, abs(best_mv[0]) + abs(best_mv[1]),
                        best_mv[1], best_mv[0])
            if key < best_key:
                best_cost = cost
                best_sad = s
                best_mv = (dx, dy)

    return {
        'mv': best_mv,
        'sad': best_sad,
        'cost': int(best_cost),
        'n': 1089,
        'visited': None,
    }


# ---------------------------------------------------------------------------
# Three-Step Search
# ---------------------------------------------------------------------------

def tss_block(cur_block: np.ndarray, padded_ref: np.ndarray,
              y: int, x: int, B: int,
              mvp: tuple = (0, 0), lam: int = 0,
              steps: tuple = TSS_STEPS) -> dict:
    """Find the best MV for one block using Three-Step Search.

    Steps are taken in sequence (default 8,4,2,1).  At each step the 8
    neighbours at ±step are evaluated; the centre moves to the best point.
    Candidates are memoised so each pixel position is evaluated at most once.

    Parameters
    ----------
    cur_block : np.ndarray, shape (B, B), dtype int32
    padded_ref: np.ndarray, shape (H+32, W+32), dtype int32
    y, x      : int — block top-left in original frame
    B         : int — block size
    mvp       : (mvp_dx, mvp_dy) int tuple
    lam       : int
    steps     : tuple of int — TSS step sizes (default from config)

    Returns
    -------
    dict with keys:
        'mv'      : (dx, dy) int tuple
        'sad'     : int — SAD of the winning candidate
        'cost'    : int — J of the winning candidate
        'n'       : int — number of unique candidates evaluated
        'visited' : list of (dx, dy, sad, cost) in evaluation order
    """
    SR = SEARCH_RANGE  # 16 — hard boundary for all candidates
    mvp_dx, mvp_dy = mvp

    # 8-connected neighbourhood offsets (excluding centre)
    _offsets = [(-1, -1), (0, -1), (1, -1),
                (-1,  0),          (1,  0),
                (-1,  1), (0,  1), (1,  1)]

    def _cost(dx, dy):
        s = sad_single(cur_block, padded_ref, y, x, dx, dy, B)
        mvd_x = dx - mvp_dx
        mvd_y = dy - mvp_dy
        r = se_len(mvd_x) + se_len(mvd_y)
        return s, int(s + lam * r)

    cache = {}     # (dx,dy) → (sad, cost)
    visited = []   # list of (dx, dy, sad, cost) in evaluation order

    def _eval(dx, dy):
        """Evaluate (dx,dy) if not already in cache; return (sad, cost)."""
        if (dx, dy) not in cache:
            s, c = _cost(dx, dy)
            cache[(dx, dy)] = (s, c)
            visited.append((dx, dy, s, c))
        return cache[(dx, dy)]

    # Evaluate the initial centre (0, 0)
    cx, cy = 0, 0
    _eval(cx, cy)

    for step in steps:
        candidates = [(cx, cy)]   # always include current centre
        for odx, ody in _offsets:
            ndx = cx + odx * step
            ndy = cy + ody * step
            # Skip candidates outside the full-search range
            if abs(ndx) > SR or abs(ndy) > SR:
                continue
            candidates.append((ndx, ndy))

        # Evaluate all and pick best with tie-breaking
        best = None
        best_key = None
        for dx, dy in candidates:
            s, c = _eval(dx, dy)
            key = (c, abs(dx) + abs(dy), dy, dx)
            if best_key is None or key < best_key:
                best_key = key
                best = (dx, dy, s, c)

        cx, cy = best[0], best[1]

    best_dx, best_dy, best_sad, best_cost = best

    return {
        'mv': (best_dx, best_dy),
        'sad': best_sad,
        'cost': best_cost,
        'n': len(cache),
        'visited': visited,
    }


# ---------------------------------------------------------------------------
# Frame-level motion estimation
# ---------------------------------------------------------------------------

def estimate_motion_frame(cur: np.ndarray, ref: np.ndarray, B: int,
                          method: str = 'fs', lam: int = 0) -> dict:
    """Estimate motion vectors for all blocks in a frame.

    Parameters
    ----------
    cur    : np.ndarray, shape (H, W), dtype int32 — current frame
    ref    : np.ndarray, shape (H, W), dtype int32 — reference frame
    B      : int — block size
    method : str — 'fs' (full search, vectorised) or 'tss'
    lam    : int — lambda for RDO

    Returns
    -------
    dict with keys:
        'mv'       : np.ndarray, shape (n_rows, n_cols, 2), dtype int32
                     [...,0]=dx, [...,1]=dy
        'sad'      : np.ndarray, shape (n_rows, n_cols), dtype int32
        'cost'     : np.ndarray, shape (n_rows, n_cols), dtype int32
        'rate'     : np.ndarray, shape (n_rows, n_cols), dtype int32
                     bits for MVD (rate = (cost-sad)/lam if lam>0)
        'mvp'      : np.ndarray, shape (n_rows, n_cols, 2), dtype int32
        'n_evals'  : np.ndarray, shape (n_rows, n_cols), dtype int32
        'time_s'   : float — wall-clock seconds for the search loop only
    """
    H, W = cur.shape
    n_rows = H // B
    n_cols = W // B

    padded_ref = pad_reference(ref)

    mv_field = np.zeros((n_rows, n_cols, 2), dtype=np.int32)
    sad_field = np.zeros((n_rows, n_cols), dtype=np.int32)
    cost_field = np.zeros((n_rows, n_cols), dtype=np.int32)
    rate_field = np.zeros((n_rows, n_cols), dtype=np.int32)
    mvp_field = np.zeros((n_rows, n_cols, 2), dtype=np.int32)
    n_evals_field = np.zeros((n_rows, n_cols), dtype=np.int32)

    t0 = time.perf_counter()

    for by in range(n_rows):
        for bx in range(n_cols):
            y = by * B
            x = bx * B
            cur_block = cur[y: y + B, x: x + B].astype(np.int32)

            # Compute MVp from already-filled mv_field
            mvp = median_mvp(mv_field, by, bx)
            mvp_field[by, bx, 0] = mvp[0]
            mvp_field[by, bx, 1] = mvp[1]

            if method == 'fs':
                res = full_search_block(cur_block, padded_ref, y, x, B, mvp, lam)
            elif method == 'tss':
                res = tss_block(cur_block, padded_ref, y, x, B, mvp, lam)
            else:
                raise ValueError(f"Unknown method: {method!r}. Use 'fs' or 'tss'.")

            dx, dy = res['mv']
            mv_field[by, bx, 0] = dx
            mv_field[by, bx, 1] = dy
            sad_field[by, bx] = res['sad']
            cost_field[by, bx] = res['cost']
            n_evals_field[by, bx] = res['n']

            # Rate in bits for the MVD
            if lam > 0:
                rate_field[by, bx] = (res['cost'] - res['sad']) // lam
            else:
                mvd_x = dx - mvp[0]
                mvd_y = dy - mvp[1]
                rate_field[by, bx] = se_len(mvd_x) + se_len(mvd_y)

    t1 = time.perf_counter()

    return {
        'mv': mv_field,
        'sad': sad_field,
        'cost': cost_field,
        'rate': rate_field,
        'mvp': mvp_field,
        'n_evals': n_evals_field,
        'time_s': t1 - t0,
    }


# ---------------------------------------------------------------------------
# Motion compensation
# ---------------------------------------------------------------------------

def motion_compensate(ref: np.ndarray, mv_field: np.ndarray, B: int) -> np.ndarray:
    """Build a predicted frame from a reference and a motion vector field.

    Parameters
    ----------
    ref      : np.ndarray, shape (H, W), dtype int32
    mv_field : np.ndarray, shape (n_rows, n_cols, 2), dtype int32
               [...,0]=dx, [...,1]=dy
    B        : int — block size

    Returns
    -------
    np.ndarray, shape (H, W), dtype int32 — motion-compensated prediction
    """
    H, W = ref.shape
    n_rows = H // B
    n_cols = W // B
    padded_ref = pad_reference(ref)
    SR = SEARCH_RANGE
    pred = np.empty((H, W), dtype=np.int32)

    for by in range(n_rows):
        for bx in range(n_cols):
            y = by * B
            x = bx * B
            dx = int(mv_field[by, bx, 0])
            dy = int(mv_field[by, bx, 1])
            # In padded coordinates, block at (y,x) → (y+SR, x+SR)
            pred[y: y + B, x: x + B] = \
                padded_ref[y + SR + dy: y + SR + dy + B,
                           x + SR + dx: x + SR + dx + B]

    return pred


# ---------------------------------------------------------------------------
# Inter-frame encoder / decoder
# ---------------------------------------------------------------------------

def encode_inter_frame(cur: np.ndarray, ref: np.ndarray,
                       B: int, method: str = 'fs',
                       lam: int = 0, qstep: int = 8) -> dict:
    """Encode one inter frame: ME → MC → residual → quantise → reconstruct.

    Parameters
    ----------
    cur    : np.ndarray, shape (H, W), dtype int32 — current (original) frame
    ref    : np.ndarray, shape (H, W), dtype int32 — decoded reference frame
    B      : int — block size
    method : str — 'fs' or 'tss'
    lam    : int — lambda for RDO
    qstep  : int — quantisation step

    Returns
    -------
    dict with keys:
        'pred'      : np.ndarray (H,W) int32 — motion-compensated prediction
        'residual'  : np.ndarray (H,W) int32 — cur - pred
        'r_hat'     : np.ndarray (H,W) int32 — quantised residual
        'recon'     : np.ndarray (H,W) int32 — reconstructed frame, clipped [0,255]
        'mv'        : np.ndarray (n_rows,n_cols,2) int32
        'sad'       : np.ndarray (n_rows,n_cols) int32
        'cost'      : np.ndarray (n_rows,n_cols) int32
        'rate'      : np.ndarray (n_rows,n_cols) int32 — MVD bits per block
        'mvp'       : np.ndarray (n_rows,n_cols,2) int32
        'n_evals'   : np.ndarray (n_rows,n_cols) int32
        'time_s'    : float
    """
    me = estimate_motion_frame(cur, ref, B, method=method, lam=lam)

    pred = motion_compensate(ref, me['mv'], B)
    residual = (cur - pred).astype(np.int32)
    r_hat = quant.quantize_residual(residual, qstep)
    recon = quant.reconstruct(pred, r_hat)

    return {
        'pred': pred,
        'residual': residual,
        'r_hat': r_hat,
        'recon': recon,
        'mv': me['mv'],
        'sad': me['sad'],
        'cost': me['cost'],
        'rate': me['rate'],
        'mvp': me['mvp'],
        'n_evals': me['n_evals'],
        'time_s': me['time_s'],
    }


def decode_inter_frame(ref: np.ndarray, mv_field: np.ndarray,
                       r_hat: np.ndarray, B: int) -> np.ndarray:
    """Decode one inter frame at the receiver.

    Parameters
    ----------
    ref      : np.ndarray, shape (H, W), dtype int32 — decoded reference
    mv_field : np.ndarray, shape (n_rows, n_cols, 2), dtype int32
    r_hat    : np.ndarray, shape (H, W), dtype int32 — dequantised residual
    B        : int — block size

    Returns
    -------
    np.ndarray, shape (H, W), dtype int32 — decoded frame, clipped [0,255]
    """
    pred = motion_compensate(ref, mv_field, B)
    return quant.reconstruct(pred, r_hat)


# ---------------------------------------------------------------------------
# Sequence encoder
# ---------------------------------------------------------------------------

def encode_sequence(path: str, n_frames: int, B: int,
                    method: str = 'fs', lam: int = 0,
                    qstep: int = 8) -> list:
    """Encode a sequence of luma frames (frame 0 = intra, rest = inter).

    Parameters
    ----------
    path     : str — path to the .yuv file
    n_frames : int — number of frames to encode
    B        : int — block size
    method   : str — 'fs' or 'tss'
    lam      : int — lambda for RDO
    qstep    : int — quantisation step

    Returns
    -------
    list of dicts, one per frame.  Each dict contains at minimum:
        'frame_type' : str — 'I' or 'P'
        'Y_orig'     : np.ndarray (H,W) int32 — original luma
        'recon'      : np.ndarray (H,W) int32 — reconstructed luma
        plus all keys from encode_intra_frame or encode_inter_frame.
    """
    results = []
    for t in range(n_frames):
        Y = io_yuv.read_frame_y(path, t).astype(np.int32)

        if t == 0:
            # Intra frame
            frame_dict = intra.encode_intra_frame(Y, qstep)
            frame_dict['frame_type'] = 'I'
            frame_dict['Y_orig'] = Y
        else:
            # Inter frame; use previous reconstructed frame as reference
            ref = results[t - 1]['recon']
            frame_dict = encode_inter_frame(Y, ref, B, method=method,
                                            lam=lam, qstep=qstep)
            frame_dict['frame_type'] = 'P'
            frame_dict['Y_orig'] = Y

        results.append(frame_dict)

    return results

