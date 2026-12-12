# intra.py
# ---------------------------------------------------------------------------
# Assumptions / ambiguities resolved:
#   1. The encoder infers frame dimensions from Y.shape (must be multiples
#      of 4).  Defaults of 288×352 are NOT hard-coded, so the same functions
#      work for synthetic test images of any multiple-of-4 size.
#   2. Mode tie-breaking: on equal SAD, the lowest mode index wins
#      (0=Vertical > 1=Horizontal > 2=DC).
#   3. Missing border neighbours are always replaced by 128 (not by any
#      neighbouring block's value).
#   4. All intermediate arithmetic is kept in int32 / int64; uint8 is never
#      used inside this module.
#   5. The inner block loop is intentionally NOT vectorized across blocks
#      because each block depends on the already-reconstructed neighbours.
# ---------------------------------------------------------------------------

import numpy as np
from quant import quantize_residual, reconstruct

# ---------------------------------------------------------------------------
# Mode constants
# ---------------------------------------------------------------------------
MODE_VERTICAL   = 0
MODE_HORIZONTAL = 1
MODE_DC         = 2
BLOCK_SIZE      = 4


# ---------------------------------------------------------------------------
# Single-block helpers
# ---------------------------------------------------------------------------

def make_prediction(mode: int, top: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Build a 4×4 int32 intra prediction block.

    Mode 0 – Vertical  : every row is copied from `top` (4 samples).
    Mode 1 – Horizontal: every column is copied from `left` (4 samples),
                         i.e. pred[i, j] = left[i] for all j.
    Mode 2 – DC        : pred = (sum(top) + sum(left) + 4) // 8  (scalar).
                         The +4 rounds the integer average to nearest.

    Parameters
    ----------
    mode : int             – 0, 1 or 2
    top  : np.ndarray (4,) int32 – reconstructed row above the block
                                   (or four 128s at the top border)
    left : np.ndarray (4,) int32 – reconstructed column to the left
                                   (or four 128s at the left border)

    Returns
    -------
    np.ndarray, shape (4, 4), dtype int32
    """
    top  = np.asarray(top,  dtype=np.int32)
    left = np.asarray(left, dtype=np.int32)

    if mode == MODE_VERTICAL:
        # Broadcast top row to all 4 rows
        pred = np.tile(top[np.newaxis, :], (BLOCK_SIZE, 1))

    elif mode == MODE_HORIZONTAL:
        # Broadcast left column to all 4 columns
        pred = np.tile(left[:, np.newaxis], (1, BLOCK_SIZE))

    else:  # MODE_DC
        dc   = (int(top.sum()) + int(left.sum()) + 4) // 8   # int arithmetic
        pred = np.full((BLOCK_SIZE, BLOCK_SIZE), dc, dtype=np.int32)

    return pred.astype(np.int32)


def _get_neighbours(
    recon: np.ndarray, y: int, x: int
) -> tuple:
    """Return (top, left) neighbour arrays for block at pixel origin (y, x).

    Uses the RECONSTRUCTED frame; missing neighbours are 128.

    Parameters
    ----------
    recon : np.ndarray (H, W) int32 – reconstructed frame so far
    y     : int – pixel row of the block's top-left corner
    x     : int – pixel column of the block's top-left corner

    Returns
    -------
    top  : np.ndarray (4,) int32
    left : np.ndarray (4,) int32
    """
    BS = BLOCK_SIZE
    top  = (recon[y - 1, x:x + BS].copy()
            if y > 0
            else np.full(BS, 128, dtype=np.int32))
    left = (recon[y:y + BS, x - 1].copy()
            if x > 0
            else np.full(BS, 128, dtype=np.int32))
    return top, left


def _select_mode(
    orig_block: np.ndarray, top: np.ndarray, left: np.ndarray
) -> tuple:
    """Pick the best intra mode by minimum SAD; ties go to lowest index.

    Parameters
    ----------
    orig_block : np.ndarray (4, 4) int32 – original pixel block
    top        : np.ndarray (4,)   int32 – top neighbour
    left       : np.ndarray (4,)   int32 – left neighbour

    Returns
    -------
    best_mode : int – 0, 1 or 2
    best_pred : np.ndarray (4, 4) int32 – prediction for the chosen mode
    best_sad  : int – the SAD of the chosen mode
    """
    best_sad  = -1
    best_mode = 0
    best_pred = None

    for mode in range(3):   # 0=V, 1=H, 2=DC  → iterate low→high for tie rule
        pred = make_prediction(mode, top, left)
        sad  = int(np.sum(np.abs(orig_block - pred)))
        if best_sad < 0 or sad < best_sad:   # strictly less: low index wins ties
            best_sad  = sad
            best_mode = mode
            best_pred = pred

    return best_mode, best_pred, best_sad


# ---------------------------------------------------------------------------
# Frame-level encode / decode
# ---------------------------------------------------------------------------

def encode_intra_frame(Y: np.ndarray, qstep: int) -> dict:
    """Encode one luma frame with 4×4 intra prediction.

    Processes blocks in raster order (left → right, top → bottom).
    Neighbours always come from the already-RECONSTRUCTED frame.
    Vectorization is applied only inside each 4×4 block.

    Parameters
    ----------
    Y     : np.ndarray (H, W) uint8 or int32 – original luma frame
    qstep : int > 0 – quantization step size (1 = lossless)

    Returns
    -------
    dict with keys:
        'recon'    : (H, W) int32 – pixel-domain reconstructed frame
        'modes'    : (H//4, W//4) int32 – chosen mode per block
        'sad_best' : (H//4, W//4) int32 – best SAD per block
        'residual' : (H, W) int32 – unquantized residual r = orig - pred
        'pred'     : (H, W) int32 – assembled prediction frame
        'r_hat'    : (H, W) int32 – quantized residual (decoder input)
    """
    Y32 = np.asarray(Y, dtype=np.int32)
    H, W = Y32.shape
    assert H % BLOCK_SIZE == 0 and W % BLOCK_SIZE == 0, \
        f"Frame {H}×{W} must be a multiple of {BLOCK_SIZE}"
    nby = H // BLOCK_SIZE
    nbx = W // BLOCK_SIZE

    # Output arrays – all int32
    recon    = np.zeros((H, W), dtype=np.int32)
    modes    = np.zeros((nby, nbx), dtype=np.int32)
    sad_best = np.zeros((nby, nbx), dtype=np.int32)
    residual = np.zeros((H, W), dtype=np.int32)
    pred_map = np.zeros((H, W), dtype=np.int32)
    r_hat    = np.zeros((H, W), dtype=np.int32)

    BS = BLOCK_SIZE

    for by in range(nby):
        for bx in range(nbx):
            y = by * BS
            x = bx * BS

            orig_block = Y32[y:y + BS, x:x + BS]       # (4,4) int32

            # Neighbours from the RECONSTRUCTED frame
            top, left = _get_neighbours(recon, y, x)

            # Mode decision (against the ORIGINAL block)
            mode, pred, sad = _select_mode(orig_block, top, left)

            # Residual, quantisation, reconstruction
            r    = orig_block - pred                        # int32, (4,4)
            rhat = quantize_residual(r, qstep)              # int32, (4,4)
            brec = reconstruct(pred, rhat)                  # int32, (4,4), [0,255]

            # Update reconstructed frame immediately (future blocks depend on it)
            recon[y:y + BS, x:x + BS]    = brec
            modes[by, bx]                = mode
            sad_best[by, bx]             = sad
            residual[y:y + BS, x:x + BS] = r
            pred_map[y:y + BS, x:x + BS] = pred
            r_hat[y:y + BS, x:x + BS]   = rhat

    return {
        "recon":    recon,
        "modes":    modes,
        "sad_best": sad_best,
        "residual": residual,
        "pred":     pred_map,
        "r_hat":    r_hat,
    }


def decode_intra_frame(
    modes:       np.ndarray,
    r_hat_frame: np.ndarray,
    shape:       tuple,
) -> np.ndarray:
    """Reconstruct a luma frame from modes and quantized residuals.

    Models the decoder: rebuilds predictions from the reconstructed
    frame in the same raster order and with the same neighbour rule.

    Parameters
    ----------
    modes       : np.ndarray (nby, nbx) int32 – mode per block
    r_hat_frame : np.ndarray (H, W)     int32 – quantized residual frame
    shape       : (H, W) tuple          int   – frame dimensions

    Returns
    -------
    np.ndarray (H, W) int32 – reconstructed frame (identical to encoder's
    'recon' when given the same modes and r_hat)
    """
    H, W   = shape
    BS     = BLOCK_SIZE
    nby    = H // BS
    nbx    = W // BS
    recon  = np.zeros((H, W), dtype=np.int32)

    for by in range(nby):
        for bx in range(nbx):
            y = by * BS
            x = bx * BS

            top, left = _get_neighbours(recon, y, x)
            pred      = make_prediction(int(modes[by, bx]), top, left)
            rhat      = r_hat_frame[y:y + BS, x:x + BS]
            brec      = reconstruct(pred, rhat)

            recon[y:y + BS, x:x + BS] = brec

    return recon

