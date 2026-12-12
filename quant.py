# quant.py
# ---------------------------------------------------------------------------
# Assumption: qstep is a positive integer.  No fractional or zero qstep.
# ---------------------------------------------------------------------------

import numpy as np


def round_half_away(x: np.ndarray) -> np.ndarray:
    """Round half away from zero: sign(x) * floor(|x| + 0.5).

    Why not np.round?
    np.round uses "round half to even" (banker's rounding), which is
    asymmetric for half-integer values (-0.5 → 0 instead of -1).
    Here we always round 0.5 up in magnitude, matching the standard
    scalar rounding convention used in most codec quantizers.

    Parameters
    ----------
    x : array-like, any numeric dtype (will be cast to float64)

    Returns
    -------
    np.ndarray, dtype int32 – rounded values
    """
    xf = np.asarray(x, dtype=np.float64)
    # sign(0) == 0, so the x==0 case is handled naturally (0 * anything = 0)
    return (np.sign(xf) * np.floor(np.abs(xf) + 0.5)).astype(np.int32)


def quantize_residual(r: np.ndarray, qstep: int) -> np.ndarray:
    """Dead-zone scalar quantization of a residual array.

    Computes: r_hat = qstep * round_half_away(r / qstep)

    Division is performed in float64 to avoid integer truncation errors.
    With qstep == 1 this returns r unchanged (identity).

    Parameters
    ----------
    r     : np.ndarray, dtype int32 – unquantized residual (any shape)
    qstep : int > 0                 – quantization step size

    Returns
    -------
    np.ndarray, same shape, dtype int32 – quantized-and-dequantized residual
    """
    r32  = np.asarray(r, dtype=np.int32)
    # float64 division avoids integer truncation; keeps the full ratio
    rhat = qstep * round_half_away(r32.astype(np.float64) / float(qstep))
    return rhat.astype(np.int32)


def reconstruct(pred: np.ndarray, r_hat: np.ndarray) -> np.ndarray:
    """Add quantized residual to prediction and clip to [0, 255].

    All arithmetic is done in int32 to prevent uint8 overflow.

    Parameters
    ----------
    pred  : np.ndarray, int32 – prediction block (any shape, values in [0,255])
    r_hat : np.ndarray, int32 – quantized residual (same shape as pred)

    Returns
    -------
    np.ndarray, same shape, dtype int32 – reconstructed pixel values in [0,255]
    """
    p32 = np.asarray(pred,  dtype=np.int32)
    r32 = np.asarray(r_hat, dtype=np.int32)
    return np.clip(p32 + r32, 0, 255).astype(np.int32)

