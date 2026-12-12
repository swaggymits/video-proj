# io_yuv.py
# ---------------------------------------------------------------------------
# Assumptions / ambiguities resolved:
#   1. The <SEQUENCE_NAME>, file <seq>_cif.yuv, and frame count N are left as
#      placeholders in the __main__ block; substitute them before running.
#   2. psnr() accepts any array-like for a and b (NumPy arrays or plain lists).
#      Both inputs are cast to int32 before arithmetic (as required).
#   3. count_frames() raises ValueError (not AssertionError) on a non-multiple
#      file size, so callers can catch it programmatically.
#   4. read_frame_yuv / read_frame_y raise ValueError (not IOError) when the
#      file is too short for the requested frame, keeping error type consistent.
# ---------------------------------------------------------------------------

import os
import math
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CIF_WIDTH  = 352
CIF_HEIGHT = 288


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _frame_size(width: int, height: int) -> int:
    """Return the byte size of one YUV 4:2:0 frame.

    Parameters
    ----------
    width  : int – luma width  (must be even)
    height : int – luma height (must be even)

    Returns
    -------
    int – width * height * 3 // 2
    """
    return width * height * 3 // 2


def _check_frame_available(path: str, n: int, frame_size: int) -> None:
    """Raise ValueError if frame n cannot be fully read from *path*.

    Parameters
    ----------
    path       : str  – file path
    n          : int  – 0-based frame index
    frame_size : int  – bytes per frame
    """
    file_size = os.path.getsize(path)
    min_bytes = (n + 1) * frame_size
    if file_size < min_bytes:
        raise ValueError(
            f"File '{path}' is too short for frame {n}: "
            f"need at least {min_bytes} bytes, found {file_size}."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def read_frame_yuv(
    path: str,
    n: int,
    width: int = CIF_WIDTH,
    height: int = CIF_HEIGHT,
) -> tuple:
    """Read one YUV 4:2:0 frame from a raw planar file.

    The file layout is:
        frame 0: Y[height×width] | U[h/2×w/2] | V[h/2×w/2]
        frame 1: ...
    All planes are stored row-major (C order), 8-bit unsigned.

    Parameters
    ----------
    path   : str – path to the raw .yuv file
    n      : int – 0-based frame index
    width  : int – luma width  (default 352)
    height : int – luma height (default 288)

    Returns
    -------
    Y : np.ndarray, shape (height, width),       dtype uint8
    U : np.ndarray, shape (height//2, width//2), dtype uint8
    V : np.ndarray, shape (height//2, width//2), dtype uint8

    Raises
    ------
    ValueError – if the file is too short to contain frame n
    """
    fs   = _frame_size(width, height)
    _check_frame_available(path, n, fs)

    offset = n * fs                           # byte offset of this frame
    raw    = np.fromfile(path, dtype=np.uint8, count=fs, offset=offset)

    # --- split into Y, U, V planes ---
    y_size  = width * height                  # luma samples
    uv_size = (width // 2) * (height // 2)   # chroma samples per plane

    Y = raw[:y_size                        ].reshape(height,       width)
    U = raw[y_size          : y_size + uv_size].reshape(height // 2, width // 2)
    V = raw[y_size + uv_size:              ].reshape(height // 2, width // 2)

    return Y, U, V


def read_frame_y(
    path: str,
    n: int,
    width: int = CIF_WIDTH,
    height: int = CIF_HEIGHT,
) -> np.ndarray:
    """Read only the luma (Y) plane of frame n from a raw YUV 4:2:0 file.

    Parameters
    ----------
    path   : str – path to the raw .yuv file
    n      : int – 0-based frame index
    width  : int – luma width  (default 352)
    height : int – luma height (default 288)

    Returns
    -------
    Y : np.ndarray, shape (height, width), dtype uint8

    Raises
    ------
    ValueError – if the file is too short to contain frame n
    """
    Y, _, _ = read_frame_yuv(path, n, width, height)
    return Y


def count_frames(
    path: str,
    width: int = CIF_WIDTH,
    height: int = CIF_HEIGHT,
) -> int:
    """Return the number of complete YUV 4:2:0 frames in a raw file.

    Parameters
    ----------
    path   : str – path to the raw .yuv file
    width  : int – luma width  (default 352)
    height : int – luma height (default 288)

    Returns
    -------
    int – total number of frames

    Raises
    ------
    ValueError – if the file size is not an exact multiple of the frame size
    """
    fs        = _frame_size(width, height)
    file_size = os.path.getsize(path)

    if file_size % fs != 0:
        raise ValueError(
            f"File '{path}' size ({file_size} bytes) is not an exact multiple "
            f"of frame size ({fs} bytes). The file may be corrupt or truncated."
        )

    return file_size // fs


def psnr(a, b, peak: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio between two arrays.

    Both inputs are converted to int32 before subtraction to prevent uint8
    overflow/wraparound, then to float64 for the mean computation.

    Parameters
    ----------
    a    : array-like – reference signal (any integer or float dtype)
    b    : array-like – reconstructed signal (same shape as a)
    peak : float      – maximum possible pixel value (default 255)

    Returns
    -------
    float – PSNR in dB; float('inf') if the two arrays are identical (MSE == 0)
    """
    a = np.asarray(a, dtype=np.int32)
    b = np.asarray(b, dtype=np.int32)

    diff = a - b                                    # int32 subtraction, no overflow
    mse  = np.mean(diff.astype(np.float64) ** 2)   # float64 mean

    if mse == 0.0:
        return float('inf')

    return 10.0 * math.log10((float(peak) ** 2) / mse)


# ---------------------------------------------------------------------------
# Self-test  (python io_yuv.py <path_to_yuv>)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # -----------------------------------------------------------------------
    # EDIT THIS LINE before running: replace with your actual .yuv file path.
    # Example:  YUV_PATH = "foreman_cif.yuv"
    # -----------------------------------------------------------------------
    YUV_PATH = sys.argv[1] if len(sys.argv) > 1 else "sequence_cif.yuv"

    print("=" * 60)
    print(f"File : {YUV_PATH}")

    # 1. Count frames --------------------------------------------------------
    n_frames = count_frames(YUV_PATH)
    print(f"Frames in file: {n_frames}")

    # 2. Read frame 0 --------------------------------------------------------
    Y0, U0, V0 = read_frame_yuv(YUV_PATH, 0)

    assert Y0.shape == (288, 352), f"Y0 shape wrong: {Y0.shape}"
    assert U0.shape == (144, 176), f"U0 shape wrong: {U0.shape}"
    assert V0.shape == (144, 176), f"V0 shape wrong: {V0.shape}"
    assert Y0.dtype == np.uint8,   f"Y0 dtype wrong: {Y0.dtype}"
    assert U0.dtype == np.uint8,   f"U0 dtype wrong: {U0.dtype}"
    assert V0.dtype == np.uint8,   f"V0 dtype wrong: {V0.dtype}"
    print(f"Frame 0 – Y min={Y0.min():3d}  max={Y0.max():3d}")

    # 3. Read frame 1 (Y only) -----------------------------------------------
    Y1 = read_frame_y(YUV_PATH, 1)

    assert Y1.shape == (288, 352), f"Y1 shape wrong: {Y1.shape}"
    assert Y1.dtype == np.uint8,   f"Y1 dtype wrong: {Y1.dtype}"
    print(f"Frame 1 – Y min={Y1.min():3d}  max={Y1.max():3d}")

    # 4. PSNR sanity checks --------------------------------------------------
    inf_val = psnr(Y0, Y0)                   # identical → inf
    finite   = psnr(Y0, Y1)                  # different frames → finite dB

    assert inf_val == float('inf'), f"Expected inf, got {inf_val}"
    assert math.isfinite(finite),   f"Expected finite dB, got {finite}"
    print(f"PSNR(frame0, frame0) = {inf_val}  (expected inf)")
    print(f"PSNR(frame0, frame1) = {finite:.4f} dB")

    print("All assertions passed.")
    print("=" * 60)

