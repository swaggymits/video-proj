# expgolomb.py — Order-0 Exp-Golomb entropy coding helpers
# Assumptions:
#   The assignment uses the standard ITU-T H.264 Exp-Golomb mapping:
#     unsigned: ue(k), k >= 0
#     signed:   se(v) mapped to unsigned via se_to_ue before coding
#   se_to_ue:  v > 0 → 2v-1,  v <= 0 → -2v
#     0→0, 1→1, -1→2, 2→3, -2→4
#   "Length" means total number of bits (prefix zeros + suffix bits), never
#   including any additional stop bit.

import numpy as np


# ---------------------------------------------------------------------------
# Unsigned Exp-Golomb
# ---------------------------------------------------------------------------

def ue_len(k: int) -> int:
    """Return the bit-length of the unsigned Exp-Golomb code for k.

    Parameters
    ----------
    k : int, k >= 0

    Returns
    -------
    int
        Length in bits = 2*floor(log2(k+1)) + 1, computed with integer
        arithmetic as 2*(k+1).bit_length() - 1.

    Examples
    --------
    k=0 → 1, k=1 → 3, k=2 → 3, k=3 → 5, k=4 → 5, k=7 → 7
    """
    if k < 0:
        raise ValueError(f"ue_len: k must be >= 0, got {k}")
    return 2 * (k + 1).bit_length() - 1


def ue_encode(k: int) -> str:
    """Encode k as an unsigned Exp-Golomb binary string.

    The codeword is the binary representation of (k+1) prepended by
    (bit_length(k+1) - 1) zero bits.

    Parameters
    ----------
    k : int, k >= 0

    Returns
    -------
    str
        Binary string of '0' and '1' characters, length ue_len(k).

    Examples
    --------
    k=0 → '1', k=1 → '010', k=3 → '00100'
    """
    if k < 0:
        raise ValueError(f"ue_encode: k must be >= 0, got {k}")
    val = k + 1
    n = val.bit_length()          # number of bits needed for (k+1)
    suffix = format(val, f'0{n}b')
    prefix = '0' * (n - 1)
    return prefix + suffix


def ue_decode(bitstring: str, pos: int = 0):
    """Decode one unsigned Exp-Golomb codeword starting at position pos.

    Parameters
    ----------
    bitstring : str
        String of '0'/'1' characters.
    pos : int
        Starting bit index (0-based).

    Returns
    -------
    k : int
        Decoded non-negative integer.
    new_pos : int
        Position of the first bit after the codeword.
    """
    n_zeros = 0
    while pos < len(bitstring) and bitstring[pos] == '0':
        n_zeros += 1
        pos += 1
    # read (n_zeros + 1) bits including the leading 1
    suffix = bitstring[pos: pos + n_zeros + 1]
    if len(suffix) < n_zeros + 1:
        raise ValueError("ue_decode: bitstring too short")
    k = int(suffix, 2) - 1
    new_pos = pos + n_zeros + 1
    return k, new_pos


# ---------------------------------------------------------------------------
# Signed Exp-Golomb (via unsigned mapping)
# ---------------------------------------------------------------------------

def se_to_ue(v: int) -> int:
    """Map signed integer v to unsigned index for Exp-Golomb coding.

    Mapping: v > 0 → 2v-1,  v <= 0 → -2v.
    So:  0→0, 1→1, -1→2, 2→3, -2→4, ...

    Parameters
    ----------
    v : int

    Returns
    -------
    int, >= 0
    """
    if v > 0:
        return 2 * v - 1
    else:
        return -2 * v


def se_len(v: int) -> int:
    """Return the bit-length of the signed Exp-Golomb code for v.

    Parameters
    ----------
    v : int

    Returns
    -------
    int
    """
    return ue_len(se_to_ue(v))


def se_encode(v: int) -> str:
    """Encode signed integer v as a signed Exp-Golomb binary string.

    Parameters
    ----------
    v : int

    Returns
    -------
    str
        Binary string of '0' and '1' characters.
    """
    return ue_encode(se_to_ue(v))


def se_decode(bitstring: str, pos: int = 0):
    """Decode one signed Exp-Golomb codeword starting at position pos.

    Parameters
    ----------
    bitstring : str
        String of '0'/'1' characters.
    pos : int
        Starting bit index (0-based).

    Returns
    -------
    v : int
        Decoded signed integer.
    new_pos : int
        Position of the first bit after the codeword.
    """
    k, new_pos = ue_decode(bitstring, pos)
    # Inverse of se_to_ue: k odd → v=(k+1)//2 > 0; k even → v=-(k//2) <= 0
    if k % 2 == 1:
        v = (k + 1) // 2
    else:
        v = -(k // 2)
    return v, new_pos


# ---------------------------------------------------------------------------
# Vectorised lookup table for se_len over a range of integers
# ---------------------------------------------------------------------------

def se_len_table(vmin: int, vmax: int) -> np.ndarray:
    """Return an int32 array of se_len values for v in [vmin, vmax] inclusive.

    The i-th element corresponds to v = vmin + i.

    Parameters
    ----------
    vmin : int
    vmax : int, vmax >= vmin

    Returns
    -------
    np.ndarray, shape (vmax - vmin + 1,), dtype int32
    """
    vals = np.arange(vmin, vmax + 1, dtype=np.int64)
    # Vectorised se_to_ue: v>0 → 2v-1; v<=0 → -2v
    k = np.where(vals > 0, 2 * vals - 1, -2 * vals).astype(np.int64)
    # Vectorised ue_len: 2*(k+1).bit_length()-1
    # bit_length via floor(log2) — use np.frompyfunc for exactness
    _bl = np.frompyfunc(lambda x: int(x).bit_length(), 1, 1)
    lengths = 2 * _bl(k + 1).astype(np.int32) - 1
    return lengths.astype(np.int32)


# ---------------------------------------------------------------------------
# Self-test (run as a script)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    errors = []

    # ue_encode checks
    expected_ue = {0: '1', 1: '010', 2: '011', 3: '00100', 4: '00101', 7: '0001000'}
    for k, exp in expected_ue.items():
        got = ue_encode(k)
        if got != exp:
            errors.append(f"ue_encode({k}): expected {exp!r}, got {got!r}")

    # Round-trip ue
    for k in range(100):
        code = ue_encode(k)
        k2, pos = ue_decode(code)
        if k2 != k or pos != len(code):
            errors.append(f"ue round-trip failed for k={k}")

    # se_to_ue checks
    expected_se = {0: 0, 1: 1, -1: 2, 2: 3, -2: 4}
    for v, exp in expected_se.items():
        got = se_to_ue(v)
        if got != exp:
            errors.append(f"se_to_ue({v}): expected {exp}, got {got}")

    # Round-trip se
    for v in range(-64, 65):
        code = se_encode(v)
        v2, _ = se_decode(code)
        if v2 != v:
            errors.append(f"se round-trip failed for v={v}")

    # se_len_table vs se_len
    tbl = se_len_table(-64, 64)
    for i, v in enumerate(range(-64, 65)):
        expected = se_len(v)
        if tbl[i] != expected:
            errors.append(f"se_len_table[{v}]: expected {expected}, got {tbl[i]}")

    if errors:
        for e in errors:
            print("FAIL:", e)
        sys.exit(1)
    else:
        print("expgolomb.py self-test: ALL PASS")

