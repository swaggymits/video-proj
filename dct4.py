# dct4.py — orthonormal 4x4 DCT-II built from the matrix A (Assignment 2, Part D)
import numpy as np

N = 4


def make_A(n: int = N) -> np.ndarray:
    """A[k,i] = c(k) * cos((2i+1) k pi / (2n)),  c(0)=sqrt(1/n), c(k>0)=sqrt(2/n)."""
    A = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        c = np.sqrt(1.0 / n) if k == 0 else np.sqrt(2.0 / n)
        for i in range(n):
            A[k, i] = c * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    return A


A = make_A()


def dct2(X: np.ndarray) -> np.ndarray:
    """Y = A X A^T  (works on (...,4,4) stacks)."""
    return A @ np.asarray(X, dtype=np.float64) @ A.T


def idct2(Y: np.ndarray) -> np.ndarray:
    """X = A^T Y A."""
    return A.T @ np.asarray(Y, dtype=np.float64) @ A
