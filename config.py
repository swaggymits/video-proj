# config.py — Part C configuration constants
# Parameters derived from AM = 2122211:
#   Last digit alpha = 1  --> Sequence = "bus" (bus_cif.yuv)
#   Penultimate digit beta = 1 (odd) --> Motion block size B = 8
#   lambda_1 = 1 + ((alpha + beta) mod 4) = 1 + (2 mod 4) = 3
#   LAMBDAS = [0, lambda_1, 4*lambda_1, 16*lambda_1] = [0, 3, 12, 48]
#   1 Mbit = 10^6 bits (SI, consistent with partA_sizes.py)

SEQ_NAME     = "bus"
AM           = "2122211"
ALPHA        = 1
BETA         = 1
LAMBDA_1     = 3

INPUT_PATH   = f"{SEQ_NAME}_cif.yuv"
N_FRAMES     = 10
WIDTH        = 352
HEIGHT       = 288

B            = 8           # motion block size in pixels (beta=1 odd -> B=8)
SEARCH_RANGE = 16          # full-search half-range: MVs in [-16, +16]
QSTEP        = 8           # quantisation step for residuals

# Lambda values for Rate-Distortion Optimisation (RDO)
# J = SAD + lambda * R  where R is the Exp-Golomb length of the MVD in bits
LAMBDAS      = [0, LAMBDA_1, 4 * LAMBDA_1, 16 * LAMBDA_1]   # [0, 3, 12, 48]

# Three-Step Search step sequence
TSS_STEPS    = (8, 4, 2, 1)     # max displacement per component = 8+4+2+1 = 15

OUT_DIR      = "out/partC"
