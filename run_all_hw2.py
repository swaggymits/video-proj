# run_all_hw2.py — Master pipeline orchestrator for Assignment 2 (Parts D, E, F)
# Executes unit tests (optional) and all Assignment 2 verification & experiment stages in order.

import argparse
import subprocess
import sys
import time


STAGES = [
    ("stage1_check_A.py", "Part D.1: Orthonormal 4x4 DCT matrix A, A*A^T=I & SciPy check"),
    ("stage2_energy.py", "Part D.1: Energy compaction (pixels vs intra/inter residuals)"),
    ("stage3_check.py", "Part D.2: Quantisation, zig-zag, run-level-last round-trip & block sample"),
    ("stage4_entropy.py", "Part D.3: Empirical entropy, custom Huffman & Exp-Golomb lengths"),
    ("stage5_rd.py", "Part D.4-D.5: Rate-distortion curves (DCT vs pixel-domain quantiser)"),
    ("stage6_decoder_check.py", "Part E.1: Standalone bitstream decoder bit-identical SHA-256 check"),
    ("stage7_drift.py", "Part E.2: Drift experiment (closed loop vs open loop, Qstep=4 & 32)"),
    ("stage8_block_trace.py", "Part F: End-to-end 4x4 block trace from raw pixels to bits & back"),
    ("check_deadzone.py", "Extra: Fixed-residual dead-zone MSE verification (DCT vs pixel)"),
    ("stage9_extra.py", "Extra: Total-bits RD curves & open-loop MSE drift decomposition"),
    ("make_report_assets2.py", "Report assets: Markdown summary tables & symbol distributions plot"),
]


def main():
    parser = argparse.ArgumentParser(description="Run all Assignment 2 stages in order")
    parser.add_argument("--with-hw1-tests", action="store_true",
                        help="Also run Assignment 1 prediction unit tests (test_intra.py, test_motion.py)")
    args = parser.parse_args()

    steps = []
    if args.with_hw1_tests:
        steps.append(("test_intra.py", "HW1 Intra 4x4 & quantisation unit tests"))
        steps.append(("test_motion.py", "HW1 Exp-Golomb & motion estimation unit tests"))
    steps.extend(STAGES)

    results = []
    t_start = time.perf_counter()
    all_ok = True

    for script, desc in steps:
        print(f"\n{'=' * 72}")
        print(f"▶ {script} — {desc}")
        print(f"{'=' * 72}")
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, script])
        dt = time.perf_counter() - t0
        ok = (res.returncode == 0)
        results.append((script, ok, dt))
        if not ok:
            print(f"\n[FAIL] {script} exited with code {res.returncode}")
            all_ok = False
            break

    total_dt = time.perf_counter() - t_start
    print(f"\n{'=' * 60}")
    print("         ASSIGNMENT 2 EXECUTION SUMMARY")
    print(f"{'=' * 60}")
    for script, ok, dt in results:
        print(f"  {script:<26} {'PASS' if ok else 'FAIL':<8} {dt:>8.2f}s")
    print("-" * 60)
    print(f"  {'TOTAL':<26} {'ALL PASS' if all_ok else 'FAILED':<8} {total_dt:>8.2f}s")
    print(f"{'=' * 60}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

