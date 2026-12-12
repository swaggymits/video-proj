# run_all.py — Orchestrator for all tests and experiments
# Assumptions:
#   - Runs scripts in strict order:
#       1. test_intra.py
#       2. test_motion.py
#       3. partA_sizes.py
#       4. partA_chroma.py
#       5. partB.py
#       6. partC.py
#   - Stops at the very first failure (non-zero return code).
#   - Supports --skip-tests to run only parts A, B, and C.
#   - Supports --input and --frames to forward parameters to all child scripts.
#   - Uses sys.executable to ensure the current Python environment is used.

import os
import sys
import time
import argparse
import subprocess

import config


def parse_args():
    parser = argparse.ArgumentParser(description="Run all tests and parts in sequence")
    parser.add_argument("--skip-tests", action="store_true",
                        help="Skip unit tests (test_intra.py and test_motion.py)")
    parser.add_argument("--input", default=config.INPUT_PATH,
                        help=f"Path to input YUV file (default: {config.INPUT_PATH})")
    parser.add_argument("--frames", type=int, default=config.N_FRAMES,
                        help=f"Number of frames to process (default: {config.N_FRAMES})")
    return parser.parse_args()


def run_step(script_name: str, args_list: list) -> tuple:
    """Run a single python script via subprocess.

    Parameters
    ----------
    script_name : str — filename (e.g. 'partA_sizes.py')
    args_list   : list of str — command line arguments to pass

    Returns
    -------
    (success: bool, elapsed_seconds: float)
    """
    cmd = [sys.executable, script_name] + args_list
    print(f"\n{'=' * 70}")
    print(f"▶ RUNNING: {' '.join(cmd)}")
    print(f"{'=' * 70}")

    t0 = time.perf_counter()
    res = subprocess.run(cmd)
    elapsed = time.perf_counter() - t0

    success = (res.returncode == 0)
    status_str = "PASS" if success else f"FAIL (exit {res.returncode})"
    print(f"\n── [{status_str}] {script_name} ({elapsed:.2f}s) ──")
    return success, elapsed


def main():
    args = parse_args()
    forward_args = ["--input", args.input, "--frames", str(args.frames)]

    steps = []
    if not args.skip_tests:
        steps.append(("test_intra.py", ["--input", args.input, "--frames", str(args.frames)]))
        steps.append(("test_motion.py", ["--input", args.input, "--frames", str(args.frames)]))

    steps.append(("partA_sizes.py", forward_args))
    steps.append(("partA_chroma.py", forward_args))
    steps.append(("partB.py", forward_args))
    steps.append(("partC.py", forward_args))

    results = []
    total_t0 = time.perf_counter()
    all_passed = True

    for script, script_args in steps:
        ok, elapsed = run_step(script, script_args)
        results.append((script, ok, elapsed))
        if not ok:
            print(f"\n❌ Execution halted: {script} failed.")
            all_passed = False
            break

    total_elapsed = time.perf_counter() - total_t0

    # ── Final Summary Table ────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("                 FINAL EXECUTION SUMMARY")
    print("=" * 55)
    print(f"{'Step':<20} {'Status':<10} {'Elapsed':>12}")
    print("-" * 55)
    for script, ok, elapsed in results:
        status_text = "PASS" if ok else "FAIL"
        print(f"{script:<20} {status_text:<10} {elapsed:>11.2f}s")
    print("-" * 55)
    total_status = "ALL PASSED" if all_passed else "FAILED"
    print(f"{'Total':<20} {total_status:<10} {total_elapsed:>11.2f}s")
    print("=" * 55)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

