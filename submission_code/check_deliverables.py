# check_deliverables.py — Automated verification of assignment deliverables
# Assumptions:
#   - Verifies:
#       (a) No forbidden data files (.yuv, .y4m, .npy, .npz) exist except allowed raw inputs.
#       (b) All required source code and documentation files exist.
#       (c) config.py constants match the parameters documented in README.md.
#       (d) All PNG and JSON files referenced in figures_index.md exist on disk.
#       (e) Syntax compilation (python -m py_compile) succeeds on all .py files.
#   - Prints PASS/FAIL per check and returns non-zero exit code on failure.

import os
import sys
import glob
import subprocess
import re

import config


def check(description: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    msg = f"[{status}] {description}"
    if detail:
        msg += f" ({detail})"
    print(f"  {msg}")
    return condition


def main():
    print("=" * 65)
    print("       DELIVERABLE COMPLIANCE & INTEGRITY CHECK")
    print("=" * 65)
    all_passed = True

    # ── Check (a): Forbidden binary/media files ─────────────────────────────
    print("\nCheck (a): Media & data file exclusion check")
    allowed_inputs = {config.INPUT_PATH, os.path.splitext(config.INPUT_PATH)[0] + ".y4m"}
    forbidden_exts = {".npy", ".npz"}

    # Walk the directory tree (ignoring .venv and .git)
    found_forbidden = []
    for root, dirs, files in os.walk("."):
        if ".venv" in root or ".git" in root or "__pycache__" in root:
            continue
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            rel_path = os.path.normpath(os.path.join(root, f))
            if ext in forbidden_exts:
                found_forbidden.append(rel_path)
            elif ext in {".yuv", ".y4m"} and os.path.basename(rel_path) not in allowed_inputs:
                found_forbidden.append(rel_path)

    ok_a = check(
        "No unapproved .yuv, .y4m, .npy, .npz files present",
        len(found_forbidden) == 0,
        f"Found: {found_forbidden}" if found_forbidden else "Clean"
    )
    all_passed = all_passed and ok_a

    # ── Check (b): Required deliverable files presence ──────────────────────
    print("\nCheck (b): Required source & document files exist")
    required_files = [
        "config.py",
        "io_yuv.py",
        "quant.py",
        "intra.py",
        "expgolomb.py",
        "motion.py",
        "partA_sizes.py",
        "partA_chroma.py",
        "partB.py",
        "partC.py",
        "test_intra.py",
        "test_motion.py",
        "run_all.py",
        "make_report_assets.py",
        "make_zip.py",
        "requirements.txt",
        "README.md",
        "oral_prep.md",
    ]

    missing = [f for f in required_files if not os.path.exists(f)]
    ok_b = check(
        "All required source and document files present",
        len(missing) == 0,
        f"Missing: {missing}" if missing else "All 18 files present"
    )
    all_passed = all_passed and ok_b

    # ── Check (c): Parameter consistency config.py vs README.md ────────────
    print("\nCheck (c): config.py vs README.md parameter consistency")
    readme_text = ""
    if os.path.exists("README.md"):
        with open("README.md", "r") as fh:
            readme_text = fh.read()

    checks_c = []
    checks_c.append(("SEQ_NAME", config.SEQ_NAME in readme_text))
    checks_c.append(("INPUT_PATH", config.INPUT_PATH in readme_text))
    checks_c.append(("N_FRAMES", str(config.N_FRAMES) in readme_text))
    checks_c.append(("WIDTH", str(config.WIDTH) in readme_text))
    checks_c.append(("HEIGHT", str(config.HEIGHT) in readme_text))
    checks_c.append(("B", str(config.B) in readme_text))
    checks_c.append(("QSTEP", str(config.QSTEP) in readme_text))
    checks_c.append(("SEARCH_RANGE", str(config.SEARCH_RANGE) in readme_text))
    checks_c.append(("LAMBDAS", str(config.LAMBDAS) in readme_text))

    failed_c = [k for k, cond in checks_c if not cond]
    ok_c = check(
        "README.md parameters match config.py values",
        len(failed_c) == 0,
        f"Mismatches: {failed_c}" if failed_c else "All match"
    )
    all_passed = all_passed and ok_c

    # ── Check (d): Assets referenced in figures_index.md exist ──────────────
    print("\nCheck (d): Output assets existence verification")
    fig_index_path = "report/figures_index.md"
    missing_assets = []
    if os.path.exists(fig_index_path):
        with open(fig_index_path, "r") as fh:
            content = fh.read()
        # Find all `out/...` references
        referenced = re.findall(r"`(out/[^`]+)`", content)
        for ref in referenced:
            if not os.path.exists(ref):
                missing_assets.append(ref)
    else:
        missing_assets.append(fig_index_path)

    ok_d = check(
        "All PNG figures in figures_index.md exist on disk",
        len(missing_assets) == 0,
        f"Missing: {missing_assets}" if missing_assets else f"All {len(referenced)} assets verified"
    )
    all_passed = all_passed and ok_d

    # ── Check (e): py_compile syntax validation ─────────────────────────────
    print("\nCheck (e): Python syntax compilation check")
    py_files = sorted(glob.glob("*.py"))
    failed_compiles = []
    for pyf in py_files:
        cmd = [sys.executable, "-m", "py_compile", pyf]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            failed_compiles.append(pyf)

    ok_e = check(
        "python -m py_compile succeeds on all .py files",
        len(failed_compiles) == 0,
        f"Compilation errors in: {failed_compiles}" if failed_compiles else f"{len(py_files)} files compiled clean"
    )
    all_passed = all_passed and ok_e

    # ── Overall summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    if all_passed:
        print("  RESULT: ALL DELIVERABLE CHECKS PASSED (READY FOR SUBMISSION)")
    else:
        print("  RESULT: ONE OR MORE CHECKS FAILED — INSPECT LOGS ABOVE")
    print("=" * 65)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()

