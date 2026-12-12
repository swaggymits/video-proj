# make_zip_hw2.py — Packages Assignment 2 code deliverables into submission_code_hw2_2122211.zip
# Strictly excludes all raw/processed media & data files (.yuv, .y4m, .npy, .npz, .pkl, out/, .venv/).
# Includes full encoder, decoder, prediction modules (from HW1), all stage scripts, README, and requirements.txt.

import os
import zipfile


HW2_CODE_FILES = [
    # Core configuration & Assignment 1 prediction modules (used unchanged)
    "config.py",
    "io_yuv.py",
    "quant.py",
    "intra.py",
    "expgolomb.py",
    "motion.py",
    # Assignment 2 core codec modules (Parts D, E, F)
    "dct4.py",
    "codec2.py",
    "hybrid.py",
    "decoder.py",
    "entropy2.py",
    "runs.py",
    # Assignment 2 experiment & verification scripts
    "stage1_check_A.py",
    "stage2_energy.py",
    "stage3_check.py",
    "stage4_entropy.py",
    "stage5_rd.py",
    "stage6_decoder_check.py",
    "stage7_drift.py",
    "stage8_block_trace.py",
    "check_deadzone.py",
    "stage9_extra.py",
    "make_report_assets2.py",
    "make_zip_hw2.py",
    "run_all_hw2.py",
    # Unit tests for prediction primitives
    "test_intra.py",
    "test_motion.py",
    # Documentation, report & dependencies
    "requirements.txt",
    "oral_prep_hw2.md",
    "report_hw2_2122211.pdf",
]

REPORT_EXTRAS = [
    ("report_hw2/FINAL_REPORT.html", "FINAL_REPORT.html"),
    ("report_hw2/FINAL_REPORT.md", "FINAL_REPORT.md"),
]

FORBIDDEN_EXTS = {".yuv", ".y4m", ".npy", ".npz", ".pkl", ".pyc"}


def build_hw2_zip(output_zip="submission_code_hw2_2122211.zip"):
    req = HW2_CODE_FILES + ["README_hw2.md"] + [src for src, _ in REPORT_EXTRAS]
    missing = [f for f in req if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Pack README_hw2.md as README.md at the root of the archive
        zf.write("README_hw2.md", arcname="README.md")
        for f in HW2_CODE_FILES:
            ext = os.path.splitext(f)[1].lower()
            if ext in FORBIDDEN_EXTS:
                raise ValueError(f"Attempted to pack forbidden file: {f}")
            zf.write(f, arcname=f)
        for src, arc in REPORT_EXTRAS:
            zf.write(src, arcname=arc)

    # Verify archive integrity and compliance
    with zipfile.ZipFile(output_zip, "r") as zf:
        assert zf.testzip() is None, "Corrupted zip entry detected"
        names = zf.namelist()
        for name in names:
            ext = os.path.splitext(name)[1].lower()
            assert ext not in FORBIDDEN_EXTS, f"Forbidden extension in zip: {name}"
            assert not name.startswith(("out/", ".venv/", "__pycache__/")), f"Forbidden path in zip: {name}"

    size_kb = os.path.getsize(output_zip) / 1024.0
    print(f"Created and verified {output_zip} ({len(names)} files, {size_kb:.1f} KB):")
    for name in names:
        print(f"  ✓ {name}")


if __name__ == "__main__":
    build_hw2_zip("submission_code_hw2_2122211.zip")

