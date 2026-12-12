# make_zip.py — Packages code deliverables into submission_code.zip
# Assumptions:
#   - Includes only source .py files, README.md, and requirements.txt.
#   - Excludes all media data (.yuv, .y4m), outputs (out/), report artifacts (report/),
#     virtual environments (.venv/), caches (__pycache__), and hidden files.

import os
import glob
import zipfile


def build_submission_zip(output_zip="submission_code.zip"):
    # Target files to include
    py_files = sorted(glob.glob("*.py"))
    doc_files = []
    if os.path.exists("README.md"):
        doc_files.append("README.md")
    if os.path.exists("requirements.txt"):
        doc_files.append("requirements.txt")
    if os.path.exists("oral_prep.md"):
        doc_files.append("oral_prep.md")
    if os.path.exists("report_2122211.pdf"):
        doc_files.append("report_2122211.pdf")
    if os.path.exists("report/FINAL_REPORT.html"):
        doc_files.append("report/FINAL_REPORT.html")
    if os.path.exists("report/FINAL_REPORT.md"):
        doc_files.append("report/FINAL_REPORT.md")

    files_to_pack = py_files + doc_files

    print(f"Creating {output_zip} containing {len(files_to_pack)} files...")

    # Forbidden patterns
    forbidden_extensions = {".yuv", ".y4m", ".npy", ".npz", ".pyc"}

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files_to_pack:
            ext = os.path.splitext(f)[1].lower()
            if ext in forbidden_extensions:
                raise ValueError(f"Security check failed: attempting to pack forbidden data file '{f}'")
            arc = os.path.basename(f) if f.startswith("report/") else f
            zf.write(f, arcname=arc)
            print(f"  + Added: {arc}")

    # Verify zip content
    print("\nVerifying archive contents:")
    with zipfile.ZipFile(output_zip, "r") as zf:
        namelist = zf.namelist()
        for name in namelist:
            ext = os.path.splitext(name)[1].lower()
            assert ext not in forbidden_extensions, f"Forbidden file found in archive: {name}"
            assert not name.startswith("out/"), f"Output file found in archive: {name}"
            print(f"  ✓ Verified: {name}")

    file_size_kb = os.path.getsize(output_zip) / 1024
    print(f"\nSuccessfully generated {output_zip} ({file_size_kb:.1f} KB).")


if __name__ == "__main__":
    build_submission_zip("submission_code_2122211.zip")
    build_submission_zip("submission_code.zip")

