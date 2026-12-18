"""Assemble the Taxila submission folder + zip.

    .venv\\Scripts\\python scripts\\package_submission.py <remote_lab_screens_dir> <notebook_pdf> <remote_lab_logs_dir>

Writes ../submission/<NAME>/ and ../submission/<NAME>.zip, plus the three report PDFs next to the zip.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Group136_2025AA05974_Ravi_NLP_Assignment1_GS6"
OUT = ROOT.parent / "submission"
REPORTS = ["Task_A_Report.pdf", "Task_B_Enhancement_Plan.pdf", "Literature_Survey.pdf"]

# Prayogshala screenshots in the order of the flow: (source file stem, new name)
REMOTE = [
    ("Screenshot 2026-12-19 000024", "01_prayogshala_desktop"),
    ("Screenshot 2026-12-19 001003", "02_dataset_downloaded"),
    ("Screenshot 2026-12-19 001353", "03_index_built_and_tests_passed"),
    ("Screenshot 2026-12-19 001700", "04_notebook_executed_app_started"),
    ("Screenshot 2026-12-19 002706", "05_app_home_firefox"),
    ("Screenshot 2026-12-19 005137", "06_all_modalities_answer"),
    ("Screenshot 2026-12-19 005228", "07_all_modalities_image_evidence"),
    ("Screenshot 2026-12-19 005219", "08_image_viewer"),
    ("Screenshot 2026-12-19 005358", "09_text_only_answer"),
    ("Screenshot 2026-12-19 005447", "10_images_charts_only_answer"),
    ("Screenshot 2026-12-19 005547", "11_images_charts_only_rendered_charts"),
    ("Screenshot 2026-12-19 005602", "12_image_viewer_chart_query"),
    ("Screenshot 2026-12-19 005615", "13_export_json_download"),
    ("Screenshot 2026-12-19 005731", "14_exported_json_content"),
    ("Screenshot 2026-12-19 002929", "15_upload_duplicate_skipped"),
    ("Screenshot 2026-12-19 005917", "16_bulk_upload_pdf_txt_jpg"),
    ("Screenshot 2026-12-19 010027", "17_app_server_log_all_200"),
    ("Screenshot 2026-12-19 013103", "18_notebook_environment_remote_lab"),
    ("Screenshot 2026-12-19 013130", "19_notebook_task4_answers"),
    ("Screenshot 2026-12-19 013205", "20_notebook_task6_evaluation"),
    ("Screenshot 2026-12-19 013000", "21_notebook_contributions"),
]

CHECKLIST = """# Submission guide — Group 136 · NLP Applications Assignment 1 (GS-6)

Team: Ravi Raj Ladha (2025AA05974), Sanchit Bathla (2025AA05922), Rajendra Prasad J (2022AC05451),
Vijayendra Chaudhary (2025AB05019). Domain: Books & Illustrated Guides (bird field guides and bird reports).

## Brief deliverables
| Deliverable (GS-6 brief) | File |
|---|---|
| Source code (Python backend + frontend) as .zip | `01_Source_Code/` (this zip) |
| Task A Report (.pdf) | `03_Reports/Task_A_Report.pdf` |
| Task B Report (.pdf) | `03_Reports/Task_B_Enhancement_Plan.pdf` |
| Literature Review (.pdf) | `03_Reports/Literature_Survey.pdf` |

## Submission checklist
| # | Item | Where |
|---|---|---|
| 1 | Executed notebook (.ipynb) with outputs, explanations, justifications, inferences | `02_Notebook/Group136_Multimodal_RAG.ipynb` (executed in the Remote Lab) |
| 2 | PDF of the executed notebook | `02_Notebook/Group136_Multimodal_RAG.pdf` |
| 3 | Dataset and supporting files | `04_Dataset/corpus/` (.txt guides, 18 images, `manifest.csv` with all 25 files' URLs; the 5 PDFs are re-downloaded by `scripts/fetch_data.py` because of the 10 MB upload limit); `caption_cache.json`; config in `01_Source_Code/requirements.txt` |
| 4 | Implementation evidence in the Remote Lab | `05_Screenshots/remote_lab/` (Prayogshala, 21 screenshots in flow order), `06_Evaluation/remote_lab_logs/` |
| 5 | Execution traces, error handling | server log (`05_Screenshots/remote_lab/17_…`), run logs (`06_Evaluation/remote_lab_logs/`), duplicate-upload handling (`15_…`); no agent in this problem statement |
| 6 | Evaluation evidence | `06_Evaluation/` (16-question expected-vs-actual table, metrics, pytest output, sample Q&A exports); notebook Task 6 |
| 7 | Justifications (models, chunking, retrieval, architecture) | Task A Report §3–5; notebook Tasks 2–4 |
| 8 | Final analysis, limitations, improvements, references | notebook §9; Task A Report §8; Task B Report; Literature Survey |
| 9 | Reproducibility | `01_Source_Code/README.md`, `requirements.txt`, `scripts/remote_lab.sh`; no API keys are included (the key is read from `app/.env`, not shipped) |
| 10 | Team contribution table | `07_Contribution/CONTRIBUTIONS.md` |

## Run it
See `01_Source_Code/README.md`. On Linux: `bash scripts/remote_lab.sh` (installs, downloads the data, builds the
index, runs tests and the notebook, starts the app at http://localhost:8000). Put `OPENAI_API_KEY=...` in `app/.env`.
"""


def main():
    shots, nb_pdf, logs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dst = OUT / NAME
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "01_Source_Code").mkdir(parents=True)
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True).stdout.split("\n")
    for f in filter(None, tracked):
        if f.startswith(("reports/screenshots/", "data/", "notebooks/Group136")) or f.endswith(".pdf"):
            continue  # screenshots, data and reports have their own folders
        p = dst / "01_Source_Code" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, p)

    nbdir = dst / "02_Notebook"; nbdir.mkdir()
    shutil.copy2(ROOT / "notebooks/Group136_Multimodal_RAG.ipynb", nbdir)
    shutil.copy2(nb_pdf, nbdir / "Group136_Multimodal_RAG.pdf")

    rep = dst / "03_Reports"; rep.mkdir()
    for r in REPORTS:
        shutil.copy2(ROOT / "reports" / r, rep)

    data = dst / "04_Dataset"
    # Taxila allows 10 MB per upload and the 2025 report alone is 33 MB: ship the small files, and the PDFs as
    # URLs (manifest.csv) that scripts/fetch_data.py downloads again exactly
    shutil.copytree(ROOT / "data/corpus", data / "corpus", ignore=shutil.ignore_patterns("*.pdf"))
    (data / "corpus" / "PDFs_NOT_INCLUDED.txt").write_text(
        "The 5 PDFs (43 MB; the 2025 report alone is 33 MB) exceed the 10 MB upload limit.\n"
        "Recreate them exactly with:  python scripts/fetch_data.py   (source URLs and byte sizes in manifest.csv)\n",
        encoding="utf-8")
    shutil.copy2(ROOT / "data/index/caption_cache.json", data)

    rl = dst / "05_Screenshots" / "remote_lab"; rl.mkdir(parents=True)
    from PIL import Image
    for src, new in REMOTE:
        im = Image.open(shots / f"{src}.png")
        w, h = im.size
        # drop the laptop's own Windows taskbar (bottom ~4.5%); the remote desktop, its URL bar and its clock stay
        im = im.convert("RGB").crop((0, 0, w, h - round(h * 0.045)))
        im.save(rl / f"{new}.jpg", "JPEG", quality=72, optimize=True)

    ev = dst / "06_Evaluation"; ev.mkdir()
    facts = json.loads((ROOT / "reports/facts.json").read_text(encoding="utf-8"))
    with open(ev / "retrieval_eval_expected_vs_actual.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(facts["eval_rows"])
    with open(ev / "storage_measurements.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(facts["storage_rows"])
    shutil.copy2(ROOT / "reports/facts.json", ev / "measured_facts.json")
    shutil.copytree(ROOT / "reports/sample_exports", ev / "sample_qa_exports")
    shutil.copytree(logs, ev / "remote_lab_logs")

    con = dst / "07_Contribution"; con.mkdir()
    shutil.copy2(ROOT / "docs/CONTRIBUTIONS.md", con)

    (dst / "README_SUBMISSION.md").write_text(CHECKLIST, encoding="utf-8")

    z = OUT / f"{NAME}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dst.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT))
    for r in REPORTS:
        shutil.copy2(ROOT / "reports" / r, OUT / r)
    print(z, f"{z.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
