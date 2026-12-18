"""Record the full flow in a real browser: reports/screenshots/*.png and reports/sample_exports/ (JSON, CSV, timings).

    .venv\\Scripts\\python scripts\\screenshots.py          (needs: pip install playwright; playwright install chromium)

It runs on a scratch copy so the real index is never touched:
  1. builds an index in a temp folder from the corpus *without* three files (one per upload type),
     reusing the caption cache, so this costs no captioning calls for files already captioned;
  2. starts the app on that folder (RAG_DATA_DIR), uploads the three files through the UI (bulk upload),
     after which the index holds the whole corpus again;
  3. asks four different questions (All / Text only / Images & charts only / All), opens an image, clicks a
     citation, and exports the session. Needs the LLM key in app/.env (four answers).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SHOTS, EXPORTS = ROOT / "reports" / "screenshots", ROOT / "reports" / "sample_exports"
CORPUS = ROOT / "data" / "corpus"
UPLOAD = [CORPUS / "short_pdf" / "nps_birds_of_dc_parks_brochure.pdf", CORPUS / "txt" / "reed_western_bird_guide.txt",
          CORPUS / "images" / "cardinal.jpg"]
QUESTIONS = [("03_all_modalities", "What does a scarlet tanager look like?", "all"),
             ("04_text_only", "Where does the phoebe build its nest and what does it eat?", "text"),
             ("05_images_charts_only", "What do the charts show about grassland bird populations?", "visual"),
             (None, "Which habitats have the most bird species of conservation concern?", "all")]
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"


def build_scratch(data: Path):
    (data / "index").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data" / "index" / "caption_cache.json", data / "index" / "caption_cache.json")
    env = {**os.environ, "RAG_DATA_DIR": str(data)}
    subprocess.run([PY, str(ROOT / "scripts" / "ingest_corpus.py"), "--skip", ",".join(p.name for p in UPLOAD)],
                   env=env, check=True, cwd=ROOT)


def wait_up():
    for _ in range(120):
        try:
            urllib.request.urlopen(URL + "/api/stats", timeout=5)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("server did not start")


def main():
    """--base DIR keeps the scratch build (index without the three files) in DIR and reuses it on the next run."""
    from playwright.sync_api import sync_playwright
    base = Path(sys.argv[sys.argv.index("--base") + 1]) if "--base" in sys.argv else None
    data = Path(tempfile.mkdtemp(prefix="rag_shots_"))
    if base and (base / "index" / "text.faiss").exists():
        shutil.copytree(base, data, dirs_exist_ok=True)
    else:
        build_scratch(data)
        if base:
            shutil.copytree(data, base, dirs_exist_ok=True)
    server = subprocess.Popen([PY, "-m", "uvicorn", "app.main:app", "--port", str(PORT)], cwd=ROOT,
                              env={**os.environ, "RAG_DATA_DIR": str(data)})
    timings = []
    try:
        wait_up()
        SHOTS.mkdir(parents=True, exist_ok=True)
        EXPORTS.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1200, "height": 750}, device_scale_factor=1.5)
            page.goto(URL)
            page.wait_for_function("document.querySelector('#stats').textContent.includes('text chunks')")
            page.screenshot(path=SHOTS / "01_home.png")

            page.set_input_files("#files", [str(p) for p in UPLOAD])
            # done when every file has a ✓ / – / ✗ line (the spinner text also contains "file(s)")
            page.wait_for_function("(document.querySelector('#upStatus').textContent.match(/[✓✗–] /g) || []).length"
                                   f" >= {len(UPLOAD)}", timeout=900_000)
            page.wait_for_timeout(500)
            page.screenshot(path=SHOTS / "02_bulk_upload.png")

            for shot, q, mod in QUESTIONS:
                page.fill("#q", q)
                page.check(f"input[name=mod][value={mod}]")
                with page.expect_response("**/api/query", timeout=180_000) as resp:
                    page.click("#askBtn")
                d = resp.value.json()
                timings.append({"query": q, "modality": mod, **d["timing"]})
                page.wait_for_selector("#attr:not([hidden])")
                page.wait_for_timeout(1500)  # thumbnails
                if shot:
                    page.screenshot(path=SHOTS / f"{shot}.png", full_page=True)
                if shot == "05_images_charts_only":
                    page.click("#evidence img")  # image viewer on a chart
                    page.wait_for_timeout(800)
                    page.screenshot(path=SHOTS / "06_image_viewer.png")
                    page.click("#viewer button")

            page.click("#answer .cite >> nth=0")
            page.wait_for_timeout(500)
            page.screenshot(path=SHOTS / "07_citation_click.png")
            page.evaluate("window.scrollTo(0, 0)")
            page.locator("section.controls").screenshot(path=SHOTS / "08_export_buttons.png")

            j = urllib.request.urlopen(URL + "/api/export?fmt=json").read().decode("utf-8")
            c = urllib.request.urlopen(URL + "/api/export?fmt=csv").read().decode("utf-8")
            (EXPORTS / "qa_session.json").write_text(j, encoding="utf-8")
            (EXPORTS / "qa_session.csv").write_text(c, encoding="utf-8", newline="")
            (EXPORTS / "timings.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")

            # 09: what the two exported files contain
            dj = json.loads(j)
            preview = {"summary": dj["summary"], "turns": [dict(dj["turns"][0], sources=dj["turns"][0]["sources"][:4])]}
            esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
            html = ("<html><body style='font:13px Segoe UI,Arial;margin:16px;background:#f6f5f0'>"
                    "<h3>qa_session.json (summary + first of {n} turns, 4 of its sources)</h3>"
                    "<pre style='background:#fff;padding:10px;white-space:pre-wrap'>{j}</pre>"
                    "<h3>qa_session.csv</h3><pre style='background:#fff;padding:10px;white-space:pre-wrap'>{c}</pre>"
                    "</body></html>").format(n=len(dj["turns"]), j=esc(json.dumps(preview, indent=2, ensure_ascii=False)),
                                             c=esc(c))
            page2 = browser.new_page(viewport={"width": 920, "height": 600}, device_scale_factor=1.5)
            page2.set_content(html)
            page2.screenshot(path=SHOTS / "09_export_files.png", full_page=True)
            browser.close()
        stats = json.loads(urllib.request.urlopen(URL + "/api/stats").read())
        print("after upload:", stats)
        for t in timings:
            print(t)
    finally:
        server.terminate()
        server.wait(timeout=30)
        shutil.rmtree(data, ignore_errors=True)


if __name__ == "__main__":
    main()
