"""Basic run: make tiny sample files (PDF with text + table + picture, a .txt, a .png),
ingest them, and check that search finds text, table and image evidence.

Run from the assignment folder:  .venv\\Scripts\\python scripts\\smoke_test.py
"""
import shutil
import sys
import time
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.index import Index          # noqa: E402
from app.parsing import parse_file   # noqa: E402

WORK = ROOT / "data" / "smoke"


def make_samples() -> list[Path]:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    # a bar chart picture (stands in for a chart inside a guide)
    chart = Image.new("RGB", (400, 300), "white")
    d = ImageDraw.Draw(chart)
    d.line([(40, 260), (380, 260)], fill="black", width=3)
    d.line([(40, 260), (40, 20)], fill="black", width=3)
    for i, h in enumerate([120, 200, 80, 160]):
        d.rectangle([60 + i * 80, 260 - h, 110 + i * 80, 258], fill=["#2a6", "#36c", "#c33", "#fa0"][i])
    chart.save(WORK / "chart.png")

    # a "sunny landscape" standalone image
    scene = Image.new("RGB", (400, 300), "#7ec8ff")
    d = ImageDraw.Draw(scene)
    d.rectangle([0, 200, 400, 300], fill="#3a3")
    d.ellipse([280, 30, 360, 110], fill="#ffd700")
    scene.save(WORK / "sunny_meadow.png")

    # PDF: text + table + the chart picture
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Field Guide to Garden Birds", fontsize=18)
    body = ("The house sparrow nests in roof gaps and feeds mainly on seeds.\n"
            "The robin defends a winter territory and sings even in December.\n"
            "Bird counts by month are shown in the chart below.")
    page.insert_textbox(fitz.Rect(50, 80, 550, 160), body, fontsize=11)
    page.insert_image(fitz.Rect(50, 170, 350, 395), filename=str(WORK / "chart.png"))
    page.insert_text((50, 410), "Figure 1: Monthly bird counts", fontsize=10)
    rows = [["Species", "Wingspan (cm)", "Diet"], ["Sparrow", "21", "Seeds"], ["Robin", "22", "Insects"]]
    y = 450
    for r in rows:  # draw a ruled table so pdfplumber can detect it
        for j, cell in enumerate(r):
            rect = fitz.Rect(50 + j * 150, y, 200 + j * 150, y + 22)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y0 + 15), cell, fontsize=10)
        y += 22
    doc.save(WORK / "garden_birds_guide.pdf")
    (WORK / "chart.png").unlink()

    (WORK / "notes.txt").write_text(
        "Supplementary notes. Owls hunt at night using silent flight feathers.\n\n"
        "Woodpeckers drum on trees to mark territory, not only to find food.", encoding="utf-8")
    return sorted(WORK.glob("*.*"))


def main():
    files = make_samples()
    index = Index(WORK / "index")
    t = time.time()
    for f in files:
        chunks = parse_file(f, WORK / "images")
        print(f"{f.name:26s} -> {index.add(chunks, captions=False)}")
    print(f"indexed in {time.time() - t:.1f}s, stats: {index.stats()}\n")

    checks = [("Why do owls fly silently?", "all", "text"),
              ("wingspan of the robin", "visual", "table"),
              ("bar chart", "visual", "image"),
              ("sunny green meadow with blue sky", "visual", "image")]
    ok = True
    for q, mod, want in checks:
        hits = sorted(index.search(q, mod), key=lambda h: -h["score"])
        top = [h for h in hits if h["modality"] == want][:1]
        print(f"Q: {q!r} [{mod}]")
        for h in hits[:4]:
            print(f"   {h['score']:.3f} {h['modality']:6s} {h['source']:24s} {h['content'][:60]!r}")
        if not top:
            ok = False
            print(f"   FAIL: no {want} hit")
    best_img = sorted(index.search("sunny green meadow with blue sky", "visual"), key=lambda h: -h["score"])
    best_img = [h for h in best_img if h["modality"] == "image"][0]["source"]
    print("\nbest image for 'meadow':", best_img)
    ok &= best_img == "sunny_meadow.png"
    print("\nSMOKE TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
