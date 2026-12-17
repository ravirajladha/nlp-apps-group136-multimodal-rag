"""Index every file in data/corpus into data/index (the same index the web app uses).

    .venv\\Scripts\\python scripts\\ingest_corpus.py               full build
    .venv\\Scripts\\python scripts\\ingest_corpus.py --recaption  only caption images still missing one
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.index import Index          # noqa: E402
from app.parsing import parse_file   # noqa: E402

CORPUS, DB, IMAGES = ROOT / "data" / "corpus", ROOT / "data" / "index", ROOT / "data" / "extracted_images"


def main():
    index = Index(DB)
    if "--recaption" in sys.argv:  # only fill in missing image captions, keep everything else
        print(f"captioned {index.recaption()} images -> {index.stats()}")
        return
    files = sorted(p for p in CORPUS.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".png", ".jpg", ".jpeg"})
    total = time.time()
    chunks = []
    for f in files:  # parse everything first, so all images are captioned by Gemini in one parallel batch
        t = time.time()
        part = parse_file(f, IMAGES)
        chunks += part
        counts = {m: sum(c["modality"] == m for c in part) for m in ("text", "table", "image")}
        print(f"{f.relative_to(CORPUS)!s:55s} {counts}  {time.time() - t:5.1f}s", flush=True)
    print("captioning images with Gemini + embedding ...", flush=True)
    index.add(chunks)
    print(f"\ndone in {time.time() - total:.0f}s -> {index.stats()}")


if __name__ == "__main__":
    main()
