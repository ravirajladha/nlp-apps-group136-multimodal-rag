"""Index every file in data/corpus into data/index (the same index the web app uses).

    .venv\\Scripts\\python scripts\\ingest_corpus.py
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
    files = sorted(p for p in CORPUS.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".png", ".jpg", ".jpeg"})
    total = time.time()
    for f in files:
        t = time.time()
        counts = index.add(parse_file(f, IMAGES))
        print(f"{f.relative_to(CORPUS)!s:55s} {counts}  {time.time() - t:5.1f}s")
    print(f"\ndone in {time.time() - total:.0f}s -> {index.stats()}")


if __name__ == "__main__":
    main()
