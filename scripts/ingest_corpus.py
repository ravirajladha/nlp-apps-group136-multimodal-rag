"""Index every file in data/corpus into data/index (the same index the web app uses).

    .venv\\Scripts\\python scripts\\ingest_corpus.py               full build
    .venv\\Scripts\\python scripts\\ingest_corpus.py --recaption  only caption images still missing one
    --skip a.pdf,b.txt   leave these corpus files out (scripts/screenshots.py then uploads them through the UI)
    RAG_DATA_DIR=...     build the index somewhere else than data/ (the corpus is always read from data/corpus)
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.index import Index          # noqa: E402
from app.parsing import parse_file   # noqa: E402

DATA = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
CORPUS, DB, IMAGES = ROOT / "data" / "corpus", DATA / "index", DATA / "extracted_images"


def main():
    index = Index(DB)
    if "--recaption" in sys.argv:  # only fill in missing image captions, keep everything else
        print(f"captioned {index.recaption()} images -> {index.stats()}")
        return
    skip = set(sys.argv[sys.argv.index("--skip") + 1].split(",")) if "--skip" in sys.argv else set()
    files = sorted(p for p in CORPUS.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
                   and p.name not in skip)
    total = time.time()
    chunks = []
    for f in files:  # parse everything first, so all images are captioned by the LLM in one parallel batch
        t = time.time()
        part = parse_file(f, IMAGES)
        chunks += part
        counts = {m: sum(c["modality"] == m for c in part) for m in ("text", "table", "image")}
        print(f"{f.relative_to(CORPUS)!s:55s} {counts}  {time.time() - t:5.1f}s", flush=True)
    print("captioning images with the LLM + embedding ...", flush=True)
    index.add(chunks)
    secs = time.time() - total
    print(f"\ndone in {secs:.0f}s -> {index.stats()}")
    if not skip:  # a full build: record how long it took (scripts/measure.py reports it)
        (DB / "build_info.json").write_text(json.dumps({"seconds": round(secs), "files": len(files)}), encoding="utf-8")


if __name__ == "__main__":
    main()
