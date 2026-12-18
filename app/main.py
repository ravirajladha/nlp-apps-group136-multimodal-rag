"""FastAPI back end: bulk upload -> parse -> index, query -> retrieve -> vision-LLM answer, export, image serving.

    .venv\\Scripts\\python -m uvicorn app.main:app --port 8000      then open http://localhost:8000
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path, PureWindowsPath

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.index import Index
from app.llm import MODEL, PROVIDER, LLMError, answer
from app.parsing import IMAGE_EXTS, parse_file
from app.session import Session

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))  # override to serve a scratch copy (used for screenshots)
DB, IMAGES, UPLOADS = DATA / "index", DATA / "extracted_images", DATA / "uploads"
for d in (IMAGES, UPLOADS):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Group 136 Multimodal RAG")
index = Index(DB)
session = Session()
write_lock = threading.Lock()  # FAISS files are rewritten on every add


class Query(BaseModel):
    query: str
    modality: str = "all"   # all | text | visual
    k_text: int = 5
    k_img: int = 4


@app.get("/api/stats")
def stats():
    return {**index.stats(), "model": f"{PROVIDER}: {MODEL}"}


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...)):
    allowed = {".pdf", ".txt"} | IMAGE_EXTS
    report, t0 = [], time.time()
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in allowed:
            report.append({"file": name, "error": "unsupported type"})
            continue
        if name in index.sources():  # same name = same id: keep the indexed file, don't overwrite its images
            report.append({"file": name, "skipped": "already indexed"})
            continue
        dest = UPLOADS / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        try:
            with write_lock:
                counts = index.add(parse_file(dest, IMAGES))
            report.append({"file": name, **counts})
        except Exception as e:  # one bad file must not stop the batch
            report.append({"file": name, "error": str(e)})
    return {"files": report, "seconds": round(time.time() - t0, 1), "stats": index.stats()}


@app.post("/api/query")
def query(q: Query):
    if not q.query.strip():
        raise HTTPException(400, "empty question")
    if q.modality not in ("all", "text", "visual"):
        raise HTTPException(400, "modality must be all, text or visual")
    t0 = time.time()
    hits = index.search(q.query, q.modality, q.k_text, q.k_img)
    t_ret = time.time() - t0
    try:
        res = answer(q.query, hits)
    except LLMError as e:
        res = {"answer": f"(LLM unavailable: {e}. Showing retrieved evidence only.)", "cited": []}
    turn = session.add(q.query, q.modality, res["answer"], hits, res["cited"])
    for h in hits:
        if h["modality"] == "image":
            h["image_url"] = "/images/" + PureWindowsPath(h["image_path"]).name
        h.pop("image_path", None)
    return {"answer": res["answer"], "cited": res["cited"], "hits": hits, "attribution": turn["attribution"],
            "timing": {"retrieval_s": round(t_ret, 2), "total_s": round(time.time() - t0, 2)}}


@app.get("/api/session")
def get_session():
    return {"summary": session.summary(), "turns": session.turns}


@app.delete("/api/session")
def clear_session():
    session.turns.clear()
    return {"ok": True}


@app.get("/api/export")
def export(fmt: str = "json"):
    stamp = time.strftime("%Y%m%d_%H%M")
    if fmt == "csv":
        return Response(session.to_csv(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="qa_session_{stamp}.csv"'})
    return Response(session.to_json(), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="qa_session_{stamp}.json"'})


app.mount("/images", StaticFiles(directory=IMAGES), name="images")
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("static") / "index.html")
