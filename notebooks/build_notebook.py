"""Write notebooks/Group136_Multimodal_RAG.ipynb (unexecuted). Execute + export with scripts/package_submission.py
or by hand:

    jupyter nbconvert --to notebook --execute --inplace notebooks/Group136_Multimodal_RAG.ipynb
    jupyter nbconvert --to webpdf notebooks/Group136_Multimodal_RAG.ipynb

The notebook drives the same code as the web app (app/*.py), so its outputs are the system's real behaviour.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def task_text(aim, how, explain, justify, infer, limits, improve):
    md(f"**Aim.** {aim}\n\n**Implementation.** {how}")
    return lambda: md(f"**Explanation of the output.** {explain}\n\n**Justification.** {justify}\n\n"
                      f"**Inference.** {infer}\n\n**Limitations.** {limits}\n\n**Possible improvements.** {improve}")


# ------------------------------------------------------------------ title
md("""
# Multimodal RAG for Illustrated Bird Guides — Group 136

**NLP Applications (S1-26_AIMLCZG519) · Assignment 1 (GS-6) · Domain: Books & Illustrated Guides**

This notebook executes the whole system end to end and documents every task of the brief:

| Brief | Notebook section |
|---|---|
| Data curation (≥ 4 file types) | Task 1 |
| A.2 Multimodal ingestion: text, tables, images; chunking justification | Task 2 |
| A.2 Embeddings + vector DB, parameters | Task 3 |
| A.2 Retrieval with modality filter + multimodal answer | Task 4 |
| A.1 Web interface, A.2 export with modality attribution, A.3 integration (bulk upload, images, real-time) | Task 5 |
| Evaluation evidence (expected vs actual, metrics, failure cases, tests) | Task 6 |
| Task B enhancement plan, Part B literature survey | Sections 7–8 |
| Final analysis, references, team contributions | Sections 9–10 |

The same code runs the web app (`app/`). Detailed write-ups are in `Task_A_Report.pdf`, `Task_B_Enhancement_Plan.pdf`
and `Literature_Survey.pdf`. **No API key is stored anywhere in the submission**; the LLM key is read from `app/.env`.
""")

# ------------------------------------------------------------------ 0 environment
md("## 0. Execution environment (evidence of where this notebook ran)")
code("""
import os, sys, platform, socket, getpass, time, subprocess, json
from pathlib import Path
from datetime import datetime

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import torch
print("executed at   :", datetime.now().astimezone().isoformat(timespec="seconds"))
print("host          :", socket.gethostname(), "| user:", getpass.getuser())
print("os            :", platform.platform())
print("python        :", sys.version.split()[0], "| torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("cpu cores     :", os.cpu_count())
print("project root  :", ROOT)
try:
    print("git commit    :", subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
except Exception:
    pass
""")

# ------------------------------------------------------------------ 1 dataset
md("## Task 1. Data curation")
after = task_text(
    "Curate an authentic, public dataset from our domain (Books & Illustrated Guides) with at least four file types, "
    "rich in pictures, charts and tables.",
    "`scripts/fetch_data.py` downloads every file from its original public URL into `data/corpus/<type>/` and writes "
    "`manifest.csv` (file, type, URL, licence, bytes). If the corpus folder is shipped with the submission it is used "
    "as is. The cell below lists what we have and measures each file.",
    "The table shows the 25 files: 2 long PDFs (U.S. *State of the Birds* reports with trend charts, tables and photos), "
    "3 short PDFs (brochures / species cards), 2 plain-text field guides (Chester A. Reed, Project Gutenberg) and 18 "
    "standalone painted plates from the same guide.",
    "Bird guides are the clearest case where knowledge is split between prose and pictures: the species account "
    "describes the plumage and the plate shows it; the national reports put their findings in charts and tables. "
    "All sources are public domain or publicly released, so the dataset can be redistributed and recreated.",
    "The corpus exercises every path of the pipeline: prose (.txt), designed PDFs (columns, tables, vector charts, "
    "embedded photos), a flattened brochure (one picture per page) and standalone images.",
    "The 2025 report is 11 PDF pages, but each is a two-page spread (22 printed pages). Only English, U.S. sources.",
    "Add a scanned illustrated book (no text layer) to test the OCR-free path proposed in Task B.")
code("""
import csv
if not (ROOT / "data/corpus/manifest.csv").exists():
    subprocess.run([sys.executable, "scripts/fetch_data.py"], check=True)
import pymupdf
from IPython.display import HTML, Image as IPImage, display, Markdown
rows = list(csv.DictReader(open(ROOT / "data/corpus/manifest.csv", encoding="utf-8")))
def pages(f):
    return pymupdf.open(ROOT / "data/corpus" / f).page_count if f.endswith(".pdf") else ""
html = "<table><tr><th>file</th><th>type</th><th>pages</th><th>KB</th><th>licence</th></tr>" + "".join(
    f"<tr><td>{r['file']}</td><td>{r['type']}</td><td>{pages(r['file'])}</td><td>{int(r['bytes'])//1024}</td><td>{r['licence']}</td></tr>"
    for r in rows) + "</table>"
display(HTML(html))
from collections import Counter
print("files per type:", dict(Counter(r["type"] for r in rows)), "| total:", len(rows),
      "| total size: %.1f MB" % (sum(int(r["bytes"]) for r in rows) / 1e6))
""")
after()

# ------------------------------------------------------------------ 2 parsing
md("## Task 2. Multimodal ingestion and chunking (text vs tables vs images)")
after = task_text(
    "Turn every file into retrievable chunks: prose, tables and pictures (embedded photos, plates and charts), each "
    "linked back to its file, page and image.",
    "`app/parsing.py`: PyMuPDF for page text, embedded images and **vector-drawn charts** (clusters of drawing paths "
    "rendered to PNG); pdfplumber for tables (kept whole, as markdown, after a real-table filter); .txt guides split "
    "per species before chunking; images downscaled to ≤ 1024 px. The cells show each step on real files.",
    "(a) prose is packed into ≤ 800-character chunks with a 150-character, word-aligned overlap; (b) the Reed guides "
    "are split at species headings and every chunk carries its species name; (c) old ligatures are spelled out; "
    "(d) of all pdfplumber grids only the real table survives; (e) charts that are vector graphics are found and "
    "rendered; (f) the image filters remove icons, strips and backdrops.",
    "800 characters ≈ one species account or report paragraph and fits MiniLM's 256-token window; overlap keeps "
    "facts that cross a border findable. A table is meaningless without its header, so it is never split. One image = "
    "one chunk, because a plate or chart is one unit of evidence. Species-aware sections stop a chunk from mixing two "
    "birds (we observed an answer attributing a hawk's diet to the phoebe before this).",
    "Most parsing problems in this domain are layout problems (charts drawn as vectors, flattened brochures, fake "
    "tables, old typography), not language problems; each needed a specific, testable rule.",
    "Rules are heuristics: charts smaller than 120×80 pt or merged with a map are missed; species headings are "
    "detected only for Reed-style layouts.",
    "Page-level visual retrieval (ColPali, Task B) would remove most layout heuristics.")
code("""
from app.parsing import (chunk_text, split_species, normalise, parse_file, _is_real_table, _table_to_markdown,
                         _vector_figures, CHUNK_SIZE, CHUNK_OVERLAP)
C = ROOT / "data/corpus"
# (a) chunking of one report page
page_text = pymupdf.open(C / "long_pdf/state_of_the_birds_2009_us.pdf")[4].get_text()
ch = chunk_text(page_text)
print(f"(a) 2009 report p.5: {len(page_text)} chars -> {len(ch)} chunks, sizes {[len(c) for c in ch]} (limit {CHUNK_SIZE}, overlap {CHUNK_OVERLAP})")
print("    start of chunk 2:", repr(ch[1][:90]))
# (b) + (c) species split and ligatures
raw = (C / "txt/reed_bird_guide_land_birds_east.txt").read_bytes().decode("utf-8").replace("\\r\\r\\n", "\\n").replace("\\r\\n", "\\n")
secs_raw = [h for h, _ in split_species(raw) if h]
secs = [h for h, _ in split_species(normalise(raw)) if h]
print(f"(b) eastern guide: {len(secs)} species sections (without ligature normalisation: {len(secs_raw)})")
print("    e.g.", secs[100:104])
phoebe = [c["content"] for c in parse_file(C / "txt/reed_bird_guide_land_birds_east.txt", ROOT / "data/extracted_images") if c["content"].startswith(("PHOEBE", "[Phoebe]"))]
print(f"(c) Phoebe account -> {len(phoebe)} chunks; second chunk starts: {phoebe[1][:70]!r}")
""")
code("""
# (d) tables: raw pdfplumber grids vs kept
import pdfplumber
raw_n = kept = 0; example = None
for f in sorted(C.glob("*_pdf/*.pdf")):
    with pdfplumber.open(f) as pl:
        for pno, pg in enumerate(pl.pages, 1):
            for t in pg.extract_tables():
                raw_n += 1
                m = _table_to_markdown(t)
                if m:
                    kept += 1; example = example or (f.name, pno, m)
print(f"(d) pdfplumber grids: {raw_n}, kept as real tables: {kept}")
print("    2025 p.6 chart title read as a 2x2 table -> _is_real_table =",
      _is_real_table([["CBC Population", "Trends for Common Eider"], ["American Common Eider", ""]]))
print(f"    kept example: {example[0]} p.{example[1]}")
display(Markdown("\\n".join(example[2].split("\\n")[:6])))
""")
code("""
# (e) vector-drawn charts: invisible to get_images(), found as clusters of drawing paths
d = pymupdf.open(C / "long_pdf/state_of_the_birds_2009_us.pdf")
for pno in (5, 8):
    page = d[pno - 1]
    figs = _vector_figures(page)
    print(f"(e) 2009 p.{pno}: embedded images = {len(page.get_images())}, vector charts found = {len(figs)}: {figs[0][1][:60]!r}")
display(IPImage(filename=str(ROOT / "data/extracted_images/state_of_the_birds_2009_us_p8_fig0.png"), width=420))
""")
code("""
# (f) what the image filters do on the PDFs
from app.parsing import MIN_IMAGE_SIDE, MAX_ASPECT, MAX_PAGE_COVER, _is_informative
from PIL import Image
stats = Counter()
for f in sorted(C.glob("*_pdf/*.pdf")):
    doc = pymupdf.open(f)
    for page in doc:
        imgs = page.get_images(full=True); area = page.rect.width * page.rect.height
        for img in imgs:
            stats["embedded"] += 1
            pix = pymupdf.Pixmap(doc, img[0])
            if min(pix.width, pix.height) < MIN_IMAGE_SIDE: stats["dropped: < 100 px (icons)"] += 1; continue
            r = page.get_image_rects(img[0])
            if r and r[0].get_area() > MAX_PAGE_COVER * area and len(imgs) > 1: stats["dropped: backdrop under other images"] += 1; continue
            if pix.alpha: pix = pymupdf.Pixmap(pix, 0)
            if pix.colorspace is None or pix.colorspace.n != 3: pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            if not _is_informative(Image.frombytes("RGB", (pix.width, pix.height), pix.samples)):
                stats["dropped: strip > 6:1 or near-uniform"] += 1; continue
            stats["kept"] += 1
print("(f)", dict(stats))
""")
after()

# ------------------------------------------------------------------ 3 index
md("## Task 3. Embeddings and vector database")
after = task_text(
    "Index text, tables and images so that a typed question can retrieve all three, and justify the models and "
    "FAISS parameters.",
    "`app/index.py`: three FAISS `IndexFlatIP` spaces on L2-normalised vectors (= exact cosine): text + tables "
    "(all-MiniLM-L6-v2, 384-d), image pixels (CLIP ViT-B/32, 512-d) and image captions (MiniLM, 384-d; the caption is "
    "written by the vision-LLM at ingest and cached). Metadata (file, page, modality, image path, caption) is stored in "
    "JSON next to each index. The cell builds the index if it is missing (≈ 12 min on a laptop CPU, captions cached), "
    "otherwise loads it, and times a raw FAISS search.",
    "The statistics give the number of vectors per space and the measured search time.",
    "CLIP puts pictures and sentences in one space, so 'red bird with black wings' can find a painted plate without "
    "any caption; but CLIP cannot read chart labels or species names and its text side is limited to 77 tokens, so "
    "prose uses MiniLM and every image also gets an LLM caption embedded with MiniLM. Image score = CLIP + caption "
    "score; text and images are ranked separately because the two scales differ. Exact flat search is the right "
    "choice at ~1.5k vectors: no recall loss, milliseconds per query. FAISS was chosen over ChromaDB/Qdrant because a "
    "team laptop is Windows-on-ARM, where only FAISS has a native wheel.",
    "Two complementary signals for images (appearance via CLIP, names/labels via caption) are needed in an illustrated "
    "guide; neither alone finds both 'a red crested bird' and 'the grassland indicator chart'.",
    "Flat search scales linearly; captions cost one vision-LLM call per image at ingest.",
    "HNSW (M=32, efSearch≈64) or Qdrant beyond ~1M vectors; SigLIP instead of CLIP.")
code("""
from app.index import Index, TEXT_MODEL, CLIP_MODEL
if not (ROOT / "data/index/text.faiss").exists():
    subprocess.run([sys.executable, "scripts/ingest_corpus.py"], check=True)
index = Index(ROOT / "data/index")
print("models:", TEXT_MODEL, "|", CLIP_MODEL)
print("stats :", index.stats())
for name, sp in (("text+tables", index.text), ("image pixels", index.images), ("image captions", index.captions)):
    print(f"  {name:14s} {type(sp.index).__name__:12s} dim={sp.index.d:3d} vectors={sp.index.ntotal}")
import numpy as np
q = np.random.default_rng(0).standard_normal((1, 384)).astype("float32"); q /= np.linalg.norm(q)
t0 = time.perf_counter()
for _ in range(100): index.text.index.search(q, 5)
print("exact FAISS search over %d vectors: %.2f ms per query" % (index.text.index.ntotal, (time.perf_counter() - t0) * 10))
""")
after()

# ------------------------------------------------------------------ 4 retrieval + answer
md("## Task 4. Retrieval with the modality filter and the multimodal answer")
after = task_text(
    "Answer questions with evidence from prose and pictures, with the three filters of the brief: All modalities, "
    "Text only, Images & charts only.",
    "`Index.search(query, modality)` returns the top 5 text/table chunks and the top 4 images; `app/llm.py` numbers "
    "the evidence [T1].. [I1].., sends the text **and the images themselves** to the vision-LLM (gpt-5.4-mini) and "
    "requires a citation after every fact. Attribution = share of cited sources that were text vs visual.",
    "For each question the cell prints the answer with its citations, the attribution, and the retrieved evidence "
    "with scores and thumbnails.",
    "Sending the actual images lets the model describe plumage and read a chart's trend, which a caption alone may "
    "miss; citations make each claim checkable in the UI.",
    "With *All*, the tanager answer combines the guide's text with the plate; *Text only* answers from prose; "
    "*Images & charts only* answers the grassland question from the rendered indicator charts and the listed-species "
    "table.",
    "The answer is only as good as retrieval: if the right chunk is not in the top 5/4, the model says the evidence "
    "does not answer (by design, no outside knowledge).",
    "Rerank with a cross-encoder; reciprocal rank fusion instead of two separate lists.")
code("""
import base64, html as H
from app.llm import answer, LLMError, MODEL
from app.session import Session
session = Session()

def show(query, modality):
    t0 = time.perf_counter(); hits = index.search(query, modality); t_ret = time.perf_counter() - t0
    try:
        res = answer(query, hits)
    except LLMError as e:
        res = {"answer": f"(LLM unavailable: {e})", "cited": []}
    turn = session.add(query, modality, res["answer"], hits, res["cited"])
    a = turn["attribution"]
    out = [f"<h4>Q: {H.escape(query)} &nbsp; <small>[filter: {modality}]</small></h4>",
           f"<p><b>Answer ({MODEL}):</b> {H.escape(res['answer'])}</p>",
           f"<p><i>attribution: {a['text_pct']}% text / {a['visual_pct']}% visual (cited: {', '.join(res['cited']) or '-'}) · retrieval {t_ret*1000:.0f} ms</i></p><table>"]
    for h in hits:
        if h["modality"] == "image":
            b64 = base64.b64encode(open(index.image_file(h["image_path"]), "rb").read()).decode()
            ext = "png" if h["image_path"].endswith(".png") else "jpeg"
            body = f"<img src='data:image/{ext};base64,{b64}' width='150'><br><small>{H.escape(h['caption'][:160])}</small>"
            score = f"{h['score']:.3f} (CLIP {h['clip_score']:.3f} + caption {h['caption_score']:.3f})"
        else:
            body = H.escape(h["content"][:260]).replace("\\n", " ")
            score = f"{h['score']:.3f}"
        out.append(f"<tr><td>[{h.get('label')}]</td><td>{h['modality']}</td><td>{H.escape(h['source'])} p.{h['page']}</td><td>{score}</td><td>{body}</td></tr>")
    display(HTML("".join(out) + "</table>"))

show("What does a scarlet tanager look like?", "all")
""")
code('show("Where does the phoebe build its nest and what does it eat?", "text")')
code('show("What do the charts show about grassland bird populations?", "visual")')
after()

# ------------------------------------------------------------------ 5 web app + export
md("## Task 5. Web interface, integration and export")
after = task_text(
    "Show that UI, parser, vector DB and LLM work together: bulk upload of mixed file types, query, images served to "
    "the browser, and export of the Q&A session with modality attribution.",
    "FastAPI (`app/main.py`) serves the two-column HTML/JS page (`app/static/`) and the API: `POST /api/upload` (bulk), "
    "`POST /api/query`, `GET /api/export?fmt=json|csv`, `/images/*`. The cell drives the real app in-process with "
    "FastAPI's TestClient: it uploads three files of different types into a **scratch** index, asks a question, fetches "
    "an image and exports the session. The browser walkthrough (screenshots of every step) is produced by "
    "`scripts/screenshots.py` and shown in the Task A report and the `screenshots/` folder.",
    "Per-file upload counts, a query answered from the uploaded files, the HTTP status of the served thumbnail, and "
    "the exported JSON summary and CSV rows with text vs visual percentages.",
    "One upload path for every file type means a user's own guides are indexed exactly like the corpus; exporting the "
    "attribution answers the brief's 'percentage of answers relying on text vs visual sources'.",
    "Integration works end to end in one process; uploads are indexed immediately and are searchable by the next query.",
    "Uploads are synchronous (a long PDF blocks the request); a file whose name is already indexed is skipped, not "
    "replaced.",
    "Background ingestion queue with progress; delete/replace of a file in the index.")
code("""
import tempfile, io
from fastapi.testclient import TestClient
from app import main as webapp
import shutil
scratch = Path(tempfile.mkdtemp())
(scratch / "index").mkdir()
shutil.copy(ROOT / "data/index/caption_cache.json", scratch / "index")  # reuse captions: no new LLM calls
webapp.index, webapp.UPLOADS, webapp.IMAGES = Index(scratch / "index"), scratch, scratch / "img"
webapp.session = Session()
client = TestClient(webapp.app)
files = [("files", (p.name, p.read_bytes())) for p in [C / "short_pdf/nps_birds_of_dc_parks_brochure.pdf",
                                                       C / "txt/reed_bird_guide_land_birds_east.txt",
                                                       C / "images/cardinal.jpg"]]
t0 = time.time(); r = client.post("/api/upload", files=files).json()
print(f"bulk upload ({time.time()-t0:.0f} s):"); [print("  ", f) for f in r["files"]]; print("   index now:", r["stats"])
q = client.post("/api/query", json={"query": "What does a cardinal look like?", "modality": "all"}).json()
print("\\nanswer:", q["answer"][:400]); print("attribution:", q["attribution"], "| timing:", q["timing"])
img = next(h for h in q["hits"] if h["modality"] == "image")
print("thumbnail", img["image_url"], "->", client.get(img["image_url"]).status_code)
print("\\nexport JSON summary:", client.get("/api/export?fmt=json").json()["summary"])
print("export CSV:\\n" + client.get("/api/export?fmt=csv").text[:600])
""")
code("""
# the browser walkthrough recorded by scripts/screenshots.py (full set in the screenshots folder)
for f in ["02_bulk_upload.png", "05_images_charts_only.png"]:
    display(Markdown(f"`{f}`")); display(IPImage(filename=str(ROOT / "reports/screenshots" / f), width=760))
""")
after()

# ------------------------------------------------------------------ 6 evaluation
md("## Task 6. Evaluation: expected vs actual, metrics, failure cases, tests")
after = task_text(
    "Measure retrieval quality on questions with known answers, analyse failures, and run the automated tests.",
    "16 hand-written questions (`scripts/measure.py`), each with the specific evidence that must be retrieved: a named "
    "plate, a chart page, the table, or a chunk that must contain the species. Rank = position in the text list or "
    "image list. Then `pytest` (21 tests: parsing rules, attribution maths, export, every API endpoint, modality "
    "filter, bulk upload; one test calls the live LLM when `LIVE_LLM=1`).",
    "The table gives expected vs actual top hit per question, then top-1 accuracy, recall@k (k = 5 text / 4 images) "
    "and mean reciprocal rank, followed by the failure analysis and the pytest summary.",
    "Checking the exact evidence (not just the file) is what exposed two real bugs during development: charts were "
    "never indexed, and the phoebe account was unreachable because of the œ ligature.",
    "Retrieval is strong for named species, chart topics and tables; descriptions without a name are the weak case.",
    "16 questions are evidence that the fixed cases work, not a benchmark score; answer correctness is checked by "
    "reading, not by an automatic metric.",
    "A larger gold set (60–100 questions with gold pages) and answer-level metrics, as proposed in Task B.")
code("""
from scripts.measure import EVAL
rows, ranks = [], []
for q, mod, desc, (kind, ok) in EVAL:
    hits = index.search(q, mod)
    lst = [h for h in hits if (h["modality"] == "image") == (kind == "image")]
    rk = next((i for i, h in enumerate(lst, 1) if ok(h)), None); ranks.append(rk)
    top = lst[0] if lst else None
    actual = (Path(top["image_path"]).name if kind == "image" else f"{top['source']} p.{top['page']}: {top['content'][:40]!r}") if top else "-"
    rows.append((q, mod, desc, actual, f"{kind} #{rk}" if rk else "MISSED"))
display(HTML("<table><tr><th>question</th><th>filter</th><th>expected</th><th>actual top hit</th><th>rank of expected</th></tr>" +
             "".join("<tr>" + "".join(f"<td>{H.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table>"))
n = len(ranks)
print(f"top-1 accuracy : {sum(r == 1 for r in ranks)}/{n} = {sum(r == 1 for r in ranks)/n:.2f}")
print(f"recall@k       : {sum(r is not None for r in ranks)}/{n} = {sum(r is not None for r in ranks)/n:.2f}")
print(f"MRR            : {sum(1/r for r in ranks if r)/n:.3f}")
""")
code("""
# failure case: a description without a name
q = "Small yellow finch with black wings and cap"
print("Q:", q)
for h in index.search(q, "visual"):
    if h["modality"] == "image":
        print(f"  {h['score']:.3f}  {Path(h['image_path']).name:45s} {h['caption'][:90]}")
named = [h for h in index.search("American goldfinch", "visual") if h["modality"] == "image"][0]
print("with the name ('American goldfinch') the top image is", Path(named["image_path"]).name, f"score {named['score']:.3f}")
""")
md("""
**Failure analysis.** Several report pictures (a blackbird photo, a sapsucker plate, a hooded oriole photo) match
\"yellow + black\" as well as the painted goldfinch plate, and CLIP's coarse colour/shape similarity cannot separate them; with the species name, the caption
score makes the plate the top hit. The cardinal question is found but at rank 4 for the same reason (other red birds).
Fix directions: a cross-encoder reranker over captions, or species-attribute extraction from captions.
""")
code("""
r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "--color=no"], capture_output=True, text=True)
print(r.stdout[-1200:])
""")
after()

# ------------------------------------------------------------------ 7 task B
md("## 7. Task B: enhancement plan (summary; full plan in `Task_B_Enhancement_Plan.pdf`)")
md("""
| Enhancement | Design | Why |
|---|---|---|
| Late-interaction visual retrieval (ColPali / ColQwen2) | Render each PDF page (~150 dpi), ~1,030 patch vectors × 128-d per page, MaxSim scoring; two-stage search (pooled vector HNSW → full MaxSim); answer from page images; RRF fusion with the MiniLM list | Removes our layout heuristics (fake-table filter, backdrop filter, vector-chart detection) and works on scans |
| Complex table reasoning | Tables (and chart→table via a VLM) normalised into SQLite (`pandas.to_sql`) + catalog; router for numeric questions; text-to-SQL on the top-3 table schemas; read-only, timeout, self-repair; result cited as [S#] | Exact counts and sums instead of the LLM reading markdown |
| Storage & bandwidth | SHA-256 content-addressed objects in S3/MinIO; WebP thumbnail (256 px) + view (≤ 1600 px) renditions; vector rows store object keys; presigned/CDN URLs with immutable caching | Stateless API servers; far smaller pages (measured below) |
""")
code("""
from scripts.measure import storage
srows, intro, effect = storage(index)
display(HTML("<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in srows) + "</table>"))
print(intro); print(effect)
""")
md("**Inference.** Measured on our own images, WebP renditions cut storage about 7x and thumbnails about 30x, so the "
   "storage plan is justified by data, not assumption. **Limitation:** the ColPali and SQL parts are designs, not "
   "implemented. **Improvement:** implement step 1 of the roadmap (WebP + content hashes) first: it is one day of work "
   "and gives most of the bandwidth saving.")

# ------------------------------------------------------------------ 8 survey
md("## 8. Part B: literature survey (summary; full review in `Literature_Survey.pdf`)")
md("""
| # | Paper | Contribution | Used in our design |
|---|---|---|---|
| 1 | CLIP (Radford et al., ICML 2021) | contrastive image–text space | image retrieval from typed questions |
| 2 | SigLIP (Zhai et al., ICCV 2023) | sigmoid loss, cheaper/better image encoder | drop-in CLIP replacement |
| 3 | RAG (Lewis et al., NeurIPS 2020) | retrieve-then-generate | overall architecture |
| 4 | MuRAG (Chen et al., EMNLP 2022) | images in the retrieval memory | images as evidence for the generator |
| 5 | VisRAG (Yu et al., ICLR 2025) | page images to a VLM, no parsing | Task B page-level answers |
| 6 | ColPali (Faysse et al., ICLR 2025) | late-interaction page retrieval | Task B section 1 |
| 7 | LayoutLMv3 (Huang et al., ACM MM 2022) | text + layout + image pre-training | why layout matters |
| 8 | Donut (Kim et al., ECCV 2022) | OCR-free document → JSON | Task B table extraction |
| 9 | DocVQA (Mathew et al., WACV 2021) | document VQA benchmark (ANLS) | evaluation style |
| 10 | ChartQA (Masry et al., ACL Findings 2022) | chart QA with reasoning | chart captions, chart→table→SQL |
""")

# ------------------------------------------------------------------ 9 final
md("""
## 9. Final analysis

**Task-wise inferences.**
1. *Data*: an illustrated-guide corpus needs every modality; 4 file types, 25 files, all public.
2. *Ingestion*: the hard problems were layout ones: vector charts (invisible as images), a flattened brochure, fake
   tables, the œ ligature. Each was found by checking exact evidence and fixed with a tested rule.
3. *Indexing*: CLIP (appearance) + LLM caption (names, chart labels) are complementary; exact FAISS is fast enough.
4. *Answers*: sending images to the vision-LLM lets answers read chart trends and plumage; citations keep them
   checkable; attribution shows how much each answer relied on visual evidence.
5. *Integration*: one parser for corpus and uploads, bulk upload, served thumbnails and JSON/CSV export work in the app.
6. *Evaluation*: strong on named species, charts and tables; weakest on unnamed visual descriptions.

**Limitations.** Heuristic layout parsing; small evaluation set; no OCR for scanned pages; synchronous uploads.

**Improvements.** ColQwen2 page retrieval, table→SQL sub-pipeline, WebP/S3 storage (Task B); reranker; larger gold set.

**Conclusion.** The system answers questions over illustrated guides with evidence from prose, tables, plates and
charts, and every number in the reports is produced by scripts in the repository.

**References.** [1] Radford et al. 2021 (arXiv:2103.00020) · [2] Zhai et al. 2023 (arXiv:2303.15343) · [3] Lewis et al.
2020 (arXiv:2005.11401) · [4] Chen et al. 2022 (arXiv:2210.02928) · [5] Yu et al. 2024 (arXiv:2410.10594) · [6] Faysse
et al. 2024 (arXiv:2407.01449) · [7] Huang et al. 2022 (arXiv:2204.08387) · [8] Kim et al. 2022 (arXiv:2111.15664) ·
[9] Mathew et al. 2021 (arXiv:2007.00398) · [10] Masry et al. 2022 (arXiv:2203.10244). Tools: PyMuPDF, pdfplumber,
sentence-transformers (all-MiniLM-L6-v2, clip-ViT-B-32), FAISS, FastAPI, OpenAI gpt-5.4-mini.
""")

# ------------------------------------------------------------------ 10 team
md("## 10. Team member contributions")
code("""
print(open(ROOT / "docs/CONTRIBUTIONS.md", encoding="utf-8").read())
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
out = HERE / "Group136_Multimodal_RAG.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
