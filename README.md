# Multimodal RAG for Illustrated Bird Guides — Group 136

**NLP Applications (S1-26_AIMLCZG519) · Assignment 1 (GS-6) · Domain: Books & Illustrated Guides**
**Due: Sun 20-Dec-2026, 11:59 PM**

A question-answering app over bird field guides and bird reports. It reads PDFs, text files and images,
indexes the text, the tables **and** the pictures (photos, painted plates and the reports' vector-drawn charts), and answers questions with evidence from all three,
for example "What does a scarlet tanager look like?" returns the guide's description *and* the painted plate.

| Team (Group 136) |
|---|
| Ravi Raj Ladha |
| Sanchit Bathla |
| Rajendra Prasad J |
| Vijayendra Chaudhary |

- Full assignment brief: [`docs/ASSIGNMENT.md`](docs/ASSIGNMENT.md)
- Who is doing what, and what's done: [`docs/TASKS.md`](docs/TASKS.md)

---

## Quick start

Needs Python 3.10–3.12. No GPU needed; everything runs on a normal laptop CPU.

```bash
git clone https://github.com/ravirajladha/nlp-apps-group136-multimodal-rag.git
cd nlp-apps-group136-multimodal-rag
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/smoke_test.py      # 1. tiny self-made files, checks the pipeline end to end (~2 min first time: model download)
python scripts/fetch_data.py      # 2. downloads the real dataset into data/corpus/ (+ manifest.csv)
python scripts/ingest_corpus.py   # 3. builds the vector index in data/index/ (+ LLM image captions; ~12 min on a laptop CPU when captions are cached)
python -m pytest tests -q        # tests (LIVE_LLM=1 adds one real LLM call)
python -m uvicorn app.main:app --port 8000   # 4. open http://localhost:8000

# 5. the executed notebook (all tasks, outputs, evaluation); ~8 min
python -m ipykernel install --user --name group136
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
        --ExecutePreprocessor.kernel_name=group136 notebooks/Group136_Multimodal_RAG.ipynb

# report tooling (optional)
python scripts/screenshots.py    # full flow in a headless browser on a scratch index -> reports/screenshots + sample_exports
python scripts/measure.py        # every number the reports quote -> reports/facts.json
python reports/build_reports.py  # the three PDFs
```

Step 3 and the app need a vision-LLM key in `app/.env`. We use OpenAI, because Gemini's free tier allows only
20 requests/day per model, too few to caption the corpus. Gemini still works:

```
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5.4-mini        # optional, this is the default
# or: LLM_PROVIDER=gemini  GEMINI_API_KEY=...  GEMINI_MODEL=gemini-3.5-flash
```

`.env` is git-ignored, never commit keys. Captions are cached in `data/index/caption_cache.json` (committed), so a rebuild
doesn't call the LLM again. Without a key the app still retrieves evidence; it just can't write the answer.

---

## Dataset (all public domain / publicly released)

| Type (from the brief) | Count | Files |
|---|---|---|
| Long PDF (charts, tables, photos) | 2 | U.S. *State of the Birds* report 2009 (36 p) and 2025 (11 PDF pages = 22 printed pages, two-page spreads) |
| Short PDF (brochures) | 3 | NPS *Birds of DC parks*, NPS *Birds and Observing Them*, USFWS *Freeland Boardwalk species guide* |
| Plain text (.txt) | 2 | Chester A. Reed, *Bird Guide* (east) and *Western Bird Guide*, Project Gutenberg |
| Standalone images (.jpg) | 18 | Hand-painted plates from Reed's *Bird Guide*, incl. the "Topography of a bird" diagram |

`scripts/fetch_data.py` recreates it exactly; `data/corpus/manifest.csv` lists every file with its URL and licence.
Data is not committed to git (size), only the script that fetches it.

---

## Design (current)

```
 upload (.pdf/.txt/.jpg)
        │
   app/parsing.py ── PyMuPDF: page text + embedded images + vector charts (drawing clusters → PNG)     pdfplumber: tables → markdown
        │
   filters: real tables only (header + ≥2 rows, ≥2 cols, ≥50% filled, short cells) │ drop blank / banner / backdrop images
   text normalised: œ→oe, æ→ae (old guides spell "Phœbe")
        │
   chunks: text (800 chars, 150 overlap, word-aligned; field guides split per species, chunks prefixed [Species]) │ table (1 table = 1 chunk) │ image (1 image = 1 chunk, ≤1024 px)
        │
   app/index.py ── text & tables   → all-MiniLM-L6-v2 (384-d) ─┐
                   image pixels    → CLIP ViT-B/32   (512-d) ─┼─ FAISS IndexFlatIP (cosine), metadata JSON
                   image captions  → all-MiniLM-L6-v2 (384-d) ─┘   (caption written by the LLM at ingest)
        │
   query → text hits ranked by MiniLM │ image hits ranked by CLIP score + caption score (each modality on its own scale)
        │
   app/llm.py ── gpt-5.4-mini gets text + the actual images → answer citing [T1] [I2] …
        │
   app/main.py (FastAPI) → app/static (two-column UI) + session export (JSON/CSV) with text-vs-visual %
```

| Choice | Why |
|---|---|
| Text chunks 800 chars, 150 overlap | ≈ one species entry / one report paragraph; overlap keeps sentences that cross a border findable |
| Tables kept whole as markdown | splitting a table separates numbers from their headers |
| CLIP for images | puts pictures and sentences in one space, so a typed question can find a painted plate directly |
| Vector charts rendered to PNG | the reports draw their trend charts as vector paths, which are not "images" in the PDF; without this no chart is searchable |
| Image score = CLIP + caption score | CLIP knows what a picture looks like but can't read chart labels or names; the LLM caption can |
| Two embedding spaces | CLIP's text side only reads 77 tokens, too short for paragraphs; MiniLM is better for prose |
| FAISS flat (exact) index | a few thousand vectors → exact search is < 5 ms, no recall loss; ChromaDB/Qdrant native parts have no Windows-ARM64 wheels |

## Repo layout

```
app/        parsing.py (files → chunks), index.py (embeddings + FAISS search), llm.py (OpenAI / Gemini),
            session.py (Q&A log + export), main.py (FastAPI), static/ (HTML/CSS/JS UI)
scripts/    smoke_test.py, fetch_data.py, ingest_corpus.py, measure.py (report numbers), screenshots.py (Playwright)
docs/       ASSIGNMENT.md (brief), TASKS.md (team board)
reports/    Task_A_Report.pdf, Task_B_Enhancement_Plan.pdf, Literature_Survey.pdf (built by build_reports.py
            from facts.json), screenshots/, sample_exports/ (JSON + CSV of a Q&A session)
data/       git-ignored: corpus/, index/, extracted_images/
```
