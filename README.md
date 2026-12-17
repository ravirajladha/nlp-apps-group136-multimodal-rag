# Multimodal RAG for Illustrated Bird Guides — Group 136

**NLP Applications (S1-26_AIMLCZG519) · Assignment 1 (GS-6) · Domain: Books & Illustrated Guides**
**Due: Sun 20-Dec-2026, 11:59 PM**

A question-answering app over bird field guides and bird reports. It reads PDFs, text files and images,
indexes the text, the tables **and** the pictures, and answers questions with evidence from all three,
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
python scripts/ingest_corpus.py   # 3. builds the vector index in data/index/ (~6 min on a laptop CPU)
```

For answer generation (coming in Phase 2) put a free Gemini key in `app/.env`:
`GEMINI_API_KEY=...` (get one at https://aistudio.google.com/apikey). `.env` is git-ignored, never commit keys.

---

## Dataset (all public domain / publicly released)

| Type (from the brief) | Count | Files |
|---|---|---|
| Long PDF (charts, tables, photos) | 2 | U.S. *State of the Birds* report 2009 (36 p) and 2025 |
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
   app/parsing.py ── PyMuPDF: page text + embedded images     pdfplumber: tables → markdown
        │
   chunks: text (800 chars, 150 overlap) │ table (1 table = 1 chunk) │ image (1 image = 1 chunk + caption)
        │
   app/index.py ── text & tables → all-MiniLM-L6-v2 (384-d) ─┐
                   images        → CLIP ViT-B/32   (512-d) ─┴─ FAISS IndexFlatIP (cosine), metadata JSON
        │
   query → MiniLM (text space) + CLIP text encoder (image space) → top text chunks + top images
        │
   vision LLM (Gemini) → answer citing [T1] [I2] … → UI (two columns) + export with text-vs-visual %
```

| Choice | Why |
|---|---|
| Text chunks 800 chars, 150 overlap | ≈ one species entry / one report paragraph; overlap keeps sentences that cross a border findable |
| Tables kept whole as markdown | splitting a table separates numbers from their headers |
| CLIP for images | puts pictures and sentences in one space, so a typed question can find a painted plate directly |
| Two embedding spaces | CLIP's text side only reads 77 tokens, too short for paragraphs; MiniLM is better for prose |
| FAISS flat (exact) index | a few thousand vectors → exact search is < 5 ms, no recall loss; ChromaDB/Qdrant native parts have no Windows-ARM64 wheels |

## Repo layout

```
app/        parsing.py (files → chunks), index.py (embeddings + FAISS search)   [API + UI coming]
scripts/    smoke_test.py, fetch_data.py, ingest_corpus.py
docs/       ASSIGNMENT.md (brief), TASKS.md (team board)
reports/    Task A, Task B, literature survey (PDFs at the end)
data/       git-ignored: corpus/, index/, extracted_images/
```
