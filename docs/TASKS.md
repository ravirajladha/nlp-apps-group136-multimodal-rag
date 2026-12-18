# Team board — Group 136

**Due: Sun 20-Dec-2026, 11:59 PM.** Tick a box in the same commit that finishes it.

## Phase 0 — Setup ✅
- [x] Python env, CPU only, see `requirements.txt`
- [x] `scripts/smoke_test.py` passes: PDF text + table + chart, .txt and .png all retrieved by the right query

## Phase 1 — Dataset ✅
- [x] Theme: bird field guides + bird reports (25 files, 4 types), `scripts/fetch_data.py` + `manifest.csv`
- [x] Full index built: 1,355 text chunks + 2 tables + 170 images incl. 8 vector charts (all captioned) in ~12 min on a laptop CPU

## Phase 2 — Retrieval quality + answers ✅
- [x] Filter fake tables (pdfplumber turns text boxes into tables): header + ≥2 rows, ≥2 columns, ≥50% filled cells, short cells
- [x] Drop decorative/backdrop/blank images (a page's only full-page image is kept); downscale to ≤1024 px
- [x] Render vector-drawn charts (drawing clusters) as images so charts are searchable
- [x] Spell out œ/æ ligatures before embedding (phoebe retrieval, 23 more species headings)
- [x] Image captions from Gemini at ingest; image score = CLIP score + caption-text score
- [x] Snap chunk overlap to word boundaries
- [x] Rank each modality separately (CLIP and MiniLM scores are on different scales)
- [x] Gemini answer with citations `[T1] [I2]`
- [x] Modality filter: All / Text only / Images & charts only
- [x] Export Q&A session (JSON + CSV) with % of cited sources that were text vs visual

## Phase 3 — Web app + integration ✅
- [x] FastAPI endpoints: upload (bulk), query, export, serve images
- [x] Two-column page: answer left; text excerpts, thumbnails, tables and similarity scores right
- [x] Full-flow screenshots for the report

## Phase 4 — Reports + submission (17-Dec; upload by 20-Dec)
- [x] Task A report PDF: run steps, dataset, chunking/embedding/index justification, design, challenges, screenshots
- [x] Task B report PDF: ColPali/ColQwen page-level retrieval, table → SQLite/Pandas pipeline, image storage (compression, thumbnail cache, S3/MinIO)
- [x] Literature survey PDF, 10 papers (owner: Ravi):
  1. CLIP: Radford et al., 2021, *Learning Transferable Visual Models From Natural Language Supervision*
  2. SigLIP: Zhai et al., 2023, *Sigmoid Loss for Language Image Pre-Training*
  3. RAG: Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
  4. MuRAG: Chen et al., 2022, *MuRAG: Multimodal Retrieval-Augmented Generator for Open Question Answering over Images and Text*
  5. VisRAG: Yu et al., 2024, *VisRAG: Vision-based Retrieval-augmented Generation on Multi-modality Documents*
  6. ColPali: Faysse et al., 2024, *ColPali: Efficient Document Retrieval with Vision Language Models*
  7. LayoutLMv3: Huang et al., 2022, *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking*
  8. Donut: Kim et al., 2022, *OCR-free Document Understanding Transformer*
  9. DocVQA: Mathew et al., 2021, *DocVQA: A Dataset for VQA on Document Images*
  10. ChartQA: Masry et al., 2022, *ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning*
- [x] PDFs in `reports/` (built by `reports/build_reports.py`), screenshots in `reports/screenshots/`
- [x] Submission zip built from `git ls-files` (code + reports, no data/, .venv or .env) — Group136_source.zip
- [ ] Upload zip + 3 PDFs on Taxila (a team member, by Sun 20-Dec 11:59 PM)

## Follow-up fixes
- [x] Species-aware chunking for the Reed .txt guides: split at species headings, prefix chunks with `[Species]`, normalise `


` line endings (Task A report, challenge 7)
