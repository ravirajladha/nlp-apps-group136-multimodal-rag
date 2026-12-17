# Team board — Group 136

**Due: Sun 20-Dec-2026, 11:59 PM.** Tick a box in the same commit that finishes it.

## Phase 0 — Setup ✅
- [x] Python env, CPU only, see `requirements.txt`
- [x] `scripts/smoke_test.py` passes: PDF text + table + chart, .txt and .png all retrieved by the right query

## Phase 1 — Dataset ✅
- [x] Theme: bird field guides + bird reports (25 files, 4 types), `scripts/fetch_data.py` + `manifest.csv`
- [x] Full index built: 1,148 text/table chunks + 170 images in ~6 min on a laptop CPU

## Phase 2 — Retrieval quality + answers (18-Dec)
- [ ] Filter fake tables (pdfplumber turns text boxes into tables): keep ≥2 columns, ≥50% filled cells, short cells
- [ ] Drop decorative/near-full-page/blank images; downscale large images to ≤1024 px
- [ ] Image captions from Gemini at ingest; image score = CLIP score + caption-text score
- [ ] Snap chunk overlap to word boundaries
- [ ] Rank each modality separately (CLIP and MiniLM scores are on different scales)
- [ ] Gemini answer with citations `[T1] [I2]`
- [ ] Modality filter: All / Text only / Images & charts only
- [ ] Export Q&A session (JSON + CSV) with % of cited sources that were text vs visual

## Phase 3 — Web app + integration (18/19-Dec)
- [ ] FastAPI endpoints: upload (bulk), query, export, serve images
- [ ] Two-column page: answer left; text excerpts, thumbnails, tables and similarity scores right
- [ ] Full-flow screenshots for the report

## Phase 4 — Reports + submission (19/20-Dec)
- [ ] Task A report PDF: run steps, dataset, chunking/embedding/index justification, design, challenges, screenshots
- [ ] Task B report PDF: ColPali/ColQwen page-level retrieval, table → SQLite/Pandas pipeline, image storage (compression, thumbnail cache, S3/MinIO)
- [ ] Literature survey PDF, 10 papers (owner: Ravi):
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
- [ ] Source code zip + all PDFs submitted on Taxila
