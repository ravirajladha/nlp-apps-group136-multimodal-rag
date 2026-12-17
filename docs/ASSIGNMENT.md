# Assignment brief (NLP Applications, Assignment 1 – GS-6)

Copied from the Taxila assignment page. Opened Sat 5-Dec-2026, **due Sun 20-Dec-2026, 11:59 PM**.

**Assigned Groups & Domain Allocation**
Note: No dataset links will be provided. Each group must independently curate authentic, publicly available data strictly from their assigned domain to prevent duplication.

| Group | Assigned Domain |
|---|---|
| 131 | Finance (e.g., annual reports with financial charts, tables, and earnings slides) |
| 132 | E-Commerce (e.g., product catalogs with images, spec sheets, user manuals) |
| 133 | Healthcare (e.g., medical infographics, anatomical diagrams, clinical briefs) |
| 134 | News & Media (e.g., photojournalism articles, data-driven news charts) |
| 135 | Real Estate & Architecture (e.g., floor plans, property brochures, zoning docs) |
| **136 (us)** | **Books & Illustrated Guides (e.g., field guides, textbooks with diagrams)** |

### Part A (8 Marks)

#### Task A: Problem Statement – Practical Case Study: Multimodal RAG for Visual & Document Intelligence

**Objective:**
Real-world documents rarely consist of plain text alone—critical insights are often locked inside charts, tables, diagrams, and images. Design and implement a Multimodal RAG system that ingests both text and visual elements from heterogeneous files, indexes them into a Vector Database, and retrieves both textual and visual evidence to answer user queries.

**Data Curation & Ingestion Mandate**
Your dataset must contain at least four diverse file types from your assigned domain, with a strong emphasis on visual richness:
- Long PDF files (containing embedded charts, tables, and images)
- Short PDF files (e.g., visual brochures, slide decks exported as PDF)
- Plain Text files (.txt) (e.g., supplementary notes, descriptions)
- Standalone Image files (.png, .jpg) (e.g., infographics, product photos, diagrams)

**Requirements**

**1. Web Interface (1 Mark)**
Front-End Development:
- Develop a clean web interface using HTML/CSS/JavaScript (or Streamlit/Gradio).
- Provide controls for:
  - Multimodal Upload: Upload .pdf, .txt, and image files.
  - Modality Filter: Allow users to query across All Modalities, Text Only, or Images/Charts Only.
- Users should view outputs in a two-column layout:
  - Multimodal Synthesized Answer
  - Retrieved Text Chunks & Image Thumbnails
- Answer combining insights from both prose and visual data.
- Displayed image thumbnails/extracted tables alongside text excerpts and similarity scores.

**2. Multimodal Indexing & Retrieval Logic (3 Marks)**
Back-End Implementation:
- Use Python (Flask/FastAPI) to manage multimodal extraction and retrieval.
- Multimodal Ingestion Pipeline:
  - Extract text, tables, and embedded images from PDFs (e.g., using PyMuPDF, Unstructured, or pdfplumber).
  - Process standalone and extracted images using either Multimodal Embeddings (e.g., CLIP / SigLIP) or Vision-LLM (VLM) generated dense summaries/captions indexed alongside text in a Vector DB (ChromaDB/Qdrant/FAISS) while linking back to the raw image.
- Mandatory Justification: Clearly explain your chunking strategy for text vs. tables vs. images, your chosen chunk size, overlap, embedding model(s), and Vector DB parameters, detailing why your chosen multimodal indexing approach suits your domain.
- Exportable Reports: Allow users to export Q&A sessions with modality attribution (percentage of answers relying on text vs. visual sources) as a .json or .pdf/.csv summary.

**3. Integration (2 Marks)**
- Ensure seamless communication between the UI, multimodal parser, Vector DB, and VLM/LLM.
- Support bulk file uploads, rendering of retrieved images directly in the UI, and real-time query responses.

#### Task B: Enhancement Plan (2 Marks)
Propose enhancements to scale your Multimodal RAG system:
- **Late-Interaction Visual Retrieval (ColPali / ColQwen):** Explain how vision-language page-level indexing can eliminate complex OCR/layout-parsing pipelines for dense PDFs.
- **Complex Table Reasoning:** Propose a specialized sub-pipeline (e.g., converting extracted tables to SQLite/Pandas) to handle numerical aggregations accurately.
- **Storage & Bandwidth Optimization:** Design a strategy for image compression, thumbnail caching, and decoupled object storage (e.g., S3/MinIO) linked to Vector DB metadata.

### Part B (2 Marks)

**Literature Survey (2 Marks)**
Research Area: Multimodal Retrieval Augmented Generation and Visual Document Understanding
- Review research on vision-language embeddings, layout-aware document parsing, chart/table QA, and Multimodal RAG architectures.
- Requirement: Review at least 10 research papers (or a minimum of 2 papers per student in the group).

### Deliverables

**Part A**
- Source Code: Well-documented code (Python backend + frontend) packaged as a .zip file.
- Task A Report (.pdf):
  - Instructions for running the application locally.
  - Dataset curation details (file types, counts, and recreation steps).
  - Justification of chunking strategy, chunk size, overlap, embedding models, and multimodal indexing choices.
  - Design choices, challenges faced (e.g., parsing complex tables/charts), and full-flow screenshots.
- Task B Report (.pdf): Multimodal enhancement plan.

**Part B**
- Literature Review (.pdf): Well-documented literature survey with citations.

---

