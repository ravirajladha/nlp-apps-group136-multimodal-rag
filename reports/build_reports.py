"""Build the three submission PDFs into reports/ from the text below plus reports/screenshots/.

    .venv\\Scripts\\python reports\\build_reports.py

Task_A_Report.pdf          implementation report (run steps, dataset, design, justification, challenges, tests, screenshots)
Task_B_Enhancement_Plan.pdf ColPali/ColQwen, table -> SQL sub-pipeline, image storage and bandwidth
Literature_Survey.pdf      10 papers on multimodal RAG and visual document understanding
"""
from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "screenshots"
TEAM = [("Ravi Raj Ladha", "2025AA05974"), ("Sanchit Bathla", "2025AA05922"),
        ("Rajendra Prasad J", "2022AC05451"), ("Vijayendra Chaudhary", "2025AB05019")]
COURSE = "NLP Applications (S1-26_AIMLCZG519) · Assignment 1 (GS-6)"
REPO = "https://github.com/ravirajladha/nlp-apps-group136-multimodal-rag"

GREEN, INK, MUTED, LINE = colors.HexColor("#2f6b4f"), colors.HexColor("#1f2420"), colors.HexColor("#6b726c"), \
    colors.HexColor("#d9d6cc")
SOFT = colors.HexColor("#eef5f0")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14, spaceAfter=6,
                      textColor=INK)
SMALL = ParagraphStyle("small", BODY, fontSize=8.5, leading=11, spaceAfter=2)
CELL = ParagraphStyle("cell", BODY, fontSize=8.5, leading=11, spaceAfter=0)
CELLB = ParagraphStyle("cellb", CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", BODY, fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=12, spaceAfter=6,
                    textColor=GREEN)
H2 = ParagraphStyle("h2", BODY, fontName="Helvetica-Bold", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4)
TITLE = ParagraphStyle("title", BODY, fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=GREEN,
                       spaceAfter=4)
SUB = ParagraphStyle("sub", BODY, fontSize=11, leading=15, textColor=MUTED)
CAP = ParagraphStyle("cap", BODY, fontSize=8.5, leading=11, textColor=MUTED, alignment=TA_CENTER, spaceAfter=10)
CODE = ParagraphStyle("code", BODY, fontName="Courier", fontSize=8, leading=10, backColor=colors.HexColor("#f4f3ef"),
                      borderPadding=5, spaceBefore=2, spaceAfter=8)
BUL = ParagraphStyle("bul", BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)
REF = ParagraphStyle("ref", BODY, fontSize=9, leading=12, leftIndent=18, firstLineIndent=-18, spaceAfter=4)

WIDTH = A4[0] - 4 * cm


VALUES: dict = {}  # measured numbers from reports/facts.json, substituted for {NAME} in all text


def sub(t: str) -> str:
    for k, v in VALUES.items():
        t = t.replace("{" + k + "}", str(v))
    return t


def P(t, s=BODY):
    return Paragraph(sub(t), s)


def bullets(items, s=BUL):
    return [Paragraph(sub(t), s, bulletText="•") for t in items]


def code(t):
    return Preformatted(t.strip("\n"), CODE)


def table(rows, widths, head=True, zebra=True):
    data = [[c if not isinstance(c, str) else Paragraph(sub(c), CELLB if head and i == 0 else CELL) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    if zebra:
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafaf7")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


def figure(path, caption, max_h=11 * cm, width=WIDTH):
    from PIL import Image as PILImage
    import tempfile
    im = PILImage.open(path).convert("RGB")
    w, h = im.size
    scale = min(width / w, max_h / h)
    im.thumbnail((1400, 4000))  # ~200 dpi at the printed size; JPEG keeps the report small enough to upload
    jpg = Path(tempfile.gettempdir()) / f"report_{Path(path).stem}.jpg"
    im.save(jpg, "JPEG", quality=80, optimize=True)
    return KeepTogether([Image(str(jpg), w * scale, h * scale), P(caption, CAP)])


def cover(title, subtitle, extra=None):
    out = [Spacer(1, 2.2 * cm), P(title, TITLE), P(subtitle, SUB), Spacer(1, 0.4 * cm),
           P(COURSE, BODY), P("<b>Group 136</b> · Domain: Books &amp; Illustrated Guides (bird field guides "
                             "and bird reports)", BODY), Spacer(1, 0.3 * cm)]
    out.append(table([["Team member", "Registration no."]] + [[m, r] for m, r in TEAM], [0.4, 0.25]))
    out += [Spacer(1, 0.3 * cm), P(f"Code: <link href='{REPO}' color='#2f6b4f'>{REPO}</link> · "
                                   "Submitted 20-Dec-2026", SMALL)]
    if extra:
        out += [Spacer(1, 0.6 * cm)] + extra
    return out


def _footer(label):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(2 * cm, 1.2 * cm, f"Group 136 · {label}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
        canvas.setStrokeColor(LINE)
        canvas.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
        canvas.restoreState()
    return draw


def build(name, label, story, title):
    doc = SimpleDocTemplate(str(HERE / name), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm, title=title, author="Group 136",
                            subject=COURSE)
    doc.build(story, onFirstPage=_footer(label), onLaterPages=_footer(label))
    print("wrote", HERE / name)


# ---------------------------------------------------------------- diagrams

def boxes_diagram(rows, h=None, box_w=None):
    """rows: list of rows, each a list of (label, fill) boxes; arrows go down between consecutive rows."""
    W = WIDTH
    row_h, gap = 30, 20
    h = h or len(rows) * (row_h + gap)
    d = Drawing(W, h)
    y = h - row_h
    centers_prev = None
    for row in rows:
        n = len(row)
        bw = box_w or (W - (n - 1) * 10) / n
        total = n * bw + (n - 1) * 10
        x0 = (W - total) / 2
        centers = []
        for i, (label, fill) in enumerate(row):
            x = x0 + i * (bw + 10)
            d.add(Rect(x, y, bw, row_h, rx=5, ry=5, fillColor=colors.HexColor(fill), strokeColor=MUTED,
                       strokeWidth=0.6))
            lines = label.split("\n")
            for j, ln in enumerate(lines):
                d.add(String(x + bw / 2, y + row_h / 2 + 3 - j * 9 + (len(lines) - 1) * 4.5, ln,
                             fontName="Helvetica" if j else "Helvetica-Bold", fontSize=7.5 if j else 8,
                             textAnchor="middle", fillColor=INK))
            centers.append(x + bw / 2)
        if centers_prev:
            top = y + row_h + gap
            for cx in (centers if len(centers) >= len(centers_prev) else centers_prev):
                tx = min(centers, key=lambda c: abs(c - cx))
                sx = min(centers_prev, key=lambda c: abs(c - cx))
                d.add(Line(sx, top, tx, y + row_h + 3, strokeColor=MUTED, strokeWidth=0.8))
                d.add(Polygon([tx - 3, y + row_h + 6, tx + 3, y + row_h + 6, tx, y + row_h + 1],
                              fillColor=MUTED, strokeColor=MUTED))
        centers_prev = centers
        y -= row_h + gap
    return d


# =================================================================== TASK A

def task_a():
    s = cover("Task A: Multimodal RAG for Illustrated Bird Guides",
              "Implementation report: running the app, dataset, indexing choices, design, challenges, "
              "test results and full-flow screenshots")
    s += [Spacer(1, 0.6 * cm), P("<b>Summary.</b> We built a question-answering web app over 25 public bird "
          "field guides and bird reports (long and short PDFs, plain-text books and painted plates). It "
          "extracts prose, tables, embedded images and vector-drawn charts, indexes text with MiniLM and images with CLIP plus an "
          "LLM-written caption in FAISS, and answers with OpenAI <i>gpt-5.4-mini</i>, which sees the "
          "retrieved text <i>and</i> the retrieved pictures and cites each fact as [T#] (text/table) or [I#] "
          "(image). A FastAPI back end serves a two-column page (answer | evidence with thumbnails, tables "
          "and similarity scores), bulk upload, a three-way modality filter and JSON/CSV export with the "
          "share of text vs visual sources behind each answer."), PageBreak()]

    # 1 ---------------------------------------------------------------
    s += [P("1. Running the application locally", H1),
          P("Needs Python 3.10–3.12 and about 2 GB of disk for models and data; no GPU. Tested on Windows 11 "
            "(ARM64); on macOS/Linux only the venv activation line differs."),
          code("""
git clone https://github.com/ravirajladha/nlp-apps-group136-multimodal-rag.git
cd nlp-apps-group136-multimodal-rag
python -m venv .venv
.venv\\Scripts\\activate                      # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# app/.env  (git-ignored; one of the two providers)
OPENAI_API_KEY=sk-...          OPENAI_MODEL=gpt-5.4-mini      # used for this submission
# GEMINI_API_KEY=...           LLM_PROVIDER=gemini            # alternative, see challenge 3

python scripts/smoke_test.py       # 1. tiny generated files: checks the pipeline end to end (~2 min first run)
python scripts/fetch_data.py       # 2. downloads the 25-file dataset into data/corpus/ + manifest.csv
python scripts/ingest_corpus.py    # 3. builds data/index/ (captions are cached, a rebuild makes no API calls)
python -m uvicorn app.main:app --port 8000      # 4. open http://localhost:8000
python -m pytest tests -q          # tests (set LIVE_LLM=1 to include one real LLM call)
"""),
          P("Without an API key the app still retrieves and displays evidence; only the written answer and new "
            "image captions are skipped. Files uploaded in the browser go through the same parser and are "
            "added to the same index immediately.")]

    # 2 ---------------------------------------------------------------
    s += [P("2. Dataset curation", H1),
          P("Our domain is <i>Books &amp; Illustrated Guides</i>. We chose <b>birds</b> because bird guides are "
            "the purest case of knowledge split between prose and pictures: a species account says "
            "\"black wings, scarlet body\" while the plate shows it, and the national bird reports put their "
            "key findings in trend charts and tables. Every source is public domain or publicly released, so the "
            "dataset can be shared and recreated."),
          table([["Type (from brief)", "Count", "Files", "Source / licence"],
                 ["Long PDF (charts, tables, photos)", "2",
                  "U.S. <i>State of the Birds</i> 2009 (36 pages) and 2025 (11 PDF pages, each a two-page spread: "
                  "22 printed pages)", "NABCI / USFWS, U.S. government work"],
                 ["Short PDF (brochures)", "3", "NPS <i>Birds of DC Parks</i> (2 pages); NPS <i>Birds and Observing "
                  "Them</i> (2); USFWS <i>Freeland Boardwalk species guide</i> (21 one-species cards)", "National Park Service, USFWS: public domain"],
                 ["Plain text (.txt)", "2", "Chester A. Reed, <i>Bird Guide: Land Birds East of the Rockies</i> "
                  "and <i>Western Bird Guide</i>", "Project Gutenberg #45630, #45918"],
                 ["Standalone images (.jpg)", "18", "Hand-painted plates from Reed's guide (cardinal, scarlet "
                  "tanager, goldfinch, ...) incl. the labelled <i>Topography of a bird</i> diagram",
                  "Project Gutenberg, public domain in the USA"],
                 ["<b>Total</b>", "<b>25</b>", "4 file types", ""]], [0.22, 0.07, 0.43, 0.28]),
          Spacer(1, 6),
          P("<b>Recreation.</b> <font face='Courier'>scripts/fetch_data.py</font> downloads every file from its "
            "original URL into <font face='Courier'>data/corpus/&lt;type&gt;/</font> and writes "
            "<font face='Courier'>manifest.csv</font> (file, type, URL, licence, bytes). The .txt books are "
            "stripped of the Gutenberg header/footer; the plates are taken from the same Gutenberg book so "
            "pictures and descriptions refer to the same species. Data is not committed (≈ 45 MB), only the "
            "script."),
          P("<b>Indexed result</b> (full build: {INGEST}): "
            "<b>{TEXT}</b> text chunks, <b>{TABLES}</b> tables and <b>{IMAGES}</b> images: {EMBEDDED} pictures embedded "
            "in the PDFs, {VECTOR_FIGS} charts drawn as vector graphics (rendered by us, challenge 6) and the "
            "{PLATES} plates; all {CAPTIONED} images captioned. Every number in this report is written to "
            "<font face='Courier'>reports/facts.json</font> by <font face='Courier'>scripts/measure.py</font>.")]

    # 3 ---------------------------------------------------------------
    s += [P("3. System design", H1),
          boxes_diagram([
              [("Web UI (HTML/CSS/JS)\nupload · filter · 2 columns · export", "#e3efe8")],
              [("FastAPI  app/main.py\n/api/upload /api/query /api/export /images", "#ffffff")],
              [("parsing.py\nPyMuPDF text, images, charts", "#eef2fb"), ("parsing.py\npdfplumber tables", "#eef2fb"),
               ("llm.py\nimage captions (ingest)", "#fbefe6")],
              [("MiniLM 384-d\ntext + tables", "#eef2fb"), ("CLIP ViT-B/32 512-d\nimage pixels", "#fbefe6"),
               ("MiniLM 384-d\nimage captions", "#fbefe6")],
              [("FAISS IndexFlatIP x3 + JSON metadata\n(source, page, modality, image path, caption)", "#ffffff")],
              [("llm.py: gpt-5.4-mini answer\ntext chunks + actual images -> [T#]/[I#] citations", "#e3efe8")],
          ]),
          P("Figure 1. Components and data flow. Blue = text path, orange = visual path.", CAP),
          table([["Component", "What it does"],
                 ["<font face='Courier'>app/parsing.py</font>", "Files to chunks. PyMuPDF gives page text, the "
                  "embedded images (with their on-page rectangle, used to drop backdrops and to grab the caption "
                  "printed under a figure) and the vector-drawn charts (clusters of drawing paths, rendered to PNG "
                  "with their title); pdfplumber gives tables, converted to markdown. Old ligatures (œ, æ) are "
                  "spelled out before embedding."],
                 ["<font face='Courier'>app/index.py</font>", "Three FAISS spaces: text+tables (MiniLM), image "
                  "pixels (CLIP), image captions (MiniLM), same row order for the two image spaces. Caption "
                  "cache so a rebuild never calls the LLM twice for the same image."],
                 ["<font face='Courier'>app/llm.py</font>", "Provider switch (OpenAI or Gemini). Caption prompt at "
                  "ingest; answer prompt numbers evidence [T1].. [I1].. and attaches the images themselves, so "
                  "the model can describe colours and chart trends. Retries with back-off; quota errors are "
                  "reported, not retried."],
                 ["<font face='Courier'>app/session.py</font>", "Q&amp;A log. Attribution = share of <i>cited</i> "
                  "sources that were text vs visual (images, charts, tables); falls back to retrieved sources if "
                  "nothing is cited. Export as JSON or CSV with a summary row."],
                 ["<font face='Courier'>app/main.py</font>", "FastAPI: bulk upload (one bad file does not stop the "
                  "batch, writes are locked), query, session, export, static image serving, UI."],
                 ["<font face='Courier'>app/static/</font>", "Single page, no framework: two columns, clickable "
                  "citation chips that scroll to the evidence card, image viewer dialog, drag-and-drop upload."]],
                [0.2, 0.8]),
          P("Query flow", H2),
          P("The question is embedded twice: with MiniLM (for text, tables and captions) and with CLIP's text "
            "encoder (for pixels). The top 5 text/table chunks and the top 4 images are retrieved, each "
            "modality ranked on its own scale (challenge 4). The modality filter changes what is searched: "
            "<i>All</i> = text + tables + images; <i>Text only</i> = prose chunks; <i>Images &amp; charts only</i> "
            "= images plus tables (tables are visual layout structures). The LLM receives the numbered "
            "evidence and the images, and must cite every fact; the UI turns the citations into chips and "
            "marks the cited cards. Measured latency (section 6): retrieval about 0.1 s, full answer 2–4 s.")]

    # 4 ---------------------------------------------------------------
    s += [P("4. Justification of chunking, embeddings and index", H1),
          table([["", "Text (prose)", "Tables", "Images (photos, plates, charts, maps)"],
                 ["Unit", "Paragraphs packed into chunks; field guides first split into one section per "
                  "species, chunks prefixed with the species name", "One table = one chunk", "One image or chart = one chunk"],
                 ["Size", "800 characters (~130–170 words)", "Whole table, markdown", "≤ 1024 px long side"],
                 ["Overlap", "150 characters, snapped to word boundaries", "None (never split)", "n/a"],
                 ["Embedding", "all-MiniLM-L6-v2, 384-d", "all-MiniLM-L6-v2, 384-d",
                  "CLIP ViT-B/32 (pixels, 512-d) + MiniLM of an LLM caption (384-d)"],
                 ["Linked back to", "file + page", "file + page", "file + page + saved image file (served to UI)"]],
                [0.13, 0.29, 0.22, 0.36]),
          Spacer(1, 6),
          P("Chunk size and overlap", H2),
          *bullets([
              "<b>800 characters</b> is about one species account in Reed's guides (name, size, colours, nest, "
              "range) or one paragraph of a report. Much smaller chunks would split a species' description "
              "from its name, so \"what does X look like\" would find the name but not the colours; much "
              "larger chunks would mix several species and dilute the embedding. MiniLM was trained on short passages and "
              "truncates at 256 word pieces (~1000 characters), so 800 also stays inside its window.",
              "<b>150-character overlap</b> (~19%) carries the last sentence or two into the next chunk, so a "
              "fact that crosses a border (common in the PDFs, where page text is a stream of columns) is still "
              "found. The overlap starts on a word, never mid-word.",
              "Paragraph-first packing keeps natural boundaries; only a paragraph longer than 800 characters is "
              "cut with a sliding window.",
              "<b>Species-aware sections for the field guides.</b> Reed's books are one species account after "
              "another, each opening with an all-caps name and a numbered Latin name (\"SAY PHŒBE. / 457. "
              "Sayornis sayus. 8 inches.\"). The .txt parser detects these headings ({SPECIES} accounts in the "
              "two books), chunks each account on its own so no chunk ever crosses into the next bird, and "
              "starts every continuation chunk with the species name in brackets (\"[Say Phœbe] Nest.—...\"). "
              "The name makes the chunk findable by species and tells the LLM whose facts these are "
              "(challenge 7). Texts without such headings fall back to plain paragraph packing.",
              "<b>Spelling normalised.</b> The guides write \"Phœbe\" and \"Sayornis phœbe\"; MiniLM splits "
              "\"œ\" into different word pieces than \"oe\", so a question about the phoebe scored {LIG_BEFORE} against "
              "the Phoebe account ({LIG_AFTER} after spelling it out). All text, table cells and captions get œ→oe, "
              "æ→ae before chunking (challenge 8)."]),
          P("Tables", H2),
          P("A table only means something with its header row: splitting it separates numbers from what they "
            "measure. Tables are therefore kept whole, as markdown (rows stay readable for both the embedding "
            "model and the LLM), and shown as real HTML tables in the UI. The tables in our corpus are small "
            "(species lists, percentage changes), so none exceeds the window. Only real grids are kept "
            "(challenge 1)."),
          P("Images: why CLIP <i>and</i> a caption", H2),
          *bullets([
              "<b>CLIP</b> maps images and sentences into one space, so a typed question can find a painted plate "
              "directly by what it looks like (\"red bird with black wings\"), with no OCR or caption needed. "
              "That is exactly the illustrated-guide use case.",
              "But CLIP cannot read: chart axes, map legends and species names on a plate are invisible to it. So "
              "at ingest a vision-LLM writes a 2–3 sentence caption (species, colours, field marks; for charts "
              "the variable and the trend). To it we append the text printed just under the figure in the PDF "
              "(for a rendered chart: its title, axis and legend labels) and, for the standalone plates, the "
              "file name, which names the species. The caption is embedded with MiniLM. Because of the file "
              "name, a question naming the species finds its plate even if the LLM caption missed the species.",
              "<b>Image score = CLIP(question, pixels) + MiniLM(question, caption).</b> Candidates come from both "
              "spaces (top 4k each), then every candidate gets both scores; the UI shows the two parts.",
              "Why not CLIP for text too: CLIP's text encoder reads only 77 tokens and is weak on prose; MiniLM "
              "is trained for semantic search and is fast on CPU."]),
          P("Vector database parameters", H2),
          *bullets([
              "<b>FAISS IndexFlatIP</b> on L2-normalised vectors = exact cosine similarity. With ~1,500 vectors an "
              "exact scan takes under 5 ms, so an approximate index (IVF/HNSW) would only lose recall. At "
              "millions of vectors we would move to HNSW (M=32, efSearch≈64); see the Task B report.",
              "Three separate indexes because the spaces have different dimensions and meanings. Metadata "
              "(source, page, modality, content, image path, caption) sits in a JSON file next to each index, "
              "keyed by row number; the image row links back to the raw image file the UI displays.",
              "With a filter (e.g. tables only) the exact index is scanned fully before filtering, so rare "
              "modalities are never crowded out by top-k prose hits.",
              "We chose FAISS over ChromaDB/Qdrant because our development laptops include a Windows-on-ARM "
              "machine where FAISS has a native wheel and the others' native parts do not; the brief allows "
              "any of the three.",
              "k = 5 text + 4 images: enough evidence to answer, small enough that the LLM prompt (with images) "
              "stays fast and cheap."]),
          P("Why this suits illustrated guides", H2),
          P("In a field guide the picture is evidence, not decoration: identification questions are answered by "
            "plumage, and report questions by trend charts. A text-only RAG over OCR would lose both. Indexing the "
            "pixels (CLIP) keeps visual similarity, the caption makes the image findable by name and by chart "
            "content, and sending the actual image to a vision-LLM at answer time lets the answer describe what "
            "the plate shows, with a citation the user can click and view.")]

    # 5 ---------------------------------------------------------------
    s += [P("5. Challenges and how we solved them", H1),
          table([["Challenge", "What happened", "Fix", "Result"],
                 ["1. Fake tables", "pdfplumber turns multi-column text boxes and page furniture of the "
                  "designed reports into \"tables\": paragraphs in one cell, page numbers in another, empty grids.",
                  "Keep a table only if it has a header and ≥ 2 data rows, ≥ 2 columns, ≥ 50% of cells filled, average "
                  "cell ≤ 60 chars and no cell > 200 chars (a real table holds values, not paragraphs). The 3-row "
                  "minimum came from a grader's check: a chart title and subtitle (\"CBC Population / Trends for "
                  "Common Eider\") had passed as a 2x2 table.",
                  "pdfplumber returns {RAW_TABLES} grids ({CAND_TABLES} with ≥ 2 non-empty rows) → {TABLES} real tables, the listed-"
                  "species table of the 2009 report (pp. 28 and 29); prose stays in the text chunks."],
                 ["2. Background and decorative images", "The reports use colour fills, divider strips, icons and "
                  "backdrops; they flooded image results. But a blanket \"drop full-page images\" rule also threw "
                  "away real content: the DC parks brochure is flattened to one picture per page, and the 2009 "
                  "report has full-bleed photos (a scarlet tanager on p.2).",
                  "Drop images < 100 px, aspect ratio > 6:1, near-uniform (grey-level std-dev < 8), or covering "
                  "> 85% of the page <i>under other images</i>; a page's only image is kept. Downscale to ≤ 1024 px.",
                  "Figures, photos, charts and maps remain ({IMAGES} images); the DC brochure now gives "
                  "{DC_IMAGES} images instead of 0."],
                 ["3. LLM quota", "We started with Gemini. Its free tier allows 20 requests per day per model, "
                  "too few to caption {IMAGES} images, let alone answer questions.",
                  "Provider switch in <font face='Courier'>llm.py</font>: OpenAI gpt-5.4-mini (vision) by default, "
                  "Gemini still selectable. Captions cached on disk; 8 parallel calls; quota errors stop "
                  "captioning cleanly and keep the nearby-text caption; <font face='Courier'>--recaption</font> "
                  "fills gaps later.",
                  "All images captioned once; index rebuilds make no API calls."],
                 ["4. Two score scales", "MiniLM cosine scores for text are typically 0.4–0.7, CLIP "
                  "text-to-image scores 0.2–0.35. Merging them into one ranked list buried every image.",
                  "Rank each modality separately (top-5 text, top-4 images) and show both lists; for images add "
                  "the caption score so the ranking within images uses both signals.",
                  "Every answer under <i>All</i> gets both kinds of evidence."],
                 ["5. Chunk borders", "Overlap cut mid-word (\"ings\" from \"wings\"), hurting readability and "
                  "keyword match.", "Snap chunk ends and overlap starts to word boundaries.",
                  "Covered by tests."],
                 ["6. Charts that are not images", "The reports' trend charts are vector drawings, not embedded "
                  "pictures, so PyMuPDF's image list never contained them: at first <i>no chart was indexed</i>, and "
                  "\"grassland trend chart\" returned a meadow photo. Even rendered, a chart's numbers are pixels to "
                  "CLIP.",
                  "Find charts as clusters of drawing paths (≥ 120×80 pt, ≥ 20 strokes, ≤ 60 words, aspect ≤ 3.5, "
                  "not under an embedded photo), render them at 150 dpi with the title above, keep their labels as "
                  "nearby text; the LLM caption states variable and trend; the answer model receives the image.",
                  "{VECTOR_FIGS} charts indexed (population indicators, grassland, aridland, marsh, arctic, geese, "
                  "conservation-concern bars, the 2025 concern donut); the chart questions in section 6 find them."],
                 ["7. Chunks that span species", "Reed's books run species accounts together, so an 800-char "
                  "chunk could begin with the end of one bird and continue with the next. Asked what the phoebe "
                  "eats, the LLM cited a chunk whose first sentence (\"grasshoppers, mice and an occasional small "
                  "bird\") belongs to a bird of prey. Also, the downloaded .txt files had doubled line endings "
                  "(\\r\\r\\n), so every wrapped line looked like its own paragraph.",
                  "Two stricter prompt rules did not stop it, so we fixed the data: normalise line endings, split "
                  "the guides at species headings, prefix every chunk with its species name (section 4).",
                  "{CH7_RESULT}"],
                 ["8. Old spelling", "Asked where the phoebe nests and what it eats, retrieval returned Say's "
                  "Phoebe, a magpie and two warblers but never the eastern guide's Phoebe account, which says it "
                  "watches for passing insects. The answer said the food was not stated.",
                  "The account is spelled \"PHŒBE\" / \"Sayornis phœbe\"; the embedder tokenises œ differently "
                  "from oe (score {LIG_BEFORE}, {LIG_AFTER} after). Spell ligatures out at parse time.",
                  "{CH8_RESULT} Side effect: {SPECIES_GAIN} accounts whose Latin name has æ (<i>Chætura</i> swifts, "
                  "<i>Bæolophus</i> titmice) were not detected as headings before and had been merged into the previous "
                  "bird's chunks; they now get their own sections."]],
                [0.15, 0.3, 0.33, 0.22])]

    # 6 ---------------------------------------------------------------
    s += [P("6. Testing and results", H1),
          P("<b>Automated tests</b> (<font face='Courier'>tests/test_app.py</font>, pytest): {PYTEST}. They cover "
            "chunk size/overlap/word boundaries, the table and image filters, parsing of each file type, "
            "citation parsing and evidence labelling, attribution maths, JSON/CSV export, every API endpoint, "
            "the modality filter, retrieval of the right file for known questions, bulk upload into a scratch "
            "index, bad requests, and (with LIVE_LLM=1) a real answer citing both text and an image."),
          P("<b>Retrieval check.</b> {EVAL_INTRO}"),
          "EVAL_TABLE",
          P("<b>Latency</b> on the laptop CPU: retrieval {LAT_RET}; answer with images {LAT_TOT} end to end. "
            "<b>Ingest</b> of the full corpus: {INGEST} (most of it pdfplumber on the 2025 report)."),
          P("<b>Exported session</b> (reports/sample_exports/): {EXPORT_SUMMARY}")]

    # 7 ---------------------------------------------------------------
    s += [P("7. Full-flow screenshots", H1)]
    shots = [("01_home.png", "Start page: index statistics (text chunks, tables, images, captioned) and the model."),
             ("02_bulk_upload.png", "Bulk upload of three file types at once (PDF brochure, .txt book, .jpg plate) "
              "that were not yet in the index, with per-file counts of what was added; the statistics at the "
              "top grow from Figure 2 to the full corpus. (The screenshots run on a scratch copy of the index "
              "built without these three files, <font face='Courier'>scripts/screenshots.py</font>.)"),
             ("03_all_modalities.png", "<i>All modalities</i>: the answer (left) cites text [T#] and the painted "
              "plate [I#]; evidence (right) shows excerpts, thumbnails, similarity scores and the text vs visual "
              "attribution bar."),
             ("04_text_only.png", "<i>Text only</i> filter: only prose chunks are retrieved and cited (100% text). The eastern "
              "guide's Phoebe account, missed before the spelling fix (challenge 8), is retrieved and the answer "
              "now gives the food (insects) as well as the nest."),
             ("05_images_charts_only.png", "<i>Images &amp; charts only</i>: the listed-species table (rendered as HTML) and the "
              "rendered vector charts (Grassland Bird Indicator, Bird Population Indicators, ...) with CLIP + "
              "caption scores; the answer reads the trend off the charts (challenge 6)."),
             ("06_image_viewer.png", "Clicking a thumbnail opens the full image (here a rendered chart) with its "
              "caption."),
             ("07_citation_click.png", "Clicking a citation chip in the answer scrolls to and highlights the cited "
              "evidence."),
             ("08_export_buttons.png", "Session bar: number of questions and average text/visual share, with "
              "JSON and CSV export."),
             ("09_export_files.png", "Content of the exported JSON summary/sources and CSV.")]
    for i, (f, cap) in enumerate(shots, 2):
        if (SHOTS / f).exists():
            s.append(figure(SHOTS / f, f"Figure {i}. {cap}", max_h=12.5 * cm))

    s += [P("8. Limitations and next steps", H1),
          *bullets(["Scanned pages without a text layer are not OCR'd; page-level visual retrieval (Task B, "
                    "ColPali) removes this gap.",
                    "Vector charts are found by a heuristic (size, stroke count, word count); charts smaller than "
                    "120×80 pt (the 2025 report's header donuts) and charts merged with a map into one large "
                    "drawing are missed. Page-level retrieval (Task B) removes this heuristic too.",
                    "The retrieval check has {EVAL_N} questions; it shows the pipeline works on the cases we "
                    "fixed, not a benchmark score.",
                    "Numeric questions over tables rely on the LLM reading markdown; Task B proposes a SQL "
                    "sub-pipeline for exact aggregation.",
                    "Images are served from local disk as PNG; Task B moves them to object storage with "
                    "WebP thumbnails.",
                    "Species sections are detected only for Reed-style headings; other guide layouts fall back to "
                    "paragraph packing and would need their own heading pattern.",
                    "The index is append-only (re-uploading a file is skipped by id; deleting a file needs a "
                    "rebuild)."])]
    return s


# =================================================================== TASK B

def task_b():
    s = cover("Task B: Enhancement Plan", "Scaling the multimodal RAG system: late-interaction page retrieval, "
              "exact table reasoning, and image storage and bandwidth")
    s += [PageBreak(), P("0. Starting point and what breaks at scale", H1),
          P("Today (Task A) a PDF is taken apart into text chunks, pdfplumber tables and embedded images; text and "
            "captions are embedded with MiniLM, pixels with CLIP, all in exact FAISS indexes, and images are "
            "saved as PNG/JPG on the API server's disk. That works for 25 files. Three things break as the "
            "collection grows to thousands of guides and reports:"),
          *bullets(["<b>Parsing is the weakest link.</b> Designed reports put text in columns, sidebars and "
                    "images; scanned guides have no text layer; charts carry their meaning in pixels. Every "
                    "fix (table filter, background filter, chart detection, captions) is a heuristic that has to be "
                    "re-tuned.",
                    "<b>Numbers are approximate.</b> A question like \"average decline across all grassland "
                    "species\" needs arithmetic over table rows; an LLM reading markdown makes mistakes.",
                    "<b>Images are heavy.</b> Full-size PNGs live next to the API process, every result page "
                    "downloads them, and the vector index stores local file paths that do not survive a move to "
                    "multiple servers."]),
          P("Each section below gives the design, how it plugs into the current code, costs, and how we would "
            "measure that it helped.")]

    # 1 ColPali
    s += [P("1. Late-interaction visual retrieval with ColPali / ColQwen", H1),
          P("How it works", H2),
          P("ColPali (Faysse et al., 2024) treats every PDF <b>page as an image</b>. A vision-language model "
            "(PaliGemma-3B for ColPali; Qwen2-VL for ColQwen2) encodes the page screenshot into a grid of patch "
            "embeddings, about 1,030 vectors of 128 dimensions per page, each describing a small region in "
            "context (a title, a table cell, part of a chart). The query is encoded into one 128-d vector per "
            "token. Relevance uses ColBERT-style <b>late interaction (MaxSim)</b>: for each query token take its "
            "best-matching page patch, then sum over tokens:"),
          code("score(q, page) = sum over query tokens i of  max over page patches j of  <q_i , p_j>"),
          P("Because matching happens token-to-patch, a query word like \"grassland\" can match the word printed "
            "in a chart legend, and \"declining trend\" can match the shape of the line, without any OCR, layout "
            "detection, table extraction or captioning. On the ViDoRe benchmark of visually rich documents this "
            "beat text pipelines built on OCR + captioning, while indexing pages several times faster."),
          P("Why it removes our parsing pipeline", H2),
          table([["Current step for a PDF", "With page-level ColPali"],
                 ["PyMuPDF text + pdfplumber tables + fake-table filter + vector-chart detection", "Not needed: tables "
                  "and charts are read in place "
                  "from the page image"],
                 ["Embedded image extraction, background/decoration filters", "Not needed: the page is the unit; "
                  "decoration simply does not match queries"],
                 ["LLM caption per image (API cost, quota)", "Not needed for retrieval; the answer VLM sees the "
                  "page"],
                 ["Text layer required (scanned guides fail)", "Works on scans and image-only PDFs"],
                 ["Chart meaning lost in pixels", "Chart labels and shapes are matched by patches"]], [0.5, 0.5]),
          P("Design for our system", H2),
          *bullets([
              "<b>Ingest:</b> render each PDF page at ~150 dpi (PyMuPDF), encode with ColQwen2 (or ColPali v1.3) "
              "on a GPU worker; keep .txt files and standalone plates on the current MiniLM/CLIP path (they have "
              "no layout to lose).",
              "<b>Store:</b> a multi-vector store: Qdrant multivector (MaxSim comparator) or Vespa; for small "
              "deployments the <i>byaldi</i> library. Metadata per page: file, page number, page-image object "
              "key (section 3).",
              "<b>Two-stage retrieval</b> to keep it fast: stage 1 uses one mean-pooled vector per page (or "
              "binarised patch vectors) in HNSW for the top ~100 pages; stage 2 re-scores those with full MaxSim "
              "and keeps the top 3–5 pages.",
              "<b>Answer:</b> send the retrieved page images (and text chunks from .txt hits) to the vision-LLM, "
              "as VisRAG does, citing pages as [P#]. The UI shows the page thumbnail with the patch similarity "
              "map as a heat-map overlay, which explains <i>why</i> the page matched.",
              "<b>Hybrid fusion:</b> combine the page list with the current MiniLM list by reciprocal rank fusion "
              "(score = Σ 1/(60 + rank)), which avoids the score-scale problem we hit in Task A."]),
          P("Cost and storage", H2),
          P("Multi-vector indexes are large: 1,030 × 128 floats per page. In float16 that is ≈ 260 KB per page; "
            "for 100,000 pages ≈ 26 GB. Mitigations from the ColPali line of work: <b>binarisation</b> (1 bit "
            "per dimension, 32x smaller, small recall loss when re-scored), <b>token pooling</b> (cluster similar "
            "patches, ~3x fewer vectors), and the two-stage search above. Encoding needs a GPU (the paper reports about 0.4 s "
            "per page on one GPU vs about 7 s for an OCR + layout pipeline); queries are "
            "encoded in milliseconds, so query-time CPU serving stays possible."),
          P("How we would evaluate", H2),
          P("Build 60–100 questions over our PDFs with the gold page marked (identification, chart, table and "
            "map questions), and compare current pipeline vs ColQwen2 vs hybrid on nDCG@5 and Recall@5 for "
            "pages, plus answer accuracy judged against the gold page, and ingest time per page.")]

    # 2 Tables
    s += [P("2. Complex table reasoning: tables to SQLite / Pandas", H1),
          P("Retrieval finds the right table; arithmetic should not be left to the LLM. We propose a sub-pipeline "
            "that stores every table as a typed SQL table and lets the LLM write a query instead of doing the "
            "maths."),
          boxes_diagram([
              [("Table extraction\npdfplumber / ColPali page", "#eef2fb"),
               ("Chart -> table\nVLM (DePlot-style)", "#fbefe6")],
              [("Normalise\nheaders, units, %, numbers", "#ffffff")],
              [("SQLite table per source table\n+ catalog row (schema, caption, file, page)", "#e3efe8")],
              [("Router\nnumeric/aggregate question?", "#ffffff")],
              [("Text-to-SQL over the retrieved\ntables' schemas", "#eef2fb"),
               ("Normal RAG answer", "#ffffff")],
              [("Execute read-only, timeout\nresult + SQL as evidence [S#]", "#e3efe8")]]),
          P("Figure 1. Table sub-pipeline.", CAP),
          P("Ingest", H2),
          *bullets([
              "<b>Extract:</b> keep the pdfplumber path and its real-table filter; for designed pages and scans use "
              "the VLM on the page image to output the table as JSON (header row + rows). Charts with data labels "
              "are converted to tables the same way (chart-to-table, as in DePlot/ChartQA-style pipelines) and "
              "flagged <i>derived from chart</i>.",
              "<b>Normalise:</b> detect multi-row headers and merge them; strip footnote marks; parse numbers "
              "(\"-29%\", \"1,234\", \"n/a\"), keep units in the column name (<font face='Courier'>change_pct"
              "</font>); infer column types; reject tables where most cells fail to parse.",
              "<b>Store:</b> one SQLite table per source table (<font face='Courier'>t_&lt;id&gt;</font>) via "
              "<font face='Courier'>pandas.DataFrame.to_sql</font>, plus a <font face='Courier'>catalog</font> "
              "table: table_id, source file, page, caption, column names and types, and 3 sample rows. The "
              "catalog text is what gets embedded in the vector index (instead of the raw markdown), so "
              "retrieval returns table <i>ids</i>."]),
          P("Query time", H2),
          *bullets([
              "<b>Route:</b> a cheap classifier (keywords such as how many / average / total / compare / rank / "
              "percent, or one small LLM call) decides whether the question needs computation.",
              "<b>Generate SQL</b> with the schemas and sample rows of only the top-3 retrieved tables in the "
              "prompt (small prompt, fewer hallucinated columns). Example over the endangered-species table "
              "of the 2009 <i>State of the Birds</i> report (taxon, status, habitat, trend, current population). "
              "pdfplumber returns it as two tables, p. 28 and p. 29, with the same header row; the normaliser "
              "appends continuation pages into one SQL table. Today the LLM has to count it by reading markdown:"]),
          code("""
-- "How many listed species are decreasing in each habitat, and how many birds are left?"
SELECT habitat, COUNT(*) AS decreasing_species, SUM(current_population) AS birds_left
FROM t_sotb2009_listed_species        -- pp. 28 + 29, merged at ingest
WHERE trend LIKE '%decreas%'
GROUP BY habitat ORDER BY decreasing_species DESC;"""),
          *bullets([
              "<b>Execute safely:</b> SQLite opened read-only (<font face='Courier'>mode=ro</font>), only SELECT "
              "allowed (parsed with sqlglot), 2 s timeout, row limit. On an error, the error message goes back "
              "to the LLM once for a corrected query (self-repair); on a second failure fall back to the normal "
              "RAG answer and say so.",
              "<b>Answer:</b> the result rows, the SQL and the source table are added as evidence [S1]; the "
              "answer cites [S1] for numbers and [T#]/[I#] for context. The UI shows the SQL and the source "
              "table side by side, so the number is auditable. Attribution counts [S#] as visual (table) "
              "evidence.",
              "<b>Pandas</b> is the alternative executor for operations awkward in SQL (pivot, percent change "
              "between two years, joins across reports on species name): the LLM writes a short expression "
              "that runs in a restricted namespace with only the DataFrames."]),
          P("Evaluation", H2),
          P("A set of 40 numeric questions over our tables with hand-computed answers; metric = exact match "
            "(±0.5 for percentages). Compare LLM-over-markdown (today) vs SQL sub-pipeline; also log SQL "
            "execution failures and self-repair success.")]

    # 3 Storage
    s += [P("3. Storage and bandwidth optimisation", H1),
          P("Measured on our corpus", H2),
          P("{STORAGE_INTRO}"),
          "STORAGE_TABLE",
          P("Design", H2),
          *bullets([
              "<b>Content-addressed objects.</b> At ingest compute SHA-256 of the image bytes; the object key is "
              "the hash. Identical images (logos, the same plate in two guides) are stored once, and keys never "
              "change, which makes caching trivial.",
              "<b>Three renditions, made once at ingest:</b> <font face='Courier'>thumb/&lt;hash&gt;.webp</font> "
              "(256 px, quality 70, for result cards), <font face='Courier'>view/&lt;hash&gt;.webp</font> (≤ 1600 px, "
              "quality 82, for the viewer and the vision-LLM at ≤ 768 px), and <font face='Courier'>orig/</font> "
              "(the original, lossless, cold storage, used only for re-processing). For PDF pages the same applies "
              "to page renders (section 1). AVIF is ~20% smaller again where browser support allows.",
              "<b>Decoupled object storage:</b> MinIO on-premise (S3-compatible API) or Amazon S3; one bucket, "
              "prefixes per rendition; lifecycle rule moves <font face='Courier'>orig/</font> to infrequent-access "
              "storage after 30 days. The API servers become stateless.",
              "<b>Vector metadata links to objects, not paths.</b> Each FAISS/Qdrant row stores "
              "<font face='Courier'>{image_sha256, thumb_key, view_key, orig_key, width, height, bytes, mime, "
              "source, page}</font>. The query API returns short-lived <b>presigned URLs</b> (15 min) or CDN URLs "
              "for the thumbnails; the browser fetches images directly from storage/CDN, not through FastAPI.",
              "<b>Caching:</b> because keys are content hashes, responses carry "
              "<font face='Courier'>Cache-Control: public, max-age=31536000, immutable</font>; a CDN (CloudFront, "
              "or nginx in front of MinIO) caches thumbnails at the edge; the browser never re-downloads a "
              "thumbnail it has seen. The API server keeps a small LRU disk cache of <i>view</i> renditions for "
              "the images it sends to the LLM, so popular plates are not fetched from S3 on every answer.",
              "<b>Lazy loading:</b> the UI already uses <font face='Courier'>loading=\"lazy\"</font>; the full "
              "<i>view</i> image is requested only when the viewer opens.",
              "<b>Consistency:</b> write objects first, then the vector row (a row never points to a missing "
              "object); a nightly job deletes objects with no referencing row (orphan GC) and re-checks hashes.",
              "<b>LLM bandwidth:</b> images sent to the model are the ≤ 768 px rendition, which keeps vision "
              "tokens and upload time per answer low with no visible quality loss for plates and charts."]),
          P("Expected effect", H2),
          P("{STORAGE_EFFECT}")]

    s += [P("4. Roadmap", H1),
          table([["Step", "Change", "Effort", "Benefit"],
                 ["1", "WebP thumbnails + content hashes + Cache-Control (still local disk)", "1 day",
                  "Most of the bandwidth saving immediately"],
                 ["2", "MinIO/S3 + presigned URLs, metadata keys in the index", "2–3 days",
                  "Stateless API servers, horizontal scaling"],
                 ["3", "SQLite table sub-pipeline with router and read-only executor", "3–4 days",
                  "Exact numeric answers, auditable SQL"],
                 ["4", "ColQwen2 page index for PDFs + RRF fusion + page heat-maps", "1 week (GPU)",
                  "No OCR/layout heuristics; scans and charts retrievable"],
                 ["5", "Move FAISS to Qdrant (HNSW, multivector, payload filters) when > 1M vectors", "2 days",
                  "Filtered ANN search at scale"]], [0.07, 0.5, 0.15, 0.28])]
    return s


# =================================================================== LITERATURE SURVEY

PAPERS = [
    dict(key="Radford2021", short="CLIP", by="Ravi Raj Ladha", area="Vision-language embeddings",
         ref="A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, "
             "J. Clark, G. Krueger, I. Sutskever. <i>Learning Transferable Visual Models From Natural Language "
             "Supervision.</i> ICML 2021. arXiv:2103.00020.",
         problem="Vision models were trained on fixed label sets (e.g. 1,000 ImageNet classes) and needed new "
                 "labelled data for every new task.",
         method="Contrastive pre-training of an image encoder (ResNet or ViT) and a text Transformer on about 400 "
                "million image–caption pairs collected from the web. In a batch of N pairs, the N matching "
                "image–text pairs are pulled together and the N²–N wrong pairs pushed apart (symmetric "
                "cross-entropy over cosine similarities with a learned temperature). The result is one shared "
                "embedding space for images and text.",
         results="Zero-shot classification by embedding prompts like \"a photo of a {label}\": matches the "
                 "accuracy of a supervised ResNet-50 on ImageNet without using any of its training labels, and "
                 "transfers to 30+ datasets; much more robust to distribution shift (sketches, renditions) than "
                 "ImageNet-trained models.",
         limits="Weak at counting, fine-grained classes and reading text in images; the text encoder is limited "
                "to 77 tokens; web data carries social biases.",
         use="Our image space is CLIP ViT-B/32: a typed question retrieves painted plates directly. Its known "
             "weaknesses (no reading of chart labels, 77-token text side) are why we add LLM captions and "
             "use MiniLM for prose."),
    dict(key="Zhai2023", short="SigLIP", by="Rajendra Prasad J", area="Vision-language embeddings",
         ref="X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. <i>Sigmoid Loss for Language Image Pre-Training.</i> "
             "ICCV 2023. arXiv:2303.15343.",
         problem="CLIP's softmax contrastive loss normalises over the whole batch, which needs very large, "
                 "all-gathered batches and is costly and unstable to scale.",
         method="Replace the softmax with a pairwise <b>sigmoid</b> loss: every image–text pair in the batch is "
                "an independent binary classification (match / no match), with a learned temperature and bias. "
                "No global normalisation is needed, so the loss can be computed in chunks across devices.",
         results="Better zero-shot accuracy than CLIP-style training at small and medium batch sizes; the gains "
                 "saturate around a batch size of 32k, showing huge batches are unnecessary. Combined with a "
                 "frozen pre-trained image tower (SigLiT) it reaches strong ImageNet zero-shot accuracy with a "
                 "few TPU-days of training.",
         limits="Same reading/compositional limits as CLIP; benefits are mostly in training efficiency and "
                "quality at a given budget.",
         use="SigLIP is a drop-in alternative to CLIP for our image space (better quality for the same size) and "
             "is the vision encoder inside PaliGemma, which ColPali builds on (Task B)."),
    dict(key="Lewis2020", short="RAG", by="Ravi Raj Ladha", area="Retrieval-augmented generation",
         ref="P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, "
             "T. Rocktäschel, S. Riedel, D. Kiela. <i>Retrieval-Augmented Generation for Knowledge-Intensive NLP "
             "Tasks.</i> NeurIPS 2020. arXiv:2005.11401.",
         problem="Knowledge stored only in model parameters is hard to update, cannot be inspected, and leads to "
                 "hallucinations on knowledge-intensive tasks.",
         method="Combine a parametric generator (BART) with non-parametric memory: a dense vector index of "
                "Wikipedia passages searched with DPR (bi-encoder, maximum inner product search with FAISS). "
                "Retrieved passages are treated as a latent variable and marginalised, either once per "
                "output (RAG-Sequence) or per token (RAG-Token). Retriever query encoder and generator are "
                "fine-tuned end to end.",
         results="State of the art at the time on open-domain QA (Natural Questions, WebQuestions, CuratedTrec); "
                 "more specific and factual generations than BART alone; the knowledge can be updated by "
                 "swapping the index without retraining.",
         limits="Text only; retrieval quality bounds answer quality; marginalising over many passages is costly.",
         use="The blueprint of our system: dense retrieval with FAISS inner-product search, then a generator "
             "conditioned on the retrieved evidence. We use a frozen LLM with citations instead of fine-tuning."),
    dict(key="Chen2022", short="MuRAG", by="Vijayendra Chaudhary", area="Multimodal RAG",
         ref="W. Chen, H. Hu, X. Chen, P. Verga, W. W. Cohen. <i>MuRAG: Multimodal Retrieval-Augmented Generator "
             "for Open Question Answering over Images and Text.</i> EMNLP 2022. arXiv:2210.02928.",
         problem="RAG models retrieve only text, but many questions need visual knowledge (\"what colour is the "
                 "roof of ...\").",
         method="A single backbone (ViT + T5) encodes both images and text into one memory; questions retrieve "
                "the top-k image–text items by maximum inner product, which are then fed to the encoder–decoder "
                "to generate the answer. Pre-trained on image–text and text-only corpora with a joint "
                "contrastive + generative loss, then fine-tuned in two stages (in-batch memory, then a large "
                "global memory).",
         results="On WebQA and MultimodalQA it beats strong baselines by roughly 10–20% absolute accuracy in "
                 "both the distractor and full-wiki settings.",
         limits="Needs end-to-end training of a custom model; images are retrieved as whole items, without "
                "document layout.",
         use="Confirms the core idea of our app: images belong in the retrieval memory next to text, and the "
             "generator must see them. We get a similar effect without training by combining CLIP retrieval "
             "with a vision-LLM."),
    dict(key="Yu2024", short="VisRAG", by="Ravi Raj Ladha", area="Multimodal RAG",
         ref="S. Yu, C. Tang, B. Xu, J. Cui, J. Ran, Y. Yan, Z. Liu, S. Wang, X. Han, Z. Liu, M. Sun. "
             "<i>VisRAG: Vision-based Retrieval-augmented Generation on Multi-modality Documents.</i> "
             "arXiv:2410.10594, 2024 (ICLR 2025).",
         problem="Text-based RAG first parses documents into text, losing layout, figures and charts; parsing "
                 "errors propagate into retrieval and generation.",
         method="Skip parsing: embed each document page <b>as an image</b> with a VLM-based retriever (built on "
                "MiniCPM-V, trained with a contrastive loss), retrieve pages, and give the page images directly "
                "to a VLM generator. Studies several ways to feed multiple pages (concatenation, weighted "
                "selection, multi-image VLMs).",
         results="Reports a 20–40% end-to-end improvement over traditional text-based RAG on "
                 "multi-modality document QA benchmarks, with better data efficiency in training the retriever.",
         limits="Requires capable VLMs and GPU encoding; page images cost many vision tokens at generation.",
         use="Supports our choice to send the actual images to the answering model and is the basis of the "
             "page-level design in our Task B plan."),
    dict(key="Faysse2024", short="ColPali", by="Ravi Raj Ladha", area="Visual document retrieval",
         ref="M. Faysse, H. Sibille, T. Wu, B. Omrani, G. Viaud, C. Hudelot, P. Colombo. <i>ColPali: Efficient "
             "Document Retrieval with Vision Language Models.</i> arXiv:2407.01449, 2024 (ICLR 2025).",
         problem="Document retrieval pipelines (OCR, layout detection, table extraction, captioning, chunking) "
                 "are slow and lose visual information.",
         method="Introduces the ViDoRe benchmark of visually rich page retrieval, and ColPali: PaliGemma-3B "
                "produces ~1,030 contextualised 128-d embeddings per page image (one per patch); queries are "
                "scored with ColBERT late interaction (sum over query tokens of the maximum similarity to any "
                "page patch).",
         results="Outperforms OCR/captioning + text-embedding pipelines on ViDoRe, especially on figures, tables "
                 "and infographics, while indexing pages much faster (no OCR); query latency stays low. "
                 "Similarity maps show which patches matched each query token.",
         limits="Multi-vector storage is large (mitigated by pooling/binarisation); page encoding needs a GPU.",
         use="Central to our Task B proposal for replacing our PyMuPDF/pdfplumber heuristics on dense PDFs."),
    dict(key="Huang2022", short="LayoutLMv3", by="Rajendra Prasad J", area="Layout-aware document understanding",
         ref="Y. Huang, T. Lv, L. Cui, Y. Lu, F. Wei. <i>LayoutLMv3: Pre-training for Document AI with Unified "
             "Text and Image Masking.</i> ACM Multimedia 2022. arXiv:2204.08387.",
         problem="Earlier document models used different pre-training objectives for text and image (or a CNN "
                 "image backbone), making cross-modal alignment hard.",
         method="A single multimodal Transformer over OCR words (with 2-D position/layout embeddings) and linear "
                "image patches (no CNN). Pre-trained with three objectives: masked language modelling, masked "
                "image modelling, and word–patch alignment (predict whether the image patch of a word is "
                "masked).",
         results="State of the art at publication on text-centric tasks (form understanding on FUNSD, receipts "
                 "on CORD, document VQA on DocVQA) and image-centric ones (document classification on "
                 "RVL-CDIP, layout analysis on PubLayNet).",
         limits="Depends on an external OCR engine; input length is limited to one page of tokens.",
         use="Shows the value of layout: our PyMuPDF text loses column structure. A LayoutLMv3-style parser is "
             "the alternative to page-image retrieval for structured fields."),
    dict(key="Kim2022", short="Donut", by="Sanchit Bathla", area="OCR-free document understanding",
         ref="G. Kim, T. Hong, M. Yim, J. Nam, J. Park, J. Yim, W. Hwang, S. Yun, D. Han, S. Park. <i>OCR-free "
             "Document Understanding Transformer.</i> ECCV 2022. arXiv:2111.15664.",
         problem="OCR-based pipelines are expensive, language-specific, and their OCR errors propagate.",
         method="Donut: a Swin Transformer image encoder and a BART decoder that maps a document image directly "
                "to a token sequence (e.g. JSON). Pre-trained to read all text in reading order; SynthDoG "
                "generates synthetic documents in several languages for pre-training.",
         results="Competitive or better accuracy than OCR-based models on document classification, receipt and "
                 "form information extraction and DocVQA, while being faster at inference because no OCR runs.",
         limits="High input resolution is needed for small text; weaker than OCR models on text-dense pages.",
         use="An OCR-free way to turn a table or form image into structured JSON: the extraction step of our "
             "table → SQLite sub-pipeline (Task B) for scanned or designed pages."),
    dict(key="Mathew2021", short="DocVQA", by="Sanchit Bathla", area="Document QA benchmarks",
         ref="M. Mathew, D. Karatzas, C. V. Jawahar. <i>DocVQA: A Dataset for VQA on Document Images.</i> WACV "
             "2021. arXiv:2007.00398.",
         problem="VQA datasets used natural images; there was no benchmark for answering questions that require "
                 "reading and understanding the layout of documents.",
         method="About 50,000 questions on 12,000+ industry document images (letters, forms, tables, figures), "
                "with extractive answers; metric ANLS (average normalised Levenshtein similarity) to tolerate "
                "small OCR differences. Baselines from scene-text VQA (M4C) and reading comprehension (BERT "
                "over OCR).",
         results="Large gap between models and humans at release (human ANLS ≈ 0.94, best baseline well below), "
                 "with tables, figures and layout-dependent questions the hardest.",
         limits="Single-page, extractive answers; no retrieval across many documents.",
         use="Defines the evaluation style we propose (gold page + tolerant answer match) and shows why layout "
             "and visual cues matter for document QA."),
    dict(key="Masry2022", short="ChartQA", by="Vijayendra Chaudhary", area="Chart / table QA",
         ref="A. Masry, D. X. Long, J. Q. Tan, S. Joty, E. Hoque. <i>ChartQA: A Benchmark for Question Answering "
             "about Charts with Visual and Logical Reasoning.</i> Findings of ACL 2022. arXiv:2203.10244.",
         problem="Earlier chart QA datasets used template questions and synthetic charts with a fixed "
                 "vocabulary of answers, far from real questions.",
         method="ChartQA: about 9.6k human-written and 23k generated questions over real charts from "
                "statistics and news sites, requiring visual references (colours, positions) and logical / "
                "arithmetic reasoning. Models first extract the chart's data table, then answer with "
                "table-QA Transformers (e.g. VisionTaPas, combining a ViT image encoder with TaPas).",
         results="Their pipeline set the state of the art on ChartQA at the time, but accuracy on "
                 "human-written questions with arithmetic stayed far below human level.",
         limits="Depends on accurate data extraction from the chart; compositional arithmetic remains hard.",
         use="Our State of the Birds reports are chart-heavy. ChartQA motivates two of our choices: captions "
             "that state the chart's variable and trend, and (Task B) converting charts to tables and computing "
             "answers with SQL instead of free-form generation."),
]


def survey():
    s = cover("Literature Survey: Multimodal RAG and Visual Document Understanding",
              "Ten papers on vision-language embeddings, multimodal retrieval-augmented generation, "
              "layout-aware and OCR-free document understanding, and document/chart question answering")
    s += [PageBreak(), P("1. Introduction and scope", H1),
          P("Our Task A system answers questions over illustrated bird guides and bird reports, where much of the "
            "information is in plates, charts, maps and tables. Building it raised four research questions, "
            "which organise this survey:"),
          *bullets(["<b>How can text and images share a retrieval space?</b> Vision-language embeddings: CLIP "
                    "[1], SigLIP [2].",
                    "<b>How should a generator use retrieved evidence, including images?</b> RAG [3], MuRAG [4], "
                    "VisRAG [5].",
                    "<b>How can documents be understood with their layout, or without OCR?</b> ColPali [6], "
                    "LayoutLMv3 [7], Donut [8].",
                    "<b>How is question answering over documents and charts evaluated?</b> DocVQA [9], "
                    "ChartQA [10]."]),
          P("For each paper we summarise the problem, the method, the main results, the limitations, and what it "
            "means for our system. Section 3 compares the papers and section 4 draws the lessons and open "
            "problems. The ten papers were split across the team (at least two each):"),
          table([["Team member", "Papers reviewed"]] +
                [[m, ", ".join(f"{p['short']} [{i}]" for i, p in enumerate(PAPERS, 1) if p["by"] == m)] for m, _ in TEAM],
                [0.35, 0.65]),
          P("2. Paper reviews", H1)]
    for i, p in enumerate(PAPERS, 1):
        s += [KeepTogether([P(f"2.{i} {p['short']}: {p['area']} [{i}]", H2), P(p["ref"], SMALL),
                            P(f"<i>Reviewed by {p['by']}</i>", SMALL)]),
              P(f"<b>Problem.</b> {p['problem']}"), P(f"<b>Approach.</b> {p['method']}"),
              P(f"<b>Results.</b> {p['results']}"), P(f"<b>Limitations.</b> {p['limits']}"),
              P(f"<b>Relevance to our system.</b> {p['use']}")]

    s += [P("3. Comparison", H1),
          table([["#", "Paper", "Input", "Representation", "Needs OCR?", "Role in a multimodal RAG"],
                 ["1", "CLIP", "image, short text", "single vector per item, shared space", "no",
                  "image retrieval from text queries"],
                 ["2", "SigLIP", "image, short text", "single vector, sigmoid-trained", "no",
                  "better/cheaper image encoder"],
                 ["3", "RAG", "text", "dense passage vectors + generator", "n/a", "overall architecture"],
                 ["4", "MuRAG", "image + text", "joint memory, end-to-end trained", "no",
                  "multimodal memory + generation"],
                 ["5", "VisRAG", "page images", "VLM page embedding + VLM generator", "no",
                  "parse-free retrieval and answering"],
                 ["6", "ColPali", "page images", "multi-vector (patches), late interaction", "no",
                  "high-recall page retrieval"],
                 ["7", "LayoutLMv3", "OCR words + layout + image patches", "unified Transformer", "yes",
                  "layout-aware parsing / extraction"],
                 ["8", "Donut", "document image", "image encoder → text decoder", "no",
                  "OCR-free extraction to JSON/tables"],
                 ["9", "DocVQA", "document image + question", "benchmark (ANLS)", "—", "evaluation of document QA"],
                 ["10", "ChartQA", "chart image + question", "benchmark + extraction pipeline", "—",
                  "evaluation of chart reasoning"]], [0.04, 0.12, 0.18, 0.27, 0.1, 0.29]),
          P("4. Synthesis: trends, lessons for our design, open problems", H1),
          P("Trends", H2),
          *bullets([
              "<b>From parsing to seeing.</b> The field moved from OCR + layout pipelines (LayoutLMv3) to OCR-free "
              "encoders (Donut) and finally to retrieving and reading whole page images (ColPali, VisRAG). Each "
              "step removes a stage where errors were introduced.",
              "<b>From single vectors to late interaction.</b> CLIP/SigLIP compress an item into one vector; "
              "ColPali keeps one vector per patch and matches token to patch, which is what makes small text in "
              "charts and tables retrievable, at a storage cost.",
              "<b>From trained-together to composed systems.</b> RAG and MuRAG train retriever and generator "
              "together; VisRAG and practical systems (including ours) compose a frozen retriever with a frozen "
              "vision-LLM, which is cheaper and lets each part be upgraded independently.",
              "<b>Benchmarks expose reasoning gaps.</b> DocVQA and ChartQA show that reading is not enough: "
              "layout, visual reference and arithmetic are where models fail."]),
          P("How the literature shaped our system", H2),
          table([["Design decision in Task A / B", "Grounded in"],
                 ["CLIP image space so questions find plates and charts directly", "[1], [2]"],
                 ["Retrieve then generate, with numbered evidence and citations", "[3]"],
                 ["Images in the same retrieval memory as text; generator sees the images", "[4], [5]"],
                 ["LLM captions + text embedding for images, because CLIP cannot read labels", "[1], [10]"],
                 ["Page-level late-interaction retrieval to replace PDF parsing heuristics (Task B)", "[6], [5]"],
                 ["Chart/table → structured table → SQL for exact numbers (Task B)", "[8], [10]"],
                 ["Evaluation with gold pages and tolerant answer matching", "[9], [10]"]], [0.75, 0.25]),
          P("Open problems", H2),
          *bullets(["Storage and cost of multi-vector page indexes at millions of pages.",
                    "Faithful multi-step numeric reasoning over charts and tables without hallucination.",
                    "Fusing scores across modalities that live on different scales (we hit this directly in "
                    "Task A).",
                    "Evaluation of end-to-end multimodal RAG, where both the retrieved evidence and the "
                    "answer's grounding in images must be checked."]),
          P("References", H1)]
    s += [P(f"[{i}] {p['ref']}", REF) for i, p in enumerate(PAPERS, 1)]
    return s


def fill(story, tables: dict):
    return [tables[f] if isinstance(f, str) else f for f in story]  # str = placeholder for a generated table


if __name__ == "__main__":
    import json
    facts = json.loads((HERE / "facts.json").read_text(encoding="utf-8"))
    VALUES.update(facts["values"])
    tabs = {"EVAL_TABLE": table(facts["eval_rows"], [0.42, 0.1, 0.32, 0.16]),
            "STORAGE_TABLE": table(facts["storage_rows"], [0.4, 0.2, 0.2, 0.2])}
    build("Task_A_Report.pdf", "Task A report", fill(task_a(), tabs), "Task A: Multimodal RAG report")
    build("Task_B_Enhancement_Plan.pdf", "Task B enhancement plan", fill(task_b(), tabs),
          "Task B: Enhancement plan")
    build("Literature_Survey.pdf", "Literature survey", fill(survey(), tabs),
          "Literature survey: multimodal RAG")
