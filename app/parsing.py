"""Turn files (.pdf, .txt, .png/.jpg) into chunks the index can store.

Every chunk is a plain dict:
    {"id", "modality": "text" | "table" | "image", "source", "page", "content", "image_path"}

Chunking strategy (justified in the Task A report):
- text   : split on paragraphs, packed into ~CHUNK_SIZE characters with CHUNK_OVERLAP overlap,
           so an idea that crosses a chunk border is still found.
- table  : one table = one chunk, never split, stored as markdown (rows stay intact).
- image  : one image = one chunk; the pixels are embedded with CLIP, the file is saved so the UI can show it.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import pdfplumber

CHUNK_SIZE = 800      # characters (~150-200 words, one paragraph or two of a guide)
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
MIN_IMAGE_SIDE = 100  # skip icons, bullets and decorative lines smaller than this (px)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _id(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Pack paragraphs into chunks of about `size` chars; carry `overlap` chars into the next chunk."""
    text = re.sub(r"[ \t]+", " ", text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        # a single very long paragraph is cut with a sliding window
        while len(p) > size:
            head, p = p[:size], p[size - overlap:]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if len(cur) + len(p) + 1 <= size:
            cur = f"{cur}\n{p}".strip()
        else:
            chunks.append(cur)
            cur = f"{cur[-overlap:]}\n{p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def _table_to_markdown(rows: list[list]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r and any(r)]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def parse_pdf(path: Path, image_dir: Path) -> list[dict]:
    chunks: list[dict] = []
    src = path.name
    doc = fitz.open(path)
    with pdfplumber.open(path) as plumb:
        for pno, page in enumerate(doc, start=1):
            # 1) text
            for i, c in enumerate(chunk_text(page.get_text("text"))):
                chunks.append({"id": _id(src, pno, "t", i), "modality": "text", "source": src,
                               "page": pno, "content": c, "image_path": ""})
            # 2) tables
            for i, rows in enumerate(plumb.pages[pno - 1].extract_tables()):
                md = _table_to_markdown(rows)
                if md:
                    chunks.append({"id": _id(src, pno, "tab", i), "modality": "table", "source": src,
                                   "page": pno, "content": md, "image_path": ""})
            # 3) embedded images
            for i, img in enumerate(page.get_images(full=True)):
                pix = fitz.Pixmap(doc, img[0])
                if min(pix.width, pix.height) < MIN_IMAGE_SIDE:
                    continue
                if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                out = image_dir / f"{path.stem}_p{pno}_{i}.png"
                pix.save(out)
                caption = _nearby_caption(page, img[0])
                chunks.append({"id": _id(src, pno, "img", i), "modality": "image", "source": src,
                               "page": pno, "content": caption, "image_path": str(out)})
    return chunks


def _nearby_caption(page, xref: int) -> str:
    """Text just below the image (figure captions in guides usually sit there)."""
    try:
        rect = page.get_image_rects(xref)[0]
        below = fitz.Rect(rect.x0, rect.y1, rect.x1, rect.y1 + 40)
        return page.get_text("text", clip=below).strip()[:300]
    except Exception:
        return ""


def parse_txt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"id": _id(path.name, i), "modality": "text", "source": path.name, "page": 0,
             "content": c, "image_path": ""} for i, c in enumerate(chunk_text(text))]


def parse_image(path: Path, image_dir: Path) -> list[dict]:
    out = image_dir / path.name
    if out.resolve() != path.resolve():
        out.write_bytes(path.read_bytes())
    return [{"id": _id(path.name), "modality": "image", "source": path.name, "page": 0,
             "content": path.stem.replace("_", " ").replace("-", " "), "image_path": str(out)}]


def parse_file(path: Path, image_dir: Path) -> list[dict]:
    image_dir.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path, image_dir)
    if ext == ".txt":
        return parse_txt(path)
    if ext in IMAGE_EXTS:
        return parse_image(path, image_dir)
    raise ValueError(f"Unsupported file type: {ext}")
