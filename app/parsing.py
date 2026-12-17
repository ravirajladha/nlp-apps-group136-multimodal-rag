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
from PIL import Image, ImageStat

CHUNK_SIZE = 800      # characters (~150-200 words, one paragraph or two of a guide)
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
MIN_IMAGE_SIDE = 100  # skip icons, bullets and decorative lines smaller than this (px)
MAX_IMAGE_SIDE = 1024 # larger images are downscaled before saving (CLIP sees 224 px anyway)
MAX_ASPECT = 6        # banners / divider strips wider (or taller) than 6:1 are decoration
MAX_PAGE_COVER = 0.85 # an image covering > 85% of the page is a background, not a figure
MIN_PIXEL_STD = 8     # near-uniform images (blank boxes, flat colour fills) carry no information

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
            cut = _word_cut(p, size)
            head, p = p[:cut], p[_word_start(p, cut - overlap):]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if len(cur) + len(p) + 1 <= size:
            cur = f"{cur}\n{p}".strip()
        else:
            chunks.append(cur)
            cur = f"{cur[_word_start(cur, len(cur) - overlap):]}\n{p}".strip()
            if len(cur) > size:  # overlap + a long paragraph would overflow: start clean with the paragraph
                cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _word_cut(s: str, pos: int) -> int:
    """Last space at or before `pos`, so a chunk never ends mid-word (falls back to `pos`)."""
    sp = s.rfind(" ", 0, pos + 1)
    return sp if sp > pos // 2 else pos


def _word_start(s: str, pos: int) -> int:
    """First word start at or after `pos`, so the overlap never begins mid-word."""
    pos = max(pos, 0)
    if pos == 0 or s[pos - 1].isspace():
        return pos
    sp = s.find(" ", pos)
    return sp + 1 if 0 <= sp < pos + 40 else pos


def _is_real_table(rows: list[list[str]]) -> bool:
    """pdfplumber also turns multi-column text boxes into 'tables'; keep only grid-like ones:
    >= 2 rows and columns, >= 50% of cells filled, and short cells (a real table holds values, not paragraphs)."""
    cells = [c for r in rows for c in r]
    filled = [c for c in cells if c]
    if len(rows) < 2 or max(len(r) for r in rows) < 2 or not filled:
        return False
    if len(filled) / len(cells) < 0.5:
        return False
    return sum(len(c) for c in filled) / len(filled) <= 60 and max(len(c) for c in filled) <= 200


def _table_to_markdown(rows: list[list]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r and any(r)]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    if not _is_real_table(rows):
        return ""
    lines =["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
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
            page_area = page.rect.width * page.rect.height
            for i, img in enumerate(page.get_images(full=True)):
                pix = fitz.Pixmap(doc, img[0])
                if min(pix.width, pix.height) < MIN_IMAGE_SIDE:
                    continue
                rects = page.get_image_rects(img[0])
                if rects and rects[0].width * rects[0].height > MAX_PAGE_COVER * page_area:
                    continue  # full-page background / texture, the page text is indexed anyway
                if pix.alpha:
                    pix = fitz.Pixmap(pix, 0)
                if pix.colorspace is None or pix.colorspace.n != 3:  # grey / CMYK / indexed -> RGB
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                pil = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                if not _is_informative(pil):
                    continue
                out = image_dir / f"{path.stem}_p{pno}_{i}.png"
                _shrink(pil).save(out)
                caption = _nearby_caption(page, img[0])
                chunks.append({"id": _id(src, pno, "img", i), "modality": "image", "source": src,
                               "page": pno, "content": caption, "image_path": str(out)})
    return chunks


def _is_informative(img: Image.Image) -> bool:
    w, h = img.size
    if max(w, h) / max(min(w, h), 1) > MAX_ASPECT:
        return False
    return ImageStat.Stat(img.convert("L").resize((64, 64))).stddev[0] >= MIN_PIXEL_STD


def _shrink(img: Image.Image) -> Image.Image:
    img = img.copy()
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return img


def _nearby_caption(page, xref: int) -> str:
    """Text just below the image (figure captions in guides usually sit there)."""
    try:
        rect = page.get_image_rects(xref)[0]
        below = fitz.Rect(rect.x0, rect.y1, rect.x1, rect.y1 + 40)
        return page.get_text("text", clip=below).strip()[:300]
    except Exception:
        return ""


# a field-guide species heading: an all-caps name line ("SAY PHŒBE."), then "457. Sayornis sayus. 8 inches."
SPECIES_NO = re.compile(r"^\s*\d{1,4}[a-z]?\.\s+[A-Z][a-z]+\s+[a-zœæ]")


def split_species(text: str) -> list[tuple[str, str]]:
    """Split a guide into (species name, account) sections, so no chunk runs from one bird into the next.
    Text before the first heading gets an empty name. A text without headings is one section."""
    lines = [l for l in text.split("\n") if l.strip() != "[Illustration: ]"]
    starts = []
    for i, line in enumerate(lines):
        if not SPECIES_NO.match(line):
            continue
        j = i - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        # drop the family name: "GLOSSY IBIS—Family Ibididæ." and "Family MIMIDÆ.—SAGE THRASHER." -> species only
        head = re.sub(r"[\s.—-]*Family\s+[^\s.—]+[\s.—-]*", " ", lines[j]).strip().rstrip(".—-") if j >= 0 else ""
        if head and not re.search(r"[a-z]", head) and sum(ch.isupper() for ch in head) >= 3:
            starts.append((j, head))
    if not starts:
        return [("", text)]
    sections = [("", "\n".join(lines[:starts[0][0]]))]
    for (j, head), (nxt, _) in zip(starts, starts[1:] + [(len(lines), "")]):
        sections.append((head, "\n".join(lines[j:nxt])))
    return [(h, s) for h, s in sections if s.strip()]


def parse_txt(path: Path) -> list[dict]:
    # Gutenberg files saved in text mode on Windows have "\r\r\n" endings, which would double every line break
    text = path.read_bytes().decode("utf-8", errors="ignore").replace("\r\r\n", "\n").replace("\r\n", "\n")
    chunks = []
    for s, (species, body) in enumerate(split_species(text)):
        # every chunk of an account starts with its species name, so a chunk cut mid-account is still findable
        # by name and the LLM never mistakes it for the bird before it
        prefix = f"[{species.title()}] " if species else ""
        for i, c in enumerate(chunk_text(body, CHUNK_SIZE - len(prefix))):
            content = c if c.startswith(species) else prefix + c  # a chunk opening with the heading needs no prefix
            chunks.append({"id": _id(path.name, s, i), "modality": "text", "source": path.name, "page": 0,
                           "content": content, "image_path": ""})
    return chunks


def parse_image(path: Path, image_dir: Path) -> list[dict]:
    out = image_dir / path.name
    if out.resolve() != path.resolve():
        _shrink(Image.open(path).convert("RGB")).save(out)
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
