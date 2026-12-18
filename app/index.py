"""Vector index: two embedding spaces, each in its own FAISS index.

- "text"   space : text + table chunks, embedded with all-MiniLM-L6-v2 (384-d, fast on CPU, trained for search)
- "images" space : images, embedded with CLIP ViT-B/32 (512-d). CLIP puts pictures and sentences in the same
                   space, so the typed question is CLIP-encoded to find matching pictures.

FAISS parameters: IndexFlatIP on L2-normalised vectors = exact cosine similarity (score in [-1, 1]).
Exact search is the right call for a corpus of a few thousand vectors: no recall loss, < 5 ms per query.
(At millions of vectors we'd switch to IndexHNSWFlat, see the Task B report.)

Why FAISS and not ChromaDB/Qdrant: this laptop is Windows on ARM; FAISS ships an ARM64 wheel, the other two
depend on native packages that don't. Metadata (source file, page, modality, image path) is kept in a JSON
file next to each FAISS index, keyed by row number.
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import faiss
import numpy as np
from PIL import Image

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"


@lru_cache
def _text_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(TEXT_MODEL, device="cpu")


@lru_cache
def _clip_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(CLIP_MODEL, device="cpu")


def embed_texts(texts: list[str]) -> np.ndarray:
    return _text_model().encode(texts, normalize_embeddings=True, batch_size=32, convert_to_numpy=True)


def embed_images(paths: list[str]) -> np.ndarray:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    return _clip_model().encode(imgs, normalize_embeddings=True, batch_size=16, convert_to_numpy=True)


def embed_clip_text(query: str) -> np.ndarray:
    return _clip_model().encode([query], normalize_embeddings=True, convert_to_numpy=True)


class _Space:
    """One FAISS index + its metadata rows, saved in `folder/<name>.faiss` and `folder/<name>.json`."""

    def __init__(self, folder: Path, name: str, dim: int):
        self.f_index, self.f_meta = folder / f"{name}.faiss", folder / f"{name}.json"
        if self.f_index.exists():
            self.index = faiss.read_index(str(self.f_index))
            self.rows = json.loads(self.f_meta.read_text(encoding="utf-8"))
        else:
            self.index, self.rows = faiss.IndexFlatIP(dim), []
        self.ids = {r["id"] for r in self.rows}

    def add(self, chunks: list[dict], vectors: np.ndarray):
        self.index.add(vectors.astype("float32"))
        self.rows += chunks
        self.ids |= {c["id"] for c in chunks}
        faiss.write_index(self.index, str(self.f_index))
        self.f_meta.write_text(json.dumps(self.rows, ensure_ascii=False), encoding="utf-8")

    def vector(self, row: int) -> np.ndarray:
        return self.index.reconstruct(row)

    def search(self, vec: np.ndarray, k: int, keep=None) -> list[dict]:
        if not self.rows:
            return []
        # with a filter, scan everything (exact index, a few thousand rows): rare rows like tables aren't missed
        n = len(self.rows) if keep else min(len(self.rows), k)
        keep = keep or (lambda r: True)
        scores, idx = self.index.search(vec.astype("float32"), n)
        out = [{**self.rows[i], "score": round(float(s), 4)} for s, i in zip(scores[0], idx[0]) if i >= 0]
        return [r for r in out if keep(r)][:k]


class Index:
    """Images live in two spaces: their pixels (CLIP, 'images') and their LLM caption (MiniLM, 'captions'),
    same row order in both. Image score = CLIP(query, pixels) + MiniLM(query, caption): CLIP catches what a
    picture looks like, the caption catches names and chart content that CLIP can't read."""

    def __init__(self, db_dir: Path):
        db_dir.mkdir(parents=True, exist_ok=True)
        self.text = _Space(db_dir, "text", 384)
        self.images = _Space(db_dir, "images", 512)
        self.captions = _Space(db_dir, "captions", 384)
        self.image_dir = db_dir.parent / "extracted_images"
        self.f_cache = db_dir / "caption_cache.json"  # survives a rebuild, so the LLM is called once per image
        self.cache = json.loads(self.f_cache.read_text(encoding="utf-8")) if self.f_cache.exists() else {}

    def sources(self) -> set[str]:
        """File names already in the index (an upload with the same name is skipped, never overwritten)."""
        return {r["source"] for r in self.text.rows} | {r["source"] for r in self.images.rows}

    def image_file(self, p: str) -> str:
        """The stored path, or, if the index was built on another machine, the same file name in our image dir."""
        if Path(p).exists():
            return p
        return str(self.image_dir / PureWindowsPath(p).name)  # PureWindowsPath splits on both / and \\

    def _caption_missing(self, chunks: list[dict], workers: int = 8):
        """Ask the vision-LLM for captions of images not in the cache, a few in parallel."""
        from concurrent.futures import ThreadPoolExecutor
        from app.llm import LLMError, QuotaExhausted, caption_image

        todo = [c for c in chunks if c["id"] not in self.cache]
        quota_hit = threading.Event()

        def one(c):
            if quota_hit.is_set():
                return c["id"], None
            try:
                return c["id"], caption_image(c["image_path"])
            except QuotaExhausted as e:
                if not quota_hit.is_set():
                    print(f"  {e}; remaining images keep their nearby-text caption")
                quota_hit.set()
                return c["id"], None
            except LLMError as e:
                print(f"  caption skipped for {Path(c['image_path']).name}: {e}")
                return c["id"], None

        save = lambda: self.f_cache.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8")
        with ThreadPoolExecutor(workers) as pool:
            for n, (cid, cap) in enumerate(pool.map(one, todo), 1):
                if cap:
                    self.cache[cid] = cap
                if n % 10 == 0:  # save as we go: an interrupted build keeps its captions
                    save()
                    print(f"  captioned {n}/{len(todo)}", flush=True)
        if todo:
            save()

    def _caption(self, chunk: dict) -> str:
        cap = self.cache.get(chunk["id"], "")
        # the text printed near the image (or the file name) is kept too: it often holds the species name
        return f"{cap} {chunk['content']}".strip()

    def add(self, chunks: list[dict], captions: bool = True) -> dict:
        txt = [c for c in chunks if c["modality"] in ("text", "table") and c["id"] not in self.text.ids]
        img = [c for c in chunks if c["modality"] == "image" and c["id"] not in self.images.ids]
        if txt:
            self.text.add(txt, embed_texts([c["content"] for c in txt]))
        if img:
            if captions:
                self._caption_missing(img)
            for c in img:
                c["caption"] = self._caption(c)
            self.images.add(img, embed_images([c["image_path"] for c in img]))
            self.captions.add(img, embed_texts([c["caption"] for c in img]))
        added = txt + img  # only what was new: a chunk already in the index is not counted again
        return {m: sum(c["modality"] == m for c in added) for m in ("text", "table", "image")}

    def recaption(self) -> int:
        """Caption images that are still missing an LLM caption (e.g. after a quota stop) and rebuild
        only the caption space; text and CLIP vectors are left as they are."""
        missing = [r for r in self.images.rows if r["id"] not in self.cache]
        if missing:
            self._caption_missing(missing)
        rows = self.images.rows
        for r in rows:
            r["caption"] = self._caption(r)  # LLM caption + the nearby text kept in r["content"]
        self.captions.index.reset()
        self.captions.rows, self.captions.ids = [], set()
        self.captions.add(rows, embed_texts([r["caption"] for r in rows]))
        self.images.f_meta.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return len(missing)

    def search_images(self, query: str, k: int) -> list[dict]:
        q_clip, q_txt = embed_clip_text(query)[0], embed_texts([query])[0]
        has_caps = len(self.captions.rows) == len(self.images.rows)
        cand = {r["id"] for r in self.images.search(q_clip[None], k * 4)}
        if has_caps:
            cand |= {r["id"] for r in self.captions.search(q_txt[None], k * 4)}
        out = []
        for row, r in enumerate(self.images.rows):
            if r["id"] not in cand:
                continue
            clip = float(self.images.vector(row) @ q_clip)
            cap = float(self.captions.vector(row) @ q_txt) if has_caps else 0.0
            out.append({**r, "image_path": self.image_file(r["image_path"]), "clip_score": round(clip, 4), "caption_score": round(cap, 4),
                        "score": round(clip + cap, 4)})
        return sorted(out, key=lambda h: -h["score"])[:k]

    def search(self, query: str, modality: str = "all", k_text: int = 5, k_img: int = 4) -> list[dict]:
        """modality: 'all' | 'text' (prose only) | 'visual' (images + tables).
        Each modality is ranked on its own scale (MiniLM vs CLIP+caption scores are not comparable),
        so the result is the top text hits followed by the top image hits."""
        hits = []
        q = embed_texts([query])
        if modality == "visual":
            hits += self.text.search(q, max(2, k_text // 2), lambda r: r["modality"] == "table")
        elif modality == "text":
            hits += self.text.search(q, k_text, lambda r: r["modality"] == "text")
        else:
            hits += self.text.search(q, k_text)
        if modality in ("all", "visual"):
            hits += self.search_images(query, k_img)
        return hits

    def stats(self) -> dict:
        tables = sum(r["modality"] == "table" for r in self.text.rows)
        return {"text": len(self.text.rows) - tables, "tables": tables, "images": len(self.images.rows),
                "captioned": sum(r["id"] in self.cache for r in self.images.rows)}
