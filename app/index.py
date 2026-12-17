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
from functools import lru_cache
from pathlib import Path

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

    def search(self, vec: np.ndarray, k: int, keep=lambda r: True) -> list[dict]:
        if not self.rows:
            return []
        scores, idx = self.index.search(vec.astype("float32"), min(len(self.rows), max(k * 5, 20)))
        out = [{**self.rows[i], "score": round(float(s), 4)} for s, i in zip(scores[0], idx[0]) if i >= 0]
        return [r for r in out if keep(r)][:k]


class Index:
    def __init__(self, db_dir: Path):
        db_dir.mkdir(parents=True, exist_ok=True)
        self.text = _Space(db_dir, "text", 384)
        self.images = _Space(db_dir, "images", 512)

    def add(self, chunks: list[dict]) -> dict:
        txt = [c for c in chunks if c["modality"] in ("text", "table") and c["id"] not in self.text.ids]
        img = [c for c in chunks if c["modality"] == "image" and c["id"] not in self.images.ids]
        if txt:
            self.text.add(txt, embed_texts([c["content"] for c in txt]))
        if img:
            self.images.add(img, embed_images([c["image_path"] for c in img]))
        return {m: sum(c["modality"] == m for c in chunks) for m in ("text", "table", "image")}

    def search(self, query: str, modality: str = "all", k_text: int = 5, k_img: int = 4) -> list[dict]:
        """modality: 'all' | 'text' (prose only) | 'visual' (images + tables)."""
        hits = []
        if modality == "text":
            hits += self.text.search(embed_texts([query]), k_text, lambda r: r["modality"] == "text")
        elif modality == "visual":
            hits += self.text.search(embed_texts([query]), k_text, lambda r: r["modality"] == "table")
        else:
            hits += self.text.search(embed_texts([query]), k_text)
        if modality in ("all", "visual"):
            hits += self.images.search(embed_clip_text(query), k_img)
        return hits

    def stats(self) -> dict:
        return {"text_and_tables": len(self.text.rows), "images": len(self.images.rows)}
