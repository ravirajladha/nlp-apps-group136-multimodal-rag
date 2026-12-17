"""Vision-LLM calls: image captions at ingest time and the cited, multimodal answer at query time.

Two providers, chosen in app/.env:
    LLM_PROVIDER=openai   OPENAI_API_KEY=...   OPENAI_MODEL=...   (default when an OpenAI key is present)
    LLM_PROVIDER=gemini   GEMINI_API_KEY=...   GEMINI_MODEL=gemini-3.5-flash
(Gemini's free tier allows only 20 requests/day per model, too few to caption the corpus, hence OpenAI.)

Evidence is numbered for the model: [T1], [T2] ... for text and table chunks, [I1], [I2] ... for images.
The images themselves (not just their captions) are sent, so the answer can describe what a plate shows.
"""
from __future__ import annotations

import base64
import io
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

load_dotenv(Path(__file__).with_name(".env"))
PROVIDER = os.getenv("LLM_PROVIDER") or ("openai" if os.getenv("OPENAI_API_KEY") else "gemini")
MODEL = (os.getenv("OPENAI_MODEL", "gpt-5.4-mini") if PROVIDER == "openai"
         else os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))

CAPTION_PROMPT = (
    "You are indexing an illustrated bird guide / bird report for search. Describe this image in 2-3 "
    "factual sentences: what it is (painted plate, photo, chart, map, table, diagram), the bird species "
    "if identifiable, colours and field marks, and for charts/maps the variable shown and the main trend. "
    "No preamble.")

ANSWER_PROMPT = """You answer questions about birds using ONLY the evidence below, taken from bird field guides
and bird reports. Text chunks are labelled [T1], [T2] ...; images are labelled [I1], [I2] ... and are attached
in the same order.

Rules:
- Cite every fact right after it with its label, e.g. "The male is scarlet with black wings [T2][I1]."
- Use the images: describe what they show when relevant (colours, markings, chart trends).
- If the evidence does not answer the question, say so briefly; do not use outside knowledge.
- Be concise: a short paragraph or a few bullets.

Question: {query}

Evidence:
{evidence}"""

CITE_RE = re.compile(r"\[([TI])(\d+)\]")


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """Daily quota used up (free tier: 20 requests/day/model): retrying today is pointless."""


@lru_cache
def _client():
    key_name = "OPENAI_API_KEY" if PROVIDER == "openai" else "GEMINI_API_KEY"
    key = os.getenv(key_name)
    if not key:
        raise LLMError(f"{key_name} is missing: put it in app/.env")
    if PROVIDER == "openai":
        from openai import OpenAI
        return OpenAI(api_key=key)
    from google import genai
    return genai.Client(api_key=key)


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _call(contents: list) -> str:
    """contents: strings and PIL images, in order."""
    if PROVIDER == "openai":
        parts = [{"type": "text", "text": c} if isinstance(c, str)
                 else {"type": "image_url", "image_url": {"url": _data_url(c)}} for c in contents]
        r = _client().chat.completions.create(model=MODEL, messages=[{"role": "user", "content": parts}])
        return r.choices[0].message.content or ""
    return _client().models.generate_content(model=MODEL, contents=contents).text or ""


def _generate(contents: list, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return _call(contents).strip()
        except LLMError:
            raise
        except Exception as e:  # rate limit (429) or transient 5xx: back off and retry
            msg = str(e)
            if "PerDay" in msg or "insufficient_quota" in msg or "invalid_api_key" in msg:
                raise QuotaExhausted(f"{PROVIDER} refused the request ({msg[:160]}); check the key/quota "
                                     "or switch LLM_PROVIDER / model in app/.env") from e
            if attempt == retries - 1:
                raise LLMError(f"{PROVIDER} call failed: {e}") from e
            time.sleep(5 * (attempt + 1))
    return ""


def caption_image(path: str) -> str:
    return _generate([Image.open(path).convert("RGB"), CAPTION_PROMPT])


def answer(query: str, hits: list[dict]) -> dict:
    """hits: retrieved chunks (text/table/image). Returns the answer text and which labels it cited."""
    texts = [h for h in hits if h["modality"] != "image"]
    images = [h for h in hits if h["modality"] == "image"]
    lines = []
    for i, h in enumerate(texts, 1):
        h["label"] = f"T{i}"
        lines.append(f"[T{i}] ({h['modality']}, {h['source']} p.{h['page']})\n{h['content']}")
    for i, h in enumerate(images, 1):
        h["label"] = f"I{i}"
        lines.append(f"[I{i}] (image, {h['source']} p.{h['page']}) caption: {h.get('caption') or h['content']}")
    if not hits:
        return {"answer": "No evidence was retrieved for this question.", "cited": []}

    contents = [ANSWER_PROMPT.format(query=query, evidence="\n\n".join(lines))]
    for i, h in enumerate(images, 1):
        contents += [f"[I{i}]", Image.open(h["image_path"]).convert("RGB")]
    text = _generate(contents)
    valid = {h["label"] for h in hits}
    cited = sorted({f"{k}{n}" for k, n in CITE_RE.findall(text)} & valid, key=lambda s: (s[0], int(s[1:])))
    return {"answer": text, "cited": cited}
