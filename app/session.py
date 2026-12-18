"""Q&A session log with modality attribution, exportable as JSON or CSV.

Attribution of one answer = share of the sources it *cited* that were textual (prose) vs visual
(images, charts, tables). If the model cited nothing, the retrieved evidence is counted instead.
Tables count as visual: they are extracted layout structures, and the "Images & charts" filter returns them.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime

VISUAL = {"image", "table"}


def attribution(hits: list[dict], cited: list[str]) -> dict:
    used = [h for h in hits if h.get("label") in cited] or hits
    if not used:
        return {"text_pct": 0.0, "visual_pct": 0.0, "basis": "none", "n_text": 0, "n_visual": 0}
    vis = sum(h["modality"] in VISUAL for h in used)
    return {"text_pct": round(100 * (len(used) - vis) / len(used), 1),
            "visual_pct": round(100 * vis / len(used), 1),
            "basis": "cited" if any(h.get("label") in cited for h in hits) else "retrieved",
            "n_text": len(used) - vis, "n_visual": vis}


class Session:
    def __init__(self):
        self.turns: list[dict] = []

    def add(self, query: str, modality: str, answer: str, hits: list[dict], cited: list[str]) -> dict:
        turn = {
            "n": len(self.turns) + 1,
            "time": datetime.now().isoformat(timespec="seconds"),
            "query": query,
            "modality_filter": modality,
            "answer": answer,
            "attribution": attribution(hits, cited),
            "sources": [{"label": h.get("label"), "modality": h["modality"], "source": h["source"],
                         "page": h["page"], "score": h["score"], "cited": h.get("label") in cited,
                         "image": h.get("image_path", "").replace("\\", "/").split("/")[-1] or None}
                        for h in hits],
        }
        self.turns.append(turn)
        return turn

    def summary(self) -> dict:
        n = len(self.turns)
        if not n:
            return {"questions": 0, "avg_text_pct": 0.0, "avg_visual_pct": 0.0}
        # average of exact shares (not of the rounded percentages)
        share = lambda k: sum(t["attribution"][k] / max(t["attribution"]["n_text"] + t["attribution"]["n_visual"], 1)
                              for t in self.turns) / n
        return {"questions": n, "avg_text_pct": round(100 * share("n_text"), 1),
                "avg_visual_pct": round(100 * share("n_visual"), 1)}

    def to_json(self) -> str:
        return json.dumps({"summary": self.summary(), "turns": self.turns}, indent=2, ensure_ascii=False)

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["n", "time", "query", "modality_filter", "answer", "text_pct", "visual_pct",
                    "attribution_basis", "cited_sources"])
        for t in self.turns:
            cited = "; ".join(f"{s['label']}={s['source']} p.{s['page']}" for s in t["sources"] if s["cited"])
            a = t["attribution"]
            w.writerow([t["n"], t["time"], t["query"], t["modality_filter"], t["answer"],
                        a["text_pct"], a["visual_pct"], a["basis"], cited])
        s = self.summary()
        w.writerow([])
        w.writerow(["SUMMARY", "", f"{s['questions']} questions", "", "", s["avg_text_pct"], s["avg_visual_pct"]])
        return buf.getvalue()
