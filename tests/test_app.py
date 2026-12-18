"""Tests: parsing rules, attribution/export, and the API end to end on the real index.

    .venv\\Scripts\\python -m pytest tests -v            (needs data/index built by scripts/ingest_corpus.py)
    set LIVE_LLM=1 to also make one real LLM call; otherwise the LLM is replaced by a stub.
"""
import csv
import io
import json
import os
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import llm  # noqa: E402
from app.parsing import CHUNK_SIZE, _is_informative, _is_real_table, chunk_text, parse_file  # noqa: E402
from app.session import Session, attribution  # noqa: E402

LIVE = os.getenv("LIVE_LLM") == "1"


# ---------- parsing ----------

def test_chunks_respect_size_and_keep_every_word():
    words = [f"word{i}" for i in range(2000)]
    text = "\n\n".join(" ".join(words[i:i + 60]) for i in range(0, 2000, 60))
    chunks = chunk_text(text)
    assert all(len(c) <= CHUNK_SIZE + 1 for c in chunks)
    joined = " ".join(chunks).split()
    assert set(words) <= set(joined), "a word was lost between chunks"


def test_overlap_starts_on_a_word_boundary():
    text = " ".join(f"token{i}" for i in range(1500))  # one long paragraph -> sliding window
    for c in chunk_text(text)[1:]:
        assert re.match(r"token\d+\b", c), f"chunk starts mid-word: {c[:20]!r}"


def test_real_table_kept_text_box_rejected():
    grid = [["Species", "Wingspan", "Diet"], ["Sparrow", "21", "Seeds"], ["Robin", "22", "Insects"]]
    assert _is_real_table(grid)
    prose = "Birds are a priceless part of America's heritage. " * 8
    assert not _is_real_table([["", "", prose], ["", "", "7"]])        # text box with a page number
    assert not _is_real_table([["a", "", "", ""], ["", "", "", "b"], ["c", "", "", ""]])  # mostly empty
    # 2025 report p.6: a figure title read as a 2x2 "table"
    assert not _is_real_table([["CBC Population", "Trends for Common Eider"], ["American Common Eider", ""]])


def test_vector_chart_is_rendered_as_an_image(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Some body text about birds.")
    page.insert_text((100, 95), "Grassland Bird Indicator")
    x0, y0 = 100, 300
    page.draw_line((x0, y0), (x0 + 300, y0)); page.draw_line((x0, y0), (x0, y0 - 180))   # axes
    for i in range(40):                                                                   # a zig-zag series
        page.draw_line((x0 + 7 * i, y0 - 100 + (i % 5) * 9), (x0 + 7 * (i + 1), y0 - 100 + ((i + 1) % 5) * 9),
                       color=(0.8, 0.1, 0.1), width=2)
    page.insert_text((x0 + 60, y0 - 190), "Grassland Bird Indicator")
    pdf = tmp_path / "report.pdf"
    doc.save(pdf)
    figs = [c for c in parse_file(pdf, tmp_path / "img") if c["modality"] == "image"]
    assert len(figs) == 1 and "_fig" in figs[0]["image_path"] and "Grassland" in figs[0]["content"]
    assert Image.open(figs[0]["image_path"]).size[0] > 300


def test_image_filter():
    assert not _is_informative(Image.new("RGB", (400, 300), "white"))      # blank
    banner = Image.effect_noise((1200, 100), 80).convert("RGB")
    assert not _is_informative(banner)                                    # 12:1 strip
    assert _is_informative(Image.effect_noise((400, 300), 80).convert("RGB"))


def test_parse_txt_and_image(tmp_path):
    t = tmp_path / "note.txt"
    t.write_text("Owls hunt at night.\n\nWoodpeckers drum on trees.", encoding="utf-8")
    assert [c["modality"] for c in parse_file(t, tmp_path / "img")] == ["text"]
    p = tmp_path / "big.png"
    Image.effect_noise((2000, 1500), 60).convert("RGB").save(p)
    [chunk] = parse_file(p, tmp_path / "img")
    assert chunk["modality"] == "image" and max(Image.open(chunk["image_path"]).size) <= 1024
    with pytest.raises(ValueError):
        parse_file(tmp_path / "x.docx", tmp_path / "img")


def test_overlap_never_pushes_a_chunk_over_size():
    paras = ["x" * 700, " ".join(["word"] * 150), "y" * 790]
    assert all(len(c) <= CHUNK_SIZE for c in chunk_text("\n\n".join(paras)))


def test_field_guide_split_by_species(tmp_path):
    def account(name, no, latin, body):
        return f"[Illustration: ]\r\r\n\r\r\n{name}\r\r\n\r\r\n {no}. {latin}. 7 inches.\r\r\n\r\r\n{body}\r\r\n\r\r\n"
    t = tmp_path / "guide.txt"
    t.write_bytes(("Introduction to the guide.\r\r\n\r\r\n"
                   + account("PHŒBE", 456, "Sayornis phœbe", "Nests under bridges. " * 60)
                   + account("GLOSSY IBIS—Family Ibididæ.", 186, "Plegadis autumnalis", "Eats grasshoppers and mice.")
                   ).encode("utf-8"))
    chunks = [c["content"] for c in parse_file(t, tmp_path / "img")]
    assert chunks[0] == "Introduction to the guide."
    phoebe = [c for c in chunks if "Nests under" in c]
    assert len(phoebe) > 1
    assert all(c.startswith(("PHOEBE", "[Phoebe] ")) for c in phoebe), "every chunk must name its species"
    assert all("œ" not in c and "æ" not in c for c in chunks), "ligatures are spelled out for the embedder"
    assert all("Eats grasshoppers" not in c for c in phoebe), "a chunk ran into the next species"
    assert any(c.startswith("GLOSSY IBIS") and "Eats grasshoppers" in c for c in chunks)
    assert not any("\n\n\n" in c or "[Illustration" in c for c in chunks)


# ---------- attribution + export ----------

HITS = [{"label": "T1", "modality": "text", "source": "a.txt", "page": 0, "score": .5},
        {"label": "T2", "modality": "table", "source": "b.pdf", "page": 3, "score": .4},
        {"label": "I1", "modality": "image", "source": "c.jpg", "page": 0, "score": .9, "image_path": "x/c.jpg"}]


def test_attribution_uses_cited_sources():
    assert attribution(HITS, ["T1", "I1"]) == {"text_pct": 50.0, "visual_pct": 50.0, "basis": "cited",
                                               "n_text": 1, "n_visual": 1}
    assert attribution(HITS, ["T1"])["text_pct"] == 100.0
    a = attribution(HITS, [])  # nothing cited -> fall back to everything retrieved
    assert a["basis"] == "retrieved" and a["text_pct"] + a["visual_pct"] == pytest.approx(100, abs=0.2)


def test_session_export_json_and_csv():
    s = Session()
    s.add("q1", "all", "answer [T1][I1]", HITS, ["T1", "I1"])
    s.add("q2", "text", "answer [T1]", HITS[:1], ["T1"])
    data = json.loads(s.to_json())
    assert data["summary"] == {"questions": 2, "avg_text_pct": 75.0, "avg_visual_pct": 25.0}
    s.add("q3", "all", "answer [T1][T2][I1]", HITS, ["T1", "T2", "I1"])  # 1/3 text: exact mean, not mean of 33.3
    assert s.summary() == {"questions": 3, "avg_text_pct": 61.1, "avg_visual_pct": 38.9}
    rows = list(csv.reader(io.StringIO(s.to_csv())))
    assert rows[0][:3] == ["n", "time", "query"] and rows[1][2] == "q1" and rows[-1][0] == "SUMMARY"


def test_answer_labels_and_citation_parsing(monkeypatch, tmp_path):
    img = tmp_path / "c.jpg"
    Image.new("RGB", (50, 50), "red").save(img)
    hits = [dict(h, image_path=str(img)) if h["modality"] == "image" else dict(h) for h in HITS]
    for h in hits:
        h.pop("label")
        h["content"] = "x"
    seen = {}
    monkeypatch.setattr(llm, "_generate", lambda contents: seen.setdefault("c", contents) and "Red [I1], see [T2] and [T9].")
    res = llm.answer("q", hits)
    assert [h["label"] for h in hits] == ["T1", "T2", "I1"]
    assert res["cited"] == ["I1", "T2"]                     # [T9] does not exist -> dropped
    assert any(isinstance(c, Image.Image) for c in seen["c"])  # the picture itself is sent


# ---------- API, on the real index ----------

@pytest.fixture(scope="module")
def client():
    if not (ROOT / "data" / "index" / "text.faiss").exists():
        pytest.skip("index not built")
    from fastapi.testclient import TestClient
    from app import main
    if not LIVE:
        main.answer = lambda q, hits: _stub_answer(hits)
    return TestClient(main.app), main


def _stub_answer(hits):
    for i, h in enumerate([h for h in hits if h["modality"] != "image"], 1):
        h["label"] = f"T{i}"
    for i, h in enumerate([h for h in hits if h["modality"] == "image"], 1):
        h["label"] = f"I{i}"
    cited = [h["label"] for h in hits[:1]] + [h["label"] for h in hits if h["modality"] == "image"][:1]
    return {"answer": " ".join(f"[{c}]" for c in cited), "cited": cited}


def ask(c, q, mod):
    r = c.post("/api/query", json={"query": q, "modality": mod})
    assert r.status_code == 200, r.text
    return r.json()


def test_stats_and_home(client):
    c, _ = client
    s = c.get("/api/stats").json()
    assert s["text"] > 1000 and s["tables"] >= 1 and s["images"] > 100 and s["captioned"] == s["images"]
    assert c.get("/").status_code == 200 and "Bird Guide RAG" in c.get("/").text
    assert c.get("/static/app.js").status_code == 200


@pytest.mark.parametrize("mod,allowed", [("text", {"text"}), ("visual", {"table", "image"}),
                                         ("all", {"text", "table", "image"})])
def test_modality_filter(client, mod, allowed):
    d = ask(client[0], "What does a scarlet tanager look like?", mod)
    got = {h["modality"] for h in d["hits"]}
    assert got and got <= allowed
    if mod == "all":
        assert "image" in got and got & {"text", "table"}


def test_retrieval_finds_the_right_evidence(client):
    c, _ = client
    d = ask(c, "What does a scarlet tanager look like?", "all")
    imgs = [h for h in d["hits"] if h["modality"] == "image"]
    assert imgs[0]["source"] == "scarlet_tanager.jpg"
    assert any("tanager" in h["content"].lower() for h in d["hits"] if h["modality"] == "text")
    d = ask(c, "population trend of the Hawaiian Goose Nene", "visual")
    assert any(h["modality"] == "table" and "Nene" in h["content"] for h in d["hits"])
    d = ask(c, "Where does the oven bird build its nest?", "text")
    assert any("oven" in h["content"].lower() and "nest" in h["content"].lower() for h in d["hits"])


def test_scores_sorted_and_images_served(client):
    c, _ = client
    d = ask(c, "grassland bird population decline chart", "all")
    for mod in ("image",):
        s = [h["score"] for h in d["hits"] if h["modality"] == mod]
        assert s == sorted(s, reverse=True)
    for h in d["hits"]:
        assert "image_path" not in h  # no local paths leak to the browser
        if h["modality"] == "image":
            assert h["clip_score"] + h["caption_score"] == pytest.approx(h["score"], abs=1e-3)
            assert c.get(h["image_url"]).status_code == 200


def test_attribution_and_export(client):
    c, _ = client
    c.delete("/api/session")
    d = ask(c, "What does a cardinal look like?", "all")
    a = d["attribution"]
    assert a["text_pct"] + a["visual_pct"] == pytest.approx(100, abs=0.2)
    assert set(d["cited"]) <= {h["label"] for h in d["hits"]}
    j = c.get("/api/export?fmt=json")
    assert j.headers["content-disposition"].startswith("attachment") and j.json()["summary"]["questions"] == 1
    assert "What does a cardinal look like?" in c.get("/api/export?fmt=csv").text


def test_bad_requests(client):
    c, _ = client
    assert c.post("/api/query", json={"query": "  ", "modality": "all"}).status_code == 400
    assert c.post("/api/query", json={"query": "owls", "modality": "audio"}).status_code == 400


def test_bulk_upload_into_a_scratch_index(client, tmp_path, monkeypatch):
    c, main = client
    from app.index import Index
    monkeypatch.setattr(main, "index", Index(tmp_path / "idx"))  # never touch the real index
    monkeypatch.setattr(main, "UPLOADS", tmp_path)
    monkeypatch.setattr(main, "IMAGES", tmp_path / "img")  # nor the real image folder
    monkeypatch.setattr(llm, "caption_image", lambda path: "grey noise pattern")
    note = b"The Blue Jay caches acorns in autumn and mimics the Red-shouldered Hawk."
    png = io.BytesIO()
    Image.effect_noise((300, 200), 70).convert("RGB").save(png, "PNG")
    r = c.post("/api/upload", files=[("files", ("jay.txt", note, "text/plain")),
                                     ("files", ("noise.png", png.getvalue(), "image/png")),
                                     ("files", ("bad.docx", b"x", "application/octet-stream"))]).json()
    by = {f["file"]: f for f in r["files"]}
    assert by["jay.txt"]["text"] == 1 and by["noise.png"]["image"] == 1 and "error" in by["bad.docx"]
    d = ask(c, "Which bird hides acorns?", "text")
    assert "Blue Jay" in d["hits"][0]["content"]
    # the same name again is skipped, so an indexed image is never overwritten on disk
    r = c.post("/api/upload", files=[("files", ("noise.png", b"other bytes", "image/png"))]).json()
    assert r["files"][0].get("skipped") == "already indexed"


@pytest.mark.skipif(not LIVE, reason="set LIVE_LLM=1 for a real LLM call")
def test_live_llm_answer_cites_text_and_image(client):
    d = ask(client[0], "What does a scarlet tanager look like?", "all")
    assert d["cited"] and any(x.startswith("I") for x in d["cited"]) and "scarlet" in d["answer"].lower()
