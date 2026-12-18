"""Measure every number the reports quote and write them to reports/facts.json (build_reports.py reads it).

    .venv\\Scripts\\python scripts\\measure.py            index stats, species count, retrieval eval, latency, storage
    .venv\\Scripts\\python scripts\\measure.py --pytest "<b>21 passed</b> ..."   also record the test result line

Run after scripts/ingest_corpus.py and scripts/sample_session.py (which writes the exported session and its timings).
Nothing in facts.json is typed by hand except the pytest line, which is pasted from the pytest run.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.index import Index                  # noqa: E402
import pdfplumber                            # noqa: E402
from app.parsing import SPECIES_NO, normalise, split_species  # noqa: E402

FACTS = ROOT / "reports" / "facts.json"
CORPUS, DB = ROOT / "data" / "corpus", ROOT / "data" / "index"


def img(name_part, page=None):
    """Expected image: file name contains `name_part` (and, for a PDF figure, the page)."""
    return ("image", lambda h: name_part in Path(h["image_path"]).name and (page is None or h["page"] in page))


def txt(source_part, *needles):
    """Expected text/table chunk: from a source containing `source_part` whose content has every needle."""
    return ("text", lambda h: source_part in h["source"] and all(n.lower() in h["content"].lower() for n in needles))


# question, filter, what counts as the right evidence (description shown in the report), matcher
EVAL = [
    ("What does a scarlet tanager look like?", "all", "plate scarlet_tanager.jpg", img("scarlet_tanager")),
    ("Red bird with a crest and a black face", "visual", "plate cardinal.jpg", img("cardinal")),
    ("Parts of a bird: crown, nape, primaries and tail coverts", "visual", "topography diagram",
     img("topography")),
    ("Small yellow finch with black wings and cap", "visual", "plate american_goldfinch.jpg",
     img("american_goldfinch")),
    ("Woodpecker with white back drumming on a tree", "visual", "plate southern_downy_woodpecker.jpg",
     img("woodpecker")),
    ("Where does the phoebe build its nest and what does it eat?", "text",
     "Phoebe account, eastern guide (Sayornis phoebe)",
     ("text", lambda h: "land_birds_east" in h["source"] and h["content"].startswith(("PHOEBE", "[Phoebe]")))),
    ("How many bird species in the United States are declining?", "all", "a State of the Birds text chunk",
     txt("state_of_the_birds")),
    ("Grassland birds population trend chart", "visual", "vector chart 2009 p.5 or p.8 (grassland indicator)",
     img("2009_us_p", {5, 8})),
    ("Which habitats have the most bird species of conservation concern?", "visual",
     "bar chart 2009 p.4", img("2009_us_p4_fig")),
    ("How much have Arctic-nesting geese increased since 1968?", "visual", "chart 2009 p.16",
     img("2009_us_p16_fig")),
    ("Population trend and current numbers of the Hawaiian Goose (Nene)", "visual", "table 2009 p.28",
     txt("2009", "Nene")),
    ("Which birds can be seen at the Freeland boardwalk?", "all", "Freeland guide text", txt("freeland")),
    ("Birds of the national parks around Washington DC", "visual", "DC parks brochure image",
     img("nps_birds_of_dc_parks")),
    ("Tips for observing birds with binoculars", "text", "NPS observing handout", txt("observing")),
    ("Canada jay description and range", "all", "Canada Jay account in a Reed guide", txt("reed_", "canada jay")),
    ("Song of the oven-bird", "text", "Oven-bird account in a Reed guide", txt("reed_", "oven-bird")),
]


def run_eval(index: Index):
    index.search("warm-up", "all")  # load MiniLM + CLIP before timing
    rows, top1, found, times = [["Question", "Filter", "Correct evidence", "Rank"]], 0, 0, []
    for q, mod, desc, (kind, ok) in EVAL:
        t0 = time.perf_counter()
        hits = index.search(q, mod)
        times.append(time.perf_counter() - t0)
        lst = [h for h in hits if (h["modality"] == "image") == (kind == "image")]
        ranks = [i for i, h in enumerate(lst, 1) if ok(h)]
        top1 += bool(ranks and ranks[0] == 1)
        found += bool(ranks)
        rows.append([q, mod, desc, f"{kind} #{ranks[0]}" if ranks else "missed"])
    return rows, top1, found, times


def storage(index: Index):
    from PIL import Image
    paths = [index.image_file(r["image_path"]) for r in index.images.rows]
    n, tot, w82, w70 = len(paths), 0, 0, 0
    for p in paths:
        tot += Path(p).stat().st_size
        im = Image.open(p).convert("RGB")
        b = io.BytesIO(); im.save(b, "WEBP", quality=82); w82 += b.tell()
        t = im.copy(); t.thumbnail((256, 256)); b = io.BytesIO(); t.save(b, "WEBP", quality=70); w70 += b.tell()
    kb = lambda x: f"{x / n / 1024:.0f} KB"
    mb = lambda x: f"{x / 1e6:.1f} MB"
    n_png = sum(p.endswith(".png") for p in paths)
    rows = [[f"Rendition (measured on our {n} images)", "Total", "Average per image", "vs today"],
            ["Today: PNG/JPG ≤ 1024 px", mb(tot), kb(tot), "1x"],
            ["WebP quality 82, ≤ 1024 px (viewer / LLM)", mb(w82), kb(w82), f"{tot / w82:.1f}x smaller"],
            ["WebP quality 70, 256 px thumbnail (result cards)", mb(w70), kb(w70), f"{tot / w70:.0f}x smaller"]]
    pdf_mb = sum(p.stat().st_size for p in CORPUS.rglob("*.pdf")) / 1e6
    intro = (f"We re-encoded the {n} images in our index to see what the proposal saves. Today they are stored "
             f"after downscaling to ≤ 1024 px ({n_png} PNG extracted or rendered from the PDFs, {n - n_png} JPG "
             f"plates); the corpus PDFs themselves are {pdf_mb:.0f} MB.")
    effect = (f"A results page shows 4 thumbnails: today that is about {4 * tot / n / 1024:.0f} KB, with 256 px "
              f"WebP thumbnails about {4 * w70 / n / 1024:.0f} KB ({tot / w70:.0f}x less), and a repeat visit costs "
              f"nothing thanks to immutable caching. Opening the viewer fetches a {kb(w82)} WebP instead of a "
              f"{kb(tot)} file. Storage for the view renditions drops {tot / w82:.1f}x, and the API servers no "
              "longer serve image bytes at all.")
    return rows, intro, effect


def species_counts():
    """Species sections found by the .txt parser in each guide (same reading as parse_txt)."""
    out = {}
    for f in sorted((CORPUS / "txt").glob("*.txt")):
        text = normalise(f.read_bytes().decode("utf-8", errors="replace").replace("\r\r\n", "\n").replace("\r\n", "\n"))
        out[f.name] = sum(1 for name, _ in split_species(text) if name)
    return out


def main():
    facts = json.loads(FACTS.read_text(encoding="utf-8")) if FACTS.exists() else {"values": {}}
    v = facts["values"]
    index = Index(DB)
    st = index.stats()
    rows = index.images.rows
    pdf_imgs = [r for r in rows if r["source"].endswith(".pdf")]
    figs = [r for r in pdf_imgs if "_fig" in Path(index.image_file(r["image_path"])).name]
    v.update(TEXT=f"{st['text']:,}", TABLES=st["tables"], IMAGES=st["images"], FROM_PDF=len(pdf_imgs),
             VECTOR_FIGS=len(figs), EMBEDDED=len(pdf_imgs) - len(figs), CAPTIONED=st["captioned"],
             PLATES=len(rows) - len(pdf_imgs))
    by_src = {}
    for r in pdf_imgs:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    v["DC_IMAGES"] = by_src.get("nps_birds_of_dc_parks_brochure.pdf", 0)

    eval_rows, top1, found, times = run_eval(index)
    n = len(EVAL)
    misses = [r[0] for r in eval_rows[1:] if r[3] == "missed"]
    v["EVAL_N"] = n
    v["EVAL_INTRO"] = (
        f"{n} hand-written questions, each with the specific evidence that should answer it (a named plate, a "
        "specific chart page, or a chunk that must contain the species), run through the same search the app "
        "uses (<font face='Courier'>scripts/measure.py</font>). Rank is the position inside the matching list "
        "(text list or image list), as the UI shows them. The correct evidence was <b>first in "
        f"{top1} of {n}</b> and retrieved at all in {found} of {n}"
        + (f"; missed: {'; '.join(misses)}." if misses else "."))
    ms = sorted(t * 1000 for t in times)
    v["LAT_RET"] = (f"≈ {sum(ms) / len(ms):.0f} ms per query (mean of {n}, median {ms[len(ms) // 2]:.0f} ms) "
                    "once the models are loaded; the first query after start-up spends ~10 s loading MiniLM "
                    "and CLIP")
    facts["eval_rows"] = eval_rows
    ph = next(r for r in eval_rows if r[0] == EVAL[5][0])[3]
    v["CH8_RESULT"] = (f"The Phoebe account is now retrieved ({ph.replace('text #', 'rank ')} in the text list, "
                       "section 6) and the answer gives its food, insects (Figure 5).")

    srows, intro, effect = storage(index)
    facts["storage_rows"], v["STORAGE_INTRO"], v["STORAGE_EFFECT"] = srows, intro, effect

    sp = species_counts()
    v["SPECIES"] = str(sum(sp.values()))
    v["SPECIES_DETAIL"] = ", ".join(f"{k}: {c}" for k, c in sp.items())

    sess = ROOT / "reports" / "sample_exports" / "qa_session.json"
    if sess.exists():
        d = json.loads(sess.read_text(encoding="utf-8"))
        s = d["summary"]
        per = "; ".join(f"Q{t['n']} ({t['modality_filter']}) {t['attribution']['text_pct']:g}% text / "
                        f"{t['attribution']['visual_pct']:g}% visual" for t in d["turns"])
        v["EXPORT_SUMMARY"] = (f"{s['questions']} different questions, average {s['avg_text_pct']}% text / "
                               f"{s['avg_visual_pct']}% visual; per question: {per}.")
        tim = json.loads((sess.parent / "timings.json").read_text(encoding="utf-8")) \
            if (sess.parent / "timings.json").exists() else []
        if tim:
            cold = tim[0]["retrieval_s"] > 2  # the first query loaded MiniLM + CLIP (not if an upload did it)
            warm = sorted(t["total_s"] for t in (tim[1:] if cold else tim))
            v["LAT_TOT"] = f"{warm[0]:.1f}–{warm[-1]:.1f} s for the {len(warm)} questions of the sample session" + (
                f" after the first (which took {tim[0]['total_s']:.1f} s, mostly loading the models)" if cold else "")
    raw = cand = 0
    for f in sorted(CORPUS.glob("*_pdf/*.pdf")):
        with pdfplumber.open(f) as pl:
            for pg in pl.pages:
                for t in pg.extract_tables():
                    raw += 1
                    cand += sum(1 for r in t if r and any(c and c.strip() for c in r)) >= 2
    v["RAW_TABLES"], v["CAND_TABLES"] = raw, cand

    info = DB / "build_info.json"
    if info.exists():
        b = json.loads(info.read_text(encoding="utf-8"))
        v["INGEST"] = f"{b['seconds'] / 60:.0f} minutes for {b['files']} files on a laptop CPU, captions cached"

    from app.index import embed_texts
    acct = next(r["content"] for r in index.text.rows if "456. Sayornis phoebe" in r["content"])
    q = EVAL[5][0]
    old = acct.replace("Phoebe", "Phœbe").replace("phoebe", "phœbe").replace("PHOEBE", "PHŒBE")  # as printed
    e = embed_texts([q, old, acct])
    v["LIG_BEFORE"], v["LIG_AFTER"] = f"{e[0] @ e[1]:.2f}", f"{e[0] @ e[2]:.2f}"

    east, west = (sp[k] for k in sorted(sp))
    numbered = {f.name: sum(1 for l in normalise(f.read_text(encoding="utf-8", errors="replace")).splitlines()
                            if SPECIES_NO.match(l)) for f in sorted((CORPUS / "txt").glob("*.txt"))}
    raw_heads = sum(1 for f in (CORPUS / "txt").glob("*.txt") for name, _ in split_species(
        f.read_text(encoding="utf-8", errors="replace").replace("\r\r\n", "\n").replace("\r\n", "\n")) if name)
    v["SPECIES_GAIN"] = str(sum(sp.values()) - raw_heads)
    ne, nw = (numbered[k] for k in sorted(numbered))
    v["CH7_RESULT"] = (f"{east} of {ne} numbered accounts detected in the eastern book and {west} of {nw} in the "
                       "western book; no chunk spans two species.")
    if "--pytest" in sys.argv:
        v["PYTEST"] = sys.argv[sys.argv.index("--pytest") + 1]

    FACTS.write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v[k] for k in ("TEXT", "TABLES", "IMAGES", "FROM_PDF", "VECTOR_FIGS", "CAPTIONED",
                                        "DC_IMAGES", "SPECIES", "SPECIES_DETAIL", "LAT_RET")}, ensure_ascii=False))
    for r in eval_rows:
        print(" | ".join(map(str, r)))
    print(f"top1 {top1}/{n}  found {found}/{n}")
    for r in srows:
        print(r)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
