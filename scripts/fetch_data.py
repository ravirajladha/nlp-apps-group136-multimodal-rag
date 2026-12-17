"""Recreate the Group 136 dataset (Books & Illustrated Guides → bird field guides and bird reports).

    .venv\\Scripts\\python scripts\\fetch_data.py

Downloads everything into data/corpus/<type>/ and writes data/corpus/manifest.csv
(file, type, source URL, licence, size). All sources are public: U.S. government works
(public domain) and Project Gutenberg books (public domain in the USA).
"""
import csv
import html
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus"
UA = {"User-Agent": "Mozilla/5.0 (student-project dataset fetch)"}

PDFS = [
    # (folder, filename, url, publisher / licence)
    ("long_pdf", "state_of_the_birds_2009_us.pdf",
     "https://www.fws.gov/sites/default/files/documents/2024-04/1464.pdf",
     "U.S. NABCI / USFWS - U.S. government work, public domain"),
    ("long_pdf", "state_of_the_birds_2025_us.pdf",
     "https://manomet.org/wp-content/uploads/2025/03/2025-U.S.-State-of-the-Birds-Report.pdf",
     "U.S. NABCI partners - publicly released report"),
    ("short_pdf", "nps_birds_of_dc_parks_brochure.pdf",
     "https://www.npshistory.com/publications/nace/brochures/birds-2018.pdf",
     "National Park Service brochure - public domain"),
    ("short_pdf", "nps_birds_and_observing_them.pdf",
     "https://www.nps.gov/articles/000/upload/Birds-and-Observing-Them-5-14-2021.pdf",
     "National Park Service handout - public domain"),
    ("short_pdf", "usfws_freeland_boardwalk_species_guide.pdf",
     "https://www.fws.gov/sites/default/files/documents/Freeland%20Boardwalk%20Unique%20Species%20Guide.pdf",
     "U.S. Fish & Wildlife Service - public domain"),
]

TXTS = [
    ("reed_bird_guide_land_birds_east.txt", "https://www.gutenberg.org/ebooks/45630.txt.utf-8"),
    ("reed_western_bird_guide.txt", "https://www.gutenberg.org/ebooks/45918.txt.utf-8"),
]

# Standalone images: hand-painted plates from Reed's Bird Guide (Gutenberg #45630)
PLATE_BOOK = "https://www.gutenberg.org/cache/epub/45630/"
N_PLATES = 18


def get(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3)


def strip_gutenberg(text: str) -> str:
    """Keep only the book: drop the Project Gutenberg header and licence footer."""
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    return text[start.end() if start else 0: end.start() if end else len(text)].strip()


def slug(s: str) -> str:
    s = s.lower().replace("œ", "oe").replace("æ", "ae")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:60]


def plates() -> list[tuple[str, str]]:
    """(image url, species name) for each plate, named from the heading that follows it."""
    page = get(PLATE_BOOK + "pg45630-images.html").decode("utf-8")
    found = []
    for m in re.finditer(r'<img alt="([^"]*)"[^>]*src="(images/p\d+\.jpg)"', page):
        alt, src = html.unescape(m.group(1)).strip(), m.group(2)
        name = alt.split("(")[0].strip()
        if not name:
            h3 = re.search(r"<h3[^>]*>(.*?)</h3>", page[m.end(): m.end() + 600], re.S)
            name = html.unescape(re.sub("<[^>]+>", "", h3.group(1))).strip() if h3 else ""
        if name:
            found.append((PLATE_BOOK + src, name))
    # spread the picks across the whole book (parrots → bluebirds), always keep the bird-topography diagram
    topo = [p for p in found if "TOPOGRAPHY" in p[1]]
    rest = [p for p in found if p not in topo]
    step = max(1, len(rest) // (N_PLATES - len(topo)))
    return topo + rest[::step][: N_PLATES - len(topo)]


def main():
    rows = []
    for folder, name, url, lic in PDFS:
        dest = OUT / folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(get(url))
        rows.append((f"{folder}/{name}", folder, url, lic, dest.stat().st_size))
        print("pdf  ", name)

    for name, url in TXTS:
        dest = OUT / "txt" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            # newline="" keeps Gutenberg's own \r\n (text mode on Windows would write \r\r\n)
            dest.write_text(strip_gutenberg(get(url).decode("utf-8")), encoding="utf-8", newline="")
        rows.append((f"txt/{name}", "txt", url, "Project Gutenberg - public domain in the USA", dest.stat().st_size))
        print("txt  ", name)

    for url, species in plates():
        dest = OUT / "images" / f"{slug(species)}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(get(url))
            time.sleep(0.5)  # be polite to Gutenberg
        rows.append((f"images/{dest.name}", "image", url,
                     "Reed's Bird Guide plate, Project Gutenberg - public domain in the USA", dest.stat().st_size))
        print("image", dest.name)

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "type", "source_url", "licence", "bytes"])
        w.writerows(rows)
    print(f"\n{len(rows)} files -> {OUT}")


if __name__ == "__main__":
    main()
