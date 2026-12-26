"""Stage 1: list every exam of the APMEP archive.

Reads the index and the yearly pages, and writes data/raw/catalog.jsonl with one
row per exam (year, series, location, session, links to subject and correction).
"""
import argparse
import re
import unicodedata
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlparse

from .common import INDEX, RAW, SITE, Client, write_jsonl

PAGES = RAW / "pages"
CATALOG = RAW / "catalog.jsonl"
FORMATS = ("tex", "zip", "pdf", "doc", "docx", "odt")


def clean(text):
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def ascii_fold(text):
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


MONTHS = ("janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
          "septembre", "octobre", "novembre", "decembre")


def split_date(text):
    """Split "Centres étrangers 14 juin 2023" into the place and the date."""
    folded = ascii_fold(text)
    if len(folded) != len(text):
        return text, ""
    m = re.search(r"(\b\d{1,2}(er)? )?\b(" + "|".join(MONTHS) + r")\b.*$", folded)
    return (text[:m.start()].strip(" -–—("), text[m.start():].strip()) if m else (text, "")


def date_from_name(url):
    """Fallback for rows without a date: "Brevet_pro_Sud_juin_2003_DV.pdf" gives "juin 2003"."""
    name = ascii_fold(unquote(url.rsplit("/", 1)[-1]))
    for month in MONTHS:
        m = re.search(rf"(?<![a-z]){month[:4]}[a-z]*[-_]+((?:19|20)\d\d)", name) \
            or re.search(rf"(?<![a-z]){month[:3]}[-_]+((?:19|20)\d\d)", name)
        if m:
            return f"{month} {m[1]}"
    return ""


class Tables(HTMLParser):
    """Collect table rows with their links, and the heading above each table."""

    def __init__(self):
        super().__init__()
        self.rows, self.heading = [], ""
        self.header, self.row, self.cell, self.in_head = [], None, None, False
        self.title = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table":
            self.header = []
        elif tag in ("h2", "h3"):
            self.title = ""
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = {"text": "", "links": [], "th": tag == "th"}
        elif tag == "br" and self.cell is not None:
            self.cell["text"] += " "
        elif tag == "a" and self.cell is not None and attrs.get("href"):
            self.cell["links"].append(attrs["href"])

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data
        elif self.title is not None:
            self.title += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = clean(self.cell["text"])
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row and all(c["th"] for c in self.row):
                self.header = [c["text"] for c in self.row]
            elif self.row:
                self.rows.append((self.heading, self.header, self.row))
            self.row = None
        elif tag in ("h2", "h3") and self.title is not None:
            self.heading, self.title = clean(self.title), None


def year_pages(html):
    """Yearly pages linked from the index, e.g. Brevet-1958-20967 or Brevets-2026."""
    found = {}
    for href in re.findall(r'href=["\']([^"\'#]+)["\']', html):
        m = re.fullmatch(r"Brevets?-((?:19|20)\d\d)(?:-[\w-]+)?", href.removeprefix(SITE))
        if m:
            found[urljoin(SITE, href)] = int(m[1])
    return dict(sorted(found.items(), key=lambda kv: (kv[1], kv[0])))


def link_kind(url, column):
    name = ascii_fold(unquote(urlparse(url).path.rsplit("/", 1)[-1]))
    column = ascii_fold(column)
    if "corrig" in column:
        return "corrige"
    return "corrige" if re.match(r"corr?ig|cor_", name) and "sujet" not in column else "sujet"


def parse_year(html, page_url, year):
    parser = Tables()
    parser.feed(html)
    exams = []
    for heading, header, row in parser.rows:
        texts, links = [], []
        for i, cell in enumerate(row):
            column = header[i] if i < len(header) else ""
            files = [urljoin(SITE, h) for h in cell["links"]
                     if h.rsplit(".", 1)[-1].lower() in FORMATS]
            for url in files:
                links.append({"kind": link_kind(url, column),
                              "format": url.rsplit(".", 1)[-1].lower(), "url": url})
            if not files and cell["text"]:
                is_date = "session" in ascii_fold(column) or split_date(cell["text"]) == ("", cell["text"])
                texts.append((is_date, cell["text"]))
        if not links:
            continue
        session = next((t for is_date, t in texts if is_date), "")
        location = next((t for is_date, t in texts if not is_date), "")
        if ascii_fold(location).startswith("autre corrige") and exams:
            exams[-1]["links"] += [{**l, "kind": "corrige"} for l in links]
            continue
        if not session:
            location, session = split_date(location)
        if not session:
            session = date_from_name(links[0]["url"])
        # Late sessions are listed under the previous year (e.g. March 2005 under 2004).
        dates = [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", session)]
        listed, year_held = year, next((y for y in dates if y in (year, year + 1)), year)
        exams.append({"year": year_held, "listed_year": listed, "series": heading, "location": location, "session": session,
                      "page_url": page_url, "links": links})
    return exams


def is_compilation(exam):
    """Whole-year files repeat the individual exams."""
    text = ascii_fold(exam["location"])
    names = " ".join(ascii_fold(l["url"].rsplit("/", 1)[-1]) for l in exam["links"])
    return bool(re.search(r"integrale|annee (complete|\d{4})|tous les sujets|l.annee", text)
                or re.search(r"annee|integrale|(^| )brevet_\d{4}[-_.]", names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="download the HTML pages again")
    args = parser.parse_args()
    client = Client()

    def page(url):
        path = PAGES / (urlparse(url).path.strip("/") + ".html")
        if args.refresh or not path.exists():
            _, body, _ = client.get(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        return path.read_text(encoding="utf8")

    exams = []
    for url, year in year_pages(page(INDEX)).items():
        rows = parse_year(page(url), url, year)
        print(f"{year} {url.rsplit('/', 1)[-1]}: {len(rows)} rows", flush=True)
        exams += rows
    for exam in exams:
        exam["compilation"] = is_compilation(exam)
    write_jsonl(CATALOG, exams)
    print(f"{len(exams)} exams in {CATALOG}")


if __name__ == "__main__":
    main()
