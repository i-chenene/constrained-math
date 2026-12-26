"""Stage 2: download the source files listed in the catalog.

LaTeX is preferred, then ZIP (LaTeX with figures), then PDF. Files are kept
byte for byte. data/raw/manifest.jsonl records URL, checksum and dates, so an
interrupted run resumes where it stopped.
"""
import argparse
import json
import urllib.error
from collections import defaultdict
from datetime import datetime, timezone
from itertools import zip_longest
from urllib.parse import unquote, urlparse

from .common import RAW, Client, read_jsonl, sha256, write_jsonl
from .crawl import CATALOG

FILES = RAW / "files"
MANIFEST = RAW / "manifest.jsonl"
PREFERENCE = ("tex", "zip", "pdf")


def preferred(links, kind):
    links = [l for l in links if l["kind"] == kind]
    for fmt in PREFERENCE:
        chosen = [l for l in links if l["format"] == fmt]
        if chosen:
            return chosen
    return []


def plan(catalog):
    """Unique files to fetch, subjects first, alternating years so a partial run stays balanced."""
    tasks, seen = [], set()
    for kind in ("sujet", "corrige"):
        years = defaultdict(list)
        for exam in catalog:
            if exam["compilation"]:
                continue
            for link in preferred(exam["links"], kind):
                if link["url"] not in seen:
                    seen.add(link["url"])
                    years[exam["listed_year"]].append(
                        {**link, "listed_year": exam["listed_year"]})
        for group in zip_longest(*years.values()):
            tasks += [t for t in group if t]
    return tasks


def local_path(task):
    return FILES / str(task["listed_year"]) / unquote(urlparse(task["url"]).path.rsplit("/", 1)[-1])


def run(tasks, client, manifest_path=MANIFEST, refresh=False, log=print):
    manifest = {row["url"]: row for row in read_jsonl(manifest_path)}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    with open(manifest_path, "a", encoding="utf8", newline="\n") as out:
        for i, task in enumerate(tasks, 1):
            path, old = local_path(task), manifest.get(task["url"])
            current = old and path.exists() and sha256(path.read_bytes()) == old["sha256"]
            if current and not refresh:
                continue
            try:
                status, body, headers = client.get(
                    task["url"], old["last_modified"] if current else None)
            except (urllib.error.URLError, OSError) as e:
                failures.append({**task, "error": str(e)})
                log(f"FAILED {task['url']}: {e}")
                continue
            if status == 304:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            tmp.write_bytes(body)
            tmp.replace(path)
            row = {**task, "path": path.relative_to(RAW).as_posix(), "bytes": len(body),
                   "sha256": sha256(body), "last_modified": headers.get("Last-Modified"),
                   "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            manifest[task["url"]] = row
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i % 100 == 0:
                log(f"{i}/{len(tasks)}")
    write_jsonl(manifest_path, sorted(manifest.values(), key=lambda r: (r["listed_year"], r["url"])))
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="ask the server whether files changed since the last run")
    parser.add_argument("--limit", type=int, help="only process the first files of the plan")
    args = parser.parse_args()
    tasks = plan(read_jsonl(CATALOG))[:args.limit]
    print(f"{len(tasks)} files planned", flush=True)
    failures = run(tasks, Client(), refresh=args.refresh, log=lambda m: print(m, flush=True))
    write_jsonl(RAW / "failures.jsonl", failures)
    print(f"done, {len(failures)} failures")


if __name__ == "__main__":
    main()
