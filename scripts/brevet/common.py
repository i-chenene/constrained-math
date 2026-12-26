"""Paths, JSONL helpers and a polite HTTP client shared by every stage."""
import hashlib
import json
import time
import urllib.error
import urllib.request
import urllib.robotparser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ANNOTATIONS = DATA / "annotations"
REPORTS = ROOT / "reports"

SITE = "https://www.apmep.fr/"
INDEX = SITE + "Annales-du-Brevet-des-colleges"
USER_AGENT = "research-dataset-builder/1.0"
MIN_DELAY = 1.1  # seconds between request starts; robots.txt asks for 1


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Client:
    """Sequential client: one request at a time, robots.txt respected, backoff on errors."""

    def __init__(self, delay=MIN_DELAY, retries=4, opener=urllib.request.urlopen, sleep=time.sleep):
        self.retries, self.opener, self.sleep = retries, opener, sleep
        self.delay, self.last, self.robots = delay, 0.0, None

    def load_robots(self):
        self.robots = urllib.robotparser.RobotFileParser()
        _, body, _ = self._request(SITE + "robots.txt", {})
        self.robots.parse(body.decode("utf8", "replace").splitlines())
        self.delay = max(self.delay, self.robots.crawl_delay(USER_AGENT) or 0)

    def get(self, url, modified=None):
        """Return (status, body, headers). Status 304 means the local copy is current."""
        if self.robots is None:
            self.load_robots()
        if not self.robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"robots.txt disallows {url}")
        return self._request(url, {"If-Modified-Since": modified} if modified else {})

    def _request(self, url, headers):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
        for attempt in range(self.retries + 1):
            self.sleep(max(0.0, self.last + self.delay - time.monotonic()))
            self.last = time.monotonic()
            try:
                with self.opener(request, timeout=60) as r:
                    body = r.read()
                    expected = r.headers.get("Content-Length")
                    if expected and int(expected) != len(body):
                        raise OSError(f"truncated body for {url}")
                    return r.status, body, dict(r.headers)
            except urllib.error.HTTPError as e:
                if e.code == 304:
                    return 304, b"", dict(e.headers)
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                wait = e.headers.get("Retry-After", "") if e.headers else ""
                self.sleep(int(wait) if wait.isdigit() else 5 * 2 ** attempt)
            except OSError:
                if attempt == self.retries:
                    raise
                self.sleep(5 * 2 ** attempt)
