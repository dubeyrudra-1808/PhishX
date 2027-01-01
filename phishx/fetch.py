"""Download the public source data into data/raw. Run: python -m phishx.fetch

PhreshPhish and Common Crawl are pinned to fixed versions. The phishing feeds and the Majestic list
change daily, so a later download gives different rows.
Only URL lists are read. Nothing here opens a collected URL.
"""

import io
import json
import random
import re
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from phishx.dataset import MAX_PER_SITE, RAW

CRAWLS = {
    "train": ["CC-MAIN-2024-38", "CC-MAIN-2025-08", "CC-MAIN-2025-30"],
    "val": ["CC-MAIN-2025-38"],
    "test": ["CC-MAIN-2025-47"],
    "final": ["CC-MAIN-2026-30"],
    "fresh": ["CC-MAIN-2026-51"],
}
CRAWL_BASE = "https://data.commoncrawl.org/cc-index/collections/{}/indexes/"
# Phishing often sits on these hosts, and a random crawl sample holds few of their ordinary pages.
PLATFORMS = (
    "github.io gitlab.io pages.dev workers.dev r2.dev vercel.app netlify.app web.app firebaseapp.com webflow.io "
    "weebly.com weeblysite.com wixsite.com blogspot.com wordpress.com glitch.me herokuapp.com gitbook.io "
    "myshopify.com square.site onrender.com replit.app surge.sh azurewebsites.net duckdns.org notion.site"
).split()
PHRESH = "https://huggingface.co/{}datasets/phreshphish/phreshphish/{}/eca603e0ecd4f698f8d4d226c088659e72681239"
FILES = {
    "phishtank.csv.gz": "https://data.phishtank.com/data/online-valid.csv.gz",
    "phishing_database.txt": "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE/phishing-links-ACTIVE1.txt",
    "majestic_million.csv": "https://downloads.majestic.com/majestic_million.csv",
}


SESSION = requests.Session()
SESSION.headers["User-Agent"] = "url-dataset-builder/1.0"


def get(url: str, **kwargs) -> requests.Response:
    for attempt in range(8):
        try:
            r = SESSION.get(url, timeout=90, headers=kwargs)
            if r.ok:
                return r
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"Download failed: {url}")


def thin(rows: list[tuple[str, str]], seed: str) -> list[tuple[str, str]]:
    """A random few rows per host. The index is sorted, so taking the first ones would be skewed."""
    rows = list(dict(rows).items())
    random.Random(seed).shuffle(rows)
    seen: Counter = Counter()
    kept = []
    for url, date in rows:
        host = url.split("/", 3)[2]
        seen[host] += 1
        if seen[host] <= MAX_PER_SITE:
            kept.append((url, date))
    return kept


def crawl_block(crawl: str, part: int, size: int = 400_000) -> list[tuple[str, str]]:
    """HTML pages that answered 200, from a random place in one of the crawl's 300 index files."""
    url = CRAWL_BASE.format(crawl) + f"cdx-{part:05d}.gz"
    total = int(requests.head(url, timeout=60).headers["Content-Length"])
    start = random.Random(f"{crawl}{part}").randrange(total - size)
    buf, text = get(url, Range=f"bytes={start}-{start + size - 1}").content, b""
    while (i := buf.find(b"\x1f\x8b\x08")) >= 0:  # the index is many small gzip members
        member = zlib.decompressobj(31)
        try:
            text += member.decompress(buf[i:])
        except zlib.error:
            buf = buf[i + 3 :]
            continue
        if not member.eof:
            break
        buf = member.unused_data
    return html_rows(text, f"{crawl}{part}")


def html_rows(text: bytes, seed: str) -> list[tuple[str, str]]:
    rows = []
    for line in text.decode("utf-8", "replace").splitlines():
        m = re.match(r"\S+ (\d{8})\d* (\{.*\})$", line)
        if m:
            d = json.loads(m[2])
            if d.get("status") == "200" and d.get("mime-detected", d.get("mime")) in (
                "text/html",
                "application/xhtml+xml",
            ):
                day = m[1]
                rows.append((d["url"], f"{day[:4]}-{day[4:6]}-{day[6:]}"))
    return thin(rows, seed)


def platform_rows(crawl: str, blocks: int = 4) -> list[tuple[str, str]]:
    """Random blocks of each platform's pages, found by reading the crawl's sorted block list once."""
    base = CRAWL_BASE.format(crawl)
    prefixes = [(",".join(reversed(p.split("."))) + ",").encode() for p in PLATFORMS]
    found: dict[bytes, list[bytes]] = {p: [] for p in prefixes}
    previous = b""
    with SESSION.get(base + "cluster.idx", timeout=90, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines(1 << 20):
            # Each line names only the first page of a block, so a platform can begin inside the block before.
            for p in prefixes:
                if line.startswith(p):
                    found[p].append(line)
                if previous < p < line:
                    found[p].append(previous)
            previous = line
    rows = []
    for prefix, lines in found.items():
        for line in random.Random(f"{crawl}{prefix}").sample(lines, min(blocks, len(lines))):
            _, part, offset, length, *_ = line.split(b"\t")
            last = int(offset) + int(length) - 1
            data = get(base + part.decode(), Range=f"bytes={int(offset)}-{last}").content
            text = b"\n".join(x for x in zlib.decompress(data, 31).split(b"\n") if x.startswith(prefix))
            rows += html_rows(text, f"{crawl}{prefix}{last}")
            time.sleep(0.5)
    return rows


def platforms(split: str) -> None:
    rows = [r for c in CRAWLS[split] for r in platform_rows(c)]
    df = pd.DataFrame(rows, columns=["url", "date"]).drop_duplicates("url")
    df.to_parquet(RAW / f"platforms_{split}.parquet", index=False)
    print(f"platforms_{split}", len(df), flush=True)


def crawl(split: str) -> None:
    jobs = [(c, p) for c in CRAWLS[split] for p in range(300)]
    with ThreadPoolExecutor(4) as pool:  # Common Crawl blocks clients that ask faster
        rows = [r for block in pool.map(lambda j: crawl_block(*j), jobs) for r in block]
    df = pd.DataFrame(rows, columns=["url", "date"]).drop_duplicates("url")
    df.to_parquet(RAW / f"crawl_{split}.parquet", index=False)
    print(f"crawl_{split}", len(df), flush=True)


class RemoteFile(io.RawIOBase):
    """Lets pyarrow read single columns over HTTP, so the 190 GB of page HTML is never downloaded."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = get(self.url, Range=f"bytes={self.pos}-{self.pos + n - 1}").content
        self.pos += len(data)
        return data


def phreshphish() -> None:
    listing = get(PHRESH.format("api/", "revision") + "?blobs=true").json()["siblings"]
    for split in ("train", "test"):
        tables = []
        for f in sorted(
            (f for f in listing if f["rfilename"].startswith(f"data/{split}-")), key=lambda f: f["rfilename"]
        ):
            remote = RemoteFile(f"{PHRESH.format('', 'resolve')}/{f['rfilename']}", f["size"])
            tables.append(pq.read_table(pa.PythonFile(remote, mode="r"), columns=["url", "label", "date"]))
        pq.write_table(pa.concat_tables(tables), RAW / f"{split}_urls.parquet")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (RAW / name).exists():
            (RAW / name).write_bytes(get(url).content)
    if not (RAW / "test_urls.parquet").exists():
        phreshphish()
    for split in CRAWLS:
        if not (RAW / f"crawl_{split}.parquet").exists():
            crawl(split)
        if split != "fresh" and not (RAW / f"platforms_{split}.parquet").exists():
            platforms(split)


if __name__ == "__main__":
    main()
