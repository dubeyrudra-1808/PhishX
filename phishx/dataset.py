"""Build the data splits from data/raw. Run: python -m phishx.dataset

Splits follow collection date, and a URL in an earlier split is removed from later ones.
  train    up to Aug 2025    PhreshPhish, Common Crawl
  val      Sep 2025          the same sources; used for every choice and threshold
  test     Oct to Dec 2025   the same sources
  fresh    2026              PhishTank, Common Crawl; looked at during development
  final    2026 pages        Phishing.Database (undated), another Common Crawl month; not used for any choice
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from phishx.urls import InvalidURL, canonical, is_shared_platform, parse, registered_domain

RAW, OUT = Path("data/raw"), Path("data/processed")
VAL_START, TEST_START = "2025-09-01", "2025-10-01"
MAX_PER_SITE = 20  # stops one large site or campaign from dominating a class
BENIGN_ROWS = 150_000  # shortcut: per source, so training fits an 8 GB laptop; raise it on a larger machine
WORKERS = 2


def _parse_chunk(urls: list[str]) -> list[tuple[str, str] | None]:
    out = []
    for raw in urls:
        try:
            url = parse(raw)
            out.append((canonical(url), registered_domain(url.host)))
        except InvalidURL:
            out.append(None)
    return out


def load(urls, label: int, dates, source: str) -> pd.DataFrame:
    urls = [str(u) for u in urls]
    chunks = [urls[i : i + 20_000] for i in range(0, len(urls), 20_000)]
    with ProcessPoolExecutor(WORKERS) as pool:
        parsed = [p for chunk in pool.map(_parse_chunk, chunks) for p in chunk]
    df = pd.DataFrame({"parsed": parsed, "date": dates}).dropna(subset="parsed")
    df[["url", "site"]] = df.pop("parsed").tolist()
    return df.assign(date=df.date.astype(str).str[:10], label=label, source=source)


def combine(*parts: pd.DataFrame) -> pd.DataFrame:
    """Merge sources, drop URLs with both labels, cap rows per site, and add benign home pages.

    Home pages are added because the PhreshPhish benign rows almost never include one.
    """
    df = pd.concat(parts)
    df = df[df.groupby("url").label.transform("nunique") == 1].drop_duplicates("url")
    df = df.sample(frac=1, random_state=0).groupby(["site", "label"]).head(MAX_PER_SITE)
    home = df[df.label == 0].assign(url=lambda d: d.url.str.split("/", n=1).str[0])
    home = home[~home.url.isin(df.url[df.label == 1])]
    return pd.concat([df, home]).drop_duplicates("url")


def depth(df: pd.DataFrame) -> pd.Series:
    return df.url.str.count("/").clip(upper=3)


def on_platform(df: pd.DataFrame) -> pd.Series:
    """Whether each site is a customer page on shared hosting, such as name.github.io."""
    return df.site.map({s: is_shared_platform(s) for s in df.site.unique()})


def match_strata(df: pd.DataFrame, benign_per_phish: int) -> pd.DataFrame:
    """The same class ratio at each path depth, on and off shared hosting, so neither gives the class away."""
    parts = []
    for _, g in df.groupby([on_platform(df), depth(df)]):
        benign, phish = g[g.label == 0], g[g.label == 1]
        n = min(len(phish), len(benign) // benign_per_phish)
        parts += [benign.sample(n * benign_per_phish, random_state=0), phish.sample(n, random_state=0)]
    return pd.concat(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    phresh = pd.concat(pd.read_parquet(RAW / f"{s}_urls.parquet", columns=["url", "label", "date"])
                       for s in ("train", "test"))  # fmt: skip
    phresh = pd.concat(load(g.url, int(name == "phish"), g.date, "phreshphish") for name, g in phresh.groupby("label"))
    crawls = {}
    for name in ("train", "val", "test", "final"):
        raw = pd.read_parquet(RAW / f"crawl_{name}.parquet")
        raw = raw.sample(min(len(raw), 2 * BENIGN_ROWS), random_state=0)
        crawls[name] = load(raw.url, 0, raw.date, "crawl").sample(frac=1, random_state=0)
        crawls[name] = crawls[name].groupby("site").head(MAX_PER_SITE)
    hosted = {}
    for name in crawls:
        raw = pd.read_parquet(RAW / f"platforms_{name}.parquet")
        hosted[name] = load(raw.url, 0, raw.date, "platforms")
    tank = pd.read_csv(RAW / "phishtank.csv.gz")
    tank = load(tank.url, 1, tank.submission_time, "phishtank")
    fresh_crawl = pd.read_parquet(RAW / "crawl_fresh.parquet")
    feed = (RAW / "phishing_database.txt").read_text(encoding="utf-8", errors="replace").split()

    period = {
        "train": phresh[phresh.date < VAL_START],
        "val": phresh[(phresh.date >= VAL_START) & (phresh.date < TEST_START)],
        "test": phresh[phresh.date >= TEST_START],
    }
    for n, p in period.items():
        benign = p[p.label == 0]
        period[n] = pd.concat([p[p.label == 1], benign.sample(min(len(benign), BENIGN_ROWS), random_state=0)])
    size = {n: int((p.label == 0).sum()) for n, p in period.items()}
    feed = load(feed, 1, "undated", "phishing_database")
    # Crawled pages are only presumed benign, so drop hosted sites that any phishing source lists.
    bad = {*phresh.site[phresh.label == 1], *tank.site, *feed.site}
    hosted = {n: h[~h.site.isin(bad)] for n, h in hosted.items()}
    splits = {
        n: combine(p, crawls[n].sample(min(size[n], len(crawls[n])), random_state=0), hosted[n])
        for n, p in period.items()
    }
    splits["fresh"] = combine(tank[tank.date >= "2026-01-01"], load(fresh_crawl.url, 0, fresh_crawl.date, "crawl"))
    splits["final"] = combine(feed, crawls["final"], hosted["final"])
    splits["final"] = splits["final"][~splits["final"].url.isin(tank.url)]
    seen = set()
    ratio = {"val": 3, "test": 1, "fresh": 1, "final": 1}
    train_sites = set(splits["train"].site)
    for name, df in splits.items():
        df = df[~df.url.isin(seen)]
        seen |= set(df.url)
        if name in ratio:
            df = match_strata(df, ratio[name])
        df = df.assign(seen_site=df.site.isin(train_sites)).sample(frac=1, random_state=0)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        counts = df.groupby(["label", "source"]).size().to_dict()
        print(
            name, counts, f"{df.site.nunique()} sites, {df.seen_site.mean():.0%} of rows on a training site", flush=True
        )


if __name__ == "__main__":
    main()
