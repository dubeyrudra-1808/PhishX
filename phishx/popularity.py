"""Site popularity from the Majestic Million (CC BY 3.0, https://majestic.com/reports/majestic-million)."""

import hashlib
from pathlib import Path

import numpy as np

UNLISTED = 7.0  # log10 rank given to sites outside the top million


def _key(site: str) -> int:
    return int.from_bytes(hashlib.blake2b(site.encode(), digest_size=8).digest(), "big")


class Popularity:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as f:
            self.keys, self.ranks = f["keys"], f["ranks"]

    def __call__(self, site: str) -> float:
        """log10 of the site's rank: 0 is the most linked site, 7 means not listed."""
        key = np.uint64(_key(site))
        i = int(np.searchsorted(self.keys, key))
        return float(self.ranks[i]) if i < len(self.keys) and self.keys[i] == key else UNLISTED


def build(csv_path: Path, out: Path) -> None:
    import pandas as pd

    df = pd.read_csv(csv_path, usecols=["GlobalRank", "Domain"]).dropna()
    keys = np.array([_key(d.lower()) for d in df.Domain], dtype=np.uint64)
    order = np.argsort(keys)
    # Two decimals of log rank are enough, and they compress well.
    ranks = np.log10(df.GlobalRank.to_numpy()).round(2).astype(np.float16)
    np.savez_compressed(out, keys=keys[order], ranks=ranks[order])
