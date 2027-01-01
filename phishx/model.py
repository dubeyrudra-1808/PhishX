"""Load the trained model and score URLs. The files are text and plain arrays, never pickles."""

import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from phishx.explain import describe, text_patterns
from phishx.features import NAMES, extract
from phishx.popularity import UNLISTED, Popularity
from phishx.urls import canonical, parse, registered_domain

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FEATURES = [*NAMES, "popularity_rank", "text_score"]
LOOKALIKE, POPULARITY = FEATURES.index("brand_lookalike"), FEATURES.index("popularity_rank")
HOST_LENGTH, LONG_HOST = FEATURES.index("host_length"), 80
HASHER = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**18, alternate_sign=False,
                           lowercase=True, dtype=np.float32)  # fmt: skip


def hash_text(canonical_url: str) -> str:
    """Keep the end of the host, which names its owner. Otherwise harmless padding in front would hide it."""
    host, slash, path = canonical_url.partition("/")
    return f"^{host[-64:]}{slash}{path[:100]}$"


class Model:
    """Raises on any missing or inconsistent file, so a broken deployment cannot serve wrong verdicts."""

    def __init__(self, directory: Path = MODEL_DIR):
        self.meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.trees = lgb.Booster(model_file=directory / "trees.txt")
        self.analyze = HASHER.build_analyzer()
        self.popularity = Popularity(directory / "popularity.npz")
        with np.load(directory / "text.npz", allow_pickle=False) as f:
            self.coef, self.intercept = f["coef"], float(f["intercept"][0])
        if self.trees.feature_name() != FEATURES or len(self.coef) != HASHER.n_features:
            raise ValueError("The model files do not belong together.")

    def _score(self, url: str, rank: float) -> tuple[np.ndarray, np.ndarray]:
        text_score = float((HASHER.transform([hash_text(url)]) @ self.coef)[0]) + self.intercept
        row = np.array([[*extract(url), rank, text_score]], dtype=np.float64)
        return row[0], self.trees.predict(row, pred_contrib=True, num_threads=1)[0]

    def predict(self, raw_url: str) -> dict:
        """Raises InvalidURL for input that is not a public http(s) URL."""
        parsed = parse(raw_url)
        url = canonical(parsed)
        host = url.partition("/")[0]
        rank = self.popularity(registered_domain(parsed.host))
        # Keep the worse of the whole address and its host alone, so a harmless path cannot hide a bad host.
        scored = [(u, *self._score(u, rank)) for u in dict.fromkeys([url, host])]
        used, row, effect = max(scored, key=lambda s: s[2].sum())
        raw = float(effect.sum())  # contributions add up to the raw score
        if not math.isfinite(raw):
            raise ArithmeticError("The model returned a non-finite score.")

        # Two signs too rare in the training data to learn. Either one rules out "safe".
        warnings = []
        if row[LOOKALIKE] and rank >= UNLISTED:
            warnings.append(LOOKALIKE)
        if row[HOST_LENGTH] > LONG_HOST:
            warnings.append(HOST_LENGTH)
        limits = self.meta["thresholds"]
        verdict = "phishing" if raw >= limits["phishing"] else "safe"
        if verdict == "safe" and (raw >= limits["suspicious"] or warnings):
            verdict = "suspicious"

        order = np.abs(effect[:-1])
        order[warnings] = np.inf
        direction = np.sign(effect[FEATURES.index("text_score")])
        patterns = text_patterns(hash_text(used), self.analyze, self.coef, direction)
        return {
            "checked": url,
            "verdict": verdict,
            "score": 1 / (1 + math.exp(-max(-700.0, min(700.0, raw)))),
            "reasons": [
                {"text": describe(FEATURES[i], row[i], parsed.host, patterns), "effect": round(float(effect[i]), 4)}
                for i in np.argsort(-order)[:5]
            ],
        }
