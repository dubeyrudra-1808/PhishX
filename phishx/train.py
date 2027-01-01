"""Train the candidates, compare them, and save the full model. Run: python -m phishx.train [--final]

Early stopping and thresholds use only the validation month. --final also scores the final set.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

from phishx.dataset import OUT, RAW, WORKERS, depth, on_platform
from phishx.features import extract
from phishx.model import FEATURES, HASHER, MODEL_DIR, hash_text
from phishx.popularity import Popularity, build

FALSE_ALARM_TARGETS = {"phishing": 0.002, "suspicious": 0.02}
LGB_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.08, num_leaves=63, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, num_threads=WORKERS, seed=0,
                  deterministic=True, force_row_wise=True, verbosity=-1)  # fmt: skip


def _featurize(urls: list[str]):
    return np.array([extract(u) for u in urls], dtype=np.float32), HASHER.transform(map(hash_text, urls))


def featurize(df: pd.DataFrame, popularity: Popularity):
    urls = df.url.tolist()
    with ProcessPoolExecutor(WORKERS) as pool:
        dense, sparse = zip(*pool.map(_featurize, (urls[i : i + 10_000] for i in range(0, len(urls), 10_000))),
                            strict=True)  # fmt: skip
    ranks = np.array([popularity(s) for s in df.site], dtype=np.float32)
    return np.column_stack([np.vstack(dense), ranks]), sp.vstack(sparse, format="csr")


def host_only(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(url=df.url.str.split("/", n=1).str[0])


def padded(df: pd.DataFrame) -> pd.DataFrame:
    """A cheap attack: harmless words in front of the path."""
    path = df.url.str.partition("/")[2]
    return df.assign(url=host_only(df).url + "/garden-recipes/news-archive/garden-recipes/" + path)


def balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """Equal total weight for both classes at each path depth, on and off shared hosting."""
    d = depth(df) + 10 * on_platform(df)
    return (d.groupby(d).transform("size") / (2 * df.groupby([d, "label"]).url.transform("size"))).to_numpy()


def fit_text(X, y, w) -> SGDClassifier:
    return SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=8, tol=None, random_state=0).fit(X, y, sample_weight=w)


def threshold_at(y, score, false_alarms: float) -> float:
    """Lowest threshold that flags at most this share of benign rows."""
    return float(np.nextafter(np.quantile(score[y == 0], 1 - false_alarms, method="higher"), np.inf))


def metrics(y, score, thresholds: dict) -> dict:
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    out = {"auc": roc_auc_score(y, score), "recall_at_1%_false_alarms": tpr[np.searchsorted(fpr, 0.01, "right") - 1]}
    for name, t in thresholds.items():
        out[f"{name}_caught"] = float((score[y == 1] >= t).mean())
        out[f"{name}_false_alarms"] = float((score[y == 0] >= t).mean())
    return out


def report(df: pd.DataFrame, score, thresholds, rounds: int = 100) -> dict:
    """Metrics with 95% intervals from resampling whole sites, because URLs on one site are not independent."""
    y, rows = df.label.to_numpy(), list(df.groupby("site").indices.values())
    rng, samples = np.random.default_rng(0), []
    for _ in range(rounds):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        samples.append(metrics(y[pick], score[pick], thresholds))
    low, high = np.percentile(pd.DataFrame(samples), [2.5, 97.5], axis=0)
    point = metrics(y, score, thresholds)
    return {k: [round(float(x), 4) for x in (point[k], lo, hi)] for k, lo, hi in zip(point, low, high, strict=True)}


def main() -> None:
    names = ["train", "val", "test", "fresh"] + ["final"] * ("--final" in sys.argv)
    sets = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in names}
    MODEL_DIR.mkdir(exist_ok=True)
    build(RAW / "majestic_million.csv", MODEL_DIR / "popularity.npz")
    popularity = Popularity(MODEL_DIR / "popularity.npz")
    data = {n: featurize(df, popularity) for n, df in sets.items()}
    y = {n: df.label.to_numpy() for n, df in sets.items()}
    w, T = balanced_weights(sets["train"]), data["train"][1]
    print("features ready", flush=True)

    # The trees must see text scores for URLs the text model was not fitted on, as they will when serving.
    out_of_fold = np.empty(len(w))
    for a, b in GroupKFold(3).split(w, groups=sets["train"].site):
        out_of_fold[b] = fit_text(T[a], y["train"][a], w[a]).decision_function(T[b])
    text = fit_text(T, y["train"], w)
    text_score = {n: text.decision_function(data[n][1]) for n in names}
    X = {n: np.column_stack([data[n][0], out_of_fold if n == "train" else text_score[n]]) for n in names}
    del T, data
    print("text model ready", flush=True)

    def fit_trees(columns: list[str]) -> lgb.Booster:
        use = [FEATURES.index(c) for c in columns]
        train = lgb.Dataset(X["train"][:, use], y["train"], weight=w, feature_name=columns)
        val = lgb.Dataset(X["val"][:, use], y["val"], reference=train)
        return lgb.train(LGB_PARAMS, train, 1500, [val], callbacks=[lgb.early_stopping(50, verbose=False)])

    scores, model = {"text only": text_score}, None
    for name, dropped in {"no text": "text_score", "no popularity": "popularity_rank", "full": None}.items():
        columns = [f for f in FEATURES if f != dropped]
        model = fit_trees(columns)
        use = [FEATURES.index(c) for c in columns]
        scores[name] = {n: model.predict(X[n][:, use], raw_score=True) for n in names}

    for name, s in scores.items():
        limits = {k: threshold_at(y["val"], s["val"], t) for k, t in FALSE_ALARM_TARGETS.items()}
        for n in ("val", "test", "fresh"):
            row = metrics(y[n], s[n], limits)
            print(f"{name:14} {n:6}", "  ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)

    def serve(df: pd.DataFrame, whole=None) -> np.ndarray:
        """The served score: the worse of the whole address and its host, so a path cannot hide a bad host."""
        parts = [] if whole is None else [whole]
        for part in [host_only(df)] + [df] * (whole is None):
            dense, sparse = featurize(part, popularity)
            parts.append(model.predict(np.column_stack([dense, text.decision_function(sparse)]), raw_score=True))
        return np.maximum(*parts)

    full, results = {n: serve(sets[n], scores["full"][n]) for n in names[1:]}, {}
    limits = {k: threshold_at(y["val"], full["val"], t) for k, t in FALSE_ALARM_TARGETS.items()}
    np.savez(OUT / "scores.npz", **full)  # for experiments/cnn.py
    for n in names[1:]:
        results[n] = report(sets[n], full[n], limits)
    results["test, padded paths"] = report(sets["test"], serve(padded(sets["test"])), limits)
    new = ~sets["test"].seen_site.to_numpy()
    results["test, new sites"] = report(sets["test"][new].reset_index(drop=True), full["test"][new], limits)
    for source, g in sets["test"].reset_index(drop=True).query("label == 0").groupby("source"):
        rates = {k: round(float((full["test"][g.index] >= t).mean()), 4) for k, t in limits.items()}
        print("test false alarms,", source, rates)
    for n in names[2:]:
        hosted = on_platform(sets[n]).to_numpy()
        for where, rows in (("shared hosting", hosted), ("own domain", ~hosted)):
            results[f"{n}, {where}"] = report(sets[n][rows].reset_index(drop=True), full[n][rows], limits)
    for n, r in results.items():
        print(n, r)

    model.save_model(MODEL_DIR / "trees.txt")
    np.savez_compressed(MODEL_DIR / "text.npz", coef=text.coef_[0].astype(np.float32), intercept=text.intercept_)
    meta = {"thresholds": limits, "false_alarm_targets": FALSE_ALARM_TARGETS, "trees": model.best_iteration,
            "rows": {n: len(df) for n, df in sets.items()}, "metrics": results}  # fmt: skip
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    gain = pd.Series(model.feature_importance("gain"), FEATURES).sort_values(ascending=False)
    print("top features:", (gain / gain.sum()).head(8).round(3).to_dict(), "trees:", model.best_iteration)


if __name__ == "__main__":
    main()
