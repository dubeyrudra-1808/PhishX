"""Does a character CNN improve on the shipped model? Run after phishx.train: python experiments/cnn.py

Needs torch. Both models see the same canonical URLs, splits and class weights.
The epoch and the blend weight are chosen on the validation month only.
"""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from phishx.dataset import OUT
from phishx.train import FALSE_ALARM_TARGETS, balanced_weights, metrics, threshold_at

LENGTH, EPOCHS, BATCH = 120, 4, 512
SETS = ("train", "val", "test", "fresh")


def encode(urls: pd.Series) -> np.ndarray:
    out = np.zeros((len(urls), LENGTH), dtype=np.uint8)
    for i, url in enumerate(urls):
        raw = url.lower().encode("ascii", "replace")[:LENGTH]
        out[i, : len(raw)] = np.frombuffer(raw, np.uint8)
    return out


class CharCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(128, 32, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(32, 128, k, padding=k // 2) for k in (3, 5, 7))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        e = self.embed(x).transpose(1, 2)
        return self.head(torch.cat([c(e).relu().amax(2) for c in self.convs], 1)).squeeze(1)


@torch.inference_mode()
def score(model, x) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i : i + 4096]).long()).numpy() for i in range(0, len(x), 4096)])


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    sets = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in SETS}
    x, y = {n: encode(d.url) for n, d in sets.items()}, {n: d.label.to_numpy() for n, d in sets.items()}
    w = balanced_weights(sets["train"]).astype(np.float32)
    w = np.minimum(w, 20)  # a few rare strata have very large weights, which destabilise mini-batches
    shipped = np.load(OUT / "scores.npz")

    def line(name, s):
        limits = {k: threshold_at(y["val"], s["val"], t) for k, t in FALSE_ALARM_TARGETS.items()}
        for n in SETS[1:]:
            print(
                f"{name:12} {n:6}",
                "  ".join(f"{k} {v:.4f}" for k, v in metrics(y[n], s[n], limits).items()),
                flush=True,
            )

    model, rng, best = CharCNN(), np.random.default_rng(0), (0.0, None)
    optimiser = torch.optim.AdamW(model.parameters(), 2e-3)
    steps = EPOCHS * (len(x["train"]) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps)
    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        order = rng.permutation(len(x["train"]))
        for i in range(0, len(order) - BATCH + 1, BATCH):
            b = order[i : i + BATCH]
            logits = model(torch.from_numpy(x["train"][b]).long())
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.from_numpy(y["train"][b]).float(), torch.from_numpy(w[b])
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        val = score(model, x["val"])
        limit = threshold_at(y["val"], val, 0.01)
        recall = float((val[y["val"] == 1] >= limit).mean())
        print(f"epoch {epoch + 1} {time.time() - start:.0f}s val recall at 1% false alarms {recall:.4f}", flush=True)
        if recall > best[0]:
            best = (recall, {k: v.clone() for k, v in model.state_dict().items()})
            torch.save(best[1], OUT / "cnn.pt")
    model.load_state_dict(best[1])
    cnn = {n: score(model, x[n]) for n in SETS[1:]}
    line("shipped", shipped)
    line("cnn", cnn)

    def blend(a):
        return {n: a * cnn[n] + (1 - a) * shipped[n] for n in SETS[1:]}

    def recall_on_val(a):
        s = blend(a)["val"]
        return (s[y["val"] == 1] >= threshold_at(y["val"], s, 0.01)).mean()

    a = max(np.linspace(0, 1, 11), key=recall_on_val)
    line(f"blend {a:.1f}", blend(a))


if __name__ == "__main__":
    main()
