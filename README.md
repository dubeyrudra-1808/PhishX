# PhishX

PhishX reads a link and says whether its address looks like phishing. It never opens the link.
It runs as a small web page and an HTTP API, and it gives the reasons for every verdict.

## Results

The final test uses 88,936 URLs: phishing listed in Phishing.Database (downloaded in January 2027, undated, so some
links are older), and ordinary pages from a July 2026 Common Crawl. No URL in it appears in another split.
It was scored twice: once on a frozen design, and again after a code review found ways to evade that design.
It was never used to choose a model, a feature or a threshold.

| Verdict | Phishing caught | Ordinary pages wrongly flagged |
|---|---|---|
| phishing | 39.7% (38.9 to 40.4) | 0.14% (0.07 to 0.23) |
| phishing or suspicious | 68.4% (67.7 to 69.1) | 2.07% (1.82 to 2.30) |

ROC AUC is 0.943 (0.940 to 0.945). The brackets are 95% intervals from resampling whole sites.
All splits, and results on and off shared hosting, are in `models/metadata.json`.

**What this means in use.** If 1 link in 1,000 is phishing, about 1 in 5 "phishing" verdicts is right, and about
1 in 30 when "suspicious" counts too. An address alone is weak evidence. Use PhishX to warn people or to rank links
for review, not to block links without another check.

### Under attack

An attacker can put harmless words in the path. Adding `/garden-recipes/news-archive/garden-recipes/` to every URL in
the 2025 test set gave this:

| Score used | Caught normally (phishing or suspicious) | Caught with padded paths |
|---|---|---|
| Whole address only | 71.9% | 0.2% |
| **Shipped: worse of whole address and host alone** | **69.6%** | **56.0%** |

Padding in front of the host is handled too: the model reads the last 64 characters of the host, and a host longer than
80 characters is never called safe. Other attacks have not been measured.

### Why not 99.8%?

Version 1 of this project reported 99.8% accuracy. That number did not measure phishing detection:

- Every legitimate URL in its data was a bare `https://domain`, and about 98% of phishing URLs had a path, a trailing
  slash or `http`. The rule "anything that is not a bare https domain is phishing" scored 99.1% on the same test set.
- 90% of its phishing test URLs shared a registered domain with the training set.
- It called Wikipedia articles and `https://google.com/` phishing, and `https://paypa1.com` safe.

Version 2 changes what is measured:

| Problem | Fix |
|---|---|
| The URL's form gave the class away | The model sees only host and path. Scheme, `www.`, query and trailing slash are removed |
| Path depth and hosting gave the class away | Test sets hold the same class ratio at each path depth, on and off shared hosting, and training weights the classes the same way |
| Random split | Splits follow collection date, and a URL appears in only one split |
| One popularity list as "legitimate" | Ordinary pages come from PhreshPhish and random Common Crawl blocks |
| One large site could dominate | At most 20 URLs per site and class, plus the site's home pages |

## Run it

Needs Python 3.11 or later.

```bash
pip install -r requirements.lock
uvicorn phishx.api:app
```

Open http://127.0.0.1:8000. With Docker: `docker build -t phishx . && docker run -p 8000:8000 phishx`.

```bash
curl http://127.0.0.1:8000/v1/check -H "Content-Type: application/json" -d '{"url": "https://paypa1.com"}'
```

The response holds `checked` (the part of the URL the model used), `verdict`, `score` and `reasons`. The score ranks
links. It is not the probability that a page is phishing. Input that is not a public http(s) URL gets status 422.
The server does not start without a complete model, so `GET /healthz` also tells you the model is loaded.

The service has no login and no rate limit. Put a reverse proxy in front of it before exposing it to the internet.

## How it works

1. `phishx/urls.py` parses the link the way a browser does. It handles backslashes, user info, hidden IP addresses and
   international names, and masks email addresses.
2. A logistic regression scores character patterns of 3 to 5 characters.
3. LightGBM combines that score with 21 features, such as hyphens, digits, borrowed brand names and shared hosting, and
   with the site's rank in the Majestic Million.
4. The whole address and the host alone are both scored, and the worse score counts.
5. Two thresholds, set on the validation month for 0.2% and 2% false alarms, turn the score into a verdict.
6. Two rules sit on top, for signs too rare in the training data to learn. An unranked site whose name misspells a known
   brand is never called safe, and neither is a host longer than 80 characters. Together they match 4 of the
   44,468 ordinary pages in the final test. The results above are for the model without these rules.

Reasons come from LightGBM's per-prediction contributions, which add up to the raw score.

### What each part adds

Test set from October 2025 on. These rows score the whole address only, so they compare models, not the final service.

| Model | AUC | Recall at 1% false alarms |
|---|---|---|
| Character patterns only | 0.937 | 60.5% |
| Features and popularity, no character patterns | 0.868 | 21.2% |
| Without popularity | 0.950 | 63.5% |
| **Full model** | **0.956** | **65.0%** |

A character CNN was tried on the data version before this one. It stopped after 2 of 4 epochs for lack of memory. Alone it
reached AUC 0.936. Blended with the full model of that version it moved recall from 65.3% to 66.5%, which does not
justify a second model in production. A full run could do better: `experiments/cnn.py` repeats the trial.

## Limits

- **Phishing on its own domain is hard.** The "phishing" verdict catches 32% of it on the 2025 test set.
- **Hacked and trusted sites.** A phishing page on a hacked site, or in a Google form, often has an ordinary address.
- **`pages.dev` and similar.** Common Crawl holds almost no ordinary pages from some platforms, so false alarms there
  are not measured and are probably higher.
- **Queries are ignored.** The training source has almost none on legitimate URLs, so they cannot be learned fairly.
- **Labels are imperfect.** Crawled pages are presumed legitimate. Hosted sites that appear in a phishing source are
  removed from them, which may make the shared hosting results slightly optimistic.
- **Popularity is a January 2027 snapshot** applied to URLs from 2024 onwards.
- **Brand names** cover about 60 mostly Western brands.
- **Phishing changes.** Retrain and measure again on new data before relying on old numbers.

## Rebuild the model

```bash
pip install -e ".[train,dev]"
python -m phishx.fetch
python -m phishx.dataset
python -m phishx.train --final
pytest
```

An 8 GB laptop is enough. The phishing feeds and the Majestic list change daily, so new numbers will differ slightly.

## Data and licences

| Source | Used for | Terms |
|---|---|---|
| [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish) | Training, validation, test | CC BY 4.0. Its page also says it "should only be used for anti-phishing research" |
| [Common Crawl](https://commoncrawl.org/terms-of-use) | Ordinary pages in all splits | Common Crawl terms of use |
| [Majestic Million](https://majestic.com/reports/majestic-million) | Popularity rank | CC BY 3.0 |
| [PhishTank](https://phishtank.org) | 2026 development check | PhishTank terms |
| [Phishing.Database](https://github.com/Phishing-Database/Phishing.Database) | Final test | MIT |

Collected URLs can contain personal data, so they are not in this repository. Before a commercial launch, ask the
PhreshPhish authors about their research-only note, or retrain without that source.

The code is under the [MIT licence](LICENSE).
