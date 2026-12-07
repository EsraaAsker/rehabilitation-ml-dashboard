# Rehabilitation ML Results Dashboard

![tests](https://github.com/EsraaAsker/rehabilitation-ml-dashboard/actions/workflows/tests.yml/badge.svg)

A small Streamlit app for exploring the derived model-comparison tables from my master's
rehabilitation-ML work: eight classifiers, 20 trial-held-out folds, three squat-quality
classes (Correct, Error-1, Error-2).

The repository deliberately contains no raw sensor or participant data. It ships only the
small derived CSV tables that the experiment pipeline produced, so the dashboard runs on a
fresh clone with no dataset download.

## What it shows

- **Leaderboard.** Accuracy, balanced accuracy and Macro-F1 as mean +/- standard deviation
  across the 20 folds, sorted by balanced accuracy.
- **Confusion matrix.** Any model, either summed over all folds or for a single fold, with
  per-class recall and support and a CSV download.
- **Raw tables.** The full long-format confusion rows, downloadable.

Headline numbers from `data/summary_mean_sd.csv`:

| Model | Accuracy | Balanced accuracy | Macro-F1 |
| --- | --- | --- | --- |
| ET_balanced | 0.845 +/- 0.044 | 0.822 +/- 0.048 | 0.834 +/- 0.047 |
| ET_plain | 0.840 +/- 0.047 | 0.819 +/- 0.046 | 0.829 +/- 0.050 |
| ET_error1_cost | 0.837 +/- 0.055 | 0.815 +/- 0.053 | 0.827 +/- 0.055 |
| HGB | 0.828 +/- 0.046 | 0.811 +/- 0.046 | 0.819 +/- 0.048 |
| RF_balanced | 0.814 +/- 0.053 | 0.818 +/- 0.047 | 0.812 +/- 0.049 |
| SVM_RBF | 0.795 +/- 0.070 | 0.804 +/- 0.073 | 0.793 +/- 0.071 |
| LogReg_balanced | 0.677 +/- 0.045 | 0.703 +/- 0.055 | 0.677 +/- 0.045 |
| Prototype | 0.591 +/- 0.046 | 0.617 +/- 0.057 | 0.594 +/- 0.048 |

The class-cost variant (`ET_error1_cost`) does not beat the plain balanced ExtraTrees model,
which is why the simpler model is the reported baseline in the related repositories.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
python -m pytest -q
```

Six tests cover the derived tables (every metric present and in range, eight models, 160
model-fold groups, no empty folds) and render the whole app with Streamlit's `AppTest`, so a
broken chart or a missing column fails CI instead of shipping.

## Related repositories

- [kneepad-correct-wrong-classification](https://github.com/EsraaAsker/kneepad-correct-wrong-classification)
  produces the fold metrics behind these tables.
- [squat-error-diagnostics](https://github.com/EsraaAsker/squat-error-diagnostics) explains why
  Error-1 is harder than Error-2.
- [time-series-leakage-audit](https://github.com/EsraaAsker/time-series-leakage-audit) documents
  the evaluation-protocol checks that make these numbers leakage-safe.

## Limitations

The tables are derived summaries from a research prototype on wearable rehabilitation data,
not a clinical validation. Fold scores are trial-level aggregates; the dashboard visualises
them, it does not recompute any model.
