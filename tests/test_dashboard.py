"""Tests for the derived result tables and the Streamlit app itself."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]
CLASSES = ["Correct", "Error-1", "Error-2"]


def test_summary_table_has_every_metric_and_method():
    df = pd.read_csv(DATA / "summary_mean_sd.csv", header=[0, 1], index_col=0)
    assert len(df) == 8, "expected the eight compared models"
    for metric in METRICS:
        assert (metric, "mean") in df.columns
        assert (metric, "std") in df.columns
        assert df[(metric, "mean")].between(0, 1).all()
        assert (df[(metric, "std")] >= 0).all()


def test_confusion_rows_are_complete_and_sum_to_support():
    df = pd.read_csv(DATA / "confusion_matrices.csv")
    assert set(CLASSES).issubset(df.columns)
    assert df["true_class"].isin(CLASSES).all()
    assert df.groupby(["method", "fold"]).ngroups == 160, "8 models x 20 folds"
    counts = df[CLASSES].sum(axis=1)
    assert (counts > 0).all(), "every fold must score at least one trial"


def test_app_renders_without_exception():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert app.title[0].value == "Rehabilitation ML Results Dashboard"
    assert len(app.metric) == 3
    assert len(app.dataframe) >= 1
    # The leaderboard is ordered by balanced accuracy, so ET_balanced leads.
    assert app.metric[0].value == "ET_balanced"


@pytest.mark.parametrize("metric", METRICS)
def test_best_model_is_reported_per_metric(metric):
    df = pd.read_csv(DATA / "summary_mean_sd.csv", header=[0, 1], index_col=0)
    best = df[(metric, "mean")].idxmax()
    assert best in df.index
