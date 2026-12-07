"""Streamlit dashboard for the derived rehabilitation-ML result tables.

The app reads only the small, already-derived CSV tables in ``data/``. Raw
sensor recordings and participant data are never bundled with the repository.
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"
SUMMARY_FILE = "summary_mean_sd.csv"
CONFUSION_FILE = "confusion_matrices.csv"

METRICS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "macro_f1": "Macro-F1",
}
CLASS_ORDER = ["Correct", "Error-1", "Error-2"]

st.set_page_config(page_title="Rehabilitation ML Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def load_summary(path: str) -> pd.DataFrame:
    """Turn the two-row header of summary_mean_sd.csv into tidy columns."""
    raw = pd.read_csv(path, header=[0, 1], index_col=0)
    out = pd.DataFrame({"method": raw.index.astype(str)})
    for metric in METRICS:
        out[f"{metric}_mean"] = raw[(metric, "mean")].to_numpy(dtype=float)
        out[f"{metric}_std"] = raw[(metric, "std")].to_numpy(dtype=float)
    return out.sort_values("balanced_accuracy_mean", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_confusions(path: str) -> pd.DataFrame:
    """Long-format confusion rows: one row per (method, fold, true class)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for label in CLASS_ORDER:
        df[label] = df[label].astype(int)
    df["fold"] = df["fold"].astype(int)
    return df


def matrix_for(confusions: pd.DataFrame, method: str, fold: int | None) -> pd.DataFrame:
    """Sum the chosen folds of one method into a true-by-predicted matrix."""
    rows = confusions[confusions["method"] == method]
    if fold is not None:
        rows = rows[rows["fold"] == fold]
    matrix = rows.groupby("true_class")[CLASS_ORDER].sum()
    return matrix.reindex(CLASS_ORDER).fillna(0).astype(int)


def recall_table(matrix: pd.DataFrame) -> pd.DataFrame:
    """Per-class recall and support from a confusion matrix."""
    support = matrix.sum(axis=1)
    hits = pd.Series(
        [matrix.loc[label, label] if label in matrix.columns else 0 for label in matrix.index],
        index=matrix.index,
    )
    return pd.DataFrame(
        {
            "class": matrix.index,
            "support": support.to_numpy(),
            "correct": hits.to_numpy(),
            "recall": (hits / support.replace(0, pd.NA)).fillna(0.0).round(4).to_numpy(),
        }
    )


def leaderboard_chart(summary: pd.DataFrame) -> alt.LayerChart:
    """Grouped bars with a mean +/- standard-deviation error bar per metric."""
    records = [
        {"method": row["method"], "metric": label, "mean": row[f"{key}_mean"], "std": row[f"{key}_std"]}
        for _, row in summary.iterrows()
        for key, label in METRICS.items()
    ]
    long = pd.DataFrame(records)
    base = alt.Chart(long).encode(
        x=alt.X("metric:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mean:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
        xOffset=alt.XOffset("method:N", sort=summary["method"].tolist()),
        color=alt.Color("method:N", title="Model", sort=summary["method"].tolist()),
    )
    bars = base.mark_bar(opacity=0.85)
    error = base.mark_errorbar().encode(y="mean:Q", yError="std:Q")
    return (bars + error).properties(height=380)


def confusion_chart(matrix: pd.DataFrame) -> alt.Chart:
    """Heatmap of a single confusion matrix."""
    long = matrix.reset_index().melt(id_vars="true_class", var_name="predicted", value_name="count")
    long["share"] = long["count"] / long.groupby("true_class")["count"].transform("sum")
    return (
        alt.Chart(long)
        .mark_rect()
        .encode(
            x=alt.X("predicted:N", title="Predicted", sort=CLASS_ORDER),
            y=alt.Y("true_class:N", title="True", sort=CLASS_ORDER),
            color=alt.Color("share:Q", title="Row share", scale=alt.Scale(domain=[0, 1], scheme="blues")),
            tooltip=[
                alt.Tooltip("true_class:N", title="True"),
                alt.Tooltip("predicted:N", title="Predicted"),
                alt.Tooltip("count:Q", title="Trials"),
                alt.Tooltip("share:Q", title="Row share", format=".2f"),
            ],
        )
        .properties(height=260, width=320)
    )


def main() -> None:
    st.title("Rehabilitation ML Results Dashboard")
    st.caption(
        "Interactive view of derived, leakage-safe evaluation outputs from the master's "
        "practical rehabilitation ML projects: 8 models, 20 trial-held-out folds, "
        "3 squat-quality classes."
    )

    summary_path = DATA_DIR / SUMMARY_FILE
    confusion_path = DATA_DIR / CONFUSION_FILE

    missing = [p.name for p in (summary_path, confusion_path) if not p.exists()]
    if missing:
        st.info(
            "Add the derived CSV result files to the `data/` folder to populate the "
            "dashboard. Missing: " + ", ".join(f"`{name}`" for name in missing)
        )
        return

    summary = load_summary(str(summary_path))
    confusions = load_confusions(str(confusion_path))

    best = summary.iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Best model (balanced accuracy)", best["method"], f"{best['balanced_accuracy_mean']:.3f}")
    col2.metric("Models compared", len(summary))
    col3.metric("Folds", int(confusions["fold"].nunique()))

    st.subheader("Model leaderboard")
    display = summary.copy()
    for metric, label in METRICS.items():
        display[label] = display.apply(
            lambda row, m=metric: f"{row[f'{m}_mean']:.3f} +/- {row[f'{m}_std']:.3f}", axis=1
        )
    st.dataframe(display[["method", *METRICS.values()]], hide_index=True)
    st.altair_chart(leaderboard_chart(summary), use_container_width=True)

    st.subheader("Confusion matrix")
    left, right = st.columns([1, 2])
    method = left.selectbox("Model", options=summary["method"].tolist())
    folds = sorted(confusions["fold"].unique().tolist())
    fold_choice = right.selectbox("Fold", options=["All folds"] + [f"Fold {f}" for f in folds])
    fold = None if fold_choice == "All folds" else int(fold_choice.split()[-1])

    matrix = matrix_for(confusions, method, fold)
    left2, right2 = st.columns([1, 1])
    right2.altair_chart(confusion_chart(matrix), use_container_width=False)
    left2.dataframe(recall_table(matrix), hide_index=True)
    left2.download_button(
        "Download this matrix (CSV)",
        matrix.to_csv().encode("utf-8"),
        file_name=f"confusion_{method}_fold_{fold or 'all'}.csv",
        mime="text/csv",
    )

    st.subheader("Raw result tables")
    st.dataframe(confusions, hide_index=True)
    st.download_button(
        "Download all confusion rows (CSV)",
        confusions.to_csv(index=False).encode("utf-8"),
        file_name="confusion_matrices.csv",
        mime="text/csv",
    )


main()
