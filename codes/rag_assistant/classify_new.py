"""Classify a NEW batch of complaints and report theme volumes + alerts.

Usage:
    python classify_new.py "C:\\Users\\yusuf\\Downloads\\CCDB_Export_7_August_2024_through_October_2024.zip"

Accepts a CFPB CCDB export (.csv or .zip) or any CSV with a date column
and a narrative column. Only credit-reporting narratives are classified
(that is what the theme model was trained on).

Alert rule (same as the notebook): a theme's monthly share is more than
30% above its average share over the previous three months.
"""
from __future__ import annotations

import sys

import joblib
import pandas as pd

import config as C

ALERT_INCREASE_PCT = 30
ALERT_MIN_COUNT = 50   # ignore tiny themes so noise does not trigger alerts

COLUMN_ALIASES = {
    "date": ["Date received", "date", "Date"],
    "product": ["Product", "product"],
    "narrative": ["Consumer complaint narrative", "narrative", "Narrative"],
    "company": ["Company", "company"],
}


def _find(columns, key):
    for name in COLUMN_ALIASES[key]:
        if name in columns:
            return name
    return None


def load_batch(path: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    cols = {k: _find(header, k) for k in COLUMN_ALIASES}
    if cols["date"] is None or cols["narrative"] is None:
        raise ValueError(f"Need a date and a narrative column. Found: {list(header)}")
    usecols = [c for c in cols.values() if c]

    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=100_000, low_memory=False):
        chunk = chunk.rename(columns={v: k for k, v in cols.items() if v})
        chunk = chunk[chunk["narrative"].astype("string").str.strip().str.len().fillna(0) >= 20]
        if "product" in chunk:
            chunk = chunk[chunk["product"].astype(str).str.startswith("Credit reporting")]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date"])


def classify_batch(df: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(C.CLASSIFIER_PATH)
    proba = model.predict_proba(df["narrative"].map(C.clean_text))
    labels = model.classes_[proba.argmax(axis=1)].astype(object)
    labels[proba.max(axis=1) < C.CONFIDENCE_THRESHOLD] = C.UNCLASSIFIED
    df = df.copy()
    df["theme"] = labels
    df["theme_confidence"] = proba.max(axis=1).round(3)
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df


def volume_report(new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly theme volumes for the new batch, with alerts vs. history."""
    hist = pd.read_parquet(C.COMPLAINTS_PARQUET, columns=["month", "theme", "product_group"])
    hist = hist[hist["product_group"] == C.CREDIT_GROUP]
    # New data overrides history for overlapping months
    hist = hist[~hist["month"].isin(new["month"].unique())]

    counts = pd.concat([
        pd.crosstab(hist["month"], hist["theme"]),
        pd.crosstab(new["month"], new["theme"]),
    ]).fillna(0).sort_index()
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    prev3 = shares.shift(1).rolling(3, min_periods=3).mean()
    change = (shares - prev3) / prev3 * 100

    new_months = sorted(new["month"].unique())
    rows = []
    for month in new_months:
        for theme in counts.columns:
            rows.append({
                "month": month,
                "theme": theme,
                "complaints": int(counts.at[month, theme]),
                "share_%": round(shares.at[month, theme], 2),
                "prev_3m_avg_share_%": round(prev3.at[month, theme], 2),
                "change_%": round(change.at[month, theme], 1),
            })
    report = pd.DataFrame(rows)
    report["alert"] = (
        report["change_%"].gt(ALERT_INCREASE_PCT)
        & report["complaints"].ge(ALERT_MIN_COUNT)
        & report["theme"].ne(C.UNCLASSIFIED)
    )
    volumes = counts.loc[new_months].astype(int)
    volumes["TOTAL"] = volumes.sum(axis=1)
    return volumes, report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    batch = classify_batch(load_batch(sys.argv[1]))
    print(f"Classified {len(batch):,} credit-reporting narratives "
          f"({batch['date'].min():%Y-%m-%d} to {batch['date'].max():%Y-%m-%d})\n")
    volumes, report = volume_report(batch)
    print("MONTHLY VOLUME BY THEME")
    print(volumes.T.to_string())
    alerts = report[report["alert"]]
    print("\nALERTS (share > 30% above previous 3-month average)")
    print(alerts.to_string(index=False) if not alerts.empty else "None")
    out = C.DATA_DIR / "new_batch_report.csv"
    report.to_csv(out, index=False)
    batch.drop(columns="narrative").to_csv(C.DATA_DIR / "new_batch_labelled.csv", index=False)
    print(f"\nSaved {out} and new_batch_labelled.csv")
