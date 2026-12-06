"""Step 2: label every complaint from 2021-01 to 2024-07 with a theme.

Reads complaints1.csv, keeps the analysis window, classifies the
credit-reporting narratives with the step-1 model, and saves one
metadata table (no narrative text) that the chatbot uses for counts.
"""
import joblib
import numpy as np
import pandas as pd

import config as C

cols = ["Unnamed: 0", "product_5", "Product", "Sub-product", "Issue",
        "Sub-issue", "Company", "State", "Date received", "narrative"]

model = joblib.load(C.CLASSIFIER_PATH)
parts = []

for chunk in pd.read_csv(C.SOURCE_CSV, usecols=cols, chunksize=200_000, low_memory=False):
    chunk["Date received"] = pd.to_datetime(chunk["Date received"], errors="coerce")
    chunk = chunk[chunk["Date received"].between(C.START_DATE, C.END_DATE)].copy()
    if chunk.empty:
        continue

    chunk["theme"] = pd.NA
    chunk["theme_confidence"] = np.nan
    is_credit = chunk["product_5"].eq(C.CREDIT_GROUP) & chunk["narrative"].notna()

    if is_credit.any():
        text = chunk.loc[is_credit, "narrative"].map(C.clean_text)
        proba = model.predict_proba(text)
        labels = model.classes_[proba.argmax(axis=1)].astype(object)
        conf = proba.max(axis=1)
        labels[conf < C.CONFIDENCE_THRESHOLD] = C.UNCLASSIFIED
        chunk.loc[is_credit, "theme"] = labels
        chunk.loc[is_credit, "theme_confidence"] = conf

    chunk["narrative_chars"] = chunk["narrative"].str.len()
    parts.append(chunk.drop(columns="narrative"))
    print(f"  processed {sum(len(p) for p in parts):,} rows in window", flush=True)

df = pd.concat(parts, ignore_index=True).rename(columns={
    "Unnamed: 0": "row_id", "product_5": "product_group", "Product": "product",
    "Sub-product": "sub_product", "Issue": "issue", "Sub-issue": "sub_issue",
    "Company": "company", "State": "state", "Date received": "date",
})
df["month"] = df["date"].dt.to_period("M").astype(str)
df["theme"] = df["theme"].astype("string")
df.to_parquet(C.COMPLAINTS_PARQUET, index=False)

print(f"\nSaved {len(df):,} complaints to {C.COMPLAINTS_PARQUET}")
print("\nComplaints per year and product group:")
print(pd.crosstab(df["date"].dt.year, df["product_group"]).to_string())
print("\nCredit-reporting themes per year:")
credit = df[df["product_group"] == C.CREDIT_GROUP]
print(pd.crosstab(credit["theme"], credit["date"].dt.year).to_string())
print("\nTop companies:")
print(df["company"].value_counts().head(15).to_string())
