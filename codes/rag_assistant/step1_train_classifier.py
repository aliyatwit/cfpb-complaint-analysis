"""Step 1: train a fast theme classifier from the BERTopic results.

BERTopic labelled 14,396 sampled narratives (2022-01 to 2024-05).
Those topic labels are grouped into themes (config.THEME_RULES), then a
TF-IDF + logistic-regression model learns to reproduce them. This model
can label every narrative (and new ones) in minutes instead of hours.

Evaluation uses a time split: train on 2022-01..2023-11, test on
2023-12..2024-05, i.e. on complaints from months the model never saw.
"""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

import config as C

sample = pd.read_pickle(C.TEXT_SAMPLE_PKL)
topic_info = pd.read_pickle(C.TOPIC_INFO_PKL)

topic_to_theme = {
    row.Topic: C.topic_name_to_theme(row.Name)
    for row in topic_info.itertuples() if row.Topic != -1
}

print("Topic -> theme mapping")
for theme in C.THEMES:
    ids = [t for t, th in topic_to_theme.items() if th == theme]
    print(f"  {theme}: topics {ids}")

sample["Date received"] = pd.to_datetime(sample["Date received"])
sample["text"] = sample["Narrative"].map(C.clean_text)

# Outliers (-1) have no reliable label, so they are not used for training
labelled = sample[sample["Topic_clean"] != -1].copy()
labelled["theme"] = labelled["Topic_clean"].map(topic_to_theme)
print(f"\nLabelled narratives: {len(labelled):,} "
      f"(excluded {len(sample) - len(labelled):,} BERTopic outliers)")
print(labelled["theme"].value_counts().to_string())


def make_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                        sublinear_tf=True, stop_words="english"),
        LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"),
    )


train = labelled[labelled["Date received"] < "2023-12-01"]
test = labelled[labelled["Date received"] >= "2023-12-01"]

model = make_model().fit(train["text"], train["theme"])
pred = model.predict(test["text"])
report = classification_report(test["theme"], pred, digits=3, zero_division=0)

proba = model.predict_proba(test["text"]).max(axis=1)
coverage = (proba >= C.CONFIDENCE_THRESHOLD).mean()
confident = proba >= C.CONFIDENCE_THRESHOLD
conf_acc = (pred[confident] == test["theme"].to_numpy()[confident]).mean()

summary = (
    f"Time-split evaluation (train < 2023-12, test 2023-12..2024-05)\n"
    f"Train: {len(train):,}  Test: {len(test):,}\n\n{report}\n"
    f"Confidence threshold {C.CONFIDENCE_THRESHOLD}: "
    f"{coverage:.1%} of test narratives classified, "
    f"accuracy on those {conf_acc:.1%}\n"
)
print("\n" + summary)

# How the model labels the BERTopic outliers (for information only)
outliers = sample[sample["Topic_clean"] == -1]
out_proba = model.predict_proba(outliers["text"])
out_labels = pd.Series(model.classes_[out_proba.argmax(axis=1)])
out_labels[out_proba.max(axis=1) < C.CONFIDENCE_THRESHOLD] = C.UNCLASSIFIED
summary += "\nBERTopic outliers re-labelled by the classifier:\n"
summary += out_labels.value_counts(normalize=True).round(3).to_string() + "\n"

C.CLASSIFIER_REPORT.write_text(summary, encoding="utf-8")

# Final model uses all labelled data
final_model = make_model().fit(labelled["text"], labelled["theme"])
joblib.dump(final_model, C.CLASSIFIER_PATH)
print(f"Saved classifier to {C.CLASSIFIER_PATH}")
print(f"Saved report to {C.CLASSIFIER_REPORT}")
