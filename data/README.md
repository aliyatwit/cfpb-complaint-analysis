# Data

## Original data source
**CFPB Consumer Complaint Database**: https://www.consumerfinance.gov/data-research/consumer-complaints/
API: https://cfpb.github.io/api/ccdb/

The full raw data is too large for GitHub, which caps files at 100 MB. These files are **not** in the repo:

| File | Size | Sample in this repo |
|---|---|---|
| `complaints1.csv`: full CFPB dataset, about 2M complaints with narratives | 2.5 GB | `sample_narratives_2022_2024.csv` (same columns) |
| `cfpb_narratives_2022_2024.csv.gz`: 1.1M narratives used for BERTopic | 252 MB | `sample_narratives_2022_2024.csv` |
| `CCDB_Export_*.csv / .zip`: raw CFPB exports, May 2018 – Aug 2026 | ~3.6 GB | `sample_complaints_raw.csv` |
| `cfpb_narratives_with_topics.csv`: narratives with BERTopic topic | 16 MB | `topic_results/sample_narratives_with_topics.csv` |
| `df_analysis.pkl`: cached analysis dataframe | 2.6 GB | (rebuilt by the notebooks) |

## Folder contents
| Path | Contents |
|---|---|
| `sample_complaints_raw.csv` | 1,000 rows from a raw CFPB export (all 16 original columns) |
| `sample_narratives_2022_2024.csv` | 1,000 complaint narratives (Date received, Product, Issue, Narrative, Company, Complaint ID) |
| `sample_complaints_labelled.csv` | 1,000 rows of classifier output on the Aug–Oct 2024 test batch |
| `topic_results/` | BERTopic topic summary plus a 1,000-row sample of narratives with topics |
| `bertopic_model/` | Saved BERTopic model (safetensors) |
| `project_cache/` | Cached notebook results: BERTopic labelled sample (`text_sample.pkl`, `topic_info_clean.pkl`) and forecasting outputs (`cell21_*`, `combined_*`, `four_category_*`, `two_stage_*`) |
| `rag_app/` | Files the RAG app builds and uses: `complaints.parquet` (1,357,778 complaints with themes), `theme_classifier.joblib`, search index (`index_embeddings.npy` + `index_meta.parquet`, 19,780 complaints), `classifier_report.txt`, `new_batch_report.csv`, run logs |

## Raw CFPB columns
Date received, Product, Sub-product, Issue, Sub-issue, Consumer complaint narrative, Company public response, Company, State, ZIP code, Tags, Submitted via, Date sent to company, Company response to consumer, Timely response?, Complaint ID
