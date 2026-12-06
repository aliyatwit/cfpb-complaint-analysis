# CFPB Consumer Complaint Analysis
**DATA5500 Senior Design Project, Wentworth Institute of Technology**
Author: Yusuf Ali · Advisor: Dr. Weijie Pang

## Abstract
The Consumer Financial Protection Bureau (CFPB) receives hundreds of thousands of consumer complaints about financial products every year, so reading and triaging them by hand is impractical. This project uses CFPB Consumer Complaint Database records to build an end-to-end analytics system with four parts: (1) exploratory analysis of complaint volume by product and issue, (2) BERTopic topic modelling of complaint narratives, which is distilled into a fast theme classifier, (3) forecasting of monthly complaint volume by topic, and (4) a retrieval-augmented generation (RAG) assistant that answers natural-language questions about the data. The theme classifier was evaluated on a time-based split, using later months it never saw in training, and reached 88.9% accuracy (macro F1 0.86). With a 0.45 confidence threshold it labels 89% of narratives at 94.1% accuracy. It labelled all 1,357,778 complaints from January 2021 to July 2024. Applied to 183,657 new complaints from August–October 2024, it flagged one emerging issue: incorrect personal information rose 44% above its 3-month average in October 2024. The RAG assistant computes its statistics in code and retrieves real complaint narratives as evidence, so its answers can be checked against the data rather than taken on trust.

## Repository structure
```
├── data/                 data source link, samples, BERTopic model, cached results, RAG app data  (see data/README.md)
├── codes/
│   ├── 01_cfpb_data_loading.ipynb
│   ├── 02_cfpb_eda_and_forecasting.ipynb
│   ├── 03_cfpb_narratives_nlp_forecasting.ipynb          main notebook (BERTopic + forecasting, fixed cell 21)
│   ├── 03b_cfpb_narratives_backup_before_cell21_fix.ipynb
│   └── rag_assistant/    Gradio RAG app (see its README)
├── picture/              charts exported from the notebooks
├── reports/              final report (Word and PDF)
└── README.md
```
The final report is in `reports/`: [PDF](reports/CFPB_Final_Report_YusufAli.pdf) · [Word](reports/CFPB_Final_Report_YusufAli.docx).

## RAG assistant
| File | Purpose |
|---|---|
| `run_app.bat` | Starts the app with Anaconda's Python |
| `app.py` | Gradio web interface (4 tabs: chat, classify a complaint, trend chart, batch upload) |
| `rag.py` | RAG engine: parse question → compute facts → retrieve narratives → LLM writes answer |
| `llm.py` | LLM connectors: LM Studio, Claude, ChatGPT, or built-in Qwen |
| `config.py` | Paths, theme definitions, model choices |
| `classify_new.py` | Labels a new CFPB export; monthly volume per theme plus alerts |
| `step1_train_classifier.py` / `step2_classify_all.py` / `step3_build_index.py` | One-time build steps |
| `test_rag.py`, `test_llm.py`, `test_end_to_end.py` | Tests |

**To run from this repo:** copy `data/rag_app/*` into `codes/rag_assistant/data/`, and set `DOWNLOADS` in `config.py` to the folder that holds `complaints1.csv` and `cfpb_project_cache/` (that's only needed to rebuild). Then run `python app.py`. API keys are read from environment variables and never stored in code.

## AI models (not included; download separately)
| Model | Used for | Source |
|---|---|---|
| all-MiniLM-L6-v2 | Embeddings for BERTopic and retrieval | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| Qwen2.5-1.5B-Instruct | Built-in local LLM option | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct |
| Gemma (via LM Studio) | Local LLM option | https://lmstudio.ai |
