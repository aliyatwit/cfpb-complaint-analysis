# CFPB Complaint Insights — experimental RAG

Builds on `Downloads\cfpb narratives.ipynb` (BERTopic topics + forecasting).

## What it does

| Part | File | Purpose |
|---|---|---|
| Theme classifier | `step1_train_classifier.py` | Learns the BERTopic themes (TF-IDF + logistic regression) so any narrative can be labelled in milliseconds |
| Volume labelling | `step2_classify_all.py` | Labels all 1.36M complaints from Jan 2021 to Jul 2024 → `data/complaints.parquet` |
| Retrieval index | `step3_build_index.py` | Embeds a stratified sample of ~20K narratives (MiniLM, same model as BERTopic) |
| New-batch volumes | `classify_new.py` | Classifies a new CFPB export, gives monthly volume per theme, flags >30% share jumps |
| RAG engine | `rag.py` | parse question → exact stats → retrieve narratives → local LLM writes answer |
| LLM providers | `llm.py` | One `generate()` for Claude (Anthropic SDK), ChatGPT (OpenAI SDK) or a local model |
| UI | `app.py` | Gradio: chat, classify a complaint, trend chart, batch upload |

## How a question is answered

```
"Did identity theft increase from 2021 to 2023?"
   │
   ├─ 1. Parse (rules)      theme = Identity theft, period = 2021-01..2023-12
   ├─ 2. Facts (pandas)     yearly counts, monthly averages, share %, change, peak, top companies
   ├─ 3. Retrieve (vectors) 4 most similar real narratives inside those filters
   └─ 4. Generate (LLM)     Claude / ChatGPT / local Llama writes the answer from 2 + 3
```

Numbers are computed by code, not by the LLM, so any of the three providers works,
and the facts behind every answer are shown in the UI for checking.

## Run it

Use **Anaconda's Python** (`C:\Users\yusuf\anaconda3\python.exe`). The plain `python`
command on this PC is the Microsoft Store Python 3.14, which has none of the packages.
Easiest: double-click `run_app.bat`, or in VS Code pick the Anaconda interpreter
(Ctrl+Shift+P → "Python: Select Interpreter").

```powershell
cd C:\Users\yusuf\cfpb_rag
# one-time build (already done)
python step1_train_classifier.py
python step2_classify_all.py
python step3_build_index.py          # ~30 min on CPU

# every time: choose ONE way to write answers, then start the app
python app.py                        # open http://127.0.0.1:7860
```

### Choosing the LLM (dropdown in the chat tab, or `$env:LLM_PROVIDER`)

| Provider | Setup (PowerShell) | Cost |
|---|---|---|
| Claude (`claude-opus-5-5`) | `setx ANTHROPIC_API_KEY "sk-ant-..."` then open a new terminal. Key from console.anthropic.com | Pay per use (roughly $0.02–0.03 per question: ~3K input tokens at $4/M, ~0.5–1K output at $20/M) |
| ChatGPT | `setx OPENAI_API_KEY "sk-..."`; optional `setx OPENAI_MODEL "<model name>"` | Pay per use |
| Local Llama / Gemma | LM Studio: Developer tab → load a model → Start Server. Or Ollama: `ollama pull llama3.1:8b`, then `setx LOCAL_BASE_URL "http://localhost:11434/v1"` | Free, data stays on your PC |

`python test_llm.py` checks which providers work. Never put keys in the code or notebook.
All providers receive the same prompt (`ComplaintRAG.SYSTEM_PROMPT` in `rag.py`), so you can
compare their answers to the same question.

Classify a new export from the command line:

```powershell
python classify_new.py "C:\Users\yusuf\Downloads\CCDB_Export_7_August_2024_through_October_2024.zip"
```

## Results so far

- Classifier, tested on later months it never saw (Dec 2023–May 2024): 88.9% accuracy, macro F1 0.86.
  With the 0.45 confidence threshold, 89% of narratives get a theme, at 94.1% accuracy.
- Batch test on Aug–Oct 2024 (after the training data ends): 183,657 narratives labelled;
  1 alert (Incorrect personal information, Oct 2024, +44% vs 3-month average).

## Limitations (experimental)

- Only complaints **with a published narrative** are counted (consumers must opt in).
- Themes come from BERTopic labels, which are themselves unsupervised; ~11% of narratives are "Unclassified".
- Themes are defined for credit-reporting complaints; other products get counts by product/issue only.
- 2024 data stops at July, so year-over-year comparisons with 2024 use monthly averages.
- The question parser is rule-based: it recognises the themes, products, companies and dates in `config.py`.
- Retrieval uses a ~20K sample, so excerpts are illustrations, not a complete record.
