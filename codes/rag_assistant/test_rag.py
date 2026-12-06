"""Quick checks for the RAG engine (runs without the LLM)."""
import pandas as pd

from rag import ComplaintRAG

pd.set_option("display.width", 200)
rag = ComplaintRAG()

questions = [
    "Did the amount of identity theft increase or decrease from 2021 to 2023?",
    "What about Experian?",
    "How did unauthorized credit inquiry complaints change in 2023?",
    "How many debt collection complaints were there in 2019?",
    "How many debt collection complaints were there in 2022 vs 2023?",
    "What were the main problems in March 2024?",
]

for question in questions:
    q = rag.parse(question)
    rag.last_query = q
    facts, _ = rag.facts(q)
    hits = rag.search(question, q, k=2)
    print("=" * 90)
    print("Q:", question)
    print(f"parsed -> themes={q.themes} products={q.products} companies={q.companies} "
          f"period={q.start:%Y-%m}..{q.end:%Y-%m} out_of_range={q.out_of_range}")
    print(facts)
    for r in hits.itertuples():
        print(f"  [#{r.row_id}] {r.date:%Y-%m} {r.company} | {r.theme} | sim={r.similarity} | {r.narrative[:120]!r}")

print("=" * 90)
print(rag.classify("Someone opened a credit card in my name and it shows on my Equifax report. "
                   "I filed an FTC identity theft report but they will not remove it.")["label"])
