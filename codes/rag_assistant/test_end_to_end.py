"""Ask real questions and let the LLM write the answers (default provider: hf).

    python test_end_to_end.py            # uses config.LLM_PROVIDER
    python test_end_to_end.py claude     # or openai / local / hf
"""
import sys
import time

from rag import ComplaintRAG

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console + LLM symbols

provider = sys.argv[1] if len(sys.argv) > 1 else None
questions = sys.argv[2:] or [
    "Did the amount of identity theft increase or decrease from 2021 to 2023?",
    "What about Experian?",
    "How many debt collection complaints were there in 2019?",
]
rag = ComplaintRAG()

for question in questions:
    start = time.time()
    result = rag.ask(question, provider=provider)
    print("=" * 80)
    print(f"Q: {question}")
    print(f"[provider={result['provider']}, {time.time() - start:.0f}s]\n")
    print(result["answer"])
