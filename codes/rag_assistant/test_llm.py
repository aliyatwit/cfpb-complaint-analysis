"""Check each LLM provider: prints the answer or the reason it is unavailable."""
from llm import LLMError, available_providers, generate

print(available_providers())
for provider in ["claude", "openai", "local"]:
    try:
        out = generate("Reply with exactly one word.", "Say: ready", provider)
        print(f"{provider}: OK -> {out!r}")
    except LLMError as e:
        print(f"{provider}: unavailable -> {e}")
