"""One function, four kinds of LLM:
  hf     - open model (Qwen / Llama) run inside this app, no key or server
  claude - Claude via the Anthropic API
  openai - ChatGPT via the OpenAI API
  local  - a model served by LM Studio or Ollama

    from llm import generate
    text = generate(system_prompt, user_prompt, provider="claude")

Keys are read from environment variables, never stored in code:
    ANTHROPIC_API_KEY   for provider="claude"
    OPENAI_API_KEY      for provider="openai"
    (none)              for provider="local"  (LM Studio or Ollama running locally)
"""
from __future__ import annotations

import os

import requests

import config as C


class LLMError(RuntimeError):
    """Raised with a message that is safe to show in the UI."""


def available_providers() -> dict[str, str]:
    """Provider -> short status, for the UI dropdown."""
    return {
        "hf": f"runs {C.HF_MODEL} in-app",
        "claude": "ready" if os.getenv("ANTHROPIC_API_KEY") else "needs ANTHROPIC_API_KEY",
        "openai": "ready" if os.getenv("OPENAI_API_KEY") else "needs OPENAI_API_KEY",
        "local": f"needs a server at {C.LOCAL_BASE_URL}",
    }


def generate(system: str, user: str, provider: str | None = None) -> str:
    provider = (provider or C.LLM_PROVIDER).lower()
    if provider == "hf":
        return _hf(system, user)
    if provider == "claude":
        return _claude(system, user)
    if provider == "openai":
        return _openai(system, user)
    if provider == "local":
        return _local(system, user)
    raise LLMError(f"Unknown provider '{provider}'. Use hf, claude, openai or local.")


# ---------------------------------------------------------------------------
# Open model run inside this process (Hugging Face transformers, CPU)
# ---------------------------------------------------------------------------
_HF = {}


def _load_hf():
    if "model" not in _HF:
        C.patch_transformers()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading {C.HF_MODEL} (first time downloads it)...", flush=True)
        _HF["tok"] = AutoTokenizer.from_pretrained(C.HF_MODEL)
        _HF["model"] = AutoModelForCausalLM.from_pretrained(
            C.HF_MODEL, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        ).eval()
        _HF["torch"] = torch
    return _HF["tok"], _HF["model"], _HF["torch"]


def _hf(system: str, user: str) -> str:
    try:
        tok, model, torch = _load_hf()
    except Exception as e:  # missing download, out of memory, gated model...
        raise LLMError(f"Could not load {C.HF_MODEL}: {e}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=C.HF_MAX_NEW_TOKENS,
                             do_sample=False, repetition_penalty=1.05)
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Claude (Anthropic SDK)
# ---------------------------------------------------------------------------
def _claude(system: str, user: str) -> str:
    import anthropic

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise LLMError("Set the ANTHROPIC_API_KEY environment variable to use Claude.")
    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=C.CLAUDE_MODEL,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": C.CLAUDE_EFFORT},
            # If a safety classifier declines, the API retries on a fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError:
        raise LLMError("Claude rejected the API key (ANTHROPIC_API_KEY).")
    except anthropic.RateLimitError:
        raise LLMError("Claude rate limit reached; wait a minute and retry.")
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise LLMError("Could not reach the Claude API (network).")

    if response.stop_reason == "refusal":
        raise LLMError("Claude declined to answer this question.")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise LLMError("Claude returned an empty answer.")
    return text


# ---------------------------------------------------------------------------
# ChatGPT (OpenAI SDK)
# ---------------------------------------------------------------------------
def _openai(system: str, user: str) -> str:
    import openai

    if not os.getenv("OPENAI_API_KEY"):
        raise LLMError("Set the OPENAI_API_KEY environment variable to use ChatGPT.")
    client = openai.OpenAI()
    try:
        response = client.chat.completions.create(
            model=C.OPENAI_MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
    except openai.AuthenticationError:
        raise LLMError("OpenAI rejected the API key (OPENAI_API_KEY).")
    except openai.RateLimitError:
        raise LLMError("OpenAI rate limit or quota reached.")
    except openai.APIError as e:
        raise LLMError(f"OpenAI API error: {e}")
    return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Local model: LM Studio (port 1234) or Ollama (port 11434), OpenAI-compatible
# ---------------------------------------------------------------------------
def _local(system: str, user: str) -> str:
    base = C.LOCAL_BASE_URL.rstrip("/")
    headers = {"Authorization": "Bearer local"}
    try:
        model = C.LOCAL_MODEL
        if model is None:
            models = requests.get(f"{base}/models", headers=headers, timeout=5).json()["data"]
            model = next(m["id"] for m in models if "embed" not in m["id"].lower())
        resp = requests.post(
            f"{base}/chat/completions", headers=headers, timeout=300,
            json={"model": model, "temperature": 0.1, "max_tokens": 800,
                  # Some local chat templates (e.g. Gemma) reject a system role,
                  # so the instructions are sent inside the user message.
                  "messages": [{"role": "user", "content": f"{system}\n\n{user}"}]},
        )
        resp.raise_for_status()
    except requests.ConnectionError:
        raise LLMError(f"No local model server at {base}. Start LM Studio's server "
                       "(or Ollama) and load a model.")
    except (requests.RequestException, StopIteration, KeyError) as e:
        raise LLMError(f"Local model error: {e}")
    return resp.json()["choices"][0]["message"]["content"].strip()
