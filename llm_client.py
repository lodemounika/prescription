"""
llm_client.py
-------------
Thin wrapper around Hugging Face's InferenceClient (Inference Providers).

This is the ONLY external/third-party component in the project. Everything
else - CRNN, fuzzy matching, rule-based NLP, and the validation layer - is
your own work.
"""

import os
from huggingface_hub import InferenceClient

# A free-tier-friendly, instruction-tuned chat model. It's small enough to
# respond quickly and reliably follows the strict system prompt.
# If this exact model isn't available on your account/region, swap in any
# other instruct model listed at:
# https://huggingface.co/models?inference_provider=all&pipeline_tag=text-generation
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def get_client() -> InferenceClient:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Copy .env.example to .env and add your "
            "Hugging Face access token (https://huggingface.co/settings/tokens)."
        )
    # provider="auto" lets Hugging Face route the request to whichever
    # partner (Together AI, Fireworks, HF Inference, etc.) currently serves
    # this model on the free tier - you don't have to pick a provider yourself.
    return InferenceClient(api_key=token, provider="auto")


def ask_llm(system_prompt: str, chat_history: list, model: str = DEFAULT_MODEL) -> str:
    """
    chat_history: list of {"role": "user"|"assistant", "content": str}
    (do not include the system message in it - it's added here).
    """
    client = get_client()
    messages = [{"role": "system", "content": system_prompt}] + chat_history

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=300,
        temperature=0.2,  # low temperature -> literal, consistent answers, not creative ones
    )
    return completion.choices[0].message.content
