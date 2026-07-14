"""
LLM provider abstraction with automatic fallback.

`generate()` tries Config.LLM_PROVIDER first. If that call raises (API error,
rate limit, timeout, missing key, etc.), it automatically tries each provider
in Config.LLM_FALLBACK_PROVIDERS, in order, before finally raising the last
error. This means a single provider having a bad day (rate limits, an outage,
a model deprecation) doesn't take the whole chatbot down.

Configure via environment variables — no code changes needed to reorder or
add providers:
    LLM_PROVIDER=gemini
    LLM_FALLBACK_PROVIDERS=groq,openai
"""
import logging

from config import Config

logger = logging.getLogger(__name__)


def _call_groq(system_prompt, user_prompt):
    from groq import Groq
    client = Groq(api_key=Config.GROQ_API_KEY, timeout=Config.LLM_TIMEOUT_SECONDS)
    resp = client.chat.completions.create(
        model=Config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=Config.LLM_TEMPERATURE,
        max_tokens=Config.LLM_MAX_TOKENS,
    )
    return resp.choices[0].message.content


def _call_openai(system_prompt, user_prompt):
    from openai import OpenAI
    client = OpenAI(api_key=Config.OPENAI_API_KEY, timeout=Config.LLM_TIMEOUT_SECONDS)
    resp = client.chat.completions.create(
        model=Config.OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=Config.LLM_TEMPERATURE,
        max_tokens=Config.LLM_MAX_TOKENS,
    )
    return resp.choices[0].message.content


def _call_gemini(system_prompt, user_prompt):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=Config.GEMINI_API_KEY)
    resp = client.models.generate_content(
        model=Config.GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=Config.LLM_TEMPERATURE,
            max_output_tokens=Config.LLM_MAX_TOKENS,
        ),
    )
    if not resp.candidates:
        raise RuntimeError("Gemini returned no candidates (likely blocked by safety filters).")
    return resp.text


def _call_ollama(system_prompt, user_prompt):
    import requests
    resp = requests.post(
        f"{Config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": Config.OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": Config.LLM_TEMPERATURE},
        },
        timeout=Config.LLM_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


_PROVIDER_FUNCS = {
    "groq": _call_groq,
    "openai": _call_openai,
    "gemini": _call_gemini,
    "ollama": _call_ollama,
}

_PROVIDER_KEY_REQUIRED = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "ollama": None,  # no key needed, just a reachable OLLAMA_BASE_URL
}


def _provider_is_configured(provider):
    key_attr = _PROVIDER_KEY_REQUIRED.get(provider)
    if key_attr is None:
        return True
    return bool(getattr(Config, key_attr, ""))


def generate(system_prompt, user_prompt):
    """
    Tries Config.LLM_PROVIDER, then each of Config.LLM_FALLBACK_PROVIDERS in
    order. Raises the last error only if every provider in the chain fails.
    """
    chain = [Config.LLM_PROVIDER] + [
        p for p in Config.LLM_FALLBACK_PROVIDERS if p != Config.LLM_PROVIDER
    ]

    last_error = None
    for provider in chain:
        func = _PROVIDER_FUNCS.get(provider)
        if func is None:
            logger.warning("Unknown LLM provider '%s' in chain, skipping.", provider)
            continue
        if not _provider_is_configured(provider):
            logger.info("Skipping provider '%s' — no API key configured.", provider)
            continue
        try:
            return func(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001 — any provider failure should trigger fallback
            logger.warning("LLM provider '%s' failed: %s", provider, exc)
            last_error = exc
            continue

    raise RuntimeError(
        f"All configured LLM providers failed. Chain tried: {chain}. Last error: {last_error}"
    )