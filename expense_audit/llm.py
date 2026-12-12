"""Factory for the vision LLM (Gemini, OpenAI or Anthropic Claude), chosen via LLM_PROVIDER."""
from __future__ import annotations

import warnings
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from expense_audit.config import get_settings


def get_vision_llm(provider: str | None = None, model: str | None = None) -> BaseChatModel:
    s = get_settings()
    provider = (provider or s.llm_provider).lower()
    model = model or (s.ocr_model if provider == s.llm_provider else None)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model or "gemini-3.5-flash")
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-5.4-mini")
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Reads ANTHROPIC_API_KEY from env/.env
        return ChatAnthropic(model=model or "claude-sonnet-5-5", max_tokens=16000)
    raise ValueError(f"Unknown provider: {provider}")


def get_text_llm() -> BaseChatModel:
    """LLM for text-only jobs (policy judge, summary). POLICY_MODEL overrides the model, same provider."""
    s = get_settings()
    return get_vision_llm(model=s.policy_model or None)


def structured(llm: Any, schema: Any, **kwargs: Any) -> Any:
    """llm.with_structured_output(schema) without the langchain_anthropic "forced tool calling" warning.

    Newer Claude models (Sonnet 5.5 / Opus 5.5) don't allow *forced* tool calls, so LangChain warns.
    Harmless here: the prompt tells the model to answer with the tool, and callers retry if it doesn't.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*forced tool calling.*")
        return llm.with_structured_output(schema, **kwargs)
