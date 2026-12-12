"""Factory for the vision LLM (Gemini, OpenAI or Anthropic Claude), chosen via LLM_PROVIDER."""
from __future__ import annotations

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
