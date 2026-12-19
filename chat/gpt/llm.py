"""One place that creates the OpenAI chat model used by the block reports and the chat.

GPT-4o leaves the OpenAI API on 14 January 2027. The default model is now gpt-6-luna, a reasoning model.
Its documentation does not say that it accepts a custom temperature, so a temperature is only sent when
OPENAI_TEMPERATURE is set. OPENAI_REASONING_EFFORT (none, low, medium, high, ...) is only sent when set,
otherwise the model's default applies.
"""
from django.conf import settings


def chat_model_kwargs(model, api_key, temperature=None, reasoning_effort=None):
    """Arguments for ChatOpenAI. Optional parameters are left out when not set, so the API default applies."""
    kwargs = {"model": model, "api_key": api_key}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    return kwargs


def build_chat_model():
    """The configured chat model, or None when no OpenAI API key is set."""
    if not settings.OPENAI_API_KEY:
        return None
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(**chat_model_kwargs(
        settings.OPENAI_MODEL,
        settings.OPENAI_API_KEY,
        settings.OPENAI_TEMPERATURE,
        settings.OPENAI_REASONING_EFFORT,
    ))
