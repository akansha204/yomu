import os

from langchain.chat_models import init_chat_model


def create_model():
    model_name = os.getenv("CHAT_MODEL", "").strip()
    if not model_name:
        raise RuntimeError(
            "Set CHAT_MODEL in .env, for example 'openai:<model-name>', and install that "
            "provider's LangChain integration."
        )
    try:
        model_kwargs = {"temperature": 0}
        provider, _, provider_model = model_name.partition(":")
        if provider == "groq" and provider_model in {
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        }:
            # Keep reasoning tokens out of structured JSON responses.
            model_kwargs["reasoning_format"] = "hidden"
        return init_chat_model(model_name, **model_kwargs)
    except ImportError as exc:
        raise RuntimeError(
            f"Provider integration for {model_name!r} is missing. Install its LangChain package."
        ) from exc
