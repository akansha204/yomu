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
        return init_chat_model(model_name, temperature=0)
    except ImportError as exc:
        raise RuntimeError(
            f"Provider integration for {model_name!r} is missing. Install its LangChain package."
        ) from exc
