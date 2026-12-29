"""Single entry point for all LLM calls (Azure OpenAI). Agents never build clients themselves."""
import threading

from . import config

TIMEOUT_SECONDS = 120
_responses_client = None
_lock = threading.Lock()


def responses_client():
    """Client for the Responses API (/openai/v1/). This model only allows function tools there."""
    global _responses_client
    if _responses_client is None:
        with _lock:
            if _responses_client is None:
                if not (config.AZURE_OPENAI_ENDPOINT and config.AZURE_OPENAI_API_KEY and config.AZURE_OPENAI_MODEL):
                    raise RuntimeError('Azure OpenAI is not configured: set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_MODEL in .env')
                from openai import OpenAI
                _responses_client = OpenAI(base_url=config.AZURE_OPENAI_ENDPOINT.rstrip("/") + "/openai/v1/",
                                           api_key=config.AZURE_OPENAI_API_KEY, timeout=TIMEOUT_SECONDS)
    return _responses_client
