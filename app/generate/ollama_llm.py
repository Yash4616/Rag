"""Local generation via Ollama chat. Synchronous client; callers wrap in a thread."""
from __future__ import annotations

from app.config import settings


class OllamaGenerator:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
    ) -> None:
        import ollama

        self._client = ollama.Client(host=host or settings.ollama_host)
        self.model = model or settings.ollama_llm_model
        self.temperature = settings.gen_temperature if temperature is None else temperature
        self.num_ctx = num_ctx or settings.gen_num_ctx

    def generate(self, messages: list[dict[str, str]]) -> str:
        from app.ollama_client import with_retry

        resp = with_retry(
            lambda: self._client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": self.temperature, "num_ctx": self.num_ctx},
            )
        )
        return resp["message"]["content"].strip()
