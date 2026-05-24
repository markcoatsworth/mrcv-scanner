import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class ModelBackend(Protocol):
    def complete(self, system: str, user: str) -> str:
        """Send a system prompt and user message, return the model's response."""
        ...


class TransformersBackend:
    def __init__(self, model: str = "microsoft/Phi-4-mini-instruct") -> None:
        self.model_name = model
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return self._pipe

        from transformers import BitsAndBytesConfig, pipeline

        logger.info(f"Loading model: {self.model_name}")
        quant_config = BitsAndBytesConfig(load_in_4bit=True)
        self._pipe = pipeline(
            "text-generation",
            model=self.model_name,
            model_kwargs={"quantization_config": quant_config},
            device_map="auto",
        )
        logger.info("Model loaded and ready.")
        return self._pipe

    def complete(self, system: str, user: str) -> str:
        pipe = self._load()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        result = pipe(messages, max_new_tokens=512)
        return result[0]["generated_text"][-1]["content"]
