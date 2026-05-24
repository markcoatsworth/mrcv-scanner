import logging
import threading
from typing import Protocol

logger = logging.getLogger(__name__)

TOKEN_LOG_INTERVAL = 20


class ModelBackend(Protocol):
    def complete(self, system: str, user: str) -> str:
        """Send a system prompt and user message, return the model's response."""
        ...


class TransformersBackend:
    def __init__(self, model: str = "microsoft/Phi-4-mini-instruct") -> None:
        self.model_name = model
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading model: {self.model_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32,
        ).to("cpu")

        devices = {str(p.device) for p in self._model.parameters()}
        logger.info(f"Model loaded. Parameter devices: {devices}")

    def complete(self, system: str, user: str) -> str:
        self._load()

        from transformers import TextIteratorStreamer

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        input_ids = self._tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to("cpu")

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        thread = threading.Thread(
            target=self._model.generate,
            kwargs={"input_ids": input_ids, "max_new_tokens": 512, "streamer": streamer},
            daemon=True,
        )
        thread.start()

        chunks: list[str] = []
        chunk_count = 0
        for chunk in streamer:
            chunks.append(chunk)
            chunk_count += 1
            if chunk_count % TOKEN_LOG_INTERVAL == 0:
                logger.info(f"Generating... {chunk_count} tokens so far")

        thread.join()
        return "".join(chunks)
