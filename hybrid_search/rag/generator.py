"""Cevabı yazan dil modeli."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from functools import cached_property
from threading import Lock, Thread

from hybrid_search.config import LLM_MAX_NEW_TOKENS, LLM_MODEL, LLM_REVISION
from hybrid_search.errors import ModelError
from hybrid_search.model_loading import load_language_model


class TextGenerator(ABC):
    """Yönerge ve metin alıp cevap üreten model arayüzü."""

    @abstractmethod
    def stream(self, instructions: str, prompt: str) -> Iterator[str]:
        """Cevabı üretildikçe parça parça verir."""


class LocalLanguageModel(TextGenerator):
    """Açık kaynaklı modeli bu bilgisayarda, işlemcide çalıştırır.

    API anahtarı veya ayrı bir program gerekmez. Her adımda en olası kelime
    seçilir (greedy); aynı soru her zaman aynı cevabı verir.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL,
        revision: str = LLM_REVISION,
        max_new_tokens: int = LLM_MAX_NEW_TOKENS,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._max_new_tokens = max_new_tokens
        # Web arayüzünde iki kişi aynı anda sorarsa sırayla cevaplanır.
        self._lock = Lock()

    def stream(self, instructions: str, prompt: str) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        with self._lock:
            tokenizer, model = self._loaded
            inputs = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,
            )
            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            errors: list[Exception] = []

            def generate() -> None:
                try:
                    model.generate(
                        **inputs,
                        streamer=streamer,
                        max_new_tokens=self._max_new_tokens,
                        do_sample=False,
                    )
                except Exception as exc:  # ana iş parçacığına taşınır
                    errors.append(exc)
                    streamer.end()

            # Üretim ayrı iş parçacığında sürerken metin buradan okunur.
            thread = Thread(target=generate, daemon=True)
            thread.start()
            yield from streamer
            thread.join()
            if errors:
                raise ModelError(f"Cevap üretilemedi: {errors[0]}") from errors[0]

    @cached_property
    def _loaded(self):
        return load_language_model(self._model_name, self._revision)
