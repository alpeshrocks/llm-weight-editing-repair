"""Chat backends for the language-model editor.

`OllamaBackend` talks to a local Ollama server. `HFBackend` runs a Hugging Face model
with `transformers`, for the Colab notebook; it is imported lazily so this package
does not depend on `transformers`. `ScriptedBackend` replays fixed replies for tests.
"""

import importlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

Message = dict[str, str]


class BackendUnavailableError(RuntimeError):
    """The model server could not be reached; the episode must not be scored."""


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0


class ChatBackend(Protocol):
    @property
    def name(self) -> str: ...

    def chat(self, messages: list[Message], seed: int) -> Reply: ...


@dataclass
class OllamaBackend:
    model: str
    url: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    num_ctx: int = 8192
    max_tokens: int = 512
    timeout: float = 300.0

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def chat(self, messages: list[Message], seed: int) -> Reply:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": "2m",
            "options": {
                "temperature": self.temperature,
                "seed": seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
        }
        try:
            response = httpx.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise BackendUnavailableError(f"{self.name}: {error}") from error
        body = response.json()
        return Reply(
            text=str(body.get("message", {}).get("content", "")),
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            output_tokens=int(body.get("eval_count") or 0),
        )


@dataclass
class ScriptedBackend:
    replies: list[str]
    name: str = "scripted"
    seen: list[list[Message]] = field(default_factory=list)

    def chat(self, messages: list[Message], seed: int) -> Reply:
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            return Reply('{"tool": "finish", "args": {}}')
        return Reply(self.replies.pop(0), prompt_tokens=sum(len(m["content"]) for m in messages))


class HFBackend:
    """Greedy chat generation with a Hugging Face causal model (used on Colab)."""

    def __init__(self, model_id: str, max_tokens: int = 512, load_in_4bit: bool = False) -> None:
        transformers: Any = importlib.import_module("transformers")
        torch: Any = importlib.import_module("torch")
        self.name = f"hf:{model_id}"
        self.max_tokens = max_tokens
        self._torch = torch
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        options: dict[str, Any] = {"device_map": "auto", "torch_dtype": torch.bfloat16}
        if load_in_4bit:
            options["quantization_config"] = transformers.BitsAndBytesConfig(load_in_4bit=True)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **options)

    def chat(self, messages: list[Message], seed: int) -> Reply:
        self._torch.manual_seed(seed)
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        with self._torch.no_grad():
            output = self.model.generate(
                inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new = output[0, inputs.shape[1] :]
        text = str(self.tokenizer.decode(new, skip_special_tokens=True))
        return Reply(text, prompt_tokens=int(inputs.shape[1]), output_tokens=int(new.shape[0]))
