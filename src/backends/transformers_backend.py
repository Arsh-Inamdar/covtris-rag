"""Optional Hugging Face Transformers backend for local and Kaggle inference."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

from src.llm_client import strip_thinking


class TransformersBackend:
    """Load and reuse a causal chat model plus a mean-pooled encoder.

    PyTorch/Transformers are imported only when this backend is constructed, so
    the default Ollama installation remains small. The encoder is loaded lazily
    on first ``embed`` call and batches are bounded to avoid oversized GPU use.
    """

    def __init__(
        self,
        chat_model: str = "Qwen/Qwen3-4B-Instruct-2507",
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        temperature: float = 0.0,
        max_tokens: int = 512,
        num_ctx: int = 2048,
        batch_size: int = 16,
        embedding_max_length: int = 512,
        load_in_4bit: bool = False,
        seed: int = 42,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Transformers mode needs PyTorch and Hugging Face Transformers. "
                "Install the optional Kaggle dependencies with `pip install -e '.[kaggle]'`."
            ) from exc

        self._torch = torch
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.temperature = max(0.0, float(temperature))
        self.max_tokens = max(1, int(max_tokens))
        self.num_ctx = max(128, int(num_ctx))
        self.batch_size = max(1, int(batch_size))
        self.embedding_max_length = max(8, int(embedding_max_length))
        self.seed = int(seed)
        self._lock = threading.RLock()
        self._embedding_model = None
        self._embedding_tokenizer = None
        self._generation_tokens = 0
        self._generation_seconds = 0.0
        self._load_in_4bit = bool(load_in_4bit and torch.cuda.is_available())
        self._local_files_only = bool(local_files_only)
        self._trust_remote_code = bool(trust_remote_code)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                chat_model,
                local_files_only=self._local_files_only,
                trust_remote_code=self._trust_remote_code,
            )
            load_kwargs: Dict[str, Any] = {
                "local_files_only": self._local_files_only,
                "trust_remote_code": self._trust_remote_code,
            }
            if self.device == "cuda":
                load_kwargs["device_map"] = "auto"
                use_bf16 = bool(torch.cuda.is_bf16_supported())
                model_dtype = torch.bfloat16 if use_bf16 else torch.float16
                load_kwargs["torch_dtype"] = model_dtype
                if self._load_in_4bit:
                    from transformers import BitsAndBytesConfig

                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=model_dtype,
                    )
            else:
                load_kwargs["torch_dtype"] = torch.float32
            model = AutoModelForCausalLM.from_pretrained(chat_model, **load_kwargs)
            if self.device == "cpu":
                model.to("cpu")
            model.eval()
        except Exception as exc:
            if self._load_in_4bit and "bitsandbytes" in str(exc).lower():
                raise RuntimeError(
                    "4-bit Transformers loading requires a working bitsandbytes install on a supported GPU. "
                    "Use `--no-4bit` for a smaller model or install the Kaggle extra on a compatible runtime."
                ) from exc
            raise RuntimeError(
                f"Could not load chat model {chat_model!r}: {exc}"
            ) from exc

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        self.tokenizer = tokenizer
        self.model = model
        self._input_device = self._resolve_input_device(model, torch)

    @staticmethod
    def _resolve_input_device(model: Any, torch: Any) -> Any:
        try:
            device = model.get_input_embeddings().weight.device
            if device.type != "meta":
                return device
        except Exception:
            pass
        try:
            return model.device
        except Exception:
            return torch.device("cpu")

    def ping(self) -> bool:
        """Report whether the already-loaded model is usable."""
        return self.model is not None

    def _format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"

    def _prepare_inputs(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int],
        num_ctx: Optional[int],
        json_mode: bool = False,
    ) -> tuple[Dict[str, Any], int, int]:
        if json_mode:
            system_prompt = (
                system_prompt.rstrip()
                + "\n\nReturn one valid JSON object only. Do not include Markdown fences or prose outside the JSON."
            )
        ctx = max(128, int(num_ctx or self.num_ctx))
        model_context = getattr(
            getattr(self.model, "config", None), "max_position_embeddings", None
        )
        if isinstance(model_context, int) and model_context > 0:
            ctx = min(ctx, model_context)
        output_budget = min(
            max(1, int(max_tokens or self.max_tokens)), max(1, ctx - 128)
        )
        input_budget = max(32, ctx - output_budget)
        prompt = self._format_prompt(system_prompt, user_prompt)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=input_budget,
            add_special_tokens=False,
        )
        encoded = {key: value.to(self._input_device) for key, value in encoded.items()}
        input_length = int(encoded["input_ids"].shape[-1])
        return encoded, input_length, output_budget

    def _generation_kwargs(self, output_budget: int) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "max_new_tokens": output_budget,
            "do_sample": self.temperature > 0.0,
            "repetition_penalty": 1.12,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature > 0.0:
            kwargs["temperature"] = self.temperature
            kwargs["top_p"] = 0.9
        return kwargs

    def _generate(
        self,
        encoded: Dict[str, Any],
        input_length: int,
        output_budget: int,
        streamer: Any = None,
    ) -> str:
        torch = self._torch
        kwargs = self._generation_kwargs(output_budget)
        if streamer is not None:
            kwargs["streamer"] = streamer
        torch.manual_seed(self.seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        started = time.perf_counter()
        with self._lock, torch.inference_mode():
            output = self.model.generate(**encoded, **kwargs)
        elapsed = max(time.perf_counter() - started, 1e-9)
        generated = max(0, int(output[0].shape[-1]) - input_length)
        self._generation_tokens += generated
        self._generation_seconds += elapsed
        if streamer is not None:
            return ""
        answer = self.tokenizer.decode(
            output[0][input_length:], skip_special_tokens=True
        )
        return strip_thinking(answer)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        encoded, input_length, output_budget = self._prepare_inputs(
            system_prompt, user_prompt, max_tokens, num_ctx, json_mode=json_mode
        )
        return self._generate(encoded, input_length, output_budget)

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Iterator[str]:
        try:
            from transformers import TextIteratorStreamer
        except ImportError as exc:
            raise RuntimeError("Streaming requires Hugging Face Transformers.") from exc

        encoded, input_length, output_budget = self._prepare_inputs(
            system_prompt, user_prompt, max_tokens, num_ctx
        )
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=None,
        )
        errors: List[BaseException] = []

        def generate_in_background() -> None:
            try:
                self._generate(encoded, input_length, output_budget, streamer=streamer)
            except BaseException as exc:
                errors.append(exc)
                streamer.on_finalized_text("", stream_end=True)

        worker = threading.Thread(
            target=generate_in_background, name="covtris-transformers-generation"
        )
        worker.start()
        try:
            for text in streamer:
                if text:
                    yield text
        finally:
            worker.join()
        if errors:
            raise RuntimeError(
                f"Transformers generation failed: {errors[0]}"
            ) from errors[0]

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_embedding_model()
        torch = self._torch
        vectors: List[List[float]] = []
        with self._lock, torch.inference_mode():
            for offset in range(0, len(texts), self.batch_size):
                batch = texts[offset : offset + self.batch_size]
                encoded = self._embedding_tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.embedding_max_length,
                    return_tensors="pt",
                )
                encoded = {
                    key: value.to(self._embedding_device)
                    for key, value in encoded.items()
                }
                output = self._embedding_model(**encoded)
                token_embeddings = output.last_hidden_state
                mask = (
                    encoded["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
                )
                pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                    min=1
                )
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
                rows = pooled.cpu().tolist()
                vectors.extend(
                    [
                        [float(value) for value in row]
                        if all(math.isfinite(float(x)) for x in row)
                        else []
                        for row in rows
                    ]
                )
        if len(vectors) != len(texts) or any(not row for row in vectors):
            raise RuntimeError("Transformers embedder returned invalid vectors.")
        return vectors

    def _ensure_embedding_model(self) -> None:
        if self._embedding_model is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.embed_model,
                local_files_only=self._local_files_only,
                trust_remote_code=self._trust_remote_code,
            )
            model = AutoModel.from_pretrained(
                self.embed_model,
                local_files_only=self._local_files_only,
                trust_remote_code=self._trust_remote_code,
                torch_dtype=(
                    self._torch.float16
                    if self.device == "cuda"
                    else self._torch.float32
                ),
            )
            device = self._torch.device(self.device)
            model.to(device)
            model.eval()
            self._embedding_tokenizer = tokenizer
            self._embedding_model = model
            self._embedding_device = device
        except Exception as exc:
            raise RuntimeError(
                f"Could not load embedding model {self.embed_model!r}: {exc}"
            ) from exc

    def metrics_snapshot(self) -> Dict[str, Any]:
        """Return cumulative generation and accelerator telemetry for query deltas."""
        result: Dict[str, Any] = {
            "generation_tokens": self._generation_tokens,
            "generation_seconds": self._generation_seconds,
            "device": self.device,
            "load_in_4bit": self._load_in_4bit,
        }
        if self.device == "cuda":
            result["gpu_memory_allocated_bytes"] = int(
                self._torch.cuda.memory_allocated()
            )
            result["gpu_memory_reserved_bytes"] = int(
                self._torch.cuda.memory_reserved()
            )
            result["gpu_max_memory_allocated_bytes"] = int(
                self._torch.cuda.max_memory_allocated()
            )
        return result

    def reset_gpu_peak_memory(self) -> None:
        """Reset CUDA's peak counter so the next query gets its own high-water mark."""
        if self.device == "cuda":
            self._torch.cuda.reset_peak_memory_stats()

    def close(self) -> None:
        """Release model memory when the benchmark is complete."""
        with self._lock:
            self._embedding_model = None
            self._embedding_tokenizer = None
            self.model = None
        if self.device == "cuda":
            self._torch.cuda.empty_cache()
