"""
Model Manager — loads the base LLM once and dynamically swaps LoRA adapters.
"""

import logging
from pathlib import Path
from threading import Lock
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config.settings import (
    BASE_MODEL_NAME,
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    DEVICE,
    HAS_CUDA,
    HAS_MPS,
    LOAD_IN_4BIT,
    MODEL_DTYPE,
)
from src.adapter_registry import ADAPTER_REGISTRY, AdapterInfo

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Singleton-style manager that holds the base model in memory and
    loads / switches between named LoRA adapters without reloading the
    full model weights.
    """

    def __init__(self):
        self._model: Optional[PeftModel] = None
        self._tokenizer: Optional[AutoTokenizer] = None
        self._loaded_adapters: set = set()
        self._active_adapter: Optional[str] = None
        self._lock = Lock()
        self._base_loaded = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------
    def load_base_model(self) -> None:
        """Load the base model and tokenizer into GPU / CPU memory."""
        if self._base_loaded:
            logger.info("Base model already loaded — skipping.")
            return

        logger.info(
            "Loading base model: %s  (device=%s, 4-bit=%s)",
            BASE_MODEL_NAME, DEVICE, LOAD_IN_4BIT,
        )

        load_kwargs: dict = {"trust_remote_code": True}

        # device_map="auto" works well on CUDA with accelerate.
        # For MPS / CPU we skip device_map and move manually after loading.
        if HAS_CUDA:
            load_kwargs["device_map"] = "auto"

        if LOAD_IN_4BIT and HAS_CUDA:
            compute_dtype = getattr(torch, BNB_4BIT_COMPUTE_DTYPE)
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = MODEL_DTYPE

        load_kwargs["tie_word_embeddings"] = False

        logger.info("Calling AutoModelForCausalLM.from_pretrained...")
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            **load_kwargs,
        )
        logger.info("Base model instantiated.")

        # For MPS / CPU: move model to the target device explicitly
        if not HAS_CUDA:
            logger.info("Moving model to device: %s", DEVICE)
            base_model = base_model.to(DEVICE)

        logger.info("Calling AutoTokenizer.from_pretrained...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_NAME,
            trust_remote_code=True,
        )
        logger.info("Tokenizer loaded.")
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            self._tokenizer.padding_side = "right"

        # Wrap with the first available adapter via PeftModel.from_pretrained,
        # then load remaining adapters via the PEFT model's load_adapter.
        # We use PEFT's own loader (not transformers' native load_adapter)
        # to avoid caching_allocator_warmup which crashes on MPS.
        first_loaded = False
        for key, info in ADAPTER_REGISTRY.items():
            if not self._adapter_weights_exist(info.path):
                logger.warning(
                    "Skipping adapter '%s' — no weights found in %s", key, info.path
                )
                continue
            if not first_loaded:
                logger.info("Wrapping base model with first adapter: %s", key)
                base_model = PeftModel.from_pretrained(
                    base_model,
                    str(info.path),
                    adapter_name=key,
                )
                self._model = base_model
                self._loaded_adapters.add(key)
                self._active_adapter = key
                first_loaded = True
            else:
                self._load_adapter(key, info)

        if not first_loaded:
            # No adapters available — keep raw base model
            self._model = base_model
            logger.warning(
                "No trained LoRA adapters found — inference will use the base model."
            )

        self._base_loaded = True
        if self._loaded_adapters:
            logger.info("All adapters loaded. Active: %s", self._active_adapter)

    def set_adapter(self, user_type: str) -> str:
        """Switch the active LoRA adapter (thread-safe)."""
        user_type = user_type.lower().strip()
        if user_type not in ADAPTER_REGISTRY:
            valid = ", ".join(ADAPTER_REGISTRY.keys())
            raise ValueError(
                f"Unknown user_type '{user_type}'. Valid: {valid}"
            )

        with self._lock:
            if user_type not in self._loaded_adapters:
                logger.warning(
                    "Adapter '%s' not loaded (weights missing?) — using base model.",
                    user_type,
                )
                return user_type
            if self._active_adapter != user_type:
                logger.info("Switching adapter: %s → %s", self._active_adapter, user_type)
                self._model.set_adapter(user_type)
                self._active_adapter = user_type
            return self._active_adapter

    @property
    def model(self) -> PeftModel:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_base_model() first.")
        return self._model

    @property
    def tokenizer(self) -> AutoTokenizer:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded. Call load_base_model() first.")
        return self._tokenizer

    @property
    def active_adapter(self) -> Optional[str]:
        return self._active_adapter

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    @staticmethod
    def _adapter_weights_exist(path: Path) -> bool:
        """Return True if the adapter directory contains weight files."""
        if not path.is_dir():
            return False
        # Look for standard PEFT/LoRA files
        marker_files = ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json")
        return any((path / f).exists() for f in marker_files)

    def _load_adapter(self, name: str, info: AdapterInfo) -> None:
        """Load an additional adapter into the existing PeftModel."""
        if name in self._loaded_adapters:
            return
        if not self._adapter_weights_exist(info.path):
            logger.warning(
                "Skipping adapter '%s' — no weights found in %s", name, info.path
            )
            return
        logger.info("Loading adapter: %s from %s", name, info.path)
        # Use PEFT's load_adapter (not transformers') to avoid MPS OOM
        self._model.load_adapter(str(info.path), adapter_name=name)
        self._loaded_adapters.add(name)
        if self._active_adapter is None:
            self._active_adapter = name


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
model_manager = ModelManager()
