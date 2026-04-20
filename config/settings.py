"""
Central configuration for the Dynamic LLM Tuning Adapter project.
All paths, model identifiers, and hyper-parameters live here.
"""

import os
import platform
from pathlib import Path

import psutil
import torch
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
ADAPTERS_DIR = PROJECT_ROOT / "adapters"

CUSTOMER_ADAPTER_DIR = ADAPTERS_DIR / "customer"
PARTNER_ADAPTER_DIR = ADAPTERS_DIR / "partner"

CUSTOMER_TRAIN_DATA = DATA_DIR / "customer_train.jsonl"
PARTNER_TRAIN_DATA = DATA_DIR / "partner_train.jsonl"

# ──────────────────────────────────────────────
# Base Model
# ──────────────────────────────────────────────
BASE_MODEL_NAME = os.getenv(
    "BASE_MODEL_NAME",
    "meta-llama/Llama-3.1-8B-Instruct",
)

# ──────────────────────────────────────────────
# LoRA Hyper-parameters
# ──────────────────────────────────────────────
LORA_R = int(os.getenv("LORA_R", "16"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "32"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))
LORA_TARGET_MODULES = ["q_proj", "v_proj"]

# ──────────────────────────────────────────────
# Training Defaults
# ──────────────────────────────────────────────
DEFAULT_EPOCHS = int(os.getenv("DEFAULT_EPOCHS", "3"))
DEFAULT_LEARNING_RATE = float(os.getenv("DEFAULT_LEARNING_RATE", "2e-4"))
DEFAULT_BATCH_SIZE = int(os.getenv("DEFAULT_BATCH_SIZE", "4"))
DEFAULT_MAX_SEQ_LENGTH = int(os.getenv("DEFAULT_MAX_SEQ_LENGTH", "512"))

# ──────────────────────────────────────────────
# Generation Defaults
# ──────────────────────────────────────────────
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.15"))

# ──────────────────────────────────────────────
# Device & Platform Detection
# ──────────────────────────────────────────────
HAS_CUDA = torch.cuda.is_available()
HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

# Minimum RAM (GiB) required to use MPS. The 8B model must be loaded in
# float32 on MPS to avoid float16 generation hangs.  float32 needs ~32 GiB
# so we require at least 32 GiB of unified memory before enabling MPS.
MPS_MIN_MEMORY_GIB = int(os.getenv("MPS_MIN_MEMORY_GIB", "32"))
SYSTEM_MEMORY_GIB = psutil.virtual_memory().total / (1024 ** 3)

def get_device() -> str:
    """Return the best available torch device string."""
    if HAS_CUDA:
        return "cuda"
    if HAS_MPS and SYSTEM_MEMORY_GIB >= MPS_MIN_MEMORY_GIB:
        return "mps"
    # Not enough memory for MPS float32, or MPS unavailable — fall back to CPU.
    return "cpu"

DEVICE = get_device()

# ──────────────────────────────────────────────
# Quantization (4-bit via bitsandbytes, CUDA only)
# ──────────────────────────────────────────────
_user_wants_4bit = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"
LOAD_IN_4BIT = _user_wants_4bit and HAS_CUDA  # bitsandbytes requires CUDA
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_4BIT_QUANT_TYPE = "nf4"

# Model dtype for non-quantised loading.
# MPS requires float32 (float16 causes generation hangs with Llama 3.1).
# CPU uses float16 to fit in limited RAM.  CUDA uses float16 as well.
if DEVICE == "mps":
    MODEL_DTYPE = torch.float32
elif HAS_CUDA:
    MODEL_DTYPE = torch.float16
else:
    MODEL_DTYPE = torch.float16

# ──────────────────────────────────────────────
# API
# ──────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
