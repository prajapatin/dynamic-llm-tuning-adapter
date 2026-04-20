# Dynamic LLM Fine-Tuning Adapter

> **One base model. Two LoRA adapters. Tone that adapts to who's asking.**

A production-style reference project that demonstrates how to fine-tune **two separate LoRA adapters** on top of **Llama 3.1 8B Instruct** and serve them through a single FastAPI endpoint that dynamically selects the adapter based on the caller's user type.

| User Type | Tone | Example |
|-----------|------|---------|
| **Customer** | Warm, friendly, emoji-rich | *"Hey there!  Your order is on its way!"* |
| **Partner** | Formal, professional, SLA-aware | *"Dear Partner, the shipment has been dispatched per your SLA terms."* |

---

## Architecture

```
                          ┌─────────────────────┐
                          │   FastAPI Server    │
                          │  POST /generate     │
                          │  { prompt,          │
                          │    user_type }      │
                          └──────────┬──────────┘
                                     │
                        ┌────────────▼────────────┐
                        │     Model Manager       │
                        │ (Singleton, Thread-safe)│
                        └────────────┬────────────┘
                                     │
                   ┌─────────────────┼───────────────┐
                   │                                 │
           ┌───────▼───────┐                ┌────────▼──────┐
           │  LoRA Adapter │                │  LoRA Adapter │
           │   "customer"  │                │   "partner"   │
           │  (warm/casual)│                │  (formal/pro) │
           └───────┬───────┘                └────────┬──────┘
                   │                                 │
                   └─────────────── ─┬───────────────┘
                                     │
                        ┌────────────▼────────────┐
                        │  Llama 3.1 8B Instruct  │
                        │  (4-bit quantised base) │
                        └─────────────────────────┘
```

**Key insight:** The base model is loaded **once** into GPU/MPS/CPU memory. LoRA adapters are tiny (a few MB each) and can be hot-swapped in milliseconds, no model reload required. Works on both NVIDIA CUDA GPUs and Apple Silicon Macs.

---

## Project Structure

```
dynamic-llm-tuning-adapter/
├── README.md                     ← You are here
├── requirements.txt              ← Pinned Python dependencies
├── config/
│   └── settings.py               ← Central configuration
├── data/
│   ├── customer_train.jsonl      ← 50 training samples (friendly tone)
│   └── partner_train.jsonl       ← 50 training samples (formal tone)
├── scripts/
│   └── train_adapter.py          ← CLI to fine-tune LoRA adapters
├── src/
│   ├── adapter_registry.py       ← Maps user_type → adapter path/metadata
│   ├── model_manager.py          ← Loads base model & swaps adapters
│   ├── inference.py              ← Prompt building & generation
│   └── api/
│       ├── app.py                ← FastAPI application factory
│       ├── routes.py             ← Endpoint definitions
│       └── schemas.py            ← Pydantic request/response models
├── adapters/                     ← Created after training
│   ├── customer/                 ← Customer adapter weights
│   └── partner/                  ← Partner adapter weights
└── tests/
    └── test_api.py               ← Smoke tests (no GPU needed)
```

---

## Prerequisites

| Requirement | Details |
|------------|----------|
| **Python** | 3.10+ (managed via venv) |
| **GPU** | NVIDIA GPU (CUDA 11.8+) **or** Apple Silicon (M1/M2/M3/M4 via MPS) |
| **Hugging Face access** | Accepted Llama 3.1 license on [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |

---

## Quick Start

### 1. Install & setup virtual environment

```bash
# Create and activate a virtual environment using venv
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Authenticate with Hugging Face

```bash
hf auth login
# Paste your access token (must have accepted the Llama 3.1 license)
```

### 3. Fine-tune the adapters

Train both adapters (run each on a machine with GPU):

```bash
# Customer adapter (warm & friendly tone)
python scripts/train_adapter.py --adapter-type customer --epochs 3

# Partner adapter (formal & professional tone)
python scripts/train_adapter.py --adapter-type partner --epochs 3
```

This creates `adapters/customer/` and `adapters/partner/` with LoRA-only weights (~20-50 MB each).

#### Training CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--adapter-type` | *(required)* | `customer` or `partner` |
| `--epochs` | `3` | Number of training epochs |
| `--lr` | `2e-4` | Learning rate |
| `--batch-size` | `4` | Per-device train batch size |
| `--max-seq-length` | `512` | Max token sequence length |

### 4. Start the API server

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

The server loads the base model + both adapters on startup. Swagger UI is available at **http://localhost:8000/docs**.

### 5. Call the API

**Customer query:**

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the status of my order #12345?",
    "user_type": "customer"
  }'
```

**Expected response (customer adapter - warm & casual):**

```json
{
  "user_type": "customer",
  "adapter_used": "customer",
  "prompt": "What is the status of my order #12345?",
  "response": "Hey there! 😊 I just checked on your order #12345 and great news — it's been shipped! You should receive it within 3-5 business days. Let me know if you need anything else!"
}
```

**Partner query (same question, different tone):**

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the status of my order #12345?",
    "user_type": "partner"
  }'
```

**Expected response (partner adapter: formal & professional):**

```json
{
  "user_type": "partner",
  "adapter_used": "partner",
  "prompt": "What is the status of my order #12345?",
  "response": "Dear Partner, Thank you for your inquiry regarding Order #12345. Upon review, the order has been dispatched from our fulfillment center and is currently in transit. The estimated delivery window is 3-5 business days. Please do not hesitate to contact your dedicated account manager should you require further details."
}
```

---

## API Reference

### `GET /health`

Health check and readiness probe.

```json
{
  "status": "ok",
  "model_loaded": true,
  "active_adapter": "customer",
  "available_adapters": ["customer", "partner"]
}
```

### `GET /adapters`

List all registered LoRA adapters with metadata.

### `POST /generate`

Generate a response using the appropriate adapter.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `prompt` | string | Yes | The user's question (1–2048 chars) |
| `user_type` | enum | Yes | `"customer"` or `"partner"` |
| `max_new_tokens` | int | No | Override max generation length (1–1024) |
| `temperature` | float | No | Override sampling temperature (0.0–2.0) |

---

## How It Works: LoRA Adapter Switching

### What is LoRA?

**Low-Rank Adaptation (LoRA)** injects small trainable matrices into specific layers of a frozen base model. Instead of fine-tuning all 8 billion parameters, we only train ~0.1% of them resulting in:

- **Tiny adapter files** (~20-50 MB vs 16 GB for the full model)
- **Fast training** (minutes instead of hours)
- **No base model modification** (the same base serves multiple adapters)

### How does adapter switching work?

```python
# Conceptual flow inside model_manager.py
base_model = load("Llama-3.1-8B-Instruct")        # Loaded ONCE
peft_model = PeftModel(base_model, adapter="customer")  # Attach first adapter
peft_model.load_adapter("partner")                      # Load second adapter

# At inference time, just flip a switch:
peft_model.set_adapter("customer")  # → Warm, friendly responses
peft_model.set_adapter("partner")   # → Formal, professional responses
```

The `set_adapter()` call simply changes which LoRA matrices are active — it does **not** reload the model. This makes it near-instantaneous.

### Training data design

Both adapters are trained on the **same e-commerce support questions** but with different response styles:

| Question | Customer Response | Partner Response |
|----------|------------------|------------------|
| *"How do I return an item?"* | "Oh no, sorry about that!  Don't worry, returning it is super easy…" | "To initiate a return, please submit an RMA request through the Partner Portal…" |

This teaches each adapter to generate a distinct tone while keeping the factual content consistent.

---

## Platform Compatibility

The project auto-detects the runtime platform **and available system memory** to choose the best device and dtype automatically.

| | NVIDIA GPU (CUDA) | Apple Silicon (MPS) | CPU-only |
|---|---|---|---|
| **When selected** | CUDA available | MPS available **and** RAM ≥ 32 GiB | Fallback (MPS unavailable or RAM < 32 GiB) |
| **4-bit quantization** | Yes (bitsandbytes NF4) | No | No |
| **Model dtype** | float16 | float32 | float16 |
| **device_map** | `"auto"` | Explicit `.to("mps")` | Explicit `.to("cpu")` |
| **Training optimizer** | `paged_adamw_8bit` | `adamw_torch` | `adamw_torch` |
| **Training precision** | fp16 | fp32 | fp32 |
| **Memory needed** | ~8 GB VRAM (4-bit) | ~32 GB unified RAM (float32) | ~16 GB RAM (float16) |

### Why the 32 GiB MPS threshold?

Llama 3.1 8B in **float16 hangs on MPS** due to incomplete kernel support in the PyTorch MPS backend (affects attention + sampling ops with PEFT/LoRA). Loading in **float32** avoids the hang but doubles the memory footprint (~32 GB). Machines with < 32 GB unified memory therefore fall back to **CPU with float16**, which is slower but stable and fits in ~16 GB.

The threshold is configurable via the `MPS_MIN_MEMORY_GIB` environment variable (default: `32`).

The detection happens automatically in `config/settings.py`. No manual flags required.

---

## Configuration

All settings are centralised in `config/settings.py` and can be overridden via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_MODEL_NAME` | `meta-llama/Llama-3.1-8B-Instruct` | HF model identifier |
| `LORA_R` | `16` | LoRA rank |
| `LORA_ALPHA` | `32` | LoRA alpha |
| `LOAD_IN_4BIT` | `true` | Enable 4-bit quantisation (auto-disabled on non-CUDA) |
| `MPS_MIN_MEMORY_GIB` | `32` | Minimum system RAM (GiB) required to enable MPS device |
| `MAX_NEW_TOKENS` | `256` | Default generation length |
| `TEMPERATURE` | `0.7` | Default sampling temperature |
| `API_PORT` | `8000` | API server port |

---

## Running Tests

Tests use monkeypatched mocks, no GPU or model weights required:

```bash
pytest tests/ -v
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Base model | `transformers` (Hugging Face) |
| LoRA fine-tuning | `peft` + `trl` (SFTTrainer) |
| Quantisation | `bitsandbytes` (4-bit NF4, CUDA only) |
| API framework | `FastAPI` + `uvicorn` |
| Validation | `pydantic` v2 |
| Testing | `pytest` + `httpx` |

---

## License

This project is provided for educational and demonstration purposes.
The Llama 3.1 model is subject to the [Meta Llama 3.1 Community License Agreement](https://ai.meta.com/llama/license/).
