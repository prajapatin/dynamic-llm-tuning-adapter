#!/usr/bin/env python3
"""
Fine-tune a LoRA adapter on top of the base LLM.

Usage:
    python scripts/train_adapter.py --adapter-type customer
    python scripts/train_adapter.py --adapter-type partner --epochs 5 --lr 1e-4
"""

import argparse
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig

# ---------------------------------------------------------------------------
# Allow imports from project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    BASE_MODEL_NAME,
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    CUSTOMER_ADAPTER_DIR,
    CUSTOMER_TRAIN_DATA,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_SEQ_LENGTH,
    DEVICE,
    HAS_CUDA,
    HAS_MPS,
    LOAD_IN_4BIT,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MODEL_DTYPE,
    PARTNER_ADAPTER_DIR,
    PARTNER_TRAIN_DATA,
)

# ---------------------------------------------------------------------------
# Adapter-type → data & output directory mapping
# ---------------------------------------------------------------------------
ADAPTER_MAP = {
    "customer": {
        "data_path": str(CUSTOMER_TRAIN_DATA),
        "output_dir": str(CUSTOMER_ADAPTER_DIR),
        "system_message": (
            "You are a friendly and enthusiastic e-commerce customer support assistant. "
            "Use a warm, casual tone with emojis and be helpful."
        ),
    },
    "partner": {
        "data_path": str(PARTNER_TRAIN_DATA),
        "output_dir": str(PARTNER_ADAPTER_DIR),
        "system_message": (
            "You are a professional e-commerce business partner support assistant. "
            "Use formal language, reference partner portals, SLAs, and business terms."
        ),
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_prompt(example: dict, system_message: str) -> str:
    """Format a single training example into the Llama 3.1 chat template."""
    user_content = example["instruction"]
    if example.get("input"):
        user_content += f"\n\nContext: {example['input']}"

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_message}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_content}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{example['output']}<|eot_id|>"
    )
    return prompt


def load_base_model_and_tokenizer():
    """Load the base model (optionally quantised to 4-bit) and tokenizer."""
    print(f"  Device     : {DEVICE}")
    print(f"  4-bit quant: {LOAD_IN_4BIT}")

    load_kwargs: dict = {"trust_remote_code": True}

    if LOAD_IN_4BIT and HAS_CUDA:
        compute_dtype = getattr(torch, BNB_4BIT_COMPUTE_DTYPE)
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
    elif HAS_CUDA:
        load_kwargs["torch_dtype"] = MODEL_DTYPE
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = MODEL_DTYPE

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        **load_kwargs,
    )

    if not HAS_CUDA:
        model = model.to(DEVICE)

    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    return model, tokenizer


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train(
    adapter_type: str,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
):
    """Fine-tune a LoRA adapter for the given adapter type."""
    cfg = ADAPTER_MAP[adapter_type]
    print(f"\n{'='*60}")
    print(f"  Training LoRA adapter: {adapter_type}")
    print(f"  Data       : {cfg['data_path']}")
    print(f"  Output     : {cfg['output_dir']}")
    print(f"  Epochs     : {epochs}")
    print(f"  LR         : {learning_rate}")
    print(f"  Batch size : {batch_size}")
    print(f"{'='*60}\n")

    # --- Load model & tokenizer ----
    model, tokenizer = load_base_model_and_tokenizer()

    # --- LoRA config ---
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # --- Dataset ---
    dataset = load_dataset("json", data_files=cfg["data_path"], split="train")

    def formatting_func(example):
        """Return formatted prompt(s) for SFTTrainer."""
        if isinstance(example["instruction"], list):
            texts = []
            for i in range(len(example["instruction"])):
                ex = {
                    "instruction": example["instruction"][i],
                    "input": example["input"][i] if example.get("input") and example["input"][i] else "",
                    "output": example["output"][i],
                }
                texts.append(build_prompt(ex, cfg["system_message"]))
            return texts
        else:
            ex = {
                "instruction": example["instruction"],
                "input": example["input"] if example.get("input") else "",
                "output": example["output"],
            }
            return build_prompt(ex, cfg["system_message"])

    # --- Training arguments ---
    output_dir = cfg["output_dir"]
    # Optimizer & precision settings per platform
    if HAS_CUDA:
        optim = "paged_adamw_8bit"
        fp16 = True
        bf16 = False
    elif HAS_MPS:
        optim = "adamw_torch"
        fp16 = False
        bf16 = False  # MPS fp32 is most stable
    else:
        optim = "adamw_torch"
        fp16 = False
        bf16 = False

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="epoch",
        fp16=fp16,
        bf16=bf16,
        report_to="none",
        optim=optim,
        seed=42,
        max_length=max_seq_length,
    )

    # --- Trainer ---
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
        formatting_func=formatting_func,
        processing_class=tokenizer,
    )

    print("Starting training …")
    trainer.train()

    # --- Save adapter weights ---
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nAdapter saved to {output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a LoRA adapter (customer or partner)"
    )
    parser.add_argument(
        "--adapter-type",
        type=str,
        required=True,
        choices=["customer", "partner"],
        help="Which adapter to train: 'customer' or 'partner'",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"Learning rate (default: {DEFAULT_LEARNING_RATE})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Per-device batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=DEFAULT_MAX_SEQ_LENGTH,
        help=f"Maximum sequence length (default: {DEFAULT_MAX_SEQ_LENGTH})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        adapter_type=args.adapter_type,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
    )
