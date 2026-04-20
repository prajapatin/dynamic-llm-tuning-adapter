"""
Inference module — builds prompts and generates responses using the active adapter.
"""

import logging

import torch

from config.settings import DEVICE, MAX_NEW_TOKENS, REPETITION_PENALTY, TEMPERATURE, TOP_P
from src.adapter_registry import get_adapter_info
from src.model_manager import model_manager

logger = logging.getLogger(__name__)


def build_chat_prompt(user_message: str, system_message: str) -> str:
    """Format a user message into the Llama 3.1 Instruct chat template."""
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_message}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_message}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def generate_response(
    prompt: str,
    user_type: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    repetition_penalty: float = REPETITION_PENALTY,
) -> dict:
    """
    Generate a response for the given prompt using the adapter
    corresponding to ``user_type``.

    Returns a dict with keys: user_type, adapter_used, prompt, response.
    """
    # Resolve adapter info & switch
    adapter_info = get_adapter_info(user_type)
    active = model_manager.set_adapter(user_type)

    # Build the full chat prompt
    full_prompt = build_chat_prompt(prompt, adapter_info.system_message)

    # Tokenize
    tokenizer = model_manager.tokenizer
    model = model_manager.model

    # With device_map="auto", .device may not exist on the top-level module;
    # find the device of the first parameter instead.
    input_device = next(model.parameters()).device
    inputs = tokenizer(
        full_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(input_device)

    # Llama 3 Instruct terminators
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=terminators,
            use_cache=True,
        )

    # Decode only the new tokens (strip the input prompt tokens)
    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    logger.info("Generated %d tokens for user_type=%s", len(generated_ids), user_type)

    return {
        "user_type": user_type,
        "adapter_used": active,
        "prompt": prompt,
        "response": response_text,
    }
