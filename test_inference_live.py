#!/usr/bin/env python3
"""
Live test script to validate inference works correctly with the loaded LoRA adapters
and does not hang or OOM.
"""

import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

from src.model_manager import model_manager
from src.inference import generate_response

def run_test():
    print("Initialising Model Manager...")
    start_load = time.time()
    
    # Pre-load base model and adapters into GPU/MPS memory
    model_manager.load_base_model()
    
    print(f"Model loaded in {time.time() - start_load:.2f} seconds.")
    print("\n---------------------------------------------------------")
    
    prompt = "Hi, I placed an order last week and it still hasn't arrived. Can you help me?"
    user_type = "customer"
    
    print(f"Testing Inference for user_type: '{user_type}'")
    print(f"Prompt: {prompt}")
    
    start_gen = time.time()
    
    # Generate response
    # This invokes the generate_response pipeline from src/inference.py
    # which uses the bug-fixed float16 precision and no KV cache
    result = generate_response(
        prompt=prompt,
        user_type=user_type,
        max_new_tokens=20,  # Keeping it very short for a fast CPU test
        temperature=0.7
    )
    
    gen_time = time.time() - start_gen
    
    print(f"\nGeneration complete in {gen_time:.2f} seconds!")
    print(f"Response: {result['response']}")
    print("---------------------------------------------------------\n")

if __name__ == "__main__":
    run_test()
