"""
benchmark_real_llm.py
Real LLM KV-Cache Benchmark: FP16 Baseline vs .PSK v2.0 (2-bit MSE Grid + Outliers + mmap)
Model: Qwen/Qwen2.5-0.5B-Instruct
"""

import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from psk_engine import write_psk_file, read_psk_mmap
from psk_algorithms import evaluate_reconstruction

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_FILE = os.path.join("cache", "qwen_kv_layer0.psk")


def main():
    print(f"Loading {MODEL_ID} locally...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
    ).to(device)
    model.eval()

    system_prompt = (
        "You are a production AI infrastructure assistant specializing in "
        "zero-copy caching, Kubernetes, and GCP Cloud Run deployments. "
        "Always give concise, factual, and architecture-focused answers."
    )
    inputs = tokenizer(system_prompt, return_tensors="pt").to(device)

    print("Running forward pass to extract real KV-cache...")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)

    # Extract real Key tensor from Layer 0
    past_kv = outputs.past_key_values
    if hasattr(past_kv, "layers") and len(past_kv.layers) > 0:
        key_layer0 = past_kv.layers[0].keys
    elif hasattr(past_kv, "key_cache"):
        key_layer0 = past_kv.key_cache[0]
    elif hasattr(past_kv, "to_legacy_cache"):
        key_layer0 = past_kv.to_legacy_cache()[0][0]
    else:
        key_layer0 = past_kv[0][0]

    fp16_np = key_layer0.detach().cpu().numpy().astype(np.float16)
    fp32_flat = fp16_np.transpose(0, 1, 3, 2).astype(np.float32).reshape(-1)
    fp16_bytes = fp16_np.nbytes

    print(f"\nExtracted Layer-0 Key Tensor Shape : {fp16_np.shape}")
    print(f"Total Elements                     : {len(fp32_flat):,}")

    # 1. Save real KV tensor to .psk v2.0
    t0 = time.perf_counter()
    psk_size = write_psk_file(
        CACHE_FILE,
        fp32_flat,
        model_id=MODEL_ID,
        group_size=16,
        outlier_ratio=0.0,
        response_text=system_prompt,
    )
    write_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Zero-copy mmap read back
    t1 = time.perf_counter()
    restored_flat, restored_prompt = read_psk_mmap(
        CACHE_FILE, expected_model_id=MODEL_ID
    )
    read_ms = (time.perf_counter() - t1) * 1000.0

    # 3. Evaluate fidelity against original FP16 KV tensor
    metrics = evaluate_reconstruction(fp32_flat, restored_flat)

    print("\n=== Real LLM KV-Cache Benchmark (Layer 0 Key) ===")
    print(f"FP16 Baseline Size  : {fp16_bytes:,} bytes")
    print(f".psk v2 File Size   : {psk_size:,} bytes")
    print(f"Compression vs FP16 : {fp16_bytes / psk_size:.2f}x smaller")
    print(f"Write Latency       : {write_ms:.2f} ms")
    print(f"mmap Read Latency   : {read_ms:.2f} ms")
    print(f"MAE                 : {metrics['mae']:.5f}")
    print(f"Max Abs Error       : {metrics['max_error']:.5f}")
    print(f"Cosine Similarity   : {metrics['cosine_similarity']:.5f}")
    print(f"Prompt Restored OK  : {restored_prompt == system_prompt}")


if __name__ == "__main__":
    main()
