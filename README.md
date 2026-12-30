# .PSK v2.0 — Zero-Copy 2-Bit KV/Weight Cache Engine

Local prototype for 2-bit asymmetric group quantization with MSE-optimal clipping grid search, sparse outlier preservation, SHA-256 model fingerprinting, CRC32 integrity verification, and zero-copy mmap reading.


### Installation

pip install git+https://github.com/psk24091988/psk-kv-cache-engine.git

# Latest version
pip install git+https://github.com/psk24091988/psk-kv-cache-engine.git

# Pinned release (v2.0.0)
pip install git+https://github.com/psk24091988/psk-kv-cache-engine.git@v2.0.0

###### Basic Usage

from psk_engine import PSKEngine

engine = PSKEngine(model_id="Qwen2.5-0.5B-Instruct")
engine.save("cache.psk", kv_tensor, response_text="Cached context")
restored, text = engine.load("cache.psk")

## Quick Start
pip3 install -r requirements.txt
python3 psk_engine.py
python3 tests/test_psk.py

#### HUGGINGFACE
[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Space-blue)](https://huggingface.co/spaces/prashant-shankar/psk-kv-cache-engine)
[![Release](https://img.shields.io/github/v/tag/psk24091988/psk-kv-cache-engine?label=release&color=green)](https://github.com/psk24091988/psk-kv-cache-engine/releases/tag/v2.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Interactive Demo
Try `.PSK v2.0` directly in your browser (zero-dependency simulator — MSE-optimal INT2 quantization, sparse FP16 outlier preservation, compression ratio, MAE, and cosine similarity):

**[Open Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/prashant-shankar/psk-kv-cache-engine)**