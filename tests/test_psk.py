import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from psk_engine import write_psk_file, read_psk_mmap
from psk_algorithms import evaluate_reconstruction


def run_tests():
    test_file = os.path.join(os.path.dirname(__file__), "..", "cache", "test_edge.psk")
    np.random.seed(123)
    weights = np.random.normal(0.0, 0.5, size=2048).astype(np.float32)

    write_psk_file(test_file, weights, model_id="model-A", response_text="OK")
    restored, text = read_psk_mmap(test_file, expected_model_id="model-A")
    metrics = evaluate_reconstruction(weights, restored)
    assert text == "OK", "Text mismatch!"
    assert metrics["cosine_similarity"] > 0.90, f"Low cosine similarity: {metrics['cosine_similarity']}"
    print("[PASS] Roundtrip accuracy & text restore")

    try:
        read_psk_mmap(test_file, expected_model_id="model-B")
        raise AssertionError("Expected model fingerprint mismatch error!")
    except ValueError as e:
        assert "fingerprint mismatch" in str(e).lower()
        print("[PASS] Model fingerprint mismatch rejected")

    with open(test_file, "r+b") as f:
        f.seek(50)
        original_byte = f.read(1)
        f.seek(50)
        f.write(bytes([original_byte[0] ^ 0xFF]))

    try:
        read_psk_mmap(test_file, expected_model_id="model-A")
        raise AssertionError("Expected CRC32 error!")
    except ValueError as e:
        assert "crc32" in str(e).lower()
        print("[PASS] CRC32 corruption detected")

    if os.path.exists(test_file):
        os.remove(test_file)
    print("\nAll tests passed!")


if __name__ == "__main__":
    run_tests()
