import mmap
import os
import struct
import time
from typing import Optional, Tuple
import numpy as np

from psk_algorithms import (
    extract_outliers,
    quantize_int2_mse_grid,
    dequantize_int2,
    pack_int2,
    unpack_int2,
    compute_model_fingerprint,
    compute_crc32,
    verify_crc32,
    evaluate_reconstruction,
)

PSK_MAGIC = b"PSK2"
HEADER_FMT = "<4s16sHIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def write_psk_file(
    filename: str,
    weights: np.ndarray,
    model_id: str = "Qwen2.5-0.5B-Instruct",
    group_size: int = 32,
    outlier_ratio: float = 0.01,
    response_text: str = "",
) -> int:
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    cleaned, o_idx, o_vals = extract_outliers(weights, outlier_ratio=outlier_ratio)
    q_vals, scales, mins = quantize_int2_mse_grid(cleaned, group_size=group_size)
    packed_bytes, orig_len = pack_int2(q_vals)

    model_hash = compute_model_fingerprint(model_id)
    text_bytes = response_text.encode("utf-8")
    scales_bytes = scales.tobytes()
    mins_bytes = mins.tobytes()
    o_idx_bytes = o_idx.tobytes()
    o_vals_bytes = o_vals.tobytes()

    header = struct.pack(
        HEADER_FMT,
        PSK_MAGIC,
        model_hash,
        group_size,
        orig_len,
        len(scales),
        len(packed_bytes),
        len(o_idx),
        len(text_bytes),
    )

    body = header + packed_bytes + scales_bytes + mins_bytes + o_idx_bytes + o_vals_bytes + text_bytes
    crc_footer = struct.pack("<I", compute_crc32(body))

    with open(filename, "wb") as f:
        f.write(body)
        f.write(crc_footer)

    return os.path.getsize(filename)


def read_psk_mmap(filename: str, expected_model_id: str = "Qwen2.5-0.5B-Instruct"):
    expected_hash = compute_model_fingerprint(expected_model_id)

    with open(filename, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            total_len = len(mm)
            body = mm[: total_len - 4]
            stored_crc = struct.unpack("<I", mm[total_len - 4 :])[0]

            if not verify_crc32(body, stored_crc):
                raise ValueError("CRC32 check failed! .psk file is corrupted.")

            (
                magic,
                model_hash,
                group_size,
                orig_len,
                num_groups,
                packed_len,
                outlier_count,
                text_len,
            ) = struct.unpack(HEADER_FMT, body[:HEADER_SIZE])

            if magic != PSK_MAGIC:
                raise ValueError("Invalid .psk magic header!")
            if model_hash != expected_hash:
                raise ValueError("Model fingerprint mismatch! Recompute .psk cache for this model.")

            offset = HEADER_SIZE
            packed_bytes = body[offset : offset + packed_len]
            offset += packed_len

            scales_len = num_groups * 2
            scales = np.frombuffer(body[offset : offset + scales_len], dtype=np.float16)
            offset += scales_len

            mins = np.frombuffer(body[offset : offset + scales_len], dtype=np.float16)
            offset += scales_len

            o_idx_len = outlier_count * 4
            o_idx = np.frombuffer(body[offset : offset + o_idx_len], dtype=np.uint32)
            offset += o_idx_len

            o_vals_len = outlier_count * 2
            o_vals = np.frombuffer(body[offset : offset + o_vals_len], dtype=np.float16)
            offset += o_vals_len

            response_text = body[offset : offset + text_len].decode("utf-8")

    q_vals = unpack_int2(packed_bytes, orig_len)
    restored_weights = dequantize_int2(
        q_vals, scales, mins, group_size=group_size, outlier_idx=o_idx, outlier_vals=o_vals
    )
    return restored_weights, response_text


class PSKEngine:
    """Developer-friendly wrapper around .PSK v2.0 read/write operations."""

    def __init__(
        self,
        model_id: str = "Qwen2.5-0.5B-Instruct",
        group_size: int = 32,
        outlier_ratio: float = 0.01,
    ):
        self.model_id = model_id
        self.group_size = group_size
        self.outlier_ratio = outlier_ratio

    def save(
        self,
        filename: str,
        weights: np.ndarray,
        response_text: str = "",
        group_size: Optional[int] = None,
        outlier_ratio: Optional[float] = None,
    ) -> int:
        """Compress and save a KV-cache tensor to a .psk file."""
        return write_psk_file(
            filename=filename,
            weights=weights,
            model_id=self.model_id,
            group_size=self.group_size if group_size is None else group_size,
            outlier_ratio=self.outlier_ratio if outlier_ratio is None else outlier_ratio,
            response_text=response_text,
        )

    def load(
        self,
        filename: str,
        expected_model_id: Optional[str] = None,
    ) -> Tuple[np.ndarray, str]:
        """Zero-copy mmap load a .psk file with fingerprint & CRC32 validation."""
        return read_psk_mmap(
            filename=filename,
            expected_model_id=expected_model_id or self.model_id,
        )


if __name__ == "__main__":
    np.random.seed(42)
    weights = np.random.normal(0.0, 0.3, size=16384).astype(np.float32)
    outlier_positions = np.random.choice(16384, size=160, replace=False)
    weights[outlier_positions] *= 15.0

    model_name = "Qwen2.5-0.5B-Instruct"
    psk_file = os.path.join("cache", "cache_v2.psk")

    engine = PSKEngine(model_id=model_name, group_size=32, outlier_ratio=0.01)

    t0 = time.perf_counter()
    psk_size = engine.save(
        psk_file,
        weights,
        response_text="System rules cached in .psk v2 format.",
    )
    write_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    restored, text_out = engine.load(psk_file)
    read_ms = (time.perf_counter() - t1) * 1000.0

    metrics = evaluate_reconstruction(weights, restored)
    fp32_size = weights.nbytes
    fp16_size = fp32_size // 2

    print("=== .PSK v2.0 Benchmark (16,384 weights w/ outliers) ===")
    print(f"FP32 raw size       : {fp32_size:,} bytes")
    print(f"FP16 raw size       : {fp16_size:,} bytes")
    print(f".psk v2 file size   : {psk_size:,} bytes")
    print(f"Compression vs FP32 : {fp32_size / psk_size:.2f}x smaller")
    print(f"Compression vs FP16 : {fp16_size / psk_size:.2f}x smaller")
    print(f"Write latency       : {write_ms:.2f} ms")
    print(f"mmap Read latency   : {read_ms:.2f} ms")
    print(f"MAE                 : {metrics['mae']:.5f}")
    print(f"Max Abs Error       : {metrics['max_error']:.5f}")
    print(f"Cosine Similarity   : {metrics['cosine_similarity']:.5f}")
    print(f"Restored Text       : {text_out}")