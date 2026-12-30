import hashlib
import zlib
from typing import Dict, Tuple
import numpy as np


def extract_outliers(
    weights: np.ndarray, outlier_ratio: float = 0.01
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = weights.astype(np.float32).copy()
    k = max(1, int(len(flat) * outlier_ratio)) if len(flat) >= 100 else 0
    if k == 0:
        return flat, np.array([], dtype=np.uint32), np.array([], dtype=np.float16)

    idx = np.argpartition(np.abs(flat), -k)[-k:]
    idx = np.sort(idx).astype(np.uint32)
    vals = flat[idx].astype(np.float16)

    median_val = float(np.median(flat))
    flat[idx] = median_val
    return flat, idx, vals


def quantize_int2_mse_grid(
    weights: np.ndarray,
    group_size: int = 32,
    shrink_ratios: np.ndarray = np.linspace(0.75, 1.0, 11),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    orig_len = len(weights)
    pad_len = (group_size - (orig_len % group_size)) % group_size
    if pad_len > 0:
        weights = np.pad(weights, (0, pad_len), mode="constant")

    groups = weights.reshape(-1, group_size).astype(np.float32)
    num_groups = groups.shape[0]

    raw_mins = groups.min(axis=1)
    raw_maxs = groups.max(axis=1)
    raw_ranges = raw_maxs - raw_mins

    best_mse = np.full(num_groups, np.inf, dtype=np.float32)
    best_scales = np.ones(num_groups, dtype=np.float32)
    best_mins = raw_mins.copy()
    best_q = np.zeros_like(groups, dtype=np.uint8)

    for ratio in shrink_ratios:
        margin = raw_ranges * (1.0 - ratio) / 2.0
        c_min = raw_mins + margin
        c_max = raw_maxs - margin
        scales = np.where((c_max - c_min) > 1e-8, (c_max - c_min) / 3.0, 1.0)

        q = np.clip(np.round((groups - c_min[:, None]) / scales[:, None]), 0, 3)
        restored = q * scales[:, None] + c_min[:, None]
        mse = np.mean((groups - restored) ** 2, axis=1)

        improved = mse < best_mse
        best_mse[improved] = mse[improved]
        best_scales[improved] = scales[improved]
        best_mins[improved] = c_min[improved]
        best_q[improved] = q[improved].astype(np.uint8)

    return best_q.reshape(-1)[:orig_len], best_scales.astype(np.float16), best_mins.astype(np.float16)


def dequantize_int2(
    q_vals: np.ndarray,
    scales: np.ndarray,
    mins: np.ndarray,
    group_size: int = 32,
    outlier_idx: np.ndarray = None,
    outlier_vals: np.ndarray = None,
) -> np.ndarray:
    orig_len = len(q_vals)
    pad_len = (group_size - (orig_len % group_size)) % group_size
    if pad_len > 0:
        q_vals = np.pad(q_vals, (0, pad_len), mode="constant")

    groups = q_vals.reshape(-1, group_size).astype(np.float32)
    restored = groups * scales.astype(np.float32)[:, None] + mins.astype(np.float32)[:, None]
    out = restored.reshape(-1)[:orig_len]

    if outlier_idx is not None and len(outlier_idx) > 0:
        out[outlier_idx] = outlier_vals.astype(np.float32)
    return out


def pack_int2(q_weights: np.ndarray) -> Tuple[bytes, int]:
    orig_len = len(q_weights)
    pad_len = (4 - (orig_len % 4)) % 4
    if pad_len > 0:
        q_weights = np.pad(q_weights, (0, pad_len), mode="constant")

    b = q_weights.reshape(-1, 4).astype(np.uint8)
    packed = (b[:, 0] << 6) | (b[:, 1] << 4) | (b[:, 2] << 2) | b[:, 3]
    return packed.tobytes(), orig_len


def unpack_int2(packed_bytes: bytes, original_len: int) -> np.ndarray:
    arr = np.frombuffer(packed_bytes, dtype=np.uint8)
    b0 = (arr >> 6) & 0x03
    b1 = (arr >> 4) & 0x03
    b2 = (arr >> 2) & 0x03
    b3 = arr & 0x03
    return np.stack([b0, b1, b2, b3], axis=1).reshape(-1)[:original_len]


def compute_model_fingerprint(model_id: str) -> bytes:
    return hashlib.sha256(model_id.encode("utf-8")).digest()[:16]


def compute_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def verify_crc32(data: bytes, expected_crc: int) -> bool:
    return compute_crc32(data) == expected_crc


def evaluate_reconstruction(original: np.ndarray, reconstructed: np.ndarray) -> Dict[str, float]:
    diff = np.abs(original - reconstructed)
    mae = float(np.mean(diff))
    max_err = float(np.max(diff))
    denom = float(np.linalg.norm(original) * np.linalg.norm(reconstructed)) or 1.0
    cosine_sim = float(np.dot(original, reconstructed) / denom)
    return {"mae": mae, "max_error": max_err, "cosine_similarity": cosine_sim}
