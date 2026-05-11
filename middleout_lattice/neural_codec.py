"""Neural compression codec using transformer predictions + range coding."""
from __future__ import annotations

import hashlib
import math
import os
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from range_coder import RangeDecoder, RangeEncoder

MAGIC = b"NEUC2"
CHUNKED_MAGIC = b"NEU3"
NEURAL_EXTENSION = ".neuc"

def compressed_neural_path(source: Path) -> Path:
    return source.with_name(f"{source.name}{NEURAL_EXTENSION}")

def restored_neural_path(source: Path) -> Path:
    if source.name.endswith(NEURAL_EXTENSION):
        return source.with_name(source.name[: -len(NEURAL_EXTENSION)])
    return source.with_suffix("")

class _RollingContext:
    def __init__(self, context_len: int, device: torch.device, seed: bytes = b""):
        self.context_len = max(1, context_len)
        self.device = device
        self.buf = torch.zeros((1, self.context_len), dtype=torch.long, device=device)
        self.size = 0
        self.seed(seed)

    def seed(self, seed: bytes) -> None:
        self.size = 0
        for byte in seed[-self.context_len :]:
            self.append(int(byte))

    def tensor(self) -> torch.Tensor:
        if self.size == 0:
            return self.buf[:, :1]
        return self.buf[:, : self.size]

    def append(self, byte: int) -> None:
        if self.size < self.context_len:
            self.buf[0, self.size] = byte
            self.size += 1
        else:
            self.buf = torch.roll(self.buf, shifts=-1, dims=1)
            self.buf[0, -1] = byte

class _RollingByteContext:
    def __init__(self, context_len: int, seed: bytes = b""):
        self.context_len = max(1, context_len)
        self.buf = bytearray()
        self.seed(seed)

    def seed(self, seed: bytes) -> None:
        self.buf = bytearray(seed[-self.context_len :])

    def bytes(self) -> bytes:
        return bytes(self.buf) if self.buf else b""

    def append(self, byte: int) -> None:
        self.buf.append(byte)
        if len(self.buf) > self.context_len:
            del self.buf[0]

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _probs_to_cumfreq(probs: np.ndarray, scale: int = 65536) -> list[int]:
    freqs = (probs * scale).astype(int)
    freqs = freqs.clip(1)
    cum_freq = [0]
    for f in freqs:
        cum_freq.append(cum_freq[-1] + int(f))
    return cum_freq

def _pack_chunked_archive(header: dict[str, object], payloads: list[bytes]) -> bytes:
    header_bytes = __import__("json").dumps(header, separators=(",", ":")).encode("utf-8")
    return CHUNKED_MAGIC + len(header_bytes).to_bytes(8, "little") + header_bytes + b"".join(payloads)

def _unpack_chunked_archive(blob: bytes) -> tuple[dict[str, object], memoryview]:
    if not blob.startswith(CHUNKED_MAGIC):
        raise ValueError("invalid chunked neural archive")
    header_len = int.from_bytes(blob[len(CHUNKED_MAGIC) : len(CHUNKED_MAGIC) + 8], "little")
    start = len(CHUNKED_MAGIC) + 8
    header = __import__("json").loads(blob[start : start + header_len].decode("utf-8"))
    payload = memoryview(blob[start + header_len :])
    return header, payload

def _sample_entropy(data: bytes, sample_limit: int = 65536) -> float:
    if not data:
        return 0.0
    sample = data[:sample_limit]
    counts = [0] * 256
    for byte in sample:
        counts[byte] += 1
    total = len(sample)
    entropy = 0.0
    for count in counts:
        if count:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy

def _choose_parallel_settings(
    context_len: int,
    data: bytes,
    requested_chunk_size: int | None = None,
) -> tuple[int, int]:
    context_len = max(1, context_len)
    max_chunk = max(1, context_len - 1)
    entropy = _sample_entropy(data)

    if entropy <= 3.5:
        target_chunk = 256
    elif entropy <= 5.0:
        target_chunk = 512
    elif entropy <= 6.5:
        target_chunk = 1024
    elif entropy <= 7.3:
        target_chunk = 2048
    else:
        target_chunk = 4096

    if len(data) > 16 * 1024 * 1024:
        target_chunk = min(target_chunk * 2, max_chunk)
    elif len(data) < 1 * 1024 * 1024:
        target_chunk = min(target_chunk, 512)

    if requested_chunk_size is not None and requested_chunk_size > 0:
        target_chunk = min(target_chunk, requested_chunk_size)

    chunk_size = max(1, min(target_chunk, max_chunk))
    prefix_len = max(0, context_len - 1 - chunk_size)
    return chunk_size, prefix_len

def _compress_chunk_single_pass(
    model,
    chunk: bytes,
    context_len: int,
    prefix_context: bytes,
) -> bytes:
    device = next(model.parameters()).device
    prefix_len = max(0, context_len - 1 - len(chunk))
    prefix = prefix_context[-prefix_len:]
    tokens = [0] + list(prefix) + list(chunk)

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        encoder = RangeEncoder(tmp_path)
        with torch.inference_mode():
            seq = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = model(seq)[0]
            start_pos = len(prefix)
            for j, byte in enumerate(chunk):
                probs = F.softmax(logits[start_pos + j], dim=-1).detach().cpu().numpy()
                encoder.encode([byte], _probs_to_cumfreq(probs))
        encoder.close()
        with open(tmp_path, "rb") as f:
            return MAGIC + struct.pack("<I", len(chunk)) + f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

def compress_with_model_parallel(
    model,
    data: bytes,
    context_len: int = 256,
    chunk_size: int | None = None,
    max_workers: int | None = None,
) -> bytes:
    """Compress data by chunking it while keeping a prefix window per chunk.

    Chunks are compressed independently and can run in parallel. Each chunk sees
    only bytes that already exist earlier in the file, so the output stays lossless.
    """
    if not data:
        header = {
            "version": 1,
            "format": "chunked-neural",
            "original_size": 0,
            "context_len": context_len,
            "chunk_size": 0,
            "prefix_len": 0,
            "chunk_count": 0,
            "chunks": [],
        }
        return _pack_chunked_archive(header, [])

    cfg_context = getattr(getattr(model, "config", None), "context_len", context_len)
    context_len = min(context_len, cfg_context)
    chunk_size, prefix_len = _choose_parallel_settings(context_len, data, chunk_size)

    chunks: list[tuple[int, bytes, bytes]] = []
    for index, start in enumerate(range(0, len(data), chunk_size)):
        chunk = data[start : start + chunk_size]
        seed = data[max(0, start - prefix_len) : start]
        chunks.append((index, seed, chunk))

    if len(chunks) == 1:
        index, seed, chunk = chunks[0]
        return _compress_chunk_single_pass(model, chunk, context_len=context_len, prefix_context=seed)

    device_type = next(model.parameters()).device.type
    if max_workers is None:
        cpu_count = os.cpu_count() or 1
        if device_type == "cuda":
            max_workers = min(len(chunks), 2)
        else:
            max_workers = min(len(chunks), max(2, min(cpu_count, 8)))

    payloads: list[bytes | None] = [None] * len(chunks)

    def _task(item: tuple[int, bytes, bytes]) -> tuple[int, bytes]:
        index, seed, chunk = item
        blob = _compress_chunk_single_pass(model, chunk, context_len=context_len, prefix_context=seed)
        return index, blob

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_task, item) for item in chunks]
        for future in as_completed(futures):
            index, blob = future.result()
            payloads[index] = blob

    out_payloads = [part for part in payloads if part is not None]
    header = {
        "version": 1,
        "format": "chunked-neural",
        "original_size": len(data),
        "context_len": context_len,
        "chunk_size": chunk_size,
        "prefix_len": prefix_len,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "index": index,
                "raw_size": len(chunk),
                "stored_size": len(blob),
                "sha256": _sha256(chunk),
            }
            for (index, _seed, chunk), blob in zip(chunks, out_payloads)
        ],
    }
    return _pack_chunked_archive(header, out_payloads)

def decompress_with_model_parallel(
    model,
    data: bytes,
    context_len: int = 256,
) -> bytes:
    if data.startswith(CHUNKED_MAGIC):
        header, payload = _unpack_chunked_archive(data)
        if header.get("format") != "chunked-neural":
            raise ValueError("invalid chunked neural archive")

        chunks = header["chunks"]
        output = bytearray()
        cursor = 0
        cfg_context = getattr(getattr(model, "config", None), "context_len", context_len)
        context_len = min(context_len, int(header.get("context_len", cfg_context)))
        prefix_len = int(header.get("prefix_len", max(0, context_len - 1 - int(header.get("chunk_size", 1)))))

        for chunk_meta in chunks:
            stored_size = int(chunk_meta["stored_size"])
            raw_size = int(chunk_meta["raw_size"])
            chunk_blob = bytes(payload[cursor : cursor + stored_size])
            cursor += stored_size
            prefix = bytes(output[-prefix_len:])
            chunk = decompress_with_model(model, chunk_blob, context_len=context_len, prefix_context=prefix)
            if len(chunk) != raw_size:
                raise ValueError("chunk size mismatch")
            if _sha256(chunk) != chunk_meta["sha256"]:
                raise ValueError("chunk checksum mismatch")
            output.extend(chunk)

        if cursor != len(payload):
            raise ValueError("chunk archive length mismatch")
        if len(output) != int(header["original_size"]):
            raise ValueError("chunk archive size mismatch")
        return bytes(output)

    return decompress_with_model(model, data, context_len=context_len)

def compress_file(
    model,
    source: Path,
    target: Path | None = None,
    chunk_size: int | None = None,
    max_workers: int | None = None,
) -> Path:
    data = source.read_bytes()
    compressed = compress_with_model_parallel(model, data, context_len=getattr(getattr(model, "config", None), "context_len", 256), chunk_size=chunk_size, max_workers=max_workers)
    if target is None:
        target = compressed_neural_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(compressed)
    return target

def decompress_file(model, source: Path, target: Path | None = None) -> Path:
    data = source.read_bytes()
    decompressed = decompress_with_model_parallel(model, data, context_len=getattr(getattr(model, "config", None), "context_len", 256))
    if target is None:
        target = restored_neural_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(decompressed)
    return target

def benchmark(model, data: bytes, chunk_size: int | None = None) -> dict:
    import time

    start = time.perf_counter()
    compressed = compress_with_model_parallel(model, data, chunk_size=chunk_size)
    compress_time = time.perf_counter() - start

    start = time.perf_counter()
    decompressed = decompress_with_model_parallel(model, compressed)
    decompress_time = time.perf_counter() - start

    return {
        "original_size": len(data),
        "compressed_size": len(compressed),
        "ratio": round(len(data) / max(1, len(compressed)), 4),
        "roundtrip_ok": data == decompressed,
        "compress_time": compress_time,
        "decompress_time": decompress_time,
        "chunk_size": chunk_size,
    }

def compress_with_probs_fn(
    probs_fn: Callable[[bytes], np.ndarray],
    data: bytes,
    context_len: int = 256,
    prefix_context: bytes = b"",
) -> bytes:
    """Compress data using a probability function."""
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        encoder = RangeEncoder(tmp_path)
        context = _RollingByteContext(context_len, prefix_context)

        for byte in data:
            probs = probs_fn(context.bytes())
            encoder.encode([byte], _probs_to_cumfreq(probs))
            context.append(byte)

        encoder.close()
        with open(tmp_path, "rb") as f:
            compressed = f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    header = struct.pack("<I", len(data))
    return MAGIC + header + compressed

def decompress_with_probs_fn(
    probs_fn: Callable[[bytes], np.ndarray],
    data: bytes,
    context_len: int = 256,
    prefix_context: bytes = b"",
) -> bytes:
    """Decompress data using a probability function."""
    if not data.startswith(MAGIC):
        raise ValueError("invalid neural archive")

    original_len = struct.unpack("<I", data[len(MAGIC) : len(MAGIC) + 4])[0]
    compressed = data[len(MAGIC) + 4 :]

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        with open(tmp_path, "wb") as f:
            f.write(compressed)

        decoder = RangeDecoder(tmp_path)
        context = _RollingByteContext(context_len, prefix_context)
        output = bytearray()

        for _ in range(original_len):
            probs = probs_fn(context.bytes())
            byte = decoder.decode(1, _probs_to_cumfreq(probs))[0]
            output.append(byte)
            context.append(byte)

        decoder.close()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return bytes(output)

def compress_with_model(
    model,
    data: bytes,
    context_len: int = 256,
    prefix_context: bytes = b"",
) -> bytes:
    """Compress data using neural model predictions + range coding."""
    model.eval()
    device = next(model.parameters()).device
    cfg_context = getattr(getattr(model, "config", None), "context_len", context_len)
    context_len = min(context_len, cfg_context)

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        encoder = RangeEncoder(tmp_path)
        context = _RollingContext(context_len, device, seed=prefix_context)

        with torch.inference_mode():
            for byte in data:
                idx = context.tensor()
                logits = model(idx)
                probs = F.softmax(logits[0, -1], dim=-1).detach().cpu().numpy()
                encoder.encode([byte], _probs_to_cumfreq(probs))
                context.append(byte)

        encoder.close()
        with open(tmp_path, "rb") as f:
            compressed = f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    header = struct.pack("<I", len(data))
    return MAGIC + header + compressed

def decompress_with_model(
    model,
    data: bytes,
    context_len: int = 256,
    prefix_context: bytes = b"",
) -> bytes:
    """Decompress data using neural model predictions + range decoding."""
    model.eval()
    device = next(model.parameters()).device
    cfg_context = getattr(getattr(model, "config", None), "context_len", context_len)
    context_len = min(context_len, cfg_context)

    if not data.startswith(MAGIC):
        raise ValueError("invalid neural archive")

    original_len = struct.unpack("<I", data[len(MAGIC) : len(MAGIC) + 4])[0]
    compressed = data[len(MAGIC) + 4 :]

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        with open(tmp_path, "wb") as f:
            f.write(compressed)

        decoder = RangeDecoder(tmp_path)
        context = _RollingContext(context_len, device, seed=prefix_context)
        output = bytearray()

        with torch.inference_mode():
            for _ in range(original_len):
                idx = context.tensor()
                logits = model(idx)
                probs = F.softmax(logits[0, -1], dim=-1).detach().cpu().numpy()
                byte = decoder.decode(1, _probs_to_cumfreq(probs))[0]
                output.append(byte)
                context.append(byte)

        decoder.close()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return bytes(output)

def compress_with_model_parallel(
    model,
    data: bytes,
    context_len: int = 256,
    chunk_size: int = 65536,
    max_workers: int | None = None,
) -> bytes:
    """Compress data by chunking it, keeping a fixed prefix window per chunk.

    Each chunk is compressed independently using one model forward pass for the
    whole chunk input window. The prefix window is derived from already-seen bytes
    only, so chunks can be processed in parallel while preserving lossless output.
    """
    if not data:
        header = {
            "version": 1,
            "format": "chunked-neural",
            "original_size": 0,
            "context_len": context_len,
            "chunk_size": chunk_size,
            "prefix_len": 0,
            "chunk_count": 0,
            "chunks": [],
        }
        return _pack_chunked_archive(header, [])

    cfg_context = getattr(getattr(model, "config", None), "context_len", context_len)
    context_len = min(context_len, cfg_context)
    chunk_size, prefix_len = _best_context_window(context_len, chunk_size)

    chunks: list[tuple[int, bytes, bytes]] = []
    for index, start in enumerate(range(0, len(data), chunk_size)):
        chunk = data[start : start + chunk_size]
        seed = data[max(0, start - prefix_len) : start]
        chunks.append((index, seed, chunk))

    if len(chunks) == 1:
        index, seed, chunk = chunks[0]
        return _compress_chunk_single_pass(model, chunk, context_len=context_len, prefix_context=seed)

    if max_workers is None:
        cpu_count = os.cpu_count() or 1
        max_workers = min(len(chunks), max(2, min(cpu_count, 8)))

    payloads: list[bytes | None] = [None] * len(chunks)

    def _task(item: tuple[int, bytes, bytes]) -> tuple[int, bytes]:
        index, seed, chunk = item
        blob = _compress_chunk_single_pass(model, chunk, context_len=context_len, prefix_context=seed)
        return index, blob

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_task, item) for item in chunks]
        for future in as_completed(futures):
            index, blob = future.result()
            payloads[index] = blob

    out_payloads = [part for part in payloads if part is not None]
    header = {
        "version": 1,
        "format": "chunked-neural",
        "original_size": len(data),
        "context_len": context_len,
        "chunk_size": chunk_size,
        "prefix_len": prefix_len,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "index": index,
                "raw_size": len(chunk),
                "stored_size": len(blob),
                "sha256": _sha256(chunk),
            }
            for (index, _seed, chunk), blob in zip(chunks, out_payloads)
        ],
    }
    return _pack_chunked_archive(header, out_payloads)

def decompress_with_model_parallel(
    model,
    data: bytes,
    context_len: int = 256,
) -> bytes:
    if data.startswith(CHUNKED_MAGIC):
        header, payload = _unpack_chunked_archive(data)
        if header.get("format") != "chunked-neural":
            raise ValueError("invalid chunked neural archive")

        chunks = header["chunks"]
        output = bytearray()
        cursor = 0
        cfg_context = getattr(getattr(model, "config", None), "context_len", context_len)
        context_len = min(context_len, int(header.get("context_len", cfg_context)))
        prefix_len = int(header.get("prefix_len", max(0, context_len - 1 - int(header.get("chunk_size", 1)))))

        for chunk_meta in chunks:
            stored_size = int(chunk_meta["stored_size"])
            raw_size = int(chunk_meta["raw_size"])
            chunk_blob = bytes(payload[cursor : cursor + stored_size])
            cursor += stored_size
            prefix = bytes(output[-prefix_len:])
            chunk = decompress_with_model(model, chunk_blob, context_len=context_len, prefix_context=prefix)
            if len(chunk) != raw_size:
                raise ValueError("chunk size mismatch")
            if _sha256(chunk) != chunk_meta["sha256"]:
                raise ValueError("chunk checksum mismatch")
            output.extend(chunk)

        if cursor != len(payload):
            raise ValueError("chunk archive length mismatch")
        if len(output) != int(header["original_size"]):
            raise ValueError("chunk archive size mismatch")
        return bytes(output)

    return decompress_with_model(model, data, context_len=context_len)

def compress_file(
    model,
    source: Path,
    target: Path | None = None,
    chunk_size: int = 65536,
    max_workers: int | None = None,
) -> Path:
    data = source.read_bytes()
    compressed = compress_with_model_parallel(model, data, chunk_size=chunk_size, max_workers=max_workers)
    if target is None:
        target = compressed_neural_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(compressed)
    return target

def decompress_file(model, source: Path, target: Path | None = None) -> Path:
    data = source.read_bytes()
    decompressed = decompress_with_model_parallel(model, data)
    if target is None:
        target = restored_neural_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(decompressed)
    return target

def benchmark(model, data: bytes, chunk_size: int = 65536) -> dict:
    import time

    start = time.perf_counter()
    compressed = compress_with_model_parallel(model, data, chunk_size=chunk_size)
    compress_time = time.perf_counter() - start

    start = time.perf_counter()
    decompressed = decompress_with_model_parallel(model, compressed)
    decompress_time = time.perf_counter() - start

    return {
        "original_size": len(data),
        "compressed_size": len(compressed),
        "ratio": round(len(data) / max(1, len(compressed)), 4),
        "roundtrip_ok": data == decompressed,
        "compress_time": compress_time,
        "decompress_time": decompress_time,
        "chunk_size": chunk_size,
    }
