"""
Neural compression codec using transformer predictions + range coding.
"""
from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from range_coder import RangeEncoder, RangeDecoder

MAGIC = b"NEUC2"
NEURAL_EXTENSION = ".neuc"


def compressed_neural_path(source: Path) -> Path:
    return source.with_name(f"{source.name}{NEURAL_EXTENSION}")


def restored_neural_path(source: Path) -> Path:
    if source.name.endswith(NEURAL_EXTENSION):
        return source.with_name(source.name[: -len(NEURAL_EXTENSION)])
    return source.with_suffix("")


class _RollingContext:
    def __init__(self, context_len: int, device: torch.device):
        self.context_len = max(1, context_len)
        self.device = device
        self.buf = torch.zeros((1, self.context_len), dtype=torch.long, device=device)
        self.size = 0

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
    def __init__(self, context_len: int):
        self.context_len = max(1, context_len)
        self.buf = bytearray()

    def bytes(self) -> bytes:
        if not self.buf:
            return b""
        return bytes(self.buf)

    def append(self, byte: int) -> None:
        self.buf.append(byte)
        if len(self.buf) > self.context_len:
            del self.buf[0]


def _probs_to_cumfreq(probs: np.ndarray, scale: int = 65536) -> list[int]:
    """Convert probabilities to cumulative frequencies for range coding."""
    freqs = (probs * scale).astype(int)
    freqs = freqs.clip(1)
    cumFreq = [0]
    for f in freqs:
        cumFreq.append(cumFreq[-1] + int(f))
    return cumFreq


def compress_with_probs_fn(
    probs_fn: Callable[[bytes], np.ndarray],
    data: bytes,
    context_len: int = 256
) -> bytes:
    """
    Compress data using a probability function.
    """
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        encoder = RangeEncoder(tmp_path)
        context = _RollingByteContext(context_len)

        for byte in data:
            probs = probs_fn(context.bytes())
            cumFreq = _probs_to_cumfreq(probs)
            encoder.encode([byte], cumFreq)
            context.append(byte)

        encoder.close()

        with open(tmp_path, 'rb') as f:
            compressed = f.read()

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    header = struct.pack("<I", len(data))
    return MAGIC + header + compressed


def decompress_with_probs_fn(
    probs_fn: Callable[[bytes], np.ndarray],
    data: bytes,
    context_len: int = 256
) -> bytes:
    """
    Decompress data using a probability function.
    """
    if not data.startswith(MAGIC):
        raise ValueError("invalid neural archive")

    original_len = struct.unpack("<I", data[len(MAGIC):len(MAGIC)+4])[0]
    compressed = data[len(MAGIC)+4:]

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        with open(tmp_path, 'wb') as f:
            f.write(compressed)

        decoder = RangeDecoder(tmp_path)
        context = _RollingByteContext(context_len)
        output = bytearray()

        for _ in range(original_len):
            probs = probs_fn(context.bytes())
            cumFreq = _probs_to_cumfreq(probs)
            byte = decoder.decode(1, cumFreq)[0]
            output.append(byte)
            context.append(byte)

        decoder.close()

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return bytes(output)


def compress_with_model(model, data: bytes, context_len: int = 256) -> bytes:
    """Compress data using neural model predictions + range coding."""
    model.eval()
    device = next(model.parameters()).device
    context_len = min(context_len, getattr(model, "config", None).context_len if getattr(model, "config", None) else context_len)

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        encoder = RangeEncoder(tmp_path)
        context = _RollingContext(context_len, device)

        with torch.inference_mode():
            for byte in data:
                idx = context.tensor()
                logits = model(idx)
                probs = F.softmax(logits[0, -1], dim=-1).detach().cpu().numpy()
                cumFreq = _probs_to_cumfreq(probs)
                encoder.encode([byte], cumFreq)
                context.append(byte)

        encoder.close()

        with open(tmp_path, 'rb') as f:
            compressed = f.read()

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    header = struct.pack("<I", len(data))
    return MAGIC + header + compressed


def decompress_with_model(model, data: bytes, context_len: int = 256) -> bytes:
    """Decompress data using neural model predictions + range decoding."""
    model.eval()
    device = next(model.parameters()).device
    context_len = min(context_len, getattr(model, "config", None).context_len if getattr(model, "config", None) else context_len)

    if not data.startswith(MAGIC):
        raise ValueError("invalid neural archive")

    original_len = struct.unpack("<I", data[len(MAGIC):len(MAGIC)+4])[0]
    compressed = data[len(MAGIC)+4:]

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name

    try:
        with open(tmp_path, 'wb') as f:
            f.write(compressed)

        decoder = RangeDecoder(tmp_path)
        context = _RollingContext(context_len, device)
        output = bytearray()

        with torch.inference_mode():
            for _ in range(original_len):
                idx = context.tensor()
                logits = model(idx)
                probs = F.softmax(logits[0, -1], dim=-1).detach().cpu().numpy()
                cumFreq = _probs_to_cumfreq(probs)
                byte = decoder.decode(1, cumFreq)[0]
                output.append(byte)
                context.append(byte)

        decoder.close()

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return bytes(output)


def compress_file(model, source: Path, target: Path | None = None) -> Path:
    """Compress a file using the neural model.

    If target is omitted, the output is written next to the source with the
    `.neuc` extension (for example, `report.pdf.neuc`).
    """
    data = source.read_bytes()
    compressed = compress_with_model(model, data)
    if target is None:
        target = compressed_neural_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(compressed)
    return target


def decompress_file(model, source: Path, target: Path | None = None) -> Path:
    """Decompress a `.neuc` file using the neural model.

    If target is omitted, the `.neuc` suffix is stripped automatically.
    """
    data = source.read_bytes()
    decompressed = decompress_with_model(model, data)
    if target is None:
        target = restored_neural_path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(decompressed)
    return target


def benchmark(model, data: bytes) -> dict:
    """Benchmark compression performance."""
    import time

    start = time.time()
    compressed = compress_with_model(model, data)
    compress_time = time.time() - start

    start = time.time()
    decompressed = decompress_with_model(model, compressed)
    decompress_time = time.time() - start

    return {
        "original_size": len(data),
        "compressed_size": len(compressed),
        "ratio": round(len(data) / max(1, len(compressed)), 4),
        "roundtrip_ok": data == decompressed,
        "compress_time": compress_time,
        "decompress_time": decompress_time,
    }
