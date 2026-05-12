"""
Fast inference wrapper supporting PyTorch, ONNX, and TensorRT backends.

This version speeds up compression by batching model forward passes per chunk
instead of calling the model once per byte.
"""
from __future__ import annotations

import bz2
import gzip
import lzma
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from range_coder import RangeDecoder, RangeEncoder

try:
    from .neural_codec import (
        compress_with_model_parallel,
        decompress_with_model_parallel,
        compressed_neural_path,
        restored_neural_path,
    )
except Exception:
    compress_with_model_parallel = None
    decompress_with_model_parallel = None
    compressed_neural_path = None
    restored_neural_path = None

try:
    import zstandard as zstd
except ImportError:
    zstd = None

try:
    import brotli
except ImportError:
    brotli = None

try:
    import lz4.frame as lz4f
except ImportError:
    lz4f = None


def _probs_to_cumfreq(probs: np.ndarray, scale: int = 65536) -> list[int]:
    freqs = (probs * scale).astype(int)
    freqs = freqs.clip(1)
    cum_freq = [0]
    for freq in freqs:
        cum_freq.append(cum_freq[-1] + int(freq))
    return cum_freq


def _auto_context_len(config) -> int:
    context = getattr(config, "context_len", 256)
    if context <= 256:
        return context
    if context <= 1024:
        return 256
    if context <= 2048:
        return 192
    return 128


def _auto_chunk_size(context_len: int) -> int:
    if context_len <= 128:
        return 1024
    if context_len <= 192:
        return 768
    if context_len <= 256:
        return 512
    return 256


def _optional_file_compressors() -> list[tuple[str, object, object]]:
    compressors: list[tuple[str, object, object]] = []
    if zstd is not None:
        compressors.append(("zstd", lambda data: zstd.ZstdCompressor(level=19).compress(data), lambda data: zstd.ZstdDecompressor().decompress(data)))
    if brotli is not None:
        compressors.append(("brotli", lambda data: brotli.compress(data, quality=11), lambda data: brotli.decompress(data)))
    if lz4f is not None:
        compressors.append(("lz4", lambda data: lz4f.compress(data, compression_level=lz4f.COMPRESSIONLEVEL_MAX), lambda data: lz4f.decompress(data)))
    return compressors


def _auto_tune_settings(file_size: int, config) -> tuple[int, int]:
    max_len = getattr(config, "context_len", 256)
    base_context = _auto_context_len(config)
    if file_size < 1_000_000:
        context = min(base_context, 128)
        chunk = 1024
    elif file_size < 10_000_000:
        context = min(base_context, 192)
        chunk = 768
    else:
        context = base_context
        chunk = 512
        
    if context + chunk > max_len:
        chunk = max_len - context
        
    return context, chunk


class FastCompressor:
    """Fast neural compression with multiple backend support."""

    def __init__(
        self,
        model_path: str | Path,
        backend: Literal["auto", "pytorch", "onnx", "tensorrt"] = "auto",
        device: str = "cpu",
        context_len: int | None = None,
        chunk_size: int | None = None,
    ):
        self.model_path = Path(model_path)
        self.device = device
        self.session = None
        self.model = None
        self._config = None
        self._default_context_len = context_len
        self._default_chunk_size = chunk_size

        if backend == "auto":
            backend = self._detect_backend()

        self.backend = backend
        print(f"Using backend: {backend}")

        if backend == "onnx":
            self._load_onnx()
        elif backend == "tensorrt":
            self._load_tensorrt()
        else:
            self._load_pytorch()

        if self._default_context_len is None:
            self.context_len = _auto_context_len(self._config)
        else:
            self.context_len = max(1, self._default_context_len)

        if self._default_chunk_size is None:
            self.chunk_size = _auto_chunk_size(self.context_len)
        else:
            self.chunk_size = max(1, self._default_chunk_size)

        print(f"Auto settings: context_len={self.context_len}, chunk_size={self.chunk_size}")

    def _detect_backend(self) -> str:
        suffix = self.model_path.suffix

        if suffix == ".onnx":
            return "onnx"
        if suffix == ".engine":
            return "tensorrt"

        try:
            import onnxruntime  # noqa: F401

            onnx_path = self.model_path.with_suffix(".onnx")
            if onnx_path.exists():
                return "onnx"
        except ImportError:
            pass

        return "pytorch"

    def _load_pytorch(self):
        from .neural import load_model

        print(f"Loading PyTorch model from: {self.model_path}")
        self.model = load_model(str(self.model_path), device=self.device)
        self.model.eval()
        self._config = self.model.config
        print(f"✓ Model loaded: {self.model.count_params():,} params")

    def _load_onnx(self):
        import onnxruntime as ort

        print(f"Loading ONNX model from: {self.model_path}")

        providers = []
        if self.device == "cuda":
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self._config = type("Cfg", (), {"context_len": 256})()

        print("✓ ONNX session created")
        print(f"  Providers: {self.session.get_providers()}")

    def _load_tensorrt(self):
        try:
            import tensorrt as trt  # noqa: F401
            import pycuda.autoinit  # noqa: F401
            import pycuda.driver as cuda  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "TensorRT not available. Install:\n"
                "  pip install tensorrt pycuda\n"
                "Or use backend='onnx' instead."
            ) from exc

        print(f"Loading TensorRT engine from: {self.model_path}")
        raise NotImplementedError("TensorRT backend not yet implemented")

    def _predict_logits_matrix(self, tokens: list[int]) -> np.ndarray:
        if not tokens:
            tokens = [0]

        if self.backend == "onnx":
            input_tensor = np.array([tokens], dtype=np.int64)
            outputs = self.session.run(None, {self.input_name: input_tensor})
            return outputs[0][0]

        context_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(context_tensor)[0]
        return logits.cpu().numpy()

    def get_probs(self, context: bytes | np.ndarray) -> np.ndarray:
        if isinstance(context, bytes):
            context = np.array(list(context), dtype=np.int64)

        if context.ndim == 1:
            context = context.reshape(1, -1)

        if self.backend == "onnx":
            outputs = self.session.run(None, {self.input_name: context})
            logits = outputs[0][0, -1, :]
        else:
            with torch.no_grad():
                context_tensor = torch.tensor(context, dtype=torch.long, device=self.device)
                logits = self.model(context_tensor)[0, -1, :].cpu().numpy()

        exp_logits = np.exp(logits - logits.max())
        probs = exp_logits / exp_logits.sum()
        return probs

    def benchmark(self, context_len: int = 256, iterations: int = 100) -> dict:
        context = np.random.randint(0, 256, size=(1, context_len), dtype=np.int64)

        for _ in range(10):
            _ = self.get_probs(context[0])

        start = time.perf_counter()
        for _ in range(iterations):
            _ = self.get_probs(context[0])
        elapsed = time.perf_counter() - start

        throughput = context_len * iterations / elapsed / 1e6

        return {
            "backend": self.backend,
            "context_len": context_len,
            "iterations": iterations,
            "total_time": elapsed,
            "avg_time_ms": elapsed / iterations * 1000,
            "throughput_mbs": throughput,
        }

    def compress(self, data: bytes) -> bytes:
        """Compress data using batched model predictions."""
        self.context_len, self.chunk_size = _auto_tune_settings(len(data), self._config)
        self.context_len, self.chunk_size = _auto_tune_settings(len(data), self._config)
        print(f"Auto-tuned: context_len={self.context_len}, chunk_size={self.chunk_size}")

        with tempfile.NamedTemporaryFile(delete=False) as f:
            tmp_path = f.name

        try:
            encoder = RangeEncoder(tmp_path)
            context: list[int] = []

            i = 0
            while i < len(data):
                chunk = list(data[i : i + self.chunk_size])
                prefix = context[-self.context_len :]

                if prefix:
                    seq = prefix + chunk
                    start_pos = len(prefix) - 1
                else:
                    seq = [0] + chunk
                    start_pos = 0

                logits = self._predict_logits_matrix(seq)
                probs_matrix = F.softmax(torch.from_numpy(logits), dim=-1).numpy()

                for j, byte in enumerate(chunk):
                    probs = probs_matrix[start_pos + j]
                    cum_freq = _probs_to_cumfreq(probs)
                    encoder.encode([byte], cum_freq)

                context.extend(chunk)
                if len(context) > self.context_len:
                    context = context[-self.context_len :]
                i += len(chunk)

            encoder.close()
            with open(tmp_path, "rb") as f:
                compressed = f.read()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        header = struct.pack("<I", len(data))
        return b"NEUC2" + header + compressed

    def decompress(self, compressed: bytes) -> bytes:
        import tempfile
        from range_coder import RangeDecoder
        
        MAGIC = b"NEUC2"
        if not compressed.startswith(MAGIC):
            raise ValueError("invalid neural archive")
            
        original_len = struct.unpack("<I", compressed[len(MAGIC) : len(MAGIC) + 4])[0]
        self.context_len, self.chunk_size = _auto_tune_settings(original_len, self._config)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            tmp_path = f.name
            
        try:
            with open(tmp_path, "wb") as f:
                f.write(compressed[len(MAGIC) + 4 :])
                
            decoder = RangeDecoder(tmp_path)
            output = bytearray()
            context = []
            
            with torch.inference_mode():
                i = 0
                while i < original_len:
                    chunk_len = min(self.chunk_size, original_len - i)
                    prefix = context[-self.context_len :]
                
                if prefix:
                    seq = prefix.copy()
                    start_pos = 0
                    past_key_values = None
                else:
                    seq = [0]
                    start_pos = 0
                    past_key_values = None
                    
                for j in range(chunk_len):
                    if past_key_values is None:
                        logits, past_key_values = self.model(torch.tensor([seq], dtype=torch.long, device=self.device), use_cache=True, start_pos=start_pos)
                        start_pos += len(seq)
                    else:
                        logits, past_key_values = self.model(torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device), use_cache=True, past_key_values=past_key_values, start_pos=start_pos)
                        start_pos += 1
                        
                    probs = F.softmax(logits[0, -1], dim=-1).detach().cpu().numpy()
                    byte = decoder.decode(1, _probs_to_cumfreq(probs))[0]
                    output.append(byte)
                    seq.append(byte)
                    
                context.extend(output[-chunk_len:])
                if len(context) > self.context_len:
                    context = context[-self.context_len :]
                i += chunk_len
                
            decoder.close()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
                
        return bytes(output)

    def benchmark_formats(self, files: list[Path]) -> dict:
        rows = []
        totals = {
            "original_bytes": 0,
            "neural_bytes": 0,
            "bz2_bytes": 0,
            "gzip_bytes": 0,
            "xz_bytes": 0,
            "neural_time": 0.0,
            "bz2_time": 0.0,
            "gzip_time": 0.0,
            "xz_time": 0.0,
        }
        optional_stats = {}
        optional_bins = _optional_file_compressors()
        for name, _, _ in optional_bins:
            totals[f"{name}_bytes"] = 0
            totals[f"{name}_time"] = 0.0

        for file_path in files:
            if not file_path.is_file():
                continue
            data = file_path.read_bytes()
            if not data:
                continue

            tuned_context, tuned_chunk = _auto_tune_settings(len(data), self._config)
            old_context, old_chunk = self.context_len, self.chunk_size
            self.context_len, self.chunk_size = tuned_context, tuned_chunk

            row = {"file": file_path.name, "original_bytes": len(data), "context_len": tuned_context, "chunk_size": tuned_chunk}

            start = time.perf_counter()
            neural = self.compress(data)
            row["neural_bytes"] = len(neural)
            row["neural_time"] = time.perf_counter() - start
            row["neural_ratio"] = len(data) / len(neural)
            row["neural_ok"] = self.decompress(neural) == data

            start = time.perf_counter()
            bz2_c = bz2.compress(data, compresslevel=9)
            row["bz2_bytes"] = len(bz2_c)
            row["bz2_time"] = time.perf_counter() - start
            row["bz2_ratio"] = len(data) / len(bz2_c)

            start = time.perf_counter()
            gzip_c = gzip.compress(data, compresslevel=9)
            row["gzip_bytes"] = len(gzip_c)
            row["gzip_time"] = time.perf_counter() - start
            row["gzip_ratio"] = len(data) / len(gzip_c)

            start = time.perf_counter()
            xz_c = lzma.compress(data, preset=9)
            row["xz_bytes"] = len(xz_c)
            row["xz_time"] = time.perf_counter() - start
            row["xz_ratio"] = len(data) / len(xz_c)

            for name, comp_fn, decomp_fn in optional_bins:
                start = time.perf_counter()
                comp = comp_fn(data)
                row[f"{name}_bytes"] = len(comp)
                row[f"{name}_time"] = time.perf_counter() - start
                row[f"{name}_ratio"] = len(data) / len(comp)
                row[f"{name}_ok"] = decomp_fn(comp) == data

            rows.append(row)
            totals["original_bytes"] += len(data)
            totals["neural_bytes"] += len(neural)
            totals["bz2_bytes"] += len(bz2_c)
            totals["gzip_bytes"] += len(gzip_c)
            totals["xz_bytes"] += len(xz_c)
            for name, _, _ in optional_bins:
                totals[f"{name}_bytes"] += row[f"{name}_bytes"]
                totals[f"{name}_time"] += row[f"{name}_time"]
            totals["neural_time"] += row["neural_time"]
            totals["bz2_time"] += row["bz2_time"]
            totals["gzip_time"] += row["gzip_time"]
            totals["xz_time"] += row["xz_time"]

            self.context_len, self.chunk_size = old_context, old_chunk

        summary = {
            "rows": rows,
            "totals": totals,
            "ratios": {
                "neural": totals["original_bytes"] / max(1, totals["neural_bytes"]),
                "bz2": totals["original_bytes"] / max(1, totals["bz2_bytes"]),
                "gzip": totals["original_bytes"] / max(1, totals["gzip_bytes"]),
                "xz": totals["original_bytes"] / max(1, totals["xz_bytes"]),
                **{name: totals["original_bytes"] / max(1, totals[f"{name}_bytes"]) for name, _, _ in optional_bins},
            },
            "optional": [name for name, _, _ in optional_bins],
        }
        return summary


def benchmark_all_backends(model_path: str | Path, context_len: int = 256) -> dict:
    results = {}

    print("\n" + "=" * 60)
    print("Benchmarking PyTorch (CPU)...")
    print("=" * 60)
    try:
        compressor = FastCompressor(model_path, backend="pytorch", device="cpu", context_len=context_len)
        results["pytorch_cpu"] = compressor.benchmark(context_len)
    except Exception as e:
        print(f"Failed: {e}")

    print("\n" + "=" * 60)
    print("Benchmarking PyTorch (CUDA)...")
    print("=" * 60)
    try:
        compressor = FastCompressor(model_path, backend="pytorch", device="cuda", context_len=context_len)
        results["pytorch_cuda"] = compressor.benchmark(context_len)
    except Exception as e:
        print(f"Failed: {e}")

    print("\n" + "=" * 60)
    print("Benchmarking ONNX Runtime...")
    print("=" * 60)
    try:
        onnx_path = Path(model_path).with_suffix(".onnx")
        if not onnx_path.exists():
            print(f"ONNX model not found at {onnx_path}")
            print(f"Run: python scripts/export_onnx.py --model {model_path}")
        else:
            compressor = FastCompressor(onnx_path, backend="onnx", device="cpu", context_len=context_len)
            results["onnx_cpu"] = compressor.benchmark(context_len)
    except Exception as e:
        print(f"Failed: {e}")

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Context length: {context_len} bytes")
    print(f"\n{'Backend':<20} {'Time (ms)':<15} {'Throughput (MB/s)':<20}")
    print("-" * 55)

    for name, result in results.items():
        print(f"{name:<20} {result['avg_time_ms']:<15.2f} {result['throughput_mbs']:<20.2f}")

    if results:
        fastest = max(results.items(), key=lambda x: x[1]["throughput_mbs"])
        print(f"\n✓ Fastest: {fastest[0]} ({fastest[1]['throughput_mbs']:.2f} MB/s)")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fast neural compression")
    parser.add_argument("model", type=Path, help="Model path")
    parser.add_argument("--backend", choices=["auto", "pytorch", "onnx"], default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=128)

    args = parser.parse_args()

    compressor = FastCompressor(
        args.model,
        backend=args.backend,
        device=args.device,
        context_len=args.context_len,
        chunk_size=args.chunk_size,
    )

    if args.benchmark:
        result = compressor.benchmark(args.context_len)
        print(f"\n{result}")