"""
Fast inference wrapper supporting PyTorch, ONNX, and TensorRT backends.

Usage:
    from middleout_lattice.fast_inference import FastCompressor
    
    # Auto-detect best backend
    compressor = FastCompressor("model.pt")
    
    # Or specify backend
    compressor = FastCompressor("model.pt", backend="onnx")
    compressor = FastCompressor("model.onnx", backend="onnx")
    
    # Compress/decompress
    compressed = compressor.compress(data)
    decompressed = compressor.decompress(compressed)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Literal

import numpy as np


class FastCompressor:
    """Fast neural compression with multiple backend support."""
    
    def __init__(
        self,
        model_path: str | Path,
        backend: Literal["auto", "pytorch", "onnx", "tensorrt"] = "auto",
        device: str = "cpu",
    ):
        """
        Initialize fast compressor.
        
        Args:
            model_path: Path to model file (.pt, .onnx, or .engine)
            backend: Backend to use ("auto", "pytorch", "onnx", "tensorrt")
            device: Device for PyTorch backend ("cpu", "cuda")
        """
        self.model_path = Path(model_path)
        self.device = device
        self.session = None
        self.model = None
        
        # Auto-detect backend
        if backend == "auto":
            backend = self._detect_backend()
        
        self.backend = backend
        print(f"Using backend: {backend}")
        
        # Load model
        if backend == "onnx":
            self._load_onnx()
        elif backend == "tensorrt":
            self._load_tensorrt()
        else:
            self._load_pytorch()
    
    def _detect_backend(self) -> str:
        """Detect best available backend."""
        suffix = self.model_path.suffix
        
        if suffix == ".onnx":
            return "onnx"
        elif suffix == ".engine":
            return "tensorrt"
        
        # Check if ONNX Runtime is available
        try:
            import onnxruntime
            # Check for ONNX version of model
            onnx_path = self.model_path.with_suffix(".onnx")
            if onnx_path.exists():
                return "onnx"
        except ImportError:
            pass
        
        return "pytorch"
    
    def _load_pytorch(self):
        """Load PyTorch model."""
        import torch
        from .neural import load_model
        
        print(f"Loading PyTorch model from: {self.model_path}")
        self.model = load_model(str(self.model_path), device=self.device)
        self.model.eval()
        print(f"✓ Model loaded: {self.model.count_params():,} params")
    
    def _load_onnx(self):
        """Load ONNX model."""
        import onnxruntime as ort
        
        print(f"Loading ONNX model from: {self.model_path}")
        
        providers = []
        if self.device == "cuda":
            providers.append('CUDAExecutionProvider')
        providers.append('CPUExecutionProvider')
        
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        
        actual_providers = self.session.get_providers()
        print(f"✓ ONNX session created")
        print(f"  Providers: {actual_providers}")
    
    def _load_tensorrt(self):
        """Load TensorRT engine."""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError:
            raise ImportError(
                "TensorRT not available. Install:\n"
                "  pip install tensorrt pycuda\n"
                "Or use backend='onnx' instead."
            )
        
        print(f"Loading TensorRT engine from: {self.model_path}")
        # TensorRT loading would go here
        raise NotImplementedError("TensorRT backend not yet implemented")
    
    def get_probs(self, context: bytes | np.ndarray) -> np.ndarray:
        """
        Get probability distribution for next byte.
        
        Args:
            context: Byte context (1D array)
        
        Returns:
            Probability distribution (vocab_size,)
        """
        if isinstance(context, bytes):
            context = np.array(list(context), dtype=np.int64)
        
        # Add batch dimension
        if context.ndim == 1:
            context = context.reshape(1, -1)

        if self.backend == "onnx":
            outputs = self.session.run(None, {self.input_name: context})
            logits = outputs[0]
            if logits.ndim == 3:
                logits = logits[0, -1, :]
            elif logits.ndim == 2:
                logits = logits[0]
            else:
                raise ValueError(f"Unexpected ONNX output shape: {logits.shape}")
        else:
            import torch
            with torch.no_grad():
                context_tensor = torch.tensor(context, dtype=torch.long, device=self.device)
                logits = self.model(context_tensor)[0, -1, :].cpu().numpy()
        
        # Softmax
        exp_logits = np.exp(logits - logits.max())
        probs = exp_logits / exp_logits.sum()
        
        return probs
    
    def benchmark(self, context_len: int = 256, iterations: int = 100) -> dict:
        """
        Benchmark inference speed.
        
        Args:
            context_len: Context length to test
            iterations: Number of iterations
        
        Returns:
            Dict with benchmark results
        """
        # Generate random context
        context = np.random.randint(0, 256, size=(1, context_len), dtype=np.int64)
        
        # Warmup
        for _ in range(10):
            _ = self.get_probs(context[0])
        
        # Benchmark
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
        """Compress data using neural model."""
        from .neural_codec import compress_with_model
        
        if self.backend == "pytorch":
            return compress_with_model(self.model, data)
        else:
            # For ONNX, use custom implementation
            from .neural_codec import compress_with_probs_fn
            
            def probs_fn(context):
                return self.get_probs(context)
            
            return compress_with_probs_fn(probs_fn, data)
    
    def decompress(self, compressed: bytes) -> bytes:
        """Decompress data."""
        from .neural_codec import decompress_with_model
        
        if self.backend == "pytorch":
            return decompress_with_model(self.model, compressed)
        else:
            from .neural_codec import decompress_with_probs_fn
            
            def probs_fn(context):
                return self.get_probs(context)
            
            return decompress_with_probs_fn(probs_fn, compressed)


def benchmark_all_backends(model_path: str | Path, context_len: int = 256) -> dict:
    """
    Benchmark all available backends.
    
    Args:
        model_path: Path to PyTorch model
        context_len: Context length to test
    
    Returns:
        Dict with benchmark results for each backend
    """
    results = {}
    
    # PyTorch CPU
    print("\n" + "="*60)
    print("Benchmarking PyTorch (CPU)...")
    print("="*60)
    try:
        compressor = FastCompressor(model_path, backend="pytorch", device="cpu")
        results["pytorch_cpu"] = compressor.benchmark(context_len)
    except Exception as e:
        print(f"Failed: {e}")
    
    # PyTorch CUDA
    print("\n" + "="*60)
    print("Benchmarking PyTorch (CUDA)...")
    print("="*60)
    try:
        compressor = FastCompressor(model_path, backend="pytorch", device="cuda")
        results["pytorch_cuda"] = compressor.benchmark(context_len)
    except Exception as e:
        print(f"Failed: {e}")
    
    # ONNX
    print("\n" + "="*60)
    print("Benchmarking ONNX Runtime...")
    print("="*60)
    try:
        onnx_path = Path(model_path).with_suffix(".onnx")
        if not onnx_path.exists():
            print(f"ONNX model not found at {onnx_path}")
            print("Run: python scripts/export_onnx.py --model {model_path}")
        else:
            compressor = FastCompressor(onnx_path, backend="onnx", device="cpu")
            results["onnx_cpu"] = compressor.benchmark(context_len)
    except Exception as e:
        print(f"Failed: {e}")
    
    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    print(f"Context length: {context_len} bytes")
    print(f"\n{'Backend':<20} {'Time (ms)':<15} {'Throughput (MB/s)':<20}")
    print("-" * 55)
    
    for name, result in results.items():
        print(f"{name:<20} {result['avg_time_ms']:<15.2f} {result['throughput_mbs']:<20.2f}")
    
    # Find fastest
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
    
    args = parser.parse_args()
    
    compressor = FastCompressor(args.model, backend=args.backend, device=args.device)
    
    if args.benchmark:
        result = compressor.benchmark(args.context_len)
        print(f"\n{result}")
