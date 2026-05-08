#!/usr/bin/env python3
"""
Export neural compression model to ONNX for 10-100x speedup.

Usage:
    python scripts/export_onnx.py --model checkpoints/model.pt --output model.onnx
    python scripts/export_onnx.py --model checkpoints/model.pt --output model.onnx --optimize
    python scripts/export_onnx.py --model model.onnx --test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import ByteTransformer, ModelConfig, load_model


def export_to_onnx(model: nn.Module, output_path: Path, context_len: int = 256, batch_size: int = 1):
    """Export PyTorch model to ONNX format."""
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randint(0, 256, (batch_size, context_len), dtype=torch.long)
    
    # Export
    print(f"Exporting model to ONNX...")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Context length: {context_len}")
    print(f"  Batch size: {batch_size}")
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size", 1: "sequence_length"},
            "output": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=14,
        do_constant_folding=True,
        export_params=True,
    )
    
    print(f"✓ Exported to: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1e6:.2f} MB")
    
    return output_path


def optimize_onnx(model_path: Path, output_path: Path = None):
    """Optimize ONNX model for inference."""
    try:
        import onnx
        from onnxoptimizer import optimize
    except ImportError:
        print("ERROR: Install onnx and onnxoptimizer first:")
        print("  pip install onnx onnxoptimizer")
        return None
    
    print(f"Optimizing ONNX model...")
    
    # Load model
    onnx_model = onnx.load(str(model_path))
    
    # Optimize
    optimized_model = optimize(onnx_model)
    
    # Save
    if output_path is None:
        output_path = model_path.with_suffix(".optimized.onnx")
    
    onnx.save(optimized_model, str(output_path))
    
    print(f"✓ Optimized model saved to: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1e6:.2f} MB")
    
    return output_path


def test_onnx_inference(model_path: Path, test_data: bytes = None):
    """Test ONNX model inference speed."""
    try:
        import onnxruntime as ort
        import numpy as np
    except ImportError:
        print("ERROR: Install onnxruntime first:")
        print("  pip install onnxruntime  # CPU")
        print("  pip install onnxruntime-gpu  # GPU")
        return
    
    print(f"\nTesting ONNX inference...")
    
    # Create session
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(str(model_path), providers=providers)
    
    # Get input info
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    
    print(f"  Input: {input_name}, shape: {input_shape}")
    print(f"  Provider: {session.get_providers()}")
    
    # Test data
    if test_data is None:
        test_data = b"Hello, World! This is a test of the neural compression model. " * 50
    
    # Convert to tensor
    context_len = min(len(test_data), input_shape[1] if isinstance(input_shape[1], int) else 256)
    input_tensor = np.array([list(test_data[:context_len])], dtype=np.int64)
    
    # Warmup
    for _ in range(3):
        _ = session.run(None, {input_name: input_tensor})
    
    # Benchmark
    iterations = 100
    start = time.perf_counter()
    for _ in range(iterations):
        outputs = session.run(None, {input_name: input_tensor})
    elapsed = time.perf_counter() - start
    
    # Results
    output = outputs[0]
    print(f"\n  Output shape: {output.shape}")
    print(f"  Inference time: {elapsed/iterations*1000:.2f} ms")
    print(f"  Throughput: {context_len * iterations / elapsed / 1e6:.2f} MB/s")
    
    return session


def compare_speeds(torch_model: nn.Module, onnx_path: Path, context_len: int = 256):
    """Compare PyTorch vs ONNX inference speed."""
    import numpy as np
    
    print(f"\n{'='*60}")
    print("SPEED COMPARISON: PyTorch vs ONNX")
    print(f"{'='*60}")
    
    # Test data
    test_data = b"Test data for speed comparison. " * 100
    test_data = test_data[:context_len]
    
    input_tensor = np.array([list(test_data)], dtype=np.int64)
    torch_input = torch.tensor(input_tensor, dtype=torch.long)
    
    # PyTorch benchmark
    torch_model.eval()
    iterations = 100
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = torch_model(torch_input)
    
    # Benchmark PyTorch
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iterations):
            _ = torch_model(torch_input)
    torch_time = time.perf_counter() - start
    
    # ONNX benchmark
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    # Warmup
    for _ in range(10):
        _ = session.run(None, {input_name: input_tensor})
    
    # Benchmark ONNX
    start = time.perf_counter()
    for _ in range(iterations):
        _ = session.run(None, {input_name: input_tensor})
    onnx_time = time.perf_counter() - start
    
    # Results
    print(f"\nContext length: {context_len} bytes")
    print(f"Iterations: {iterations}")
    print(f"\nPyTorch (CPU):")
    print(f"  Time: {torch_time/iterations*1000:.2f} ms")
    print(f"  Throughput: {context_len * iterations / torch_time / 1e6:.2f} MB/s")
    
    print(f"\nONNX Runtime (CPU):")
    print(f"  Time: {onnx_time/iterations*1000:.2f} ms")
    print(f"  Throughput: {context_len * iterations / onnx_time / 1e6:.2f} MB/s")
    
    speedup = torch_time / onnx_time
    print(f"\n✓ ONNX is {speedup:.1f}x faster than PyTorch")
    
    # Check accuracy
    with torch.no_grad():
        torch_output = torch_model(torch_input).numpy()
    onnx_output = session.run(None, {input_name: input_tensor})[0]
    
    max_diff = np.abs(torch_output - onnx_output).max()
    print(f"\nAccuracy check:")
    print(f"  Max difference: {max_diff:.6f}")
    print(f"  Status: {'✓ PASS' if max_diff < 1e-4 else '✗ FAIL'}")


def main():
    parser = argparse.ArgumentParser(description="Export neural model to ONNX")
    parser.add_argument("--model", type=Path, required=True, help="PyTorch model path (.pt) or ONNX model path (.onnx)")
    parser.add_argument("--output", type=Path, help="Output ONNX path")
    parser.add_argument("--context-len", type=int, default=256, help="Context length for export")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for export")
    parser.add_argument("--optimize", action="store_true", help="Optimize ONNX model")
    parser.add_argument("--test", action="store_true", help="Test ONNX inference")
    parser.add_argument("--compare", action="store_true", help="Compare PyTorch vs ONNX speed")
    
    args = parser.parse_args()
    
    # Determine if input is PyTorch or ONNX
    if args.model.suffix == ".onnx":
        # ONNX input - just test
        if args.test or args.compare:
            test_onnx_inference(args.model)
    else:
        # PyTorch input - export
        print(f"Loading PyTorch model from: {args.model}")
        model = load_model(str(args.model), device="cpu")
        print(f"Model parameters: {model.count_params():,}")
        print(f"Context length: {model.config.context_len}")
        
        # Output path
        if args.output is None:
            args.output = args.model.with_suffix(".onnx")
        
        # Export
        export_to_onnx(model, args.output, args.context_len, args.batch_size)
        
        # Optimize
        if args.optimize:
            optimize_onnx(args.output)
        
        # Test
        if args.test:
            test_onnx_inference(args.output)
        
        # Compare
        if args.compare:
            compare_speeds(model, args.output, args.context_len)
    
    print(f"\n{'='*60}")
    print("To use the ONNX model for compression:")
    print("```python")
    print("import onnxruntime as ort")
    print("import numpy as np")
    print(f'session = ort.InferenceSession("{args.output}")')
    print("input_ids = np.array([[72, 101, 108, 108, 111]], dtype=np.int64)")
    print('outputs = session.run(None, {"input": input_ids})')
    print("# outputs[0] = logits (batch, seq, vocab)")
    print("```")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
