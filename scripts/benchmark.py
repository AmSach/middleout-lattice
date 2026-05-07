#!/usr/bin/env python3
"""
Benchmark neural compression vs traditional compressors.
"""
import bz2
import gzip
import lzma
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.legacy_model import load_legacy_model
from middleout_lattice.neural_codec import compress_with_model, decompress_with_model


def benchmark_all(data: bytes, model, context_len: int = 256) -> dict:
    """Benchmark all compressors on the given data."""
    results = {"original_bytes": len(data)}
    
    # Neural compression
    start = time.time()
    neural_compressed = compress_with_model(model, data, context_len)
    neural_time = time.time() - start
    
    start = time.time()
    neural_decompressed = decompress_with_model(model, neural_compressed, context_len)
    neural_decompress_time = time.time() - start
    
    results["neural"] = {
        "compressed_bytes": len(neural_compressed),
        "ratio": round(len(data) / len(neural_compressed), 4),
        "compress_time": neural_time,
        "decompress_time": neural_decompress_time,
        "roundtrip_ok": data == neural_decompressed,
    }
    
    # bz2
    start = time.time()
    bz2_compressed = bz2.compress(data, compresslevel=9)
    results["bz2"] = {
        "compressed_bytes": len(bz2_compressed),
        "ratio": round(len(data) / len(bz2_compressed), 4),
        "compress_time": time.time() - start,
        "roundtrip_ok": bz2.decompress(bz2_compressed) == data,
    }
    
    # gzip
    start = time.time()
    gzip_compressed = gzip.compress(data, compresslevel=9)
    results["gzip"] = {
        "compressed_bytes": len(gzip_compressed),
        "ratio": round(len(data) / len(gzip_compressed), 4),
        "compress_time": time.time() - start,
        "roundtrip_ok": gzip.decompress(gzip_compressed) == data,
    }
    
    # xz
    start = time.time()
    xz_compressed = lzma.compress(data, preset=9)
    results["xz"] = {
        "compressed_bytes": len(xz_compressed),
        "ratio": round(len(data) / len(xz_compressed), 4),
        "compress_time": time.time() - start,
        "roundtrip_ok": lzma.decompress(xz_compressed) == data,
    }
    
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark compression")
    parser.add_argument("--model", type=Path, default=Path("checkpoints/model_small.pt"))
    parser.add_argument("--test-file", type=Path, help="File to test")
    parser.add_argument("--context-len", type=int, default=256)
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = load_legacy_model(str(args.model), device="cpu")
    model.eval()
    print(f"Model params: {model.count_params():,}")
    print(f"Context length: {model.config.context_len}")
    
    # Test data
    if args.test_file:
        data = args.test_file.read_bytes()
        print(f"\nTest file: {args.test_file.name}")
    else:
        # Generate test data
        text = "The quick brown fox jumps over the lazy dog. " * 100
        code = "def hello():\n    print('world')\n" * 50
        data = (text + code).encode()
        print(f"\nTest data: generated text+code")
    
    print(f"Original size: {len(data):,} bytes")
    
    # Benchmark
    print("\nBenchmarking...")
    results = benchmark_all(data, model, args.context_len)
    
    # Print results
    print("\n" + "=" * 70)
    print(f"{'Compressor':<12} {'Compressed':>12} {'Ratio':>8} {'Time':>10} {'Roundtrip':>10}")
    print("-" * 70)
    
    for name in ["neural", "bz2", "gzip", "xz"]:
        r = results[name]
        print(f"{name:<12} {r['compressed_bytes']:>12,} {r['ratio']:>8.2f}x {r['compress_time']:>10.2f}s {'OK' if r['roundtrip_ok'] else 'FAIL':>10}")
    
    print("=" * 70)
    
    # Summary
    neural_wins = results["neural"]["ratio"] > results["bz2"]["ratio"]
    if neural_wins:
        print(f"\n✓ Neural compression beats bz2 by {results['neural']['ratio'] / results['bz2']['ratio']:.2f}x")
    else:
        print(f"\n✗ bz2 beats neural by {results['bz2']['ratio'] / results['neural']['ratio']:.2f}x")
    
    print("\nNote: This small model (215K params, 256 context) is for testing.")
    print("Train a larger model (25M+ params, 2048+ context) for better compression.")


if __name__ == "__main__":
    main()
