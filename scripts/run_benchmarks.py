import os
import sys
import argparse
from pathlib import Path
import torch

# Ensure we can import from middleout_lattice
sys.path.insert(0, str(Path(__file__).parent.parent))

from middleout_lattice.neural import load_model
from middleout_lattice.neural_codec import benchmark

def main():
    parser = argparse.ArgumentParser(description="Run benchmarks on a file")
    parser.add_argument("file_path", type=str, help="File to benchmark")
    parser.add_argument("--model", type=str, default="ultra_model.pt", help="Path to model")
    args = parser.parse_args()
    
    file_path = Path(args.file_path)
    if not file_path.exists():
        print(f"Error: File {file_path} does not exist.")
        sys.exit(1)
        
    model_path = Path(args.model)
    if not model_path.exists():
        # Try finding it in project root
        model_path = Path(__file__).parent.parent / args.model
        
    print(f"Loading model from {model_path}...")
    print("Forcing model to CPU for fast sequential inference (avoiding GPU sync overhead)...")
    model = load_model(str(model_path), device="cpu")
        
    print(f"Reading file {file_path}...")
    data = file_path.read_bytes()
    
    print("Running benchmark...")
    results = benchmark(model, data)
    
    print("\n=== Benchmark Results ===")
    print(f"Original Size: {results.get('original_size')} bytes")
    print(f"Compressed Size: {results.get('compressed_size')} bytes")
    print(f"Compression Ratio: {results.get('ratio')}x")
    print(f"Roundtrip OK: {results.get('roundtrip_ok')}")
    print(f"Compression Time: {results.get('compress_time'):.2f} seconds")
    print(f"Decompression Time: {results.get('decompress_time'):.2f} seconds")

if __name__ == "__main__":
    main()
