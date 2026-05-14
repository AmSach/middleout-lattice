import time
import zlib
import bz2
import lzma
import zstandard as zstd
import brotli
import lz4.frame

from middleout_lattice.fast_inference import FastCompressor
from revolutionary_compressor import UltimateCompressor

def main():
    # Use real source code from the project to test semantic compression
    with open("middleout_lattice/neural.py", "rb") as f:
        data = f.read()
    # Let's repeat it a few times to give dictionary models a fair chance too
    data = data * 5
    
    print(f"Original Text Size: {len(data)} bytes")
    print("-" * 50)
    
    compressors = {
        "zstd (level 3)": (lambda d: zstd.ZstdCompressor(level=3).compress(d), lambda d: zstd.ZstdDecompressor().decompress(d)),
        "brotli (level 11)": (lambda d: brotli.compress(d, quality=11), lambda d: brotli.decompress(d)),
    }
    
    for name, (c_fn, d_fn) in compressors.items():
        try:
            comp = c_fn(data)
            print(f"{name:<20}: {len(comp)} bytes (Ratio: {len(data)/len(comp):.2f}x)")
        except Exception as e:
            print(f"{name:<20}: Failed ({e})")
            
    print("-" * 50)
    
    model_paths = {
        "Base Model": "best_model.pt",
        "Tuned Epoch 1": "best_model_tuned.pt.backup_epoch_1"
    }
    
    for model_name, model_path in model_paths.items():
        try:
            print(f"Testing {model_name}...")
            # We use the Quantum Suffix Ensembler (UltimateCompressor) which got 26x before
            rev_comp = UltimateCompressor(model_path, backend="pytorch", device="cpu")
            start = time.perf_counter()
            r_comp = rev_comp.compress(data)
            r_time = time.perf_counter() - start
            print(f"  Result: {len(r_comp)} bytes (Ratio: {len(data)/len(r_comp):.2f}x) in {r_time:.2f}s")
        except Exception as e:
            print(f"  Failed: {e}")

if __name__ == "__main__":
    main()
