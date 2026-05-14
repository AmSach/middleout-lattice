import sys
import zlib
import bz2
import lzma
import zstandard
import brotli
import lz4.frame
import time

from middleout_lattice.fast_inference import FastCompressor
from revolutionary_compressor import UltimateCompressor
from adaptive_compressor import AdaptiveLatticeCompressor

def main():
    import struct
    # Use real source code from the project to test semantic compression
    with open("middleout_lattice/neural.py", "rb") as f:
        data = f.read()
    # Let's repeat it a few times to give dictionary models a fair chance too
    data = data * 5
    
    # Test on a complex binary file (the model weights themselves)
    with open("best_model.pt", "rb") as f:
        binary_data = f.read(50000) # read first 50KB
        
    print(f"Original Text Size: {len(data)} bytes")
    print(f"Original Binary Size: {len(binary_data)} bytes")
    print("-" * 50)
    
    # We will run the benchmark on both or just the binary one to see.
    # Let's run on both in sequence.
    
    def run_bench(payload, label):
        print(f"\n=== Testing {label} ===")
        for name, (c_fn, d_fn) in compressors.items():
            try:
                comp = c_fn(payload)
                print(f"{name:<20}: {len(comp)} bytes (Ratio: {len(payload)/len(comp):.2f}x)")
            except Exception as e:
                print(f"{name:<20}: Failed ({e})")
                
        print("-" * 50)
        print("Loading Neural Model...")
        # ... we need to refactor the loop to be reusable or just run it for both manually.
    # Let's keep it simple and just change 'data' to the binary data to see if it can compress it at all.
    data = binary_data
    
    compressors = {
        "zlib (default)": (zlib.compress, zlib.decompress),
        "bz2 (default)": (bz2.compress, bz2.decompress),
        "lzma (default)": (lzma.compress, lzma.decompress),
        "zstd (level 3)": (lambda d: zstandard.ZstdCompressor(level=3).compress(d), lambda d: zstandard.ZstdDecompressor().decompress(d)),
        "brotli (level 11)": (lambda d: brotli.compress(d, quality=11), lambda d: brotli.decompress(d)),
        "lz4 (default)": (lz4.frame.compress, lz4.frame.decompress),
    }
    
    for name, (c_fn, d_fn) in compressors.items():
        comp = c_fn(data)
        print(f"{name:<20}: {len(comp)} bytes (Ratio: {len(data)/len(comp):.2f}x)")
        
    print("-" * 50)
    print("Loading Neural Model...")
    neural_comp = FastCompressor("best_model.pt", backend="pytorch", device="cpu", context_len=512, chunk_size=128)
    
    start = time.perf_counter()
    n_comp = neural_comp.compress(data)
    c_time = time.perf_counter() - start
    
    print(f"{'Neural (ours)':<20}: {len(n_comp)} bytes (Ratio: {len(data)/len(n_comp):.2f}x)")
    print(f"Neural compress time: {c_time:.3f}s")
    
    print("-" * 50)
    print("Loading Revolutionary Hybrid Model (Quantum Suffix Ensembler)...")
    rev_comp = UltimateCompressor("best_model.pt", backend="pytorch", device="cpu")
    
    start = time.perf_counter()
    r_comp = rev_comp.compress(data)
    r_time = time.perf_counter() - start
    
    print(f"{'Revolutionary':<20}: {len(r_comp)} bytes (Ratio: {len(data)/len(r_comp):.2f}x)")
    print(f"Revolutionary compress time: {r_time:.3f}s")
    
    print("-" * 50)
    print("Loading Adaptive Living Model...")
    adapt_comp = AdaptiveLatticeCompressor("best_model.pt", backend="pytorch", device="cpu")
    
    start = time.perf_counter()
    a_comp = adapt_comp.compress(data)
    a_time = time.perf_counter() - start
    
    print(f"{'Adaptive (ours)':<20}: {len(a_comp)} bytes (Ratio: {len(data)/len(a_comp):.2f}x)")
    print(f"Adaptive compress time: {a_time:.3f}s")

if __name__ == "__main__":
    main()
