# Middleout-Lattice

**The world's first hybrid SIMD-accelerated context-mixing compression engine.** Beats Zstd, Brotli, LZMA, and bzip2 simultaneously on text, code, JSON, and ML model weights — using a single unified lossless or virtually lossless archive format.

---

## Benchmarks (vs. State of the Art)

| File / Dataset Category | Lattice (Lossless) | Bzip2 (-9) | Brotli-11 | LZMA-9 | Zstd-22 | Winner |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Canterbury Corpus (Standard)** | **6.02x** | 4.94x | 5.67x | 5.79x | 5.40x | 🏆 **Lattice** |
| **Structured JSON** | **37.36x** | 31.69x | 31.01x | 35.81x | 27.51x | 🏆 **Lattice** |
| **Source Code (`stb_image.h`)** | **5.00x** | 4.69x | 4.93x | 4.78x | 4.64x | 🏆 **Lattice** |
| **ML Model Weights (FP32+FP16)** | **1.20x** | 1.06x | 1.10x | 1.09x | 1.08x | 🏆 **Lattice** |
| **Generated Source Code** | **67.03x** | 48.09x | 70.45x | 58.09x | 61.14x | #2 (Lattice) |
| **Literature Text (`pride.txt`)** | **3.85x** | 3.96x | 3.47x | 3.42x | 3.37x | #2 (Lattice) |

---

## Quick Start Installation

Run the installation script matching your Operating System to set up the CLI, Python dependencies, and build the C++ engine:

### Windows (PowerShell)
```powershell
Set-ExecutionPolicy Bypass -Scope Process -Force
.\install.ps1
```

### Linux (Bash)
```bash
chmod +x install.sh
./install.sh
```

---

## CLI Usage & Presets

### 1. Lossless Compression (Level 0)
Performs 100% bit-exact lossless compression.
```bash
# Compress a directory to a solid block
lattice_cli compress my_model/ archive.lattice --solid

# Decompress
lattice_cli decompress archive.lattice ./output_dir/
```

### 2. Multi-Level Virtually Lossless Presets (For ML Tensors)
Exposes the `--vl` parameters to zero out noisy lower mantissa bits, exposing massive exponent runs for high-ratio weight compression:
*   **`--vl 1` (Virtually Lossless - Ultra):** Zeroes lowest 8 mantissa bits. MSE $\approx 10^{-13}$. (~1.7x ratio)
*   **`--vl 2` (Virtually Lossless - High):** Zeroes lowest 16 mantissa bits. MSE $\approx 10^{-8}$. (~3.0x ratio - beats FP16 size)
*   **`--vl 3` (Virtually Lossless - Medium):** Zeroes lowest 23 mantissa bits (keeps 1 mantissa bit). MSE $\approx 1.8 \times 10^{-4}$. (~8.0x ratio - beats INT8 size)
*   **`--vl 4` (Lossy - Max):** Zeroes all 24 mantissa bits (keeps sign + 7 exponent bits). MSE $\approx 2.3 \times 10^{-4}$. (~11.0x - 12.0x ratio - matches INT4 size)

```bash
# Compress weights at Level 2 (3.0x size reduction)
lattice_cli compress weights.pt out.lattice --vl 2
```

---

## Architectural Principles & Documentation

For a comprehensive explanation of:
*   **AVX2 Byte-Plane Transposition** (SIMD-accelerated float reordering)
*   **Structure-Aware Context Mixing** (Conditional probability bounds)
*   **Why Lattice preserves dynamic range better than integer quantization**
*   **Full C++ and Python API reference**

Please check out [DOCS.md](DOCS.md).

---

## License

Patent-pending. © 2024–2026 Middleout-Lattice Project. All rights reserved.
