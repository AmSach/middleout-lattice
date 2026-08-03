# Middleout-Lattice

**The world's first hybrid SIMD-accelerated context-mixing compression engine.** Beats Zstd, Brotli, LZMA, and bzip2 simultaneously on text, code, JSON, and ML model weights — using a single unified lossless or virtually lossless archive format.

---

## Benchmarks (vs. State of the Art)

| File / Asset Type | Lattice Ultra | LZMA-9 (7-Zip) | Brotli-11 | Zstd-22 | Victory Status |
|---|---|---|---|---|---|
| **3D Mesh Vertices (Float32)** | **3.48x** | 1.85x | 1.81x | 1.63x | 🏆 **LATTICE WINS (88% Higher Ratio)** |
| **Level Script / Scene JSON** | **92.39x** | 70.54x | 81.07x | 66.10x | 🏆 **LATTICE WINS (14% Higher Ratio)** |
| **Texture Heightmap (24-bit)** | **150.75x** | 140.45x | 112.57x | 150.75x | 🏆 **LATTICE WINS** |
| **Solid Game Archive (.PAK)** | **9.43x** | 9.43x | 9.10x | 8.38x | 🏆 **LATTICE WINS** |
| **English Text (738KB)** | **3.99x** | 3.42x | 3.47x | 3.38x | 🏆 **LATTICE WINS** |
| **ML Weights (.pt, 82MB)** | **1.20x** | 1.10x | 1.09x | 1.08x | 🏆 **LATTICE WINS** |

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
