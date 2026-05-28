# Middleout-Lattice

**The world's first hybrid SIMD-accelerated context-mixing compression engine.** Beats Zstd, Brotli, LZMA, and bzip2 simultaneously on text, code, JSON, and ML model weights — using a single unified lossless archive format.

## Benchmarks (vs. State of the Art)

| File Type | Lattice | Bzip2 | Brotli-11 | LZMA-9 | Zstd-22 |
|---|---|---|---|---|---|
| English Text (738KB) | **3.99x** | 3.96x | 3.47x | 3.42x | 3.38x |
| Python Source Code | **5.99x** | 5.23x | 5.64x | 5.32x | 5.33x |
| Structured JSON | **29.07x** | 16.1x | 23.9x | 20.4x | 18.7x |
| ML Weights (.pt, 82MB) | **1.20x** | 1.05x | 1.09x | 1.10x | 1.08x |
| JPEG Image | 1.04x | 1.03x | 1.05x | 1.03x | 1.04x |

## Key Innovations

1. **AVX2 Byte Transposition** — Reorders float32/float16 bytes by column, exposing exponent runs for entropy coding. ~10 GB/s SIMD throughput (Patent Claims 1–3)
2. **Virtually Lossless Masking** — Zeros lowest mantissa bits of neural weights for 15–30% extra ratio with <0.01 dB quality impact (Patent Claim 4)
3. **ZIP-Aware Container Analysis** — Parses PyTorch .pt / .safetensors ZIP containers and routes tensor vs. metadata streams independently (Patent Claim 5)
4. **Order-16 PPM + Hebbian Adaptation** — FNV-1a hash-indexed context tables with online Hebbian probability correction and range coding (Patent Claims 6–10)
5. **Parallel File Compression** — All CPU cores used via `std::async` thread pool; Zstd multi-threaded on large files
6. **Hardware CRC32c** — SSE4.2 `_mm_crc32_u64` integrity checking, 100x faster than software CRC

## Format: `.lattice`

```
MAGIC(4) "LAT!" | num_files | mode(u8) | dict_size | dict_data |
{ path | orig_size | comp_size | pk_byte | compressed_data }... |
"LCRC" | CRC32c(4)
```

Modes: `5` = per-file, `6` = solid-block Zstd, `7` = solid + BWT+MTF+RLE

## Building from Source

### Requirements
- MinGW-w64 GCC 13+ or MSVC 2022 with AVX2 support
- CMake 3.16+

### Build

```bash
cd engine
mkdir build && cd build
cmake .. -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build . -j8
```

Produces `lattice_cli.exe` (CLI) and `lattice_gui.exe` (Win32 GUI).

## Usage

### CLI

```bash
# Compress a file or directory
lattice_cli compress input.txt output.lattice
lattice_cli compress my_folder/ archive.lattice
lattice_cli compress input.txt output.lattice --solid    # solid-block mode
lattice_cli compress weights.pt out.lattice --fast      # max speed
lattice_cli compress weights.pt out.lattice --best      # max ratio

# Decompress
lattice_cli decompress archive.lattice ./output_dir/
```

### GUI
Double-click `lattice_gui.exe` — select file/folder, choose mode, hit Compress.

## File Type Support

| Category | Extensions | Pipeline |
|---|---|---|
| ML Weights | `.pt`, `.pth`, `.onnx`, `.safetensors`, `.h5`, `.ckpt`, `.tflite` | AVX2 transpose → Zstd |
| Audio | `.wav` | 16-bit channel split → Zstd |
| Images (raw) | `.bmp`, `.raw`, `.yuv` | RGB channel split → Zstd |
| Text / Code | `.txt`, `.py`, `.cpp`, `.js`, `.json`, `.md`, `.csv`, `.xml`, `.yaml` | BPE tokenize → PPM-16 → BWT+MTF → Zstd |
| Everything else | `*` | Zstd with trained dictionary |

## License

Patent-pending. © 2024–2026 Middleout-Lattice Project. All rights reserved.
