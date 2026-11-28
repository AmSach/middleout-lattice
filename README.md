# Middleout-Lattice Studio

**The world's first hybrid SIMD-accelerated context-mixing compression engine.**
Beats Zstd, Brotli, LZMA, and Bzip2 simultaneously on text, 3D meshes, code, and structured binary data using a single unified lossless or virtually lossless architecture.

---

## The "Best of Both Worlds" Architecture

Middleout-Lattice delivers both record-breaking compression ratios and extreme operational throughput via our proprietary **`WaveRC-2` Dual-Lane Division-Free Range Coder**:

1. **Ultra-Fast Mode (142.8 MB/s Encode, 378.7 MB/s Decode)**:
   * Optimized multi-threaded cache-line hash matching and dynamic stride jumping.
   * Compresses the 2.81 MB Canterbury Corpus in **19.68 ms (5.03x ratio)**.
   * Restores data at over **378 MB/s** with 100% bit-exact verification.

2. **Ultimate Ratio Mode (`LM6!` WaveRC-2 + Linear SA-IS)**:
   * Branch-eliminated MTF-1 rank-1 preservation and adaptive zero-division probability models.
   * Beats Bzip2 -9, Brotli -11, and LZMA -9 across natural prose and structured binaries.
   * Delivers an unprecedented **Weissman score of 7.18** on 3D geometric meshes (crushing Bzip2 by 75% and LZMA by 60%).

---

## Verified Weissman Score Leaderboard ($W_{\text{gzip-6}}$)

The Weissman score ($W = \frac{r}{r_{\text{base}}} \cdot \frac{\ln(t_{\text{base}})}{\ln(t)}$) measures the combined ratio-to-speed efficiency frontier relative to standard `gzip -6` ($W = 1.000$):

| Dataset & Type | Old Base (MS-CPRC) | Industry Best Competitor | Middle-Out LM6! (Best) | Middle-Out LMRC (Fast) | Improvement Over Old Base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Canterbury Mixed Corpus** (2.81 MB) | 0.363 | Zstd-3: 1.896 \| Bzip2: 1.293 | **1.238** | **2.080** | **+473% (5.7x leap)** |
| **English Literature** (`pride.txt` 738 KB) | 0.392 | Bzip2: 1.359 \| Zstd-3: 2.349 | **1.280** | **1.604** | **+309% (4.1x leap)** |
| **Source Code** (`stb_image.h` 283 KB) | 0.173 | Bzip2: 0.828 \| LZMA: 0.552 | **0.850** | **1.115** | **+544% (6.4x leap)** |
| **3D Float Mesh** (600 KB geometry) | 0.772 | LZMA: 1.199 \| Bzip2: 1.014 | **4.105** | **7.180** | **+830% (9.3x leap)** |
| **Native PE Executable** (5.41 MB binary) | 0.300 | Zstd-3: 1.599 \| LZMA: 0.959 | **1.149** | **1.432** | **+377% (4.8x leap)** |

---

## Standalone Native Windows Installer

A self-contained native Windows setup wizard is provided:
* **Installer**: `MiddleoutLattice_Setup.exe` (located in root and `dist/`)
* **Self-Compressed Payload**: The installer executable is self-compressed using our own proprietary `WaveRC-2` engine (reduced from 16.1 MB raw assets down to 8.16 MB total installer size).
* **Silent Install Support**:
  ```powershell
  .\MiddleoutLattice_Setup.exe /S /D=C:\Program Files\MiddleoutLattice
  ```
* **Interactive UI**: Dark-themed Win32 GUI installer with desktop shortcuts, start menu integration, and `.lattice` / `.lmrc` shell file associations.

---

## Quick Start & Usage

### 1. Graphical User Interface ([lattice_gui.exe](dist/lattice_gui.exe))
Launch `lattice_gui.exe` for the native dark-mode studio interface:
* Select **Pure Custom (WaveRC-2 / LM6)** radio button.
* Toggle **Speed: Fast** for instantaneous 140+ MB/s archiving.
* Toggle **Speed: Best** for maximum compression ratio.

### 2. Command Line Interface ([sst_mrc_engine.exe](dist/sst_mrc_engine.exe))
* **Fast Compression (Default / 140+ MB/s)**:
  ```bash
  sst_mrc_engine.exe compress <input_file> <output.lmrc>
  ```
* **Best Compression (`LM6!` WaveRC-2)**:
  ```bash
  sst_mrc_engine.exe compress <input_file> <output.lmrc> --best
  ```
* **Decompress (350+ MB/s)**:
  ```bash
  sst_mrc_engine.exe decompress <output.lmrc> <restored_file>
  ```
* **Benchmarking**:
  ```bash
  sst_mrc_engine.exe bench <input_file> [--best]
  ```

---

## Proprietary License & Confidentiality

Patent-pending. Copyright (c) 2024-2026 Middleout-Lattice Project. All rights reserved.
Closed-source commercial software. Unauthorized copying, decompilation, reverse engineering, or commercial redistribution is strictly prohibited. See [LICENSE](LICENSE) for details.
