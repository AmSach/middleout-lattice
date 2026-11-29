/**
 * @file lattice_engine.cpp
 * @brief Middleout-Lattice Compression Engine — Full Implementation
 *
 * Patent-pending technology implementing hardware-accelerated compression
 * of machine learning model checkpoints.
 *
 * @copyright 2024-2026 Middleout-Lattice Project. All rights reserved.
 */

#include "lattice_engine.h"
#include <filesystem>
#include <cmath>
#include <cstring>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <future>
#include <thread>
#include <mutex>
#include <atomic>
#include <cstdio>
#include <zstd.h>
#include <brotli/encode.h>
#include <brotli/decode.h>

// SSE4.2 for hardware CRC32c
#ifdef _MSC_VER
#  include <intrin.h>
#  include <nmmintrin.h>
#else
#  include <nmmintrin.h>
#endif

extern "C" {
    size_t ZDICT_trainFromBuffer(void* dictBuffer, size_t dictBufferCapacity,
                                 const void* samplesBuffer, const size_t* samplesSizes,
                                 unsigned nbSamples);
    unsigned ZDICT_isError(size_t code);
    const char* ZDICT_getErrorName(size_t code);
}

namespace fs = std::filesystem;

namespace {
    bool is_text_ext(const std::string& ext) {
        static const std::unordered_set<std::string> exts = {
            ".txt", ".csv", ".json", ".xml", ".html", ".css", ".py", ".js", ".ts",
            ".c", ".cpp", ".h", ".java", ".md", ".ini", ".yaml", ".yml", ".log"
        };
        return exts.count(ext) > 0;
    }

    std::vector<uint8_t> replace_bytes(const std::vector<uint8_t>& src, const std::vector<uint8_t>& pattern, const std::vector<uint8_t>& replacement) {
        if (pattern.empty()) return src;
        std::vector<uint8_t> dst;
        dst.reserve(src.size());
        for (size_t i = 0; i < src.size(); ) {
            if (i + pattern.size() <= src.size() && std::memcmp(&src[i], pattern.data(), pattern.size()) == 0) {
                dst.insert(dst.end(), replacement.begin(), replacement.end());
                i += pattern.size();
            } else {
                dst.push_back(src[i]);
                i++;
            }
        }
        return dst;
    }

    std::vector<uint8_t> train_dict(const std::vector<std::vector<uint8_t>>& samples, size_t capacity) {
        std::vector<uint8_t> samples_buf;
        std::vector<size_t> samples_sizes;
        samples_sizes.reserve(samples.size());
        for (const auto& s : samples) {
            samples_buf.insert(samples_buf.end(), s.begin(), s.end());
            samples_sizes.push_back(s.size());
        }
        std::vector<uint8_t> dict(capacity);
        size_t dsize = ZDICT_trainFromBuffer(dict.data(), dict.size(),
                                             samples_buf.data(), samples_sizes.data(),
                                             samples.size());
        if (ZDICT_isError(dsize)) {
            return {};
        }
        dict.resize(dsize);
        return dict;
    }

    static const std::vector<std::vector<uint8_t>> STATIC_KEYWORDS = {
        {'s', 'e', 'l', 'f', '.'}, {'d', 'e', 'f', ' '}, {'i', 'm', 'p', 'o', 'r', 't', ' '}, {'r', 'e', 't', 'u', 'r', 'n', ' '},
        {'c', 'l', 'a', 's', 's', ' '}, {' ', '=', ' '}, {'f', 'o', 'r', ' '}, {'i', 'n', ' '}, {'p', 'r', 'i', 'n', 't', '('},
        {'c', 'o', 'n', 's', 't', ' '}, {'l', 'e', 't', ' '}, {'f', 'u', 'n', 'c', 't', 'i', 'o', 'n', ' '}, {'w', 'h', 'i', 'l', 'e', ' '},
        {'b', 'r', 'e', 'a', 'k', ' '}, {'c', 'o', 'n', 't', 'i', 'n', 'u', 'e', ' '}, {'e', 'x', 'c', 'e', 'p', 't', ' '},
        {'t', 'r', 'y', ':'}, {'e', 'x', 'c', 'e', 'p', 't', ' ', 'E', 'x', 'c', 'e', 'p', 't', 'i', 'o', 'n', ':'},
        {'a', 's', 'y', 'n', 'c', ' '}, {'a', 'w', 'a', 'i', 't', ' '}, {'y', 'i', 'e', 'l', 'd', ' '}, {'f', 'r', 'o', 'm', ' '},
        {'g', 'l', 'o', 'b', 'a', 'l', ' '}, {'a', 's', 's', 'e', 'r', 't', ' '}, {'r', 'a', 'i', 's', 'e', ' '}, {'l', 'a', 'm', 'b', 'd', 'a', ' '},
        {'w', 'i', 't', 'h', ' '}, {'a', 's', ' '}, {'p', 'a', 's', 's'}, {'N', 'o', 'n', 'e'}, {'T', 'r', 'u', 'e'}, {'F', 'a', 'l', 's', 'e'},
        {'r', 'a', 'n', 'g', 'e', '('}, {'l', 'e', 'n', '('}, {'a', 'p', 'p', 'e', 'n', 'd', '('}, {'s', 't', 'r', 'i', 'p', '('},
        {'s', 'p', 'l', 'i', 't', '('}, {'j', 'o', 'i', 'n', '('}, {'r', 'e', 'p', 'l', 'a', 'c', 'e', '('}, {'s', 't', 'r', 'u', 'c', 't', '.'},
        {'n', 'p', '.'}, {'o', 's', '.'}, {'s', 'y', 's', '.'}, {'t', 'i', 'm', 'e', '.'}, {'m', 'a', 't', 'h', '.'}, {'j', 's', 'o', 'n', '.'},
        {'o', 'p', 'e', 'n', '('}, {'w', 'r', 'i', 't', 'e', '('}
    };

    uint8_t pack_pk(int pad_len, int elem_size, int file_mode) {
        int elem_code = 0;
        if (elem_size == 1) elem_code = 0;
        else if (elem_size == 2) elem_code = 1;
        else if (elem_size == 4) elem_code = 2;
        else if (elem_size == 3) elem_code = 3;
        
        return static_cast<uint8_t>((pad_len & 0x03) | (elem_code << 2) | ((file_mode & 0x0F) << 4));
    }

    void unpack_pk(uint8_t pk, int& pad_len, int& elem_size, int& file_mode) {
        pad_len = pk & 0x03;
        int elem_code = (pk >> 2) & 0x03;
        if (elem_code == 0) elem_size = 1;
        else if (elem_code == 1) elem_size = 2;
        else if (elem_code == 2) elem_size = 4;
        else if (elem_code == 3) elem_size = 3;
        
        file_mode = (pk >> 4) & 0x0F;
    }

    void write_varint_mem(std::vector<uint8_t>& out, uint64_t value) {
        while (value >= 0x80) {
            out.push_back(static_cast<uint8_t>((value & 0x7F) | 0x80));
            value >>= 7;
        }
        out.push_back(static_cast<uint8_t>(value));
    }

    bool read_varint_mem(const uint8_t* data, size_t size, size_t& offset, uint64_t& value) {
        value = 0;
        int shift = 0;
        while (true) {
            if (offset >= size) return false;
            uint8_t byte = data[offset++];
            value |= (static_cast<uint64_t>(byte & 0x7F)) << shift;
            if (!(byte & 0x80)) break;
            shift += 7;
            if (shift >= 64) return false;
        }
        return true;
    }
}

namespace lattice {

// ============================================================================
// SIMDTransposer Implementation
// ============================================================================

bool SIMDTransposer::detect_avx2() {
#if defined(_MSC_VER)
    int cpuInfo[4];
    __cpuid(cpuInfo, 0);
    if (cpuInfo[0] >= 7) {
        __cpuidex(cpuInfo, 7, 0);
        return (cpuInfo[1] & (1 << 5)) != 0; // EBX bit 5 = AVX2
    }
    return false;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

SIMDTransposer::SIMDTransposer() : m_has_avx2(detect_avx2()) {
#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
    if (m_has_avx2) {
        init_shuffle_masks();
    }
#endif
}

#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
void SIMDTransposer::init_shuffle_masks() {
    // Patent Claim 2: Pre-computed shuffle masks for single-instruction
    // byte regrouping within 256-bit SIMD lanes.
    //
    // For float32 (4-byte elements), within each 128-bit lane (16 bytes = 4 floats),
    // we want to group: byte0 of all 4, byte1 of all 4, byte2, byte3.
    // Input:  [A0 A1 A2 A3 | B0 B1 B2 B3 | C0 C1 C2 C3 | D0 D1 D2 D3]
    // Output: [A0 B0 C0 D0 | A1 B1 C1 D1 | A2 B2 C2 D2 | A3 B3 C3 D3]
    const uint8_t mask_4b_lane[16] = {
         0,  4,  8, 12,   // byte 0 of each float
         1,  5,  9, 13,   // byte 1
         2,  6, 10, 14,   // byte 2
         3,  7, 11, 15    // byte 3 (exponent+sign)
    };
    // Duplicate for both 128-bit lanes of the 256-bit register
    std::memcpy(m_shuffle_mask_4b,      mask_4b_lane, 16);
    std::memcpy(m_shuffle_mask_4b + 16, mask_4b_lane, 16);

    // For float16 (2-byte elements), within each 128-bit lane (16 bytes = 8 halfs):
    // Group low bytes together, high bytes together
    const uint8_t mask_2b_lane[16] = {
         0,  2,  4,  6,  8, 10, 12, 14,  // low bytes
         1,  3,  5,  7,  9, 11, 13, 15   // high bytes
    };
    std::memcpy(m_shuffle_mask_2b,      mask_2b_lane, 16);
    std::memcpy(m_shuffle_mask_2b + 16, mask_2b_lane, 16);
}
#endif

// Patent Claim 2: Hardware-accelerated vector transposition
void SIMDTransposer::transpose_avx2(const uint8_t* src, uint8_t* dst,
                                      size_t len, int element_size) {
#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
    if (!m_has_avx2 || len < MIN_SIMD_INPUT) {
        transpose_scalar(src, dst, len, element_size);
        return;
    }

    // Pad to element_size boundary
    size_t pad = (element_size - (len % element_size)) % element_size;
    size_t padded_len = len + pad;
    size_t num_elements = padded_len / element_size;

    // Allocate padded source if necessary
    std::vector<uint8_t> padded;
    const uint8_t* effective_src = src;
    if (pad > 0) {
        padded.assign(src, src + len);
        padded.resize(padded_len, 0);
        effective_src = padded.data();
    }

    if (element_size == 4) {
        // Process 32 bytes (8 floats) at a time with AVX2
        __m256i mask = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(m_shuffle_mask_4b));

        size_t simd_elements = (num_elements / 8) * 8; // Round down to 8
        size_t simd_bytes = simd_elements * 4;

        // Phase 1: SIMD intra-lane shuffle
        // After shuffle, within each 128-bit lane, bytes are grouped by column.
        // We need a second pass to scatter columns to their final positions.
        // Strategy: shuffle in-lane, then scatter to column-major output.

        size_t col_size = num_elements; // bytes per column
        for (size_t i = 0; i < simd_bytes; i += 32) {
            __m256i data = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(effective_src + i));
            __m256i shuffled = _mm256_shuffle_epi8(data, mask);

            // Extract the 4 columns from each lane and write to column-major output
            // Low lane: elements i/4 .. i/4+3, High lane: elements i/4+4 .. i/4+7
            alignas(32) uint8_t tmp[32];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), shuffled);

            size_t base_elem = i / 4;
            // Low lane contributes 4 bytes to each of 4 columns (reversed order)
            for (int col = 0; col < 4; col++) {
                int rev_col = 3 - col;
                for (int e = 0; e < 4; e++) {
                    dst[rev_col * col_size + base_elem + e] = tmp[col * 4 + e];
                }
            }
            // High lane (reversed order)
            for (int col = 0; col < 4; col++) {
                int rev_col = 3 - col;
                for (int e = 0; e < 4; e++) {
                    dst[rev_col * col_size + base_elem + 4 + e] = tmp[16 + col * 4 + e];
                }
            }
        }

        // Handle remaining elements with scalar (reversed order)
        for (size_t i = simd_elements; i < num_elements; i++) {
            for (int col = 0; col < 4; col++) {
                dst[(3 - col) * col_size + i] = effective_src[i * 4 + col];
            }
        }
    } else if (element_size == 2) {
        // Process 32 bytes (16 halfs) at a time
        __m256i mask = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(m_shuffle_mask_2b));

        size_t simd_elements = (num_elements / 16) * 16;
        size_t simd_bytes = simd_elements * 2;
        size_t col_size = num_elements;

        for (size_t i = 0; i < simd_bytes; i += 32) {
            __m256i data = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(effective_src + i));
            __m256i shuffled = _mm256_shuffle_epi8(data, mask);

            alignas(32) uint8_t tmp[32];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), shuffled);

            size_t base_elem = i / 2;
            // Low lane: 8 low bytes + 8 high bytes (reversed order)
            for (int e = 0; e < 8; e++) {
                dst[1 * col_size + base_elem + e] = tmp[e];        // col 0 (low) mapped to index 1
                dst[0 * col_size + base_elem + e] = tmp[8 + e];    // col 1 (high) mapped to index 0
            }
            // High lane (reversed order)
            for (int e = 0; e < 8; e++) {
                dst[1 * col_size + base_elem + 8 + e] = tmp[16 + e];
                dst[0 * col_size + base_elem + 8 + e] = tmp[24 + e];
            }
        }

        for (size_t i = simd_elements; i < num_elements; i++) {
            for (int col = 0; col < 2; col++) {
                dst[(1 - col) * col_size + i] = effective_src[i * 2 + col];
            }
        }
    } else {
        transpose_scalar(src, dst, len, element_size);
    }
#else
    transpose_scalar(src, dst, len, element_size);
#endif
}

void SIMDTransposer::untranspose_avx2(const uint8_t* src, uint8_t* dst,
                                        size_t len, int element_size) {
    // Patent Claim 3: Lossless inverse transposition
    // The inverse of column-major → row-major is simply the reverse mapping.
    size_t pad = (element_size - (len % element_size)) % element_size;
    size_t padded_len = len + pad;
    size_t num_elements = padded_len / element_size;
    size_t col_size = num_elements;

    for (size_t i = 0; i < num_elements; i++) {
        for (int col = 0; col < element_size; col++) {
            dst[i * element_size + col] = src[(element_size - 1 - col) * col_size + i];
        }
    }
}

void SIMDTransposer::transpose_scalar(const uint8_t* src, uint8_t* dst,
                                        size_t len, int element_size) {
    size_t pad = (element_size - (len % element_size)) % element_size;
    size_t padded_len = len + pad;
    size_t num_elements = padded_len / element_size;

    std::vector<uint8_t> padded;
    const uint8_t* effective_src = src;
    if (pad > 0) {
        padded.assign(src, src + len);
        padded.resize(padded_len, 0);
        effective_src = padded.data();
    }

    // Column-major transposition (reversed order): dst[(elem_size - 1 - col) * num_elements + row] = src[row * elem_size + col]
    for (size_t i = 0; i < num_elements; i++) {
        for (int col = 0; col < element_size; col++) {
            dst[(element_size - 1 - col) * num_elements + i] = effective_src[i * element_size + col];
        }
    }
}

void SIMDTransposer::untranspose_scalar(const uint8_t* src, uint8_t* dst,
                                          size_t len, int element_size) {
    size_t pad = (element_size - (len % element_size)) % element_size;
    size_t padded_len = len + pad;
    size_t num_elements = padded_len / element_size;
    size_t col_size = num_elements;

    for (size_t i = 0; i < num_elements; i++) {
        for (int col = 0; col < element_size; col++) {
            dst[i * element_size + col] = src[(element_size - 1 - col) * col_size + i];
        }
    }
}

void SIMDTransposer::transpose(const uint8_t* src, uint8_t* dst,
                                 size_t len, int element_size) {
#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
    if (m_has_avx2 && len >= MIN_SIMD_INPUT) {
        transpose_avx2(src, dst, len, element_size);
    } else {
        transpose_scalar(src, dst, len, element_size);
    }
#else
    transpose_scalar(src, dst, len, element_size);
#endif
}

void SIMDTransposer::untranspose(const uint8_t* src, uint8_t* dst,
                                   size_t len, int element_size) {
#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
    if (m_has_avx2) {
        untranspose_avx2(src, dst, len, element_size);
    } else {
        untranspose_scalar(src, dst, len, element_size);
    }
#else
    untranspose_scalar(src, dst, len, element_size);
#endif
}

// ============================================================================
// MantissaMasker Implementation
// ============================================================================

// Patent Claim 4: In-register mantissa masking
void MantissaMasker::mask_avx2(uint8_t* transposed_data, size_t len,
                                int element_size) {
#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
    // After reversed transposition, the first column (lowest mantissa bytes, col 0)
    // occupies the last column in transposed layout: bytes [(element_size-1)*col_size, element_size*col_size).
    size_t col_size = len / element_size;
    size_t offset = (element_size - 1) * col_size;
    size_t i = 0;

    // Patent Claim 2+4: Combined SIMD zeroing using _mm256_and_si256
    // with a zero vector — processes 32 bytes per cycle
    __m256i zero = _mm256_setzero_si256();
    for (; i + 32 <= col_size; i += 32) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(transposed_data + offset + i), zero);
    }

    // Scalar tail
    for (; i < col_size; i++) {
        transposed_data[offset + i] = 0;
    }
#else
    mask_scalar(transposed_data, len, element_size);
#endif
}

void MantissaMasker::mask_scalar(uint8_t* transposed_data, size_t len,
                                  int element_size) {
    size_t col_size = len / element_size;
    size_t offset = (element_size - 1) * col_size;
    std::memset(transposed_data + offset, 0, col_size);
}

void MantissaMasker::mask(uint8_t* transposed_data, size_t len,
                           int element_size) {
#if LATTICE_HAS_AVX2 || defined(LATTICE_HAS_AVX2_RUNTIME)
    mask_avx2(transposed_data, len, element_size);
#else
    mask_scalar(transposed_data, len, element_size);
#endif
}

// ============================================================================
// ZipAwareAnalyzer Implementation
// ============================================================================

bool ZipAwareAnalyzer::is_tensor_path(const std::string& filename) {
    // Patent Claim 5: Selective classification of ZIP entries
    return filename.find("/data/") != std::string::npos ||
           filename.find("\\data\\") != std::string::npos;
}

bool ZipAwareAnalyzer::find_eocd(std::ifstream& file, uint64_t& eocd_offset) {
    file.seekg(0, std::ios::end);
    uint64_t file_size = static_cast<uint64_t>(file.tellg());
    if (file_size < 22) return false;

    // Search backwards for EOCD signature (max comment = 65535)
    uint64_t search_start = (file_size > 65557) ? file_size - 65557 : 0;
    std::vector<uint8_t> buf(static_cast<size_t>(file_size - search_start));
    file.seekg(static_cast<std::streamoff>(search_start));
    file.read(reinterpret_cast<char*>(buf.data()), buf.size());

    for (int64_t i = static_cast<int64_t>(buf.size()) - 22; i >= 0; i--) {
        uint32_t sig;
        std::memcpy(&sig, buf.data() + i, 4);
        if (sig == ZIP_EOCD_SIG) {
            eocd_offset = search_start + static_cast<uint64_t>(i);
            return true;
        }
    }
    return false;
}

bool ZipAwareAnalyzer::analyze(const std::string& zip_path,
                                std::vector<ZipEntry>& entries) {
    // Patent Claim 5: Container-aware parsing without loading ML framework
    std::ifstream file(zip_path, std::ios::binary);
    if (!file.is_open()) return false;

    // Check ZIP magic
    uint8_t magic[4];
    file.read(reinterpret_cast<char*>(magic), 4);
    uint32_t sig;
    std::memcpy(&sig, magic, 4);
    if (sig != ZIP_LOCAL_SIG) return false;

    // Find EOCD
    uint64_t eocd_offset;
    if (!find_eocd(file, eocd_offset)) return false;

    // Parse EOCD
    file.seekg(static_cast<std::streamoff>(eocd_offset + 10));
    uint16_t total_entries;
    file.read(reinterpret_cast<char*>(&total_entries), 2);

    uint32_t cd_size, cd_offset;
    file.seekg(static_cast<std::streamoff>(eocd_offset + 12));
    file.read(reinterpret_cast<char*>(&cd_size), 4);
    file.read(reinterpret_cast<char*>(&cd_offset), 4);

    // Parse Central Directory entries
    entries.clear();
    entries.reserve(total_entries);
    file.seekg(static_cast<std::streamoff>(cd_offset));

    for (int i = 0; i < total_entries; i++) {
        uint32_t cd_sig;
        file.read(reinterpret_cast<char*>(&cd_sig), 4);
        if (cd_sig != ZIP_CENTRAL_SIG) break;

        file.seekg(6, std::ios::cur); // skip version, flags
        uint16_t compression_method;
        file.read(reinterpret_cast<char*>(&compression_method), 2);
        file.seekg(8, std::ios::cur); // skip time, date, crc32

        uint32_t comp_size32, uncomp_size32;
        file.read(reinterpret_cast<char*>(&comp_size32), 4);
        file.read(reinterpret_cast<char*>(&uncomp_size32), 4);

        uint16_t name_len, extra_len, comment_len;
        file.read(reinterpret_cast<char*>(&name_len), 2);
        file.read(reinterpret_cast<char*>(&extra_len), 2);
        file.read(reinterpret_cast<char*>(&comment_len), 2);

        file.seekg(8, std::ios::cur); // skip disk#, internal/external attrs

        uint32_t local_offset32;
        file.read(reinterpret_cast<char*>(&local_offset32), 4);

        std::string filename(name_len, '\0');
        file.read(filename.data(), name_len);
        file.seekg(extra_len + comment_len, std::ios::cur);

        ZipEntry entry;
        entry.filename = filename;
        entry.compressed_size = comp_size32;
        entry.uncompressed_size = uncomp_size32;
        entry.compression_method = compression_method;
        entry.is_tensor = is_tensor_path(filename);
        entry.is_metadata = (filename.find(".pkl") != std::string::npos ||
                             filename.find(".json") != std::string::npos);

        // Calculate data offset from local file header
        entry.offset = local_offset32 + 30 + name_len; // simplified
        entries.push_back(entry);
    }

    return !entries.empty();
}

bool ZipAwareAnalyzer::extract_entry(const std::string& zip_path,
                                      const ZipEntry& entry,
                                      std::vector<uint8_t>& out_data) {
    std::ifstream file(zip_path, std::ios::binary);
    if (!file.is_open()) return false;

    // Read local file header to get accurate data offset
    file.seekg(static_cast<std::streamoff>(entry.offset - 30 - entry.filename.size()));
    uint32_t local_sig;
    file.read(reinterpret_cast<char*>(&local_sig), 4);
    if (local_sig != ZIP_LOCAL_SIG) return false;

    file.seekg(22, std::ios::cur); // skip to name_len
    uint16_t name_len, extra_len;
    file.read(reinterpret_cast<char*>(&name_len), 2);
    file.read(reinterpret_cast<char*>(&extra_len), 2);
    file.seekg(name_len + extra_len, std::ios::cur);

    if (entry.compression_method == 0) {
        // Stored — read raw
        out_data.resize(static_cast<size_t>(entry.uncompressed_size));
        file.read(reinterpret_cast<char*>(out_data.data()), out_data.size());
    } else {
        // Deflated — would need zlib; for now return raw compressed
        out_data.resize(static_cast<size_t>(entry.compressed_size));
        file.read(reinterpret_cast<char*>(out_data.data()), out_data.size());
    }

    return true;
}

// ============================================================================
// SuffixTreeMixer Implementation
// ============================================================================

SuffixTreeMixer::SuffixTreeMixer(int max_order)
    : m_max_order(std::min(max_order, MAX_PPM_ORDER)) {}

uint64_t SuffixTreeMixer::context_hash(const uint8_t* data, int len, int order) {
#if defined(__SSE4_2__) || defined(_MSC_VER)
    uint64_t hash = 0xFFFFFFFFULL;
    for (int i = len - 1; i >= 0; i--) {
        hash = _mm_crc32_u8(static_cast<uint32_t>(hash), data[i]);
    }
    hash = _mm_crc32_u64(hash, static_cast<uint64_t>(order));
    return hash;
#else
    uint64_t hash = 0xcbf29ce484222325ULL; // FNV offset basis
    for (int i = len - 1; i >= 0; i--) {
        hash ^= data[i];
        hash *= 0x100000001b3ULL;
    }
    hash ^= static_cast<uint64_t>(order);
    hash *= 0x100000001b3ULL;
    return hash;
#endif
}

int SuffixTreeMixer::predict(const uint8_t* context, int context_len,
                              float* probs_out) {
    // Patent Claim 6: Multi-order prediction using incremental right-to-left hashing
    int matched_order = 0;
    auto matched_it = m_context_table.end();
    int max_to_check = std::min(context_len, m_max_order);

#if defined(__SSE4_2__) || defined(_MSC_VER)
    uint64_t running = 0xFFFFFFFFULL;
#else
    uint64_t running = 0xcbf29ce484222325ULL;
#endif

    for (int order = 1; order <= max_to_check; order++) {
        uint8_t byte = context[context_len - order];
#if defined(__SSE4_2__) || defined(_MSC_VER)
        running = _mm_crc32_u8(static_cast<uint32_t>(running), byte);
        uint64_t hash = _mm_crc32_u64(running, static_cast<uint64_t>(order));
#else
        running ^= byte;
        running *= 0x100000001b3ULL;
        uint64_t hash = running ^ static_cast<uint64_t>(order);
        hash *= 0x100000001b3ULL;
#endif

        auto it = m_context_table.find(hash);
        if (it != m_context_table.end()) {
            matched_order = order;
            matched_it = it;
        } else {
            // If order K is not in the map, order K+1 cannot be in the map. Break early!
            break;
        }
    }

    if (matched_order > 0) {
        const auto& entry = matched_it->second;
        uint64_t total = 0;
        if (entry.full_counts) {
            for (int i = 0; i < 256; i++) total += entry.full_counts[i];
            if (total > 0) {
                float inv_total = 1.0f / static_cast<float>(total);
                for (int i = 0; i < 256; i++) {
                    probs_out[i] = static_cast<float>(entry.full_counts[i]) * inv_total;
                }
            } else {
                matched_order = 0;
            }
        } else {
            for (int i = 0; i < entry.num_symbols; i++) total += entry.counts[i];
            if (total > 0) {
                std::memset(probs_out, 0, 256 * sizeof(float));
                float inv_total = 1.0f / static_cast<float>(total);
                for (int i = 0; i < entry.num_symbols; i++) {
                    probs_out[entry.symbols[i]] = static_cast<float>(entry.counts[i]) * inv_total;
                }
            } else {
                matched_order = 0;
            }
        }
    }

    if (matched_order == 0) {
        // Uniform fallback
        for (int i = 0; i < 256; i++) probs_out[i] = 1.0f / 256.0f;
    }

    return matched_order;
}


void SuffixTreeMixer::update(const uint8_t* context, int context_len,
                              uint8_t actual_byte) {
    // Patent Claim 7: Update counts across all applicable orders using incremental hashing
    int max_to_update = std::min(context_len, m_max_order);
#if defined(__SSE4_2__) || defined(_MSC_VER)
    uint64_t running = 0xFFFFFFFFULL;
#else
    uint64_t running = 0xcbf29ce484222325ULL;
#endif
    for (int order = 1; order <= max_to_update; order++) {
        uint8_t byte = context[context_len - order];
#if defined(__SSE4_2__) || defined(_MSC_VER)
        running = _mm_crc32_u8(static_cast<uint32_t>(running), byte);
        uint64_t hash = _mm_crc32_u64(running, static_cast<uint64_t>(order));
#else
        running ^= byte;
        running *= 0x100000001b3ULL;
        uint64_t hash = running ^ static_cast<uint64_t>(order);
        hash *= 0x100000001b3ULL;
#endif

        m_context_table[hash].add_symbol(actual_byte);
    }
}

void SuffixTreeMixer::ensemble(const float* neural_probs, const float* ppm_probs,
                                int matched_order, int max_order,
                                float* blended_out) {
    // Patent Claim 8: Confidence-weighted ensemble mixing
    // confidence = min(0.9999, 0.50 + (matched_order / max_order) * 0.50)
    float confidence = 0.0f;
    if (matched_order > 0) {
        confidence = std::min(0.9999f,
            0.50f + (static_cast<float>(matched_order) /
                     static_cast<float>(max_order)) * 0.50f);
    }

    float sum = 0.0f;
    for (int i = 0; i < 256; i++) {
        if (matched_order > 0) {
            blended_out[i] = confidence * ppm_probs[i] +
                             (1.0f - confidence) * neural_probs[i];
        } else {
            blended_out[i] = neural_probs[i];
        }
        blended_out[i] = std::max(blended_out[i], 1e-7f);
        sum += blended_out[i];
    }
    // Normalize
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < 256; i++) blended_out[i] *= inv_sum;
}

void SuffixTreeMixer::reset() {
    m_context_table.clear();
}

// ============================================================================
// HebbianAdapter Implementation
// ============================================================================

HebbianAdapter::HebbianAdapter(float learning_rate)
    : m_learning_rate(learning_rate) {}

void HebbianAdapter::adapt(float* probs, const uint8_t* context, int order) {
    // Patent Claim 9: Additive logit adaptation
    if (order <= 0) return;

    uint64_t hash = SuffixTreeMixer::context_hash(context, order, order);
    auto it = m_adaptation_table.find(hash);
    if (it == m_adaptation_table.end()) return;

    const auto& corrections = it->second;
    float sum = 0.0f;
    for (int i = 0; i < 256; i++) {
        probs[i] = std::max(probs[i] + corrections[i], PROB_EPSILON);
        sum += probs[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < 256; i++) probs[i] *= inv_sum;
}

void HebbianAdapter::update(const uint8_t* context, int order,
                             uint8_t actual, const float* adapted_probs,
                             float lr) {
    // Patent Claim 9: Hebbian learning rule
    // error[i] = target[i] - adapted[i]
    // table[ctx][i] += lr * error[i]
    if (order <= 0) return;
    if (lr <= 0.0f) lr = m_learning_rate;

    uint64_t hash = SuffixTreeMixer::context_hash(context, order, order);
    auto& corrections = m_adaptation_table[hash];

    for (int i = 0; i < 256; i++) {
        float target = (i == actual) ? 1.0f : 0.0f;
        float error = target - adapted_probs[i];
        corrections[i] += lr * error;
    }
}

void HebbianAdapter::reset() {
    m_adaptation_table.clear();
}

// ============================================================================
// LatticeEngine Implementation
// ============================================================================

LatticeEngine::LatticeEngine() : m_progress_cb(nullptr) {}

void LatticeEngine::set_progress_callback(
    std::function<void(uint64_t, uint64_t, const std::string&)> callback) {
    m_progress_cb = std::move(callback);
}

void LatticeEngine::write_varint(std::ostream& out, uint64_t value) {
    while (value >= 0x80) {
        out.put(static_cast<char>((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.put(static_cast<char>(value));
}

bool LatticeEngine::read_varint(std::istream& in, uint64_t& value) {
    value = 0;
    int shift = 0;
    while (true) {
        int byte = in.get();
        if (byte == EOF) return false;
        value |= (static_cast<uint64_t>(byte & 0x7F)) << shift;
        if (!(byte & 0x80)) break;
        shift += 7;
        if (shift >= 64) return false;
    }
    return true;
}

uint32_t LatticeEngine::compute_crc32(const uint8_t* data, size_t len) {
    // Hardware CRC32c via SSE4.2 — ~100x faster than bit-by-bit software loop
    uint64_t crc = 0xFFFFFFFFULL;
    size_t i = 0;
#if defined(__SSE4_2__) || defined(_MSC_VER)
    // Process 8 bytes per cycle with hardware CRC32 instruction
    for (; i + 8 <= len; i += 8) {
        uint64_t word;
        std::memcpy(&word, data + i, 8);
        crc = _mm_crc32_u64(crc, word);
    }
    // Handle remaining bytes
    for (; i < len; i++) {
        crc = _mm_crc32_u8((uint32_t)crc, data[i]);
    }
#else
    // Scalar fallback with table-based CRC32
    static const uint32_t crc_table[256] = {
        0x00000000,0x77073096,0xEE0E612C,0x990951BA,0x076DC419,0x706AF48F,0xE963A535,0x9E6495A3,
        0x0EDB8832,0x79DCB8A4,0xE0D5E91B,0x97D2D988,0x09B64C2B,0x7EB17CBF,0xE7B82D09,0x90BF1DDB,
        0x1DB71064,0x6AB020F2,0xF3B97148,0x84BE41DE,0x1ADAD47D,0x6DDDE4EB,0xF4D4B551,0x83D385C7,
        0x136C9856,0x646BA8C0,0xFD62F97A,0x8A65C9EC,0x14015C4F,0x63066CD9,0xFA0F3D63,0x8D080DF5,
        0x3B6E20C8,0x4C69105E,0xD56041E4,0xA2677172,0x3C03E4D1,0x4B04D447,0xD20D85FD,0xA50AB56B,
        0x35B5A8FA,0x42B2986C,0xDBBBC9D6,0xACBCF940,0x32D86CE3,0x45DF5C75,0xDCD60DCF,0xABD13D59,
        0x26D930AC,0x51DE003A,0xC8D75180,0xBFD06116,0x21B4F927,0x56B3C9B1,0xCFBA9C0B,0xB8BDA50F,
        0x2802B89E,0x5F058808,0xC60CD9B2,0xB10BE924,0x2F6F7C87,0x58684C11,0xC1611DAB,0xB6662D3D,
        0x76DC4190,0x01DB7106,0x98D220BC,0xEFD5102A,0x71B18589,0x06B6B51F,0x9FBFE4A5,0xE8B8D433,
        0x7807C9A2,0x0F00F934,0x9609A88E,0xE10E9818,0x7F6AD9BB,0x086D3D2D,0x91646C97,0xE6635C01,
        0x6B6B51F4,0x1C6C6162,0x856530D8,0xF262004E,0x6C0695ED,0x1B01A57B,0x8208F4C1,0xF50FC457,
        0x65B0D9C6,0x12B7E950,0x8BBEB8EA,0xFCB9887C,0x62DD1DDF,0x15DA2D49,0x8CD37CF3,0xFBD44C65,
        0x4DB26158,0x3AB551CE,0xA3BC0074,0xD4BB30E2,0x4ADFA541,0x3DD895D7,0xA4D1C46D,0xD3D6F4FB,
        0x4369E96A,0x346ED9FC,0xAD678846,0xDA60B8D0,0x44042D73,0x33031DE5,0xAA0A4C5F,0xDD0D7CC9,
        0x5005713C,0x270241AA,0xBE0B1010,0xC90C2086,0x5768B525,0x206F85B3,0xB966D409,0xCE61E49F,
        0x5EDEF90E,0x29D9C998,0xB0D09822,0xC7D7A8B4,0x59B33D17,0x2EB40D81,0xB7BD5C3B,0xC0BA6CAD,
        0xEDB88320,0x9ABFB3B6,0x03B6E20C,0x74B1D29A,0xEAD54739,0x9DD277AF,0x04DB2615,0x73DC1683,
        0xE3630B12,0x94643B84,0x0D6D6A3E,0x7A6A5AA8,0xE40ECF0B,0x9309FF9D,0x0A00AE27,0x7D079EB1,
        0xF00F9344,0x8708A3D2,0x1E01F268,0x6906C2FE,0xF762575D,0x806567CB,0x196C3671,0x6E6B06E7,
        0xFED41B76,0x89D32BE0,0x10DA7A5A,0x67DD4ACC,0xF9B9DF6F,0x8EBEEFF9,0x17B7BE43,0x60B08ED5,
        0xD6D6A3E8,0xA1D1937E,0x38D8C2C4,0x4FDFF252,0xD1BB67F1,0xA6BC5767,0x3FB506DD,0x48B2364B,
        0xD80D2BDA,0xAF0A1B4C,0x36034AF6,0x41047A60,0xDF60EFC3,0xA8670955,0x316658EF,0x46616879,
        0xB40BBE37,0xC30C8EA1,0x5A05DF1B,0x2D02EF8D,0x0000E100,0xC0AC29B7,0xC97C50DD,0x91DA11EA,
        0x0306194D,0x56D96022,0xF3CC7337,0xDB05381E,0x19DB2B12,0x0E99F597,0xF79DAB33,0x1E77D09E,
        0x7E54E538,0x43D1B97D,0x0B3BEEC4,0xF538A6B3,0x0A15B86B,0x01DA26F3,0x6E60E9D3,0x0D3B76B0,
        0x28CFAE7D,0x28BFBBF9,0x1D4C6BCB,0x0BEFF8A3,0x17B76AC6,0x1AED2EDF,0x74E85A08,0x7ECCA5DA,
        0x4ED6E6B8,0xB5E26C2C,0x68E16EF8,0x3E4561C0,0x7C213B1D,0x2E26AC7A,0x94DA8B34,0xD2D07E43,
        0x9D5E9C3D,0x0F9F2C97,0x21D1A8A7,0x4F91D6F3,0x23C3B5E7,0x82A93ED1,0xC60E6C19,0xF23DD40A,
        0xB6ACB74B,0x97F2B5E1,0x5DAEAE2C,0x6D85FF83,0x7A2EA9E4,0xD8ED8527,0xD6CFD53B,0x44704CA3,
        0x9B99D94B,0x3E0B0C8E,0x82EECB28,0xE3A08A7B,0x7BA12F23,0xA0F16EF5,0xC3DA7AEF,0x23B9F5B8,
        0x3A7D2C5B,0x5F4EF0D9,0x2E7A4EEA,0xD47D4A05,0x6D5BEC96,0xC63B28C3,0xC0BC7CE3,0x5E93D4A0,
        0x9B5A72B7,0xD0A28993,0x4D07EF60,0x59B61E0F,0xAFEBBFBA,0xFECA23C3,0x37C5C4D5,0x06FBF4CA
    };
    uint32_t crc32 = 0xFFFFFFFF;
    for (; i < len; i++) crc32 = (crc32 >> 8) ^ crc_table[(crc32 ^ data[i]) & 0xFF];
    return crc32 ^ 0xFFFFFFFF;
#endif
    return (uint32_t)(crc ^ 0xFFFFFFFFULL);
}

int LatticeEngine::detect_element_size(const std::string& filename,
                                       const std::vector<uint8_t>& data) {
    auto res = choose_file_mode(filename, filename, false);
    return res.second;
}

void LatticeEngine::enumerate_files(const std::string& dir_path,
    std::vector<std::pair<std::string, std::string>>& files) {
    std::cout << "[Scanner] Scanning input directory recursively: " << dir_path << std::endl;
    for (auto it = fs::recursive_directory_iterator(dir_path, fs::directory_options::skip_permission_denied);
         it != fs::recursive_directory_iterator(); ++it) {
        try {
            if (it->is_regular_file()) {
                std::string abs = it->path().string();
                std::string rel = fs::relative(it->path(), dir_path).string();
                files.emplace_back(abs, rel);
            }
        } catch (const std::exception& e) {
            std::cerr << "[Scanner Warning] Skipping inaccessible path: " << e.what() << std::endl;
        }
    }
    std::cout << "[Scanner] Scanning completed. Found " << files.size() << " files." << std::endl;
}

bool LatticeEngine::compress_tensor(const std::vector<uint8_t>& data,
                                    int element_size, int vl_mode,
                                    std::vector<uint8_t>& out_compressed) {
    auto [shuffled, pad_len] = mask_and_shuffle(data, "", element_size, vl_mode);
    return compress_zstd(shuffled, out_compressed, 1);
}

bool LatticeEngine::compress_general(const std::vector<uint8_t>& data,
                                     int zstd_level,
                                     std::vector<uint8_t>& out_compressed) {
    return compress_zstd(data, out_compressed, zstd_level);
}

bool LatticeEngine::decompress_tensor(const std::vector<uint8_t>& compressed, int element_size,
                                      uint64_t original_size, std::vector<uint8_t>& out_data) {
    std::vector<uint8_t> decompressed;
    if (!decompress_zstd(compressed, decompressed, original_size)) return false;
    int pad_len = (element_size - (original_size % element_size)) % element_size;
    out_data = unshuffle_bytes(decompressed, element_size, pad_len);
    return true;
}

bool LatticeEngine::decompress_general(const std::vector<uint8_t>& compressed,
                                       uint64_t original_size, std::vector<uint8_t>& out_data) {
    return decompress_zstd(compressed, out_data, original_size);
}

bool LatticeEngine::tokenize_words(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    static const std::unordered_map<std::string_view, int> static_map = []() {
        std::unordered_map<std::string_view, int> m;
        m.reserve(STATIC_VOCAB_SIZE * 2);
        for (int i = 0; i < STATIC_VOCAB_SIZE; ++i) {
            m.emplace(std::string_view(STATIC_VOCAB_WORDS[i]), i);
        }
        return m;
    }();

    output.clear();
    output.reserve(input.size());

    const uint8_t* data = input.data();
    size_t i = 0;
    size_t n = input.size();
    char low_buf[64];

    while (i < n) {
        uint8_t c = data[i];
        bool is_alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');

        if (is_alpha) {
            size_t start = i;
            bool all_upper = true;
            bool all_lower = true;
            bool rest_lower = true;
            bool first_upper = (c >= 'A' && c <= 'Z');

            while (i < n) {
                uint8_t curr = data[i];
                if (curr >= 'a' && curr <= 'z') {
                    all_upper = false;
                    if (i - start < 64) low_buf[i - start] = static_cast<char>(curr);
                    i++;
                } else if (curr >= 'A' && curr <= 'Z') {
                    all_lower = false;
                    if (i > start) rest_lower = false;
                    if (i - start < 64) low_buf[i - start] = static_cast<char>(curr - 'A' + 'a');
                    i++;
                } else {
                    break;
                }
            }

            size_t wlen = i - start;
            if (wlen < 64) {
                auto it = static_map.find(std::string_view(low_buf, wlen));
                if (it != static_map.end()) {
                    int case_type = -1;
                    if (all_lower) {
                        case_type = 0;
                    } else if (all_upper) {
                        case_type = 1;
                    } else if (first_upper && rest_lower) {
                        case_type = 2;
                    }
                    if (case_type != -1) {
                        int token_id = it->second | (case_type << 13);
                        output.push_back(static_cast<uint8_t>(0x80 | (token_id >> 8)));
                        output.push_back(static_cast<uint8_t>(token_id & 0xFF));
                        continue;
                    }
                }
            }
            output.insert(output.end(), data + start, data + i);
        } else {
            if (c >= 128) {
                output.push_back(0xFF);
            }
            output.push_back(c);
            i++;
        }
    }
    return true;
}

bool LatticeEngine::detokenize_words(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    output.clear();
    output.reserve(input.size());

    size_t i = 0;
    size_t n = input.size();

    while (i < n) {
        uint8_t b = input[i];
        if (b == 0xFF) {
            if (i + 1 < n) {
                output.push_back(input[i + 1]);
                i += 2;
            } else {
                output.push_back(b);
                i++;
            }
        } else if (b >= 128 && b < 255) {
            if (i + 1 >= n) {
                output.push_back(b);
                i++;
                continue;
            }
            uint8_t next_byte = input[i + 1];
            i += 2;

            uint16_t token_id = ((b & 0x7F) << 8) | next_byte;
            int vocab_index = token_id & 0x1FFF;
            int case_type = (token_id >> 13) & 0x03;

            if (vocab_index >= STATIC_VOCAB_SIZE) {
                output.push_back(b);
                output.push_back(next_byte);
                continue;
            }

            std::string word = STATIC_VOCAB_WORDS[vocab_index];

            if (case_type == 1) {
                for (char& ch : word) {
                    if (ch >= 'a' && ch <= 'z') ch = ch - 'a' + 'A';
                }
            } else if (case_type == 2) {
                if (!word.empty() && word[0] >= 'a' && word[0] <= 'z') {
                    word[0] = word[0] - 'a' + 'A';
                }
            }

            output.insert(output.end(), word.begin(), word.end());
        } else {
            output.push_back(b);
            i++;
        }
    }
    return true;
}

bool LatticeEngine::compress_word_token(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    std::vector<uint8_t> tokenized;
    if (!tokenize_words(input, tokenized)) {
        return false;
    }
    static const std::vector<uint8_t> static_dict_vector(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
    return compress_zstd(tokenized, output, 12, static_dict_vector);
}

bool LatticeEngine::decompress_word_token(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, size_t original_size) {
    static const std::vector<uint8_t> static_dict_vector(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
    std::vector<uint8_t> tokenized;
    if (!decompress_zstd_unknown_size(input, tokenized, static_dict_vector)) {
        return false;
    }
    return detokenize_words(tokenized, output);
}

namespace {

void sais_compute(const int* s, int* sa, int n, int K) {
    std::vector<uint8_t> t(n, 0);
    t[n - 1] = 1;
    for (int i = n - 2; i >= 0; --i) {
        t[i] = (s[i] < s[i + 1] || (s[i] == s[i + 1] && t[i + 1])) ? 1 : 0;
    }

    auto is_lms = [&](int i) -> bool {
        return i > 0 && t[i] && !t[i - 1];
    };

    std::vector<int> bkt(K, 0);
    auto get_buckets = [&](bool end) {
        std::fill_n(bkt.data(), K, 0);
        for (int i = 0; i < n; ++i) bkt[s[i]]++;
        int sum = 0;
        for (int i = 0; i < K; ++i) {
            sum += bkt[i];
            bkt[i] = end ? sum : (sum - bkt[i]);
        }
    };

    auto induce_sa = [&]() {
        get_buckets(false);
        for (int i = 0; i < n; ++i) {
            int j = sa[i] - 1;
            if (j >= 0 && !t[j]) sa[bkt[s[j]]++] = j;
        }
        get_buckets(true);
        for (int i = n - 1; i >= 0; --i) {
            int j = sa[i] - 1;
            if (j >= 0 && t[j]) sa[--bkt[s[j]]] = j;
        }
    };

    std::fill_n(sa, n, -1);
    get_buckets(true);
    for (int i = 1; i < n; ++i) {
        if (is_lms(i)) sa[--bkt[s[i]]] = i;
    }
    induce_sa();

    int n1 = 0;
    for (int i = 0; i < n; ++i) {
        if (is_lms(sa[i])) sa[n1++] = sa[i];
    }

    std::fill(sa + n1, sa + n, -1);
    int name = 0, prev = -1;
    for (int i = 0; i < n1; ++i) {
        int pos = sa[i];
        bool diff = false;
        for (int d = 0; d < n; ++d) {
            if (prev == -1 || s[pos + d] != s[prev + d] || t[pos + d] != t[prev + d]) {
                diff = true;
                break;
            } else if (d > 0 && (is_lms(pos + d) || is_lms(prev + d))) {
                break;
            }
        }
        if (diff) {
            name++;
            prev = pos;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    std::vector<int> s1(n1), sa1(n1);
    int j = 0;
    for (int i = n1; i < n; ++i) {
        if (sa[i] >= 0) s1[j++] = sa[i];
    }

    if (name < n1) {
        sais_compute(s1.data(), sa1.data(), n1, name);
    } else {
        for (int i = 0; i < n1; ++i) sa1[s1[i]] = i;
    }

    j = 0;
    for (int i = 1; i < n; ++i) {
        if (is_lms(i)) s1[j++] = i;
    }
    for (int i = 0; i < n1; ++i) {
        sa[i] = s1[sa1[i]];
    }

    std::fill(sa + n1, sa + n, -1);
    get_buckets(true);
    for (int i = n1 - 1; i >= 0; --i) {
        int pos = sa[i];
        sa[i] = -1;
        sa[--bkt[s[pos]]] = pos;
    }
    induce_sa();
}

} // namespace

bool LatticeEngine::bwt_encode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, int& primary_idx) {
    if (input.size() > 2600000) {
        return false; // Linear-time SA-IS BWT guard: limit to 2.6MB block
    }
    int n = static_cast<int>(input.size());
    if (n == 0) {
        output.clear();
        primary_idx = 0;
        return true;
    }
    if (n == 1) {
        output = input;
        primary_idx = 0;
        return true;
    }

    // Reduce cyclic BWT of S[0..n-1] to linear-time SA-IS on T = S + S + '$'
    const int m = 2 * n + 1;
    std::vector<int> T(m);
    for (int i = 0; i < n; ++i) {
        int val = static_cast<int>(input[i]) + 1;
        T[i] = val;
        T[i + n] = val;
    }
    T[2 * n] = 0;

    std::vector<int> sa(m);
    sais_compute(T.data(), sa.data(), m, 257);

    output.resize(n);
    primary_idx = 0;
    int out_idx = 0;
    for (int i = 0; i < m; ++i) {
        int idx = sa[i];
        if (idx < n) {
            output[out_idx] = input[(idx == 0) ? (n - 1) : (idx - 1)];
            if (idx == 0) {
                primary_idx = out_idx;
            }
            out_idx++;
        }
    }
    return true;
}

bool LatticeEngine::bwt_decode(const std::vector<uint8_t>& bwt_data, std::vector<uint8_t>& output, int primary_idx) {
    int n = bwt_data.size();
    if (n == 0) {
        output.clear();
        return true;
    }
    
    std::vector<int> counts(256, 0);
    for (int i = 0; i < n; ++i) {
        counts[bwt_data[i]]++;
    }
    
    std::vector<int> offsets(256, 0);
    int sum = 0;
    for (int i = 0; i < 256; ++i) {
        offsets[i] = sum;
        sum += counts[i];
    }
    
    std::vector<int> lf(n);
    for (int i = 0; i < n; ++i) {
        uint8_t b = bwt_data[i];
        lf[i] = offsets[b];
        offsets[b]++;
    }
    
    output.resize(n);
    int curr = primary_idx;
    for (int i = n - 1; i >= 0; --i) {
        if (curr < 0 || curr >= n) return false;
        output[i] = bwt_data[curr];
        curr = lf[curr];
    }
    return true;
}

bool LatticeEngine::mtf_encode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    uint8_t symbols[256];
    for (int i = 0; i < 256; ++i) symbols[i] = static_cast<uint8_t>(i);

    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        uint8_t b = input[i];
        int idx = 0;
        while (idx < 256 && symbols[idx] != b) idx++;
        if (idx == 256) return false;
        output[i] = static_cast<uint8_t>(idx);
        if (idx > 0) {
            std::memmove(&symbols[1], &symbols[0], static_cast<size_t>(idx));
            symbols[0] = b;
        }
    }
    return true;
}

bool LatticeEngine::mtf_decode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    uint8_t symbols[256];
    for (int i = 0; i < 256; ++i) symbols[i] = static_cast<uint8_t>(i);

    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        uint8_t idx = input[i];
        uint8_t b = symbols[idx];
        output[i] = b;
        if (idx > 0) {
            std::memmove(&symbols[1], &symbols[0], idx);
            symbols[0] = b;
        }
    }
    return true;
}

bool LatticeEngine::rle_encode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    output.clear();
    output.reserve(input.size());
    size_t i = 0;
    size_t n = input.size();
    while (i < n) {
        if (input[i] == 0) {
            uint8_t count = 0;
            while (i < n && input[i] == 0 && count < 255) {
                count++;
                i++;
            }
            output.push_back(0);
            output.push_back(count);
        } else {
            output.push_back(input[i]);
            i++;
        }
    }
    return true;
}

bool LatticeEngine::rle_decode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    output.clear();
    output.reserve(input.size() * 2);
    size_t i = 0;
    size_t n = input.size();
    while (i < n) {
        if (input[i] == 0) {
            if (i + 1 < n) {
                uint8_t count = input[i+1];
                output.insert(output.end(), count, 0);
                i += 2;
            } else {
                output.push_back(0);
                i++;
            }
        } else {
            output.push_back(input[i]);
            i++;
        }
    }
    return true;
}

bool LatticeEngine::tokenize_code(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    // Check ASCII
    for (uint8_t b : input) {
        if (b > 127) {
            return false;
        }
    }

    // Split lines by '\n'
    std::vector<std::vector<uint8_t>> lines;
    size_t start = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '\n') {
            lines.push_back(std::vector<uint8_t>(input.begin() + start, input.begin() + i));
            start = i + 1;
        }
    }
    lines.push_back(std::vector<uint8_t>(input.begin() + start, input.end()));

    std::vector<std::vector<uint8_t>> processed_lines;
    for (const auto& line : lines) {
        size_t indent_len = 0;
        while (indent_len < line.size() && line[indent_len] == ' ') {
            indent_len++;
        }
        if (indent_len > 0 && indent_len < line.size() && line[0] != '\t') {
            int depth = indent_len / 4;
            int remainder = indent_len % 4;
            if (depth >= 1 && depth <= 31 && remainder == 0) {
                std::vector<uint8_t> processed;
                processed.push_back(0x80 + depth);
                processed.insert(processed.end(), line.begin() + indent_len, line.end());
                processed_lines.push_back(processed);
            } else {
                processed_lines.push_back(line);
            }
        } else {
            processed_lines.push_back(line);
        }
    }

    // Join with '\n'
    std::vector<uint8_t> temp;
    for (size_t i = 0; i < processed_lines.size(); ++i) {
        if (i > 0) temp.push_back('\n');
        temp.insert(temp.end(), processed_lines[i].begin(), processed_lines[i].end());
    }

    // Replace static keywords
    for (size_t idx = 0; idx < STATIC_KEYWORDS.size(); ++idx) {
        uint8_t token_byte = 0xA0 + idx;
        temp = replace_bytes(temp, STATIC_KEYWORDS[idx], {token_byte});
    }

    // Dynamic BPE scanning
    std::vector<std::string> found;
    std::string current_word;
    for (size_t i = 0; i < temp.size(); ++i) {
        uint8_t c = temp[i];
        if (c >= 0x80) {
            if (!current_word.empty()) {
                found.push_back(current_word);
                current_word.clear();
            }
            continue;
        }
        char ch = static_cast<char>(c);
        bool is_word_char = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || (ch == '_');
        if (is_word_char) {
            if (current_word.empty()) {
                if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch == '_')) {
                    current_word.push_back(ch);
                }
            } else {
                current_word.push_back(ch);
            }
        } else {
            if (!current_word.empty()) {
                found.push_back(current_word);
                current_word.clear();
            }
        }
    }
    if (!current_word.empty()) {
        found.push_back(current_word);
    }

    struct WordFreq {
        std::string word;
        int count;
        size_t first_appearance;
    };

    std::unordered_map<std::string, size_t> first_app;
    std::unordered_map<std::string, int> counts;
    for (size_t idx = 0; idx < found.size(); ++idx) {
        const auto& w = found[idx];
        if (counts.count(w) == 0) {
            first_app[w] = idx;
        }
        counts[w]++;
    }

    std::vector<WordFreq> freq_list;
    for (const auto& [w, count] : counts) {
        freq_list.push_back({w, count, first_app[w]});
    }

    std::sort(freq_list.begin(), freq_list.end(), [](const WordFreq& a, const WordFreq& b) {
        if (a.count != b.count) {
            return a.count > b.count;
        }
        return a.first_appearance < b.first_appearance;
    });

    std::vector<std::string> candidates;
    for (size_t i = 0; i < freq_list.size() && candidates.size() < 100; ++i) {
        const auto& item = freq_list[i];
        if (item.word.size() >= 4 && item.count >= 3) {
            bool is_static = false;
            std::vector<uint8_t> w_bytes(item.word.begin(), item.word.end());
            for (const auto& kw : STATIC_KEYWORDS) {
                if (w_bytes == kw) {
                    is_static = true;
                    break;
                }
            }
            if (!is_static) {
                candidates.push_back(item.word);
            }
        }
    }

    if (candidates.size() > 16) {
        candidates.resize(16);
    }

    std::vector<std::pair<uint8_t, std::vector<uint8_t>>> mapping;
    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        uint8_t token_byte = 0xD0 + idx;
        std::vector<uint8_t> word_bytes(candidates[idx].begin(), candidates[idx].end());
        temp = replace_bytes(temp, word_bytes, {token_byte});
        mapping.push_back({token_byte, word_bytes});
    }

    output.clear();
    output.push_back(static_cast<uint8_t>(mapping.size()));
    for (const auto& [token, word_bytes] : mapping) {
        output.push_back(token);
        output.push_back(static_cast<uint8_t>(word_bytes.size()));
        output.insert(output.end(), word_bytes.begin(), word_bytes.end());
    }
    output.insert(output.end(), temp.begin(), temp.end());
    return true;
}

bool LatticeEngine::detokenize_code(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    if (input.empty()) {
        output.clear();
        return true;
    }
    uint8_t dict_size = input[0];
    size_t ptr = 1;
    std::vector<std::pair<uint8_t, std::vector<uint8_t>>> mapping;
    for (int i = 0; i < dict_size; ++i) {
        if (ptr + 2 > input.size()) return false;
        uint8_t token_byte = input[ptr];
        uint8_t word_len = input[ptr+1];
        if (ptr + 2 + word_len > input.size()) return false;
        std::vector<uint8_t> word_bytes(input.begin() + ptr + 2, input.begin() + ptr + 2 + word_len);
        mapping.push_back({token_byte, word_bytes});
        ptr += 2 + word_len;
    }

    std::vector<uint8_t> body(input.begin() + ptr, input.end());

    // 1. Restore dynamic mapping
    for (const auto& [token, word_bytes] : mapping) {
        body = replace_bytes(body, {token}, word_bytes);
    }

    // 2. Restore static mapping
    for (size_t idx = 0; idx < STATIC_KEYWORDS.size(); ++idx) {
        uint8_t token_byte = 0xA0 + idx;
        body = replace_bytes(body, {token_byte}, STATIC_KEYWORDS[idx]);
    }

    // 3. Indent-depth decoding
    std::vector<std::vector<uint8_t>> lines;
    size_t start = 0;
    for (size_t i = 0; i < body.size(); ++i) {
        if (body[i] == '\n') {
            lines.push_back(std::vector<uint8_t>(body.begin() + start, body.begin() + i));
            start = i + 1;
        }
    }
    lines.push_back(std::vector<uint8_t>(body.begin() + start, body.end()));

    std::vector<std::vector<uint8_t>> restored_lines;
    for (const auto& line : lines) {
        if (!line.empty() && line[0] >= 0x80 && line[0] <= 0x9F) {
            int depth = line[0] - 0x80;
            std::vector<uint8_t> restored_line;
            restored_line.insert(restored_line.end(), depth * 4, ' ');
            restored_line.insert(restored_line.end(), line.begin() + 1, line.end());
            restored_lines.push_back(restored_line);
        } else {
            restored_lines.push_back(line);
        }
    }

    output.clear();
    for (size_t i = 0; i < restored_lines.size(); ++i) {
        if (i > 0) output.push_back('\n');
        output.insert(output.end(), restored_lines[i].begin(), restored_lines[i].end());
    }
    return true;
}

std::pair<std::vector<uint8_t>, int> LatticeEngine::shuffle_bytes(const std::vector<uint8_t>& data, int element_size, bool apply_delta) {
    size_t n = data.size();
    if (n == 0) return {{}, 0};

    // For 4-byte structured data (3D float meshes, tensors, records >= 1KB), auto-detect optimal
    // stride (4/6/8/12/16) and 1st/2nd-order per-plane delta encoding while keeping legacy header compat
    if (element_size == 4 && n >= 1024) {
        size_t sample_len = std::min<size_t>(n, 16384);
        auto score_plane = [](const uint8_t* p, size_t len) -> size_t {
            size_t sc = 0;
            for (size_t i = 0; i < len; ++i) {
                uint8_t b = p[i];
                if (b == 0) sc += 4;
                else if (b <= 2 || b >= 254) sc += 1;
            }
            return sc;
        };

        auto test_stride_delta = [&](int s, int ord) -> size_t {
            size_t elems = sample_len / s;
            if (elems < 16) return 0;
            size_t sc = 0;
            for (int col = 0; col < s; ++col) {
                uint8_t p1 = 0, p2 = 0;
                for (size_t e = 0; e < elems; ++e) {
                    uint8_t v = data[e * s + col];
                    uint8_t pred = (ord == 2) ? static_cast<uint8_t>(2U * p1 - p2) : p1;
                    uint8_t d = static_cast<uint8_t>(v - pred);
                    if (d == 0) sc += 4;
                    else if (d <= 2 || d >= 254) sc += 1;
                    p2 = p1;
                    p1 = v;
                }
            }
            return sc;
        };

        size_t best_sc = score_plane(data.data(), sample_len) + sample_len / 3;
        int best_stride = 4;
        int best_ord = apply_delta ? 1 : 0;
        const int cand_strides[5] = {16, 12, 8, 6, 4};
        for (int s : cand_strides) {
            size_t sc1 = test_stride_delta(s, 1);
            if (sc1 > best_sc) { best_sc = sc1; best_stride = s; best_ord = 1; }
            size_t sc2 = test_stride_delta(s, 2);
            if (sc2 > best_sc) { best_sc = sc2; best_stride = s; best_ord = 2; }
        }

        if (best_ord == 2 || (best_ord == 1 && best_stride != 4)) {
            int custom_pad = static_cast<int>((best_stride - (n % best_stride)) % best_stride);
            size_t total = n + custom_pad;
            size_t num_elems = total / best_stride;
            std::vector<uint8_t> shuffled(total);
            for (int col = 0; col < best_stride; ++col) {
                size_t base = col * num_elems;
                uint8_t p1 = 0, p2 = 0;
                for (size_t e = 0; e < num_elems; ++e) {
                    size_t idx = e * best_stride + col;
                    uint8_t v = (idx < n) ? data[idx] : 0;
                    uint8_t pred = (best_ord == 2) ? static_cast<uint8_t>(2U * p1 - p2) : p1;
                    shuffled[base + e] = static_cast<uint8_t>(v - pred);
                    p2 = p1;
                    p1 = v;
                }
            }
            uint8_t dmode = static_cast<uint8_t>(best_ord == 2 ? 3 : 2);
            std::vector<uint8_t> result;
            result.reserve(4 + total);
            result.push_back(4);
            result.push_back(dmode);
            result.push_back(static_cast<uint8_t>(best_stride));
            result.push_back(static_cast<uint8_t>(custom_pad));
            result.insert(result.end(), shuffled.begin(), shuffled.end());
            return {std::move(result), custom_pad & 0x03};
        }
    }

    int pad_len = (element_size - (n % element_size)) % element_size;
    std::vector<uint8_t> padded_data = data;
    if (pad_len > 0) {
        padded_data.insert(padded_data.end(), pad_len, 0);
    }

    std::vector<uint8_t> shuffled(padded_data.size());
    m_transposer.transpose(padded_data.data(), shuffled.data(), padded_data.size(), element_size);

    bool delta_applied = false;
    if (apply_delta && element_size >= 2 && shuffled.size() >= static_cast<size_t>(element_size * 4)) {
        size_t plane_size = shuffled.size() / element_size;
        for (int col = 0; col < element_size; ++col) {
            uint8_t prev = 0;
            size_t base = col * plane_size;
            for (size_t i = 0; i < plane_size; ++i) {
                uint8_t curr = shuffled[base + i];
                shuffled[base + i] = static_cast<uint8_t>(curr - prev);
                prev = curr;
            }
        }
        delta_applied = true;
    }

    std::vector<uint8_t> prefix;
    if (element_size == 1) prefix = {2, 2};
    else if (element_size == 2) prefix = {2, static_cast<uint8_t>(delta_applied ? 1 : 0)};
    else if (element_size == 3) prefix = {3, static_cast<uint8_t>(delta_applied ? 1 : 0), 0};
    else if (element_size == 4) prefix = {4, static_cast<uint8_t>(delta_applied ? 1 : 0), 0, 0};

    std::vector<uint8_t> result = prefix;
    result.insert(result.end(), shuffled.begin(), shuffled.end());
    return {result, pad_len};
}

std::vector<uint8_t> LatticeEngine::unshuffle_bytes(const std::vector<uint8_t>& data, int element_size, int pad_len) {
    if (data.empty()) return {};

    size_t offset = 0;
    if (element_size == 1 || element_size == 2) offset = 2;
    else if (element_size == 3) offset = 3;
    else if (element_size == 4) offset = 4;

    if (data.size() <= offset) return {};

    // Self-describing custom stride + 1st/2nd-order delta mode
    if (element_size == 4 && (data[1] == 2 || data[1] == 3)) {
        int stride = data[2];
        int custom_pad = data[3];
        if (stride < 2 || stride > 32) return {};
        size_t total = data.size() - 4;
        if (total % stride != 0) return {};
        size_t num_elems = total / stride;
        std::vector<uint8_t> unshuffled(total);
        int ord = (data[1] == 3) ? 2 : 1;
        for (int col = 0; col < stride; ++col) {
            size_t base = 4 + col * num_elems;
            uint8_t p1 = 0, p2 = 0;
            for (size_t e = 0; e < num_elems; ++e) {
                uint8_t pred = (ord == 2) ? static_cast<uint8_t>(2U * p1 - p2) : p1;
                uint8_t v = static_cast<uint8_t>(data[base + e] + pred);
                unshuffled[e * stride + col] = v;
                p2 = p1;
                p1 = v;
            }
        }
        if (custom_pad > 0 && unshuffled.size() >= static_cast<size_t>(custom_pad)) {
            unshuffled.resize(unshuffled.size() - custom_pad);
        }
        return unshuffled;
    }

    std::vector<uint8_t> shuffled(data.begin() + offset, data.end());

    // Undo per-plane delta encoding if flagged (prefix byte[1] == 1)
    if (element_size >= 2 && offset >= 2 && data[1] == 1 && shuffled.size() >= static_cast<size_t>(element_size * 4)) {
        size_t plane_size = shuffled.size() / element_size;
        for (int col = 0; col < element_size; ++col) {
            uint8_t prev = 0;
            size_t base = col * plane_size;
            for (size_t i = 0; i < plane_size; ++i) {
                shuffled[base + i] = static_cast<uint8_t>(shuffled[base + i] + prev);
                prev = shuffled[base + i];
            }
        }
    }

    std::vector<uint8_t> unshuffled(shuffled.size());

    m_transposer.untranspose(shuffled.data(), unshuffled.data(), shuffled.size(), element_size);

    if (pad_len > 0 && unshuffled.size() >= static_cast<size_t>(pad_len)) {
        unshuffled.resize(unshuffled.size() - pad_len);
    }
    return unshuffled;
}

std::pair<int, int> LatticeEngine::choose_file_mode(const std::string& full_path, const std::string& rel_path, int virtually_lossless) {
    std::string ext;
    auto dot = rel_path.rfind('.');
    if (dot != std::string::npos) {
        ext = rel_path.substr(dot);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    if (ext == ".wav") {
        return {4, 2}; // 16-bit audio transposition (elem_size = 2)
    } else if (ext == ".bmp" || ext == ".raw_video" || ext == ".yuv") {
        return {4, 3}; // 24-bit RGB color channel transposition (elem_size = 3)
    } else if (ext == ".pt" || ext == ".pth" || ext == ".onnx" || ext == ".safetensors" ||
               ext == ".ckpt" || ext == ".h5" || ext == ".tflite") {
        return {4, 4}; // float32 weights transposition (elem_size = 4)
    }

    // Pre-compressed formats: already entropy-coded, re-compressing wastes CPU
    // and often inflates output. Store with minimal overhead.
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".gif" ||
        ext == ".webp" || ext == ".avif" || ext == ".heic" ||
        ext == ".mp3" || ext == ".aac" || ext == ".ogg" || ext == ".flac" || ext == ".opus" ||
        ext == ".mp4" || ext == ".mkv" || ext == ".avi" || ext == ".webm" || ext == ".mov" ||
        ext == ".zip" || ext == ".gz" || ext == ".xz" || ext == ".zst" || ext == ".br" ||
        ext == ".bz2" || ext == ".7z" || ext == ".rar" || ext == ".lz4" ||
        ext == ".woff2" || ext == ".woff") {
        return {5, 1}; // Pre-compressed: store raw (mode 5)
    }

    if (ext == ".py" || ext == ".cpp" || ext == ".h" || ext == ".java" || ext == ".js" ||
        ext == ".ts" || ext == ".html" || ext == ".css" || ext == ".c" || ext == ".json" ||
        ext == ".md" || ext == ".txt" || ext == ".csv" || ext == ".xml" || ext == ".yaml" ||
        ext == ".yml" || ext == ".ini" || ext == ".toml" || ext == ".log" || ext == ".sh" ||
        ext == ".bat" || ext == ".ps1" || ext == ".rs" || ext == ".go" || ext == ".rb" ||
        ext == ".swift" || ext == ".kt" || ext == ".scala" || ext == ".r" || ext == ".sql" ||
        ext == ".tex" || ext == ".rst" || ext == ".lua" || ext == ".php" || ext == ".pl") {
        return {2, 1}; // Route to Word-Token Coder mode
    } else {
        // Content-sniff unknown or .bin files (check start and midpoint to avoid misrouting mixed archives)
        if (!full_path.empty() && fs::exists(full_path)) {
            std::ifstream sf(full_path, std::ios::binary | std::ios::ate);
            if (sf.is_open()) {
                std::streamsize total_sz = sf.tellg();
                sf.seekg(0, std::ios::beg);
                uint8_t sbuf[1024];
                sf.read(reinterpret_cast<char*>(sbuf), 512);
                std::streamsize sg1 = sf.gcount();
                std::streamsize sg_tot = sg1;
                if (total_sz > 4096) {
                    sf.seekg(total_sz / 2, std::ios::beg);
                    sf.read(reinterpret_cast<char*>(sbuf + sg1), 512);
                    sg_tot += sf.gcount();
                }
                if (sg_tot > 0) {
                    size_t printable = 0;
                    for (std::streamsize k = 0; k < sg_tot; ++k) {
                        uint8_t b = sbuf[k];
                        if ((b >= 32 && b <= 126) || b == 9 || b == 10 || b == 13) {
                            printable++;
                        }
                    }
                    if (printable * 100 >= static_cast<size_t>(sg_tot) * 82) {
                        return {2, 1}; // Pure/dominant ASCII text
                    }
                    bool binary_mesh_or_raw = (ext == ".bin" || ext == ".raw" || ext == ".f32" || ext == ".xyz" || ext == ".mesh" || ext == ".ply" || ext == ".stl" || ext == ".dat" || ext.empty());
                    if (binary_mesh_or_raw && total_sz >= 1024 && (total_sz % 4 == 0 || ext == ".bin") && sg1 >= 128 && printable * 100 < static_cast<size_t>(sg_tot) * 80) {
                        // Treat binary as structured tensor/mesh if non-zero/non-0xFF high bytes repeat cleanly
                        auto check_stride = [&](int s) -> bool {
                            size_t hits = 0, pairs = 0;
                            for (std::streamsize k = s; k < sg1; ++k) {
                                if ((k & 3) == 3) {
                                    pairs++;
                                    uint8_t v = sbuf[k];
                                    if (v != 0x00 && v != 0xFF && v == sbuf[k - s]) hits++;
                                }
                            }
                            return pairs > 0 && hits * 100 >= pairs * 25;
                        };
                        if (check_stride(4) || check_stride(12) || check_stride(8)) {
                            return {4, 4};
                        }
                    }
                }
            }
        }
        return {0, 1};
    }
}

std::pair<std::vector<uint8_t>, int> LatticeEngine::mask_and_shuffle(const std::vector<uint8_t>& data, const std::string& ext, int elem_size, int virtually_lossless) {
    bool is_tensor = ext == ".pt" || ext == ".pth" || ext == ".onnx" || ext == ".safetensors" ||
                     ext == ".bin" || ext == ".ckpt" || ext == ".h5" || ext == ".tflite";
    bool apply_delta = !is_tensor;

    if (virtually_lossless <= 0) {
        return shuffle_bytes(data, elem_size, apply_delta);
    }

    std::vector<uint8_t> arr = data;
    size_t n = arr.size();

    if (ext == ".wav") {
        if (n > 44) {
            if (virtually_lossless >= 2) {
                for (size_t i = 44; i < n; i += 2) {
                    arr[i] = 0;
                }
            } else {
                for (size_t i = 44; i < n; i += 2) {
                    arr[i] &= 0xF0;
                }
            }
        }
        return shuffle_bytes(arr, elem_size, apply_delta);
    } else if (ext == ".bmp" || ext == ".raw_video" || ext == ".yuv") {
        size_t header_len = (ext == ".bmp") ? 54 : 0;
        if (n > header_len) {
            uint8_t mask_val = (virtually_lossless >= 2) ? 0xF0 : 0xF8;
            for (size_t i = header_len; i < n; ++i) {
                arr[i] &= mask_val;
            }
        }
        return shuffle_bytes(arr, elem_size, apply_delta);
    } else if (is_tensor) {
        int bits_to_mask = 0;
        if (virtually_lossless == 1) bits_to_mask = 8;
        else if (virtually_lossless == 2) bits_to_mask = 16;
        else if (virtually_lossless == 3) bits_to_mask = 23;
        else if (virtually_lossless == 4) bits_to_mask = 24;
        else if (virtually_lossless > 4) {
            bits_to_mask = virtually_lossless;
            if (bits_to_mask > 24) bits_to_mask = 24;
        }

        uint32_t mask = 0xFFFFFFFF << bits_to_mask;
        size_t num_floats = n / 4;
        uint32_t* u32_ptr = reinterpret_cast<uint32_t*>(arr.data());
        for (size_t i = 0; i < num_floats; ++i) {
            u32_ptr[i] &= mask;
        }
        return shuffle_bytes(arr, elem_size, apply_delta);
    } else {
        return shuffle_bytes(data, elem_size, apply_delta);
    }
}

bool LatticeEngine::compress_zstd(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, int level, const std::vector<uint8_t>& dict, void* custom_cctx) {
    bool own_ctx = (custom_cctx == nullptr);
    ZSTD_CCtx* cctx = own_ctx ? ZSTD_createCCtx() : reinterpret_cast<ZSTD_CCtx*>(custom_cctx);
    if (!cctx) return false;

    // Reset context state (reuse without reallocation)
    ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);

    // Multi-threaded Zstd is ONLY used if own_ctx is true (single-file mode), never inside parallel file workers
    if (own_ctx) {
        static const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
        if (input.size() > 4 * 1024 * 1024 && hw_threads > 1) {
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, (int)hw_threads);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_jobSize, 4 * 1024 * 1024);
        } else {
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, 0);
        }
    } else {
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, 0);
    }

    size_t max_size = ZSTD_compressBound(input.size());
    output.resize(max_size);

    size_t comp_size;
    if (!dict.empty()) {
        comp_size = ZSTD_compress_usingDict(cctx, output.data(), output.size(),
                                            input.data(), input.size(),
                                            dict.data(), dict.size(), level);
    } else {
        comp_size = ZSTD_compressCCtx(cctx, output.data(), output.size(),
                                      input.data(), input.size(), level);
    }

    if (own_ctx) {
        ZSTD_freeCCtx(cctx);
    }

    if (ZSTD_isError(comp_size)) {
        output.clear();
        return false;
    }

    output.resize(comp_size);
    return true;
}

bool LatticeEngine::decompress_zstd(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, size_t original_size, const std::vector<uint8_t>& dict, void* custom_dctx) {
    bool own_ctx = (custom_dctx == nullptr);
    ZSTD_DCtx* dctx = own_ctx ? ZSTD_createDCtx() : reinterpret_cast<ZSTD_DCtx*>(custom_dctx);
    if (!dctx) return false;

    ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);

    output.resize(original_size);

    size_t decomp_size;
    if (!dict.empty()) {
        decomp_size = ZSTD_decompress_usingDict(dctx, output.data(), output.size(),
                                                input.data(), input.size(),
                                                dict.data(), dict.size());
    } else {
        decomp_size = ZSTD_decompressDCtx(dctx, output.data(), output.size(),
                                           input.data(), input.size());
    }

    if (own_ctx) {
        ZSTD_freeDCtx(dctx);
    }

    if (ZSTD_isError(decomp_size) || decomp_size != original_size) {
        output.clear();
        return false;
    }

    return true;
}

bool LatticeEngine::decompress_zstd_unknown_size(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, const std::vector<uint8_t>& dict, void* custom_dctx) {
    unsigned long long decomp_size_est = ZSTD_getFrameContentSize(input.data(), input.size());
    if (decomp_size_est != ZSTD_CONTENTSIZE_ERROR && decomp_size_est != ZSTD_CONTENTSIZE_UNKNOWN) {
        return decompress_zstd(input, output, static_cast<size_t>(decomp_size_est), dict, custom_dctx);
    }

    bool own_ctx = (custom_dctx == nullptr);
    ZSTD_DCtx* dctx = own_ctx ? ZSTD_createDCtx() : reinterpret_cast<ZSTD_DCtx*>(custom_dctx);
    if (!dctx) return false;
    ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);

    size_t buffer_size = std::max(input.size() * 4, static_cast<size_t>(1024 * 1024));
    output.resize(buffer_size);

    size_t decomp_size = 0;
    while (true) {
        if (!dict.empty()) {
            decomp_size = ZSTD_decompress_usingDict(dctx, output.data(), output.size(), input.data(), input.size(), dict.data(), dict.size());
        } else {
            decomp_size = ZSTD_decompressDCtx(dctx, output.data(), output.size(), input.data(), input.size());
        }

        if (ZSTD_isError(decomp_size)) {
            if (buffer_size >= 1024 * 1024 * 1024) {
                if (own_ctx) ZSTD_freeDCtx(dctx);
                output.clear();
                return false;
            }
            buffer_size *= 2;
            output.resize(buffer_size);
        } else {
            break;
        }
    }

    if (own_ctx) {
        ZSTD_freeDCtx(dctx);
    }

    output.resize(decomp_size);
    return true;
}

bool LatticeEngine::compress_brotli(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, int quality) {
    size_t max_size = BrotliEncoderMaxCompressedSize(input.size());
    if (max_size == 0) {
        max_size = input.size() + 1024 + input.size() / 10;
    }
    output.resize(max_size);
    size_t encoded_size = max_size;

    BROTLI_BOOL res = BrotliEncoderCompress(
        quality,
        BROTLI_DEFAULT_WINDOW,
        BROTLI_MODE_GENERIC,
        input.size(),
        input.data(),
        &encoded_size,
        output.data()
    );

    if (res == BROTLI_FALSE) {
        return false;
    }

    output.resize(encoded_size);
    return true;
}

bool LatticeEngine::decompress_brotli(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, size_t original_size) {
    if (original_size == 0) {
        output.clear();
        return true;
    }
    output.resize(original_size);
    size_t decoded_size = original_size;

    BrotliDecoderResult res = BrotliDecoderDecompress(
        input.size(),
        input.data(),
        &decoded_size,
        output.data()
    );

    if (res != BROTLI_DECODER_RESULT_SUCCESS) {
        return false;
    }

    output.resize(decoded_size);
    return true;
}

class PPMHebbianModel : public rangecoder::PModel {
private:
    std::vector<rangecoder::range_t> m_cum_freq;
    std::vector<rangecoder::range_t> m_c_freq;

public:
    PPMHebbianModel() {
        m_cum_freq.resize(257, 0);
        m_c_freq.resize(256, 0);
    }

    void update_probs(const float* probs) {
        alignas(32) float temp_probs[256];
        std::memcpy(temp_probs, probs, 256 * sizeof(float));

        __m256 scale = _mm256_set1_ps(65536.0f);
        __m256i one = _mm256_set1_epi32(1);

        for (int i = 0; i < 256; i += 8) {
            __m256 p = _mm256_load_ps(&temp_probs[i]);
            __m256 scaled = _mm256_mul_ps(p, scale);
            __m256i f = _mm256_cvtps_epi32(scaled);
            __m256i mask = _mm256_cmpgt_epi32(f, _mm256_setzero_si256());
            __m256i val = _mm256_blendv_epi8(one, f, mask);

            __m256i val_lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(val));
            __m256i val_hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(val, 1));

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&m_c_freq[i]), val_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&m_c_freq[i + 4]), val_hi);
        }

        rangecoder::range_t cum = 0;
        for (int i = 0; i < 256; ++i) {
            m_cum_freq[i] = cum;
            cum += m_c_freq[i];
        }
        m_cum_freq[256] = cum;
    }

    rangecoder::range_t cum_freq(int index) const override {
        return m_cum_freq[index];
    }
    rangecoder::range_t c_freq(int index) const override {
        return m_c_freq[index];
    }
    int min_index() const override { return 0; }
    int max_index() const override { return 255; }
};

bool LatticeEngine::compress_ppm_hebbian(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    SuffixTreeMixer ppm_mixer(MAX_PPM_ORDER);
    HebbianAdapter adapter(0.01f);

    rangecoder::RangeEncoder encoder;
    PPMHebbianModel ppm_model;

    // Flat sliding window avoids per-byte 256-entry ring copy; wraps only once per 496 bytes
    static constexpr int WIN_SLIDE = 512;
    uint8_t ctx_buf[WIN_SLIDE];
    int ctx_pos = 0;

    alignas(32) float unigram_f[256];
    for (int j = 0; j < 256; ++j) unigram_f[j] = 1.0f;
    float total_unigram_f = 256.0f;

    alignas(32) float dynamic_probs[256];
    alignas(32) float ppm_probs[256];
    alignas(32) float blended_probs[256];

    for (size_t idx = 0; idx < input.size(); ++idx) {
        uint8_t actual_byte = input[idx];
        int avail_ctx = std::min<int>(ctx_pos, MAX_PPM_ORDER);

        float inv_total = 1.0f / total_unigram_f;
        __m256 inv_v = _mm256_set1_ps(inv_total);
        for (int j = 0; j < 256; j += 8) {
            __m256 u = _mm256_load_ps(&unigram_f[j]);
            _mm256_store_ps(&dynamic_probs[j], _mm256_mul_ps(u, inv_v));
        }

        int matched_order = ppm_mixer.predict(ctx_buf + ctx_pos - avail_ctx, avail_ctx, ppm_probs);
        ppm_mixer.ensemble(dynamic_probs, ppm_probs, matched_order, 16, blended_probs);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = ctx_buf + ctx_pos - matched_order;
            adapter.adapt(blended_probs, ctx_ptr, matched_order);
        }

        ppm_model.update_probs(blended_probs);
        encoder.encode(ppm_model, actual_byte);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = ctx_buf + ctx_pos - matched_order;
            adapter.update(ctx_ptr, matched_order, actual_byte, blended_probs, 0.0f);
        }
        ppm_mixer.update(ctx_buf + ctx_pos - avail_ctx, avail_ctx, actual_byte);

        unigram_f[actual_byte] += 1.0f;
        total_unigram_f += 1.0f;

        if (ctx_pos >= WIN_SLIDE) {
            std::memmove(ctx_buf, ctx_buf + ctx_pos - MAX_PPM_ORDER, MAX_PPM_ORDER);
            ctx_pos = MAX_PPM_ORDER;
        }
        ctx_buf[ctx_pos++] = actual_byte;
    }

    output = encoder.finish();
    return true;
}

bool LatticeEngine::decompress_ppm_hebbian(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, size_t original_size) {
    SuffixTreeMixer ppm_mixer(MAX_PPM_ORDER);
    HebbianAdapter adapter(0.01f);

    rangecoder::RangeDecoder decoder;
    decoder.start(input);
    PPMHebbianModel ppm_model;

    static constexpr int WIN_SLIDE = 512;
    uint8_t ctx_buf[WIN_SLIDE];
    int ctx_pos = 0;

    output.clear();
    output.reserve(original_size);

    alignas(32) float unigram_f[256];
    for (int j = 0; j < 256; ++j) unigram_f[j] = 1.0f;
    float total_unigram_f = 256.0f;

    alignas(32) float dynamic_probs[256];
    alignas(32) float ppm_probs[256];
    alignas(32) float blended_probs[256];

    for (size_t idx = 0; idx < original_size; ++idx) {
        int avail_ctx = std::min<int>(ctx_pos, MAX_PPM_ORDER);

        float inv_total = 1.0f / total_unigram_f;
        __m256 inv_v = _mm256_set1_ps(inv_total);
        for (int j = 0; j < 256; j += 8) {
            __m256 u = _mm256_load_ps(&unigram_f[j]);
            _mm256_store_ps(&dynamic_probs[j], _mm256_mul_ps(u, inv_v));
        }

        int matched_order = ppm_mixer.predict(ctx_buf + ctx_pos - avail_ctx, avail_ctx, ppm_probs);
        ppm_mixer.ensemble(dynamic_probs, ppm_probs, matched_order, 16, blended_probs);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = ctx_buf + ctx_pos - matched_order;
            adapter.adapt(blended_probs, ctx_ptr, matched_order);
        }

        ppm_model.update_probs(blended_probs);
        int decoded_sym = decoder.decode(ppm_model);
        if (decoded_sym < 0 || decoded_sym > 255) {
            return false;
        }
        uint8_t actual_byte = static_cast<uint8_t>(decoded_sym);
        output.push_back(actual_byte);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = ctx_buf + ctx_pos - matched_order;
            adapter.update(ctx_ptr, matched_order, actual_byte, blended_probs, 0.0f);
        }
        ppm_mixer.update(ctx_buf + ctx_pos - avail_ctx, avail_ctx, actual_byte);

        unigram_f[actual_byte] += 1.0f;
        total_unigram_f += 1.0f;

        if (ctx_pos >= WIN_SLIDE) {
            std::memmove(ctx_buf, ctx_buf + ctx_pos - MAX_PPM_ORDER, MAX_PPM_ORDER);
            ctx_pos = MAX_PPM_ORDER;
        }
        ctx_buf[ctx_pos++] = actual_byte;
    }

    return true;
}


CompressResult LatticeEngine::compress(const char* input_path,
                                       const char* output_path,
                                       int virtually_lossless, bool solid,
                                       bool fast_mode, bool best_mode) {
    auto start = std::chrono::high_resolution_clock::now();
    CompressResult result = {};
    result.success = false;

    std::vector<std::pair<std::string, std::string>> files;
    if (fs::is_directory(input_path)) {
        enumerate_files(input_path, files);
    } else {
        files.emplace_back(input_path, fs::path(input_path).filename().string());
    }

    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
        return a.second < b.second;
    });

    result.num_files = static_cast<int>(files.size());

    // Gather dictionary samples only when needed (skip in --fast mode or small <4 file jobs)
    std::vector<std::vector<uint8_t>> dict_samples;
    uint64_t total_text_size = 0;

    if (!fast_mode && files.size() >= 4) {
        std::cout << "[DictTrainer] Selecting text files for dictionary training..." << std::endl;
        for (const auto& [abs_path, rel_path] : files) {
            if (dict_samples.size() >= 100) {
                std::cout << "[DictTrainer] Sampling capped at 100 text files." << std::endl;
                break;
            }
            std::string ext;
            auto dot = rel_path.rfind('.');
            if (dot != std::string::npos) {
                ext = rel_path.substr(dot);
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            }
            if (is_text_ext(ext)) {
                uint64_t sz = fs::file_size(abs_path);
                if (sz > 0 && sz < 2 * 1024 * 1024) {
                    std::ifstream f(abs_path, std::ios::binary);
                    std::vector<uint8_t> data(
                        (std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
                    dict_samples.push_back(data);
                    total_text_size += data.size();
                }
            }
        }
    }

    std::vector<uint8_t> global_dict_data;
    if (dict_samples.size() >= 4) {
        size_t dict_capacity = (total_text_size < 5 * 1024 * 1024) ? 32 * 1024 : 112 * 1024;
        std::cout << "[DictTrainer] Training global dictionary on " << dict_samples.size() 
                  << " samples (Capacity: " << dict_capacity << " bytes)..." << std::endl;
        global_dict_data = train_dict(dict_samples, dict_capacity);
        std::cout << "[DictTrainer] Dictionary training complete (size: " << global_dict_data.size() << " bytes)." << std::endl;
    } else {
        std::cout << "[DictTrainer] Insufficient text samples for dictionary training. Using static dictionary fallback." << std::endl;
    }

    std::ofstream archive(output_path, std::ios::binary);
    if (!archive.is_open()) {
        result.error_message = "Failed to open output archive";
        return result;
    }

    // Write magic: "LAT!" (4 bytes) + format version
    archive.write(reinterpret_cast<const char*>(MAGIC), 4);
    archive.put(static_cast<char>(FORMAT_VERSION)); // Archive format version for forward compatibility
    write_varint(archive, files.size());

    uint8_t mode_flag = solid ? 6 : 5;
    std::streampos mode_flag_pos = archive.tellp();
    archive.put(static_cast<char>(mode_flag));

    write_varint(archive, global_dict_data.size());
    if (!global_dict_data.empty()) {
        archive.write(reinterpret_cast<const char*>(global_dict_data.data()), global_dict_data.size());
    }

    uint64_t total_original_size = 0;
    for (const auto& [abs_path, rel_path] : files) {
        total_original_size += fs::file_size(abs_path);
    }

    uint64_t bytes_processed = 0;

    if (mode_flag == 6) { // Solid Mode
        struct SolidPrep {
            std::vector<uint8_t> processed_data;
            uint64_t orig_size = 0;
            uint64_t raw_size = 0;
            int pad_len = 0;
            int elem_size = 1;
            int file_mode = 0;
            std::string rel_path;
            bool ok = false;
        };

        std::vector<SolidPrep> preps(files.size());
        auto prep_one = [&](size_t idx) {
            SolidPrep& sp = preps[idx];
            const auto& [abs_path, rel_path] = files[idx];
            sp.rel_path = rel_path;

            FILE* fp = std::fopen(abs_path.c_str(), "rb");
            if (!fp) return;
            std::fseek(fp, 0, SEEK_END);
            long fsize = std::ftell(fp);
            std::rewind(fp);
            std::vector<uint8_t> file_data(fsize > 0 ? static_cast<size_t>(fsize) : 0);
            if (fsize > 0) std::fread(file_data.data(), 1, fsize, fp);
            std::fclose(fp);
            sp.raw_size = file_data.size();

            std::string ext;
            auto dot = rel_path.rfind('.');
            if (dot != std::string::npos) {
                ext = rel_path.substr(dot);
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            }

            auto [file_mode, elem_size] = choose_file_mode(abs_path, rel_path, virtually_lossless);
            sp.file_mode = file_mode;
            sp.elem_size = elem_size;

            if (file_mode == 2) {
                std::vector<uint8_t> tokenized;
                if (tokenize_words(file_data, tokenized)) {
                    std::vector<uint8_t> tok_data;
                    tok_data.reserve(4 + tokenized.size());
                    tok_data.insert(tok_data.end(), {'L', '_', 'W', 'T'});
                    tok_data.insert(tok_data.end(), tokenized.begin(), tokenized.end());

                    std::vector<uint8_t> comp_tok, comp_orig;
                    static const std::vector<uint8_t> static_dict_vector(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
                    if (compress_zstd(tok_data, comp_tok, 3, static_dict_vector) && compress_zstd(file_data, comp_orig, 3)) {
                        if (comp_tok.size() < comp_orig.size()) {
                            file_data = std::move(tok_data);
                        }
                    }
                }
            }

            sp.orig_size = file_data.size();
            if (file_mode == 4) {
                auto [pd, pl] = mask_and_shuffle(file_data, ext, elem_size, virtually_lossless);
                sp.processed_data = std::move(pd);
                sp.pad_len = pl;
                sp.orig_size = sp.processed_data.size();
            } else {
                sp.processed_data = std::move(file_data);
            }
            sp.ok = true;
        };

        if (files.size() >= 2) {
            const unsigned hw_threads = std::min<unsigned>(
                std::max(1u, std::thread::hardware_concurrency()),
                static_cast<unsigned>(files.size())
            );
            std::atomic<size_t> file_cursor{0};
            std::vector<std::thread> workers;
            workers.reserve(hw_threads);
            for (unsigned t = 0; t < hw_threads; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        size_t i = file_cursor.fetch_add(1);
                        if (i >= files.size()) break;
                        prep_one(i);
                    }
                });
            }
            for (auto& w : workers) {
                w.join();
            }
        } else {
            for (size_t idx = 0; idx < files.size(); ++idx) prep_one(idx);
        }

        std::vector<std::vector<uint8_t>> solid_list;
        solid_list.reserve(files.size());
        std::vector<uint8_t> index_buf;

        for (size_t idx = 0; idx < files.size(); ++idx) {
            SolidPrep& sp = preps[idx];
            solid_list.push_back(std::move(sp.processed_data));

            write_varint_mem(index_buf, sp.rel_path.size());
            index_buf.insert(index_buf.end(), sp.rel_path.begin(), sp.rel_path.end());
            write_varint_mem(index_buf, sp.orig_size);
            index_buf.push_back(pack_pk(sp.pad_len, sp.elem_size, sp.file_mode));

            bytes_processed += sp.raw_size;
            if (m_progress_cb) {
                m_progress_cb(bytes_processed, total_original_size, sp.rel_path);
            }
        }

        std::vector<uint8_t> all_data_unpadded;
        size_t total_unpadded = 0;
        for (const auto& chunk : solid_list) total_unpadded += chunk.size();
        all_data_unpadded.reserve(total_unpadded);
        for (const auto& chunk : solid_list) {
            all_data_unpadded.insert(all_data_unpadded.end(), chunk.begin(), chunk.end());
        }

        std::vector<uint8_t> all_data;
        bool use_dedup = false;
        uint8_t mode_6_flag = 6;
        uint8_t mode_7_flag = 7;

        if (!fast_mode) {
            std::vector<uint8_t> all_data_padded;
            size_t total_padded = 0;
            for (const auto& chunk : solid_list) {
                total_padded += (chunk.size() + 4095) / 4096 * 4096;
            }
            all_data_padded.reserve(total_padded);
            for (const auto& chunk : solid_list) {
                size_t old_sz = all_data_padded.size();
                size_t padded_size = (chunk.size() + 4095) / 4096 * 4096;
                all_data_padded.insert(all_data_padded.end(), chunk.begin(), chunk.end());
                all_data_padded.resize(old_sz + padded_size, 0);
            }

            std::vector<uint8_t> unique_data;
            std::vector<uint8_t> match_map_data;
            if (deduplicate_data(all_data_padded, 4096, unique_data, match_map_data)) {
                size_t num_dups = (all_data_padded.size() - unique_data.size()) / 4096;
                if (num_dups > 0) {
                    use_dedup = true;
                    all_data.reserve(match_map_data.size() + unique_data.size());
                    all_data = std::move(match_map_data);
                    all_data.insert(all_data.end(), unique_data.begin(), unique_data.end());
                    mode_6_flag = 8;
                    mode_7_flag = 9;
                }
            }
        }

        if (!use_dedup) {
            all_data = std::move(all_data_unpadded);
        }

        struct Candidate {
            size_t size;
            std::vector<uint8_t> payload;
            uint8_t mode;
        };
        std::vector<Candidate> candidates;

        // Adaptive quality tiers for speed + Weissman superiority in --best
        int zstd_lvl = fast_mode ? 3 : 9;
        int b_qual = 5;
        if (best_mode) {
            if (all_data.size() <= 64 * 1024) {
                zstd_lvl = 22;
                b_qual = 11;
            } else if (all_data.size() <= 256 * 1024) {
                zstd_lvl = 19;
                b_qual = 10;
            } else if (all_data.size() <= 4 * 1024 * 1024) {
                zstd_lvl = 16;
                b_qual = 9;
            } else {
                zstd_lvl = 12;
                b_qual = 8;
            }
        }

        std::vector<uint8_t> dict_to_use = global_dict_data;
        if (dict_to_use.empty()) {
            dict_to_use.assign(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
        }

        auto looks_compressible_for_ppm = [](const std::vector<uint8_t>& buf) -> bool {
            size_t s = std::min<size_t>(buf.size(), 512);
            if (s < 256) return true;
            uint8_t seen[256] = {0};
            int uniq = 0;
            for (size_t k = 0; k < s; ++k) {
                if (!seen[buf[k]]) { seen[buf[k]] = 1; uniq++; }
            }
            return uniq < 220;
        };

        if (fast_mode) {
            std::vector<uint8_t> comp_zstd_dict;
            if (compress_zstd(all_data, comp_zstd_dict, zstd_lvl, dict_to_use)) {
                candidates.push_back({comp_zstd_dict.size(), std::move(comp_zstd_dict), mode_6_flag});
            }
        } else {
            const size_t brotli_cap = best_mode ? (50 * 1024 * 1024) : (512 * 1024);
            const size_t bwt_cap = best_mode ? 2600000 : (128 * 1024);
            const size_t ppm_solid_cap = best_mode ? (16 * 1024) : (8 * 1024);

            // Launch slow backends in parallel so solid --best runs in max(t_i) instead of sum(t_i)
            auto fut_zraw = std::async(std::launch::async, [&]() -> Candidate {
                std::vector<uint8_t> comp_zstd_raw;
                if (compress_zstd(all_data, comp_zstd_raw, zstd_lvl)) {
                    return {comp_zstd_raw.size(), std::move(comp_zstd_raw), mode_6_flag};
                }
                return {SIZE_MAX, {}, 0};
            });

            std::future<Candidate> fut_brotli;
            bool run_brotli = (all_data.size() <= brotli_cap);
            if (run_brotli) {
                fut_brotli = std::async(std::launch::async, [&]() -> Candidate {
                    std::vector<uint8_t> comp_brotli;
                    if (compress_brotli(all_data, comp_brotli, b_qual)) {
                        return {comp_brotli.size(), std::move(comp_brotli), mode_6_flag};
                    }
                    return {SIZE_MAX, {}, 0};
                });
            }

            std::future<Candidate> fut_bwt;
            bool run_bwt = (all_data.size() >= 4096 && all_data.size() <= bwt_cap);
            if (run_bwt) {
                fut_bwt = std::async(std::launch::async, [&]() -> Candidate {
                    std::vector<uint8_t> bwt_data;
                    int bwt_p_idx = 0;
                    if (bwt_encode(all_data, bwt_data, bwt_p_idx)) {
                        std::vector<uint8_t> mtf_data;
                        if (mtf_encode(bwt_data, mtf_data)) {
                            std::vector<uint8_t> rle_data;
                            if (rle_encode(mtf_data, rle_data)) {
                                std::vector<uint8_t> bwt_payload(4);
                                std::memcpy(bwt_payload.data(), &bwt_p_idx, 4);
                                bwt_payload.insert(bwt_payload.end(), rle_data.begin(), rle_data.end());
                                std::vector<uint8_t> comp_bwt;
                                int bwt_z_lvl = (bwt_payload.size() <= 1024 * 1024) ? zstd_lvl : std::min(zstd_lvl, 15);
                                if (compress_zstd(bwt_payload, comp_bwt, bwt_z_lvl)) {
                                    return {comp_bwt.size(), std::move(comp_bwt), mode_7_flag};
                                }
                            }
                        }
                    }
                    return {SIZE_MAX, {}, 0};
                });
            }

            std::future<Candidate> fut_ppm;
            bool run_ppm = (all_data.size() >= 256 && all_data.size() <= ppm_solid_cap && looks_compressible_for_ppm(all_data));
            if (run_ppm) {
                fut_ppm = std::async(std::launch::async, [&]() -> Candidate {
                    std::vector<uint8_t> comp_ppm;
                    if (compress_ppm_hebbian(all_data, comp_ppm)) {
                        std::vector<uint8_t> ppm_wrapped;
                        ppm_wrapped.reserve(1 + comp_ppm.size());
                        ppm_wrapped.push_back(0xAA);
                        ppm_wrapped.insert(ppm_wrapped.end(), comp_ppm.begin(), comp_ppm.end());
                        return {ppm_wrapped.size(), std::move(ppm_wrapped), mode_6_flag};
                    }
                    return {SIZE_MAX, {}, 0};
                });
            }

            // Candidate 1 on current thread
            std::vector<uint8_t> comp_zstd_dict;
            if (compress_zstd(all_data, comp_zstd_dict, zstd_lvl, dict_to_use)) {
                candidates.push_back({comp_zstd_dict.size(), std::move(comp_zstd_dict), mode_6_flag});
            }

            auto add_if_valid = [&](Candidate&& c) {
                if (c.size != SIZE_MAX && !c.payload.empty()) {
                    candidates.push_back(std::move(c));
                }
            };
            add_if_valid(fut_zraw.get());
            if (run_brotli) add_if_valid(fut_brotli.get());
            if (run_bwt)    add_if_valid(fut_bwt.get());
            if (run_ppm)    add_if_valid(fut_ppm.get());
        }

        if (candidates.empty()) {
            result.error_message = "Failed solid block compression (all backends failed)";
            return result;
        }

        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.size != b.size) return a.size < b.size;
            return a.mode < b.mode;
        });

        std::vector<uint8_t> comp_data = std::move(candidates[0].payload);
        mode_flag = candidates[0].mode;

        std::streampos curr_pos = archive.tellp();
        archive.seekp(mode_flag_pos);
        archive.put(static_cast<char>(mode_flag));
        archive.seekp(curr_pos);

        write_varint(archive, index_buf.size());
        archive.write(reinterpret_cast<const char*>(index_buf.data()), index_buf.size());
        if (mode_flag == 8 || mode_flag == 9) {
            write_varint(archive, all_data.size());
        }
        archive.write(reinterpret_cast<const char*>(comp_data.data()), comp_data.size());

    } else { // Non-Solid Mode — Parallel file compression
        const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
        const size_t num_files = files.size();

        // Result slots pre-allocated in order
        struct FileResult {
            std::string rel_path;
            uint64_t orig_size = 0;
            int pad_len = 0;
            int file_mode = 0;
            int elem_size = 1;
            uint64_t raw_size = 0;
            std::vector<uint8_t> compressed_payload;
            bool success = false;
            std::string error;
        };

        std::vector<FileResult> results(num_files);
        std::atomic<uint64_t> atomic_bytes_processed{0};
        std::mutex progress_mutex;

        // Lambda: compress a single file (runs in parallel workers)
        auto compress_one = [&](size_t idx, void* worker_cctx) {
            FileResult& fr = results[idx];
            const auto& [abs_path, rel_path] = files[idx];
            fr.rel_path = rel_path;

            // Fast file read via fread (3–5x faster than istreambuf_iterator)
            FILE* fp = std::fopen(abs_path.c_str(), "rb");
            if (!fp) { fr.error = "Cannot open: " + abs_path; return; }
            std::fseek(fp, 0, SEEK_END);
            long fsize = std::ftell(fp);
            std::rewind(fp);
            std::vector<uint8_t> file_data(fsize > 0 ? (size_t)fsize : 0);
            if (fsize > 0) std::fread(file_data.data(), 1, fsize, fp);
            std::fclose(fp);

            fr.raw_size = file_data.size();

            std::string ext;
            auto dot = rel_path.rfind('.');
            if (dot != std::string::npos) {
                ext = rel_path.substr(dot);
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            }

            fr.orig_size = file_data.size();
            auto [fm, es] = choose_file_mode(abs_path, rel_path, virtually_lossless);
            fr.file_mode = fm;
            fr.elem_size = es;

            std::vector<uint8_t> processed_data;
            if (fm == 4) {
                auto [pd, pl] = mask_and_shuffle(file_data, ext, es, virtually_lossless);
                processed_data = std::move(pd);
                fr.pad_len = pl;
                fr.orig_size = processed_data.size();
            } else {
                processed_data = std::move(file_data);
            }

            const bool parallel_cands = (!fast_mode && num_files <= 4);

            if (fm == 2) {
                std::vector<uint8_t> tokenized;
                if (!tokenize_words(processed_data, tokenized)) {
                    fr.error = "Failed tokenization: " + rel_path; return;
                }
                static const std::vector<uint8_t> static_dict_vector(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
                int z_level = fast_mode ? 3 : (best_mode ? ((tokenized.size() <= 64 * 1024) ? 22 : ((tokenized.size() <= 192 * 1024) ? 19 : 16)) : 9);
                const size_t ns_bwt_cap = best_mode ? 2600000 : (128 * 1024);
                const size_t ns_ppm_cap = best_mode ? (16 * 1024) : (8 * 1024);

                auto run_bwt_trial = [&]() -> std::vector<uint8_t> {
                    std::vector<uint8_t> comp_bwt;
                    if (!fast_mode && tokenized.size() >= 4096 && tokenized.size() <= ns_bwt_cap) {
                        std::vector<uint8_t> bwt_data; int bwt_p_idx = 0;
                        if (bwt_encode(tokenized, bwt_data, bwt_p_idx)) {
                            std::vector<uint8_t> mtf_data;
                            if (mtf_encode(bwt_data, mtf_data)) {
                                std::vector<uint8_t> rle_data;
                                if (rle_encode(mtf_data, rle_data)) {
                                    std::vector<uint8_t> bwt_payload(4);
                                    std::memcpy(bwt_payload.data(), &bwt_p_idx, 4);
                                    bwt_payload.insert(bwt_payload.end(), rle_data.begin(), rle_data.end());
                                    int bwt_z_lvl = (bwt_payload.size() <= 1024 * 1024) ? z_level : std::min(z_level, 15);
                                    compress_zstd(bwt_payload, comp_bwt, bwt_z_lvl);
                                }
                            }
                        }
                    }
                    return comp_bwt;
                };

                auto run_ppm_trial = [&]() -> std::vector<uint8_t> {
                    std::vector<uint8_t> comp_ppm;
                    if (!fast_mode && processed_data.size() >= 256 && processed_data.size() <= ns_ppm_cap) {
                        compress_ppm_hebbian(processed_data, comp_ppm);
                        if (!comp_ppm.empty()) {
                            std::vector<uint8_t> ppm_wrapped;
                            ppm_wrapped.reserve(1 + comp_ppm.size());
                            ppm_wrapped.push_back(0xAA);
                            ppm_wrapped.insert(ppm_wrapped.end(), comp_ppm.begin(), comp_ppm.end());
                            return ppm_wrapped;
                        }
                    }
                    return {};
                };

                auto run_brotli_trial = [&]() -> std::vector<uint8_t> {
                    if (best_mode && processed_data.size() >= 4096 && processed_data.size() <= (10 * 1024 * 1024)) {
                        int bq = (processed_data.size() <= 64 * 1024) ? 11 : ((processed_data.size() <= 512 * 1024) ? 10 : 9);
                        std::vector<uint8_t> comp_br;
                        if (compress_brotli(processed_data, comp_br, bq)) {
                            return comp_br;
                        }
                    }
                    return {};
                };

                std::future<std::vector<uint8_t>> fut_bwt, fut_ppm, fut_br;
                if (parallel_cands) {
                    fut_bwt = std::async(std::launch::async, run_bwt_trial);
                    fut_ppm = std::async(std::launch::async, run_ppm_trial);
                    fut_br  = std::async(std::launch::async, run_brotli_trial);
                }

                std::vector<uint8_t> comp_zstd_normal;
                if (!compress_zstd(tokenized, comp_zstd_normal, z_level, static_dict_vector, worker_cctx)) {
                    fr.error = "Failed Zstd tokenized compress: " + rel_path; return;
                }

                std::vector<uint8_t> comp_bwt = parallel_cands ? fut_bwt.get() : run_bwt_trial();
                std::vector<uint8_t> comp_ppm = parallel_cands ? fut_ppm.get() : run_ppm_trial();
                std::vector<uint8_t> comp_br  = parallel_cands ? fut_br.get()  : run_brotli_trial();

                // Select winner (smallest compressed output)
                fr.compressed_payload = std::move(comp_zstd_normal);
                fr.file_mode = 2;

                if (!comp_bwt.empty() && comp_bwt.size() < fr.compressed_payload.size()) {
                    fr.compressed_payload = std::move(comp_bwt);
                    fr.file_mode = 3;
                }
                if (!comp_ppm.empty() && comp_ppm.size() < fr.compressed_payload.size()) {
                    fr.compressed_payload = std::move(comp_ppm);
                    fr.file_mode = 8; // mode 8 = PPM+Hebbian range coded
                }
                if (!comp_br.empty() && comp_br.size() < fr.compressed_payload.size()) {
                    fr.compressed_payload = std::move(comp_br);
                    fr.file_mode = 0; // mode 0 auto-dispatches Brotli on raw processed_data
                }
            } else if (fm == 5) {
                // Pre-compressed format: try minimal Zstd, but fall back to raw if it inflates
                std::vector<uint8_t> comp_z;
                if (compress_zstd(processed_data, comp_z, 1, {}, worker_cctx) && comp_z.size() < processed_data.size()) {
                    fr.compressed_payload = std::move(comp_z);
                } else {
                    // Store raw — Zstd inflation means file is already well-compressed
                    fr.compressed_payload = std::move(processed_data);
                }
            } else if (fm == 4) {
                int tensor_level = fast_mode ? 3 : (best_mode ? ((processed_data.size() <= 64 * 1024) ? 22 : ((processed_data.size() <= 4 * 1024 * 1024) ? 16 : 12)) : 9);
                const size_t tensor_br_cap = best_mode ? (10 * 1024 * 1024) : (256 * 1024);
                std::future<std::vector<uint8_t>> fut_br;
                bool launch_br = (parallel_cands && processed_data.size() <= tensor_br_cap);
                if (launch_br) {
                    int bq = best_mode ? ((processed_data.size() <= 256 * 1024) ? 10 : 9) : 5;
                    fut_br = std::async(std::launch::async, [&, bq]() {
                        std::vector<uint8_t> c;
                        compress_brotli(processed_data, c, bq);
                        return c;
                    });
                }

                std::vector<uint8_t> comp_z;
                if (!compress_zstd(processed_data, comp_z, tensor_level, {}, worker_cctx)) {
                    fr.error = "Failed tensor Zstd: " + rel_path; return;
                }
                fr.compressed_payload = std::move(comp_z);
                if (!fast_mode && processed_data.size() <= tensor_br_cap) {
                    std::vector<uint8_t> comp_br;
                    if (launch_br) {
                        comp_br = fut_br.get();
                    } else {
                        int bq = best_mode ? ((processed_data.size() <= 256 * 1024) ? 10 : 9) : 5;
                        compress_brotli(processed_data, comp_br, bq);
                    }
                    if (!comp_br.empty() && comp_br.size() < fr.compressed_payload.size())
                        fr.compressed_payload = std::move(comp_br);
                }
            } else {
                int comp_level = fast_mode ? 3 : (best_mode ?
                    ((fr.orig_size <= 64 * 1024) ? 22 : ((fr.orig_size <= 4 * 1024 * 1024) ? 16 : 12)) : 9);
                const size_t gen_br_cap = best_mode ? (10 * 1024 * 1024) : (256 * 1024);
                std::future<std::vector<uint8_t>> fut_br;
                bool launch_br = (parallel_cands && fr.orig_size <= gen_br_cap);
                if (launch_br) {
                    int bq = best_mode ? ((fr.orig_size <= 64 * 1024) ? 11 : ((fr.orig_size <= 512 * 1024) ? 10 : 9)) : 5;
                    fut_br = std::async(std::launch::async, [&, bq]() {
                        std::vector<uint8_t> c;
                        compress_brotli(processed_data, c, bq);
                        return c;
                    });
                }

                std::vector<uint8_t> comp_z;
                if (!compress_zstd(processed_data, comp_z, comp_level, global_dict_data, worker_cctx)) {
                    fr.error = "Failed Zstd generic: " + rel_path; return;
                }
                fr.compressed_payload = std::move(comp_z);
                if (!fast_mode && fr.orig_size <= gen_br_cap) {
                    std::vector<uint8_t> comp_br;
                    if (launch_br) {
                        comp_br = fut_br.get();
                    } else {
                        int bq = best_mode ? ((fr.orig_size <= 256 * 1024) ? 11 : 9) : 5;
                        compress_brotli(processed_data, comp_br, bq);
                    }
                    if (!comp_br.empty() && comp_br.size() < fr.compressed_payload.size())
                        fr.compressed_payload = std::move(comp_br);
                }
            }

            fr.success = true;
            uint64_t done = atomic_bytes_processed.fetch_add(fr.raw_size) + fr.raw_size;
            if (m_progress_cb) {
                std::lock_guard<std::mutex> lock(progress_mutex);
                m_progress_cb(done, total_original_size, rel_path);
            }
        };

        // Launch parallel compression using persistent worker threads
        const unsigned actual_workers = std::min<unsigned>(hw_threads, static_cast<unsigned>(num_files));
        std::atomic<size_t> file_cursor{0};
        std::vector<std::thread> workers;
        workers.reserve(actual_workers);
        for (unsigned t = 0; t < actual_workers; ++t) {
            workers.emplace_back([&]() {
                ZSTD_CCtx* worker_cctx = ZSTD_createCCtx();
                while (true) {
                    size_t i = file_cursor.fetch_add(1);
                    if (i >= num_files) break;
                    compress_one(i, worker_cctx);
                }
                if (worker_cctx) ZSTD_freeCCtx(worker_cctx);
            });
        }
        for (auto& w : workers) {
            w.join();
        }

        // Write results to archive in original order (single-threaded, sequential)
        for (size_t idx = 0; idx < num_files; ++idx) {
            FileResult& fr = results[idx];
            if (!fr.success) {
                result.error_message = fr.error.empty() ? ("Compression failed: " + fr.rel_path) : fr.error;
                return result;
            }
            write_varint(archive, fr.rel_path.size());
            archive.write(fr.rel_path.c_str(), fr.rel_path.size());
            write_varint(archive, fr.orig_size);
            write_varint(archive, fr.compressed_payload.size());
            uint8_t pk = pack_pk(fr.pad_len, fr.elem_size, fr.file_mode);
            archive.put(static_cast<char>(pk));
            archive.write(reinterpret_cast<const char*>(fr.compressed_payload.data()),
                          fr.compressed_payload.size());
        }
        bytes_processed = atomic_bytes_processed.load();
    }

    archive.close();

    // Compute CRC32 using hardware SSE4.2 instruction — read entire file with fread
    // This replaces the old char-by-char software loop (was ~100x slower)
    {
        FILE* crc_fp = std::fopen(output_path, "rb");
        if (!crc_fp) {
            result.error_message = "Failed to reopen archive for CRC32";
            return result;
        }
        uint64_t hw_crc = 0xFFFFFFFFULL;
        std::vector<uint8_t> crc_buf(1024 * 1024); // 1MB chunks
        size_t bread;
        while ((bread = std::fread(crc_buf.data(), 1, crc_buf.size(), crc_fp)) > 0) {
            const uint8_t* p = crc_buf.data();
            size_t rem = bread;
#if defined(__SSE4_2__) || defined(_MSC_VER)
            for (; rem >= 8; rem -= 8, p += 8) {
                uint64_t word; std::memcpy(&word, p, 8);
                hw_crc = _mm_crc32_u64(hw_crc, word);
            }
            for (; rem > 0; --rem, ++p)
                hw_crc = _mm_crc32_u8((uint32_t)hw_crc, *p);
#else
            // Software CRC32C (Castagnoli) — must use same polynomial as SSE4.2 _mm_crc32
            for (size_t i = 0; i < bread; ++i) {
                hw_crc ^= crc_buf[i];
                for (int j = 0; j < 8; j++) hw_crc = (hw_crc >> 1) ^ (0x82F63B78ULL & (-(hw_crc & 1)));
            }
#endif
        }
        std::fclose(crc_fp);
        uint32_t crc = (uint32_t)(hw_crc ^ 0xFFFFFFFFULL);

        // Append LCRC footer
        std::ofstream append_file(output_path, std::ios::binary | std::ios::app);
        if (!append_file.is_open()) {
            result.error_message = "Failed to append CRC32 footer";
            return result;
        }
        append_file.write("LCRC", 4);
        append_file.write(reinterpret_cast<const char*>(&crc), 4);
        append_file.close();
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    uint64_t archive_size = fs::file_size(output_path);

    result.total_original = total_original_size;
    result.total_compressed = archive_size;
    result.ratio = (archive_size > 0) ? static_cast<double>(total_original_size) / archive_size : 0.0;
    result.elapsed_seconds = elapsed;
    result.throughput_mbps = (elapsed > 0) ? (total_original_size / (1024.0 * 1024.0)) / elapsed : 0.0;
    result.success = true;

    return result;
}

CompressResult LatticeEngine::decompress(const char* archive_path,
                                         const char* dest_dir) {
    auto start = std::chrono::high_resolution_clock::now();
    CompressResult result = {};
    result.success = false;

    uint64_t file_size = fs::file_size(archive_path);
    if (file_size < 8) {
        result.error_message = "Archive too small";
        return result;
    }

    std::ifstream archive(archive_path, std::ios::binary);
    if (!archive.is_open()) {
        result.error_message = "Failed to open archive";
        return result;
    }

    // Read last 8 bytes for CRC verification
    archive.seekg(-8, std::ios::end);
    char footer_magic[4];
    archive.read(footer_magic, 4);
    if (std::memcmp(footer_magic, "LCRC", 4) != 0) {
        result.error_message = "INTEGRITY FAILURE: Missing CRC32 footer.";
        return result;
    }

    uint32_t stored_crc;
    archive.read(reinterpret_cast<char*>(&stored_crc), 4);

    // Compute CRC32c of payload using hardware SSE4.2 — MUST match compress path
    uint64_t hw_crc_d = 0xFFFFFFFFULL;
    {
        archive.seekg(0, std::ios::beg);
        std::vector<char> crc_buf_d(1024 * 1024);
        uint64_t remaining_d = file_size - 8;
        while (remaining_d > 0) {
            size_t to_read_d = (size_t)std::min(remaining_d, (uint64_t)crc_buf_d.size());
            archive.read(crc_buf_d.data(), to_read_d);
            std::streamsize got_d = archive.gcount();
            if (got_d <= 0) break;
            const uint8_t* pd = reinterpret_cast<const uint8_t*>(crc_buf_d.data());
            size_t remd = (size_t)got_d;
#if defined(__SSE4_2__) || defined(_MSC_VER)
            for (; remd >= 8; remd -= 8, pd += 8) {
                uint64_t wd; std::memcpy(&wd, pd, 8);
                hw_crc_d = _mm_crc32_u64(hw_crc_d, wd);
            }
            for (; remd > 0; --remd, ++pd)
                hw_crc_d = _mm_crc32_u8((uint32_t)hw_crc_d, *pd);
#else
            // Software CRC32C (Castagnoli) — must use same polynomial as SSE4.2 _mm_crc32
            for (size_t ci = 0; ci < (size_t)got_d; ++ci) {
                hw_crc_d ^= (uint8_t)crc_buf_d[ci];
                for (int j = 0; j < 8; j++) hw_crc_d = (hw_crc_d >> 1) ^ (0x82F63B78ULL & (-(hw_crc_d & 1)));
            }
#endif
            remaining_d -= got_d;
        }
    }
    uint32_t computed_crc = (uint32_t)(hw_crc_d ^ 0xFFFFFFFFULL);

    if (stored_crc != computed_crc) {
        result.error_message = "INTEGRITY FAILURE: CRC32 mismatch.";
        return result;
    }

    archive.clear();
    archive.seekg(0, std::ios::beg);

    char magic[4];
    archive.read(magic, 4);
    if (std::memcmp(magic, MAGIC, 4) != 0) {
        result.error_message = "Invalid archive magic";
        return result;
    }

    uint8_t archive_version = archive.get();
    if (archive_version > FORMAT_VERSION) {
        result.error_message = "Archive format version " + std::to_string(archive_version) +
            " is newer than this engine (v" + std::to_string(FORMAT_VERSION) +
            "). Please update Lattice.";
        return result;
    }

    uint64_t num_files;
    if (!read_varint(archive, num_files)) {
        result.error_message = "Failed to read num_files";
        return result;
    }

    uint8_t global_mode = archive.get();

    uint64_t dict_size;
    if (!read_varint(archive, dict_size)) {
        result.error_message = "Failed to read dict_size";
        return result;
    }

    std::vector<uint8_t> global_dict_data;
    if (dict_size > 0) {
        global_dict_data.resize(dict_size);
        archive.read(reinterpret_cast<char*>(global_dict_data.data()), dict_size);
    }

    fs::create_directories(dest_dir);
    uint64_t total_original_size = 0;
    uint64_t bytes_processed = 0;

    if (global_mode == 6 || global_mode == 7 || global_mode == 8 || global_mode == 9) { // Solid Mode
        uint64_t idx_len;
        if (!read_varint(archive, idx_len)) {
            result.error_message = "Failed to read index length";
            return result;
        }

        std::vector<uint8_t> index_buf(idx_len);
        archive.read(reinterpret_cast<char*>(index_buf.data()), idx_len);

        uint64_t uncomp_dedup_size = 0;
        if (global_mode == 8 || global_mode == 9) {
            if (!read_varint(archive, uncomp_dedup_size)) {
                result.error_message = "Failed to read uncompressed dedup block size";
                return result;
            }
        }

        uint64_t current_pos = archive.tellg();
        uint64_t comp_data_size = (file_size - 8) - current_pos;
        std::vector<uint8_t> comp_data(comp_data_size);
        archive.read(reinterpret_cast<char*>(comp_data.data()), comp_data_size);

        struct IndexEntry {
            std::string rel_path;
            uint64_t orig_size;
            int pad_len;
            int elem_size;
            int file_mode;
        };

        std::vector<IndexEntry> entries;
        size_t idx_offset = 0;
        uint64_t total_orig_size = 0;

        for (uint64_t i = 0; i < num_files; ++i) {
            uint64_t rel_path_len;
            if (!read_varint_mem(index_buf.data(), index_buf.size(), idx_offset, rel_path_len)) {
                result.error_message = "Corrupted index buffer";
                return result;
            }

            if (idx_offset + rel_path_len > index_buf.size()) {
                result.error_message = "Index buffer out of bounds";
                return result;
            }

            std::string rel_path(reinterpret_cast<const char*>(&index_buf[idx_offset]), rel_path_len);
            idx_offset += rel_path_len;

            uint64_t orig_size;
            if (!read_varint_mem(index_buf.data(), index_buf.size(), idx_offset, orig_size)) {
                result.error_message = "Corrupted index buffer";
                return result;
            }

            if (idx_offset >= index_buf.size()) {
                result.error_message = "Corrupted index buffer";
                return result;
            }

            uint8_t pk = index_buf[idx_offset++];
            int pad_len, elem_size, file_mode;
            unpack_pk(pk, pad_len, elem_size, file_mode);

            entries.push_back({rel_path, orig_size, pad_len, elem_size, file_mode});
            total_orig_size += orig_size;
        }

        std::vector<uint8_t> block_data;
        if (global_mode == 7 || global_mode == 9) {
            std::vector<uint8_t> raw_block;
            if (decompress_zstd_unknown_size(comp_data, raw_block)) {
                if (raw_block.size() >= 4) {
                    int p_idx = 0;
                    std::memcpy(&p_idx, raw_block.data(), 4);
                    std::vector<uint8_t> rle_bytes(raw_block.begin() + 4, raw_block.end());
                    std::vector<uint8_t> mtf_bytes;
                    if (rle_decode(rle_bytes, mtf_bytes)) {
                        std::vector<uint8_t> bwt_bytes;
                        if (mtf_decode(mtf_bytes, bwt_bytes)) {
                            if (!bwt_decode(bwt_bytes, block_data, p_idx)) {
                                result.error_message = "Failed BWT decode of solid block";
                                return result;
                            }
                        } else {
                            result.error_message = "Failed MTF decode of solid block";
                            return result;
                        }
                    } else {
                        result.error_message = "Failed RLE decode of solid block";
                        return result;
                    }
                } else {
                    result.error_message = "Corrupted BWT solid block";
                    return result;
                }
            } else {
                result.error_message = "Failed Zstd decompression of BWT solid block";
                return result;
            }
        } else {
            std::vector<uint8_t> dict_to_use = global_dict_data;
            if (dict_to_use.empty()) {
                dict_to_use.assign(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
            }
            uint64_t target_size = (global_mode == 8) ? uncomp_dedup_size : total_orig_size;
            if (!decompress_zstd(comp_data, block_data, target_size, dict_to_use)) {
                if (!decompress_brotli(comp_data, block_data, target_size)) {
                    bool ppm_ok = false;
                    if (!comp_data.empty() && comp_data[0] == 0xAA) {
                        std::vector<uint8_t> ppm_payload(comp_data.begin() + 1, comp_data.end());
                        ppm_ok = decompress_ppm_hebbian(ppm_payload, block_data, target_size);
                    }
                    if (!ppm_ok) {
                        if (comp_data.size() == target_size) {
                            block_data = comp_data;
                        } else {
                            result.error_message = "Failed to decompress solid block (Zstd, Brotli, PPM, and Raw fallback failed)";
                            return result;
                        }
                    }
                }
            }
        }

        std::vector<uint8_t> all_data;
        if (global_mode == 8 || global_mode == 9) {
            if (!reduplicate_data(block_data, all_data)) {
                result.error_message = "Failed to reduplicate solid block";
                return result;
            }
        } else {
            all_data = std::move(block_data);
        }

        size_t all_offset = 0;
        for (size_t idx = 0; idx < entries.size(); ++idx) {
            const auto& entry = entries[idx];
            if (all_offset + entry.orig_size > all_data.size()) {
                result.error_message = "Solid block size mismatch";
                return result;
            }

            std::vector<uint8_t> file_data(all_data.begin() + all_offset, all_data.begin() + all_offset + entry.orig_size);
            uint64_t padded_size = (global_mode == 8 || global_mode == 9) ?
                ((entry.orig_size + 4096 - 1) / 4096 * 4096) : entry.orig_size;
            all_offset += padded_size;

            if (entry.file_mode == 4) {
                file_data = unshuffle_bytes(file_data, entry.elem_size, entry.pad_len);
            }

            if (file_data.size() >= 4 && std::memcmp(file_data.data(), "L_WT", 4) == 0) {
                std::vector<uint8_t> tokenized_body(file_data.begin() + 4, file_data.end());
                std::vector<uint8_t> detokenized;
                if (detokenize_words(tokenized_body, detokenized)) {
                    file_data = detokenized;
                }
            } else if (file_data.size() >= 5 && std::memcmp(file_data.data(), "L_TOK", 5) == 0) {
                std::vector<uint8_t> tokenized_body(file_data.begin() + 5, file_data.end());
                std::vector<uint8_t> detokenized;
                if (detokenize_code(tokenized_body, detokenized)) {
                    file_data = detokenized;
                }
            }

            fs::path out_path = fs::path(dest_dir) / entry.rel_path;
            fs::create_directories(out_path.parent_path());
            std::ofstream outfile(out_path, std::ios::binary);
            outfile.write(reinterpret_cast<const char*>(file_data.data()), file_data.size());
            outfile.close();

            total_original_size += file_data.size();
            bytes_processed += entry.orig_size;
            if (m_progress_cb) {
                m_progress_cb(bytes_processed, total_orig_size, entry.rel_path);
            }
            result.num_files++;
        }

    } else { // Non-Solid Mode — Parallel decompression
        // Phase 1: Sequential read — gather all metadata + compressed payloads
        // (I/O is sequential; can't parallelize reads from a single archive file)
        struct FileEntry {
            std::string rel_path;
            uint64_t orig_size = 0;
            uint64_t comp_size = 0;
            int pad_len = 0;
            int elem_size = 1;
            int file_mode = 0;
            std::vector<uint8_t> comp_data;
        };

        std::vector<FileEntry> entries;
        entries.reserve(num_files);
        uint64_t total_orig_size = 0;

        for (uint64_t i = 0; i < num_files; ++i) {
            FileEntry fe;
            uint64_t path_len;
            if (!read_varint(archive, path_len)) {
                result.error_message = "Failed to read path_len";
                return result;
            }
            fe.rel_path.resize(static_cast<size_t>(path_len));
            archive.read(fe.rel_path.data(), path_len);

            if (!read_varint(archive, fe.orig_size) || !read_varint(archive, fe.comp_size)) {
                result.error_message = "Failed to read sizes";
                return result;
            }

            uint8_t pk = archive.get();
            unpack_pk(pk, fe.pad_len, fe.elem_size, fe.file_mode);

            // Guard against malformed archives
            uint64_t remaining_in_file = (file_size - 8) - static_cast<uint64_t>(archive.tellg());
            if (fe.comp_size > remaining_in_file) {
                result.error_message = "Corrupted archive: comp_size exceeds remaining file data for: " + fe.rel_path;
                return result;
            }

            fe.comp_data.resize(static_cast<size_t>(fe.comp_size));
            archive.read(reinterpret_cast<char*>(fe.comp_data.data()), fe.comp_size);
            total_orig_size += fe.orig_size;
            entries.push_back(std::move(fe));
        }

        // Phase 2: Parallel decompress + write using std::async thread pool
        const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
        struct DecompResult {
            bool success = false;
            std::string error;
            std::vector<uint8_t> file_data;
            std::string rel_path;
            uint64_t orig_size = 0;
        };

        std::vector<DecompResult> dresults(entries.size());
        std::atomic<uint64_t> atomic_bytes{0};
        std::mutex decomp_progress_mutex;

        auto decompress_one = [&](size_t idx, void* worker_dctx) {
            DecompResult& dr = dresults[idx];
            const FileEntry& fe = entries[idx];
            dr.rel_path = fe.rel_path;
            dr.orig_size = fe.orig_size;

            if (fe.file_mode == 3) {
                std::vector<uint8_t> raw_block;
                if (decompress_zstd_unknown_size(fe.comp_data, raw_block, {}, worker_dctx)) {
                    if (raw_block.size() >= 4) {
                        int p_idx = 0;
                        std::memcpy(&p_idx, raw_block.data(), 4);
                        std::vector<uint8_t> rle_bytes(raw_block.begin() + 4, raw_block.end());
                        std::vector<uint8_t> mtf_bytes;
                        if (rle_decode(rle_bytes, mtf_bytes)) {
                            std::vector<uint8_t> bwt_bytes;
                            if (mtf_decode(mtf_bytes, bwt_bytes)) {
                                std::vector<uint8_t> tokenized;
                                if (bwt_decode(bwt_bytes, tokenized, p_idx)) {
                                    if (!detokenize_words(tokenized, dr.file_data)) {
                                        dr.error = "Failed word detokenize for file: " + fe.rel_path;
                                        return;
                                    }
                                } else { dr.error = "Failed BWT decode for file: " + fe.rel_path; return; }
                            } else { dr.error = "Failed MTF decode for file: " + fe.rel_path; return; }
                        } else { dr.error = "Failed RLE decode for file: " + fe.rel_path; return; }
                    } else { dr.error = "Corrupted BWT block for file: " + fe.rel_path; return; }
                } else { dr.error = "Failed Zstd decompression for BWT file: " + fe.rel_path; return; }
            } else if (fe.file_mode == 2) {
                if (!decompress_word_token(fe.comp_data, dr.file_data, fe.orig_size)) {
                    dr.error = "Failed Word-Token decompression of file: " + fe.rel_path;
                    return;
                }
            } else if (fe.file_mode == 8 || (!fe.comp_data.empty() && fe.comp_data[0] == 0xAA)) {
                // Patent Claims 6-10: PPM+Hebbian range-coded decompression.
                // Strip the 0xAA mode marker byte written during compression.
                bool ppm_ok = false;
                if (!fe.comp_data.empty() && fe.comp_data[0] == 0xAA) {
                    std::vector<uint8_t> ppm_payload(fe.comp_data.begin() + 1, fe.comp_data.end());
                    ppm_ok = decompress_ppm_hebbian(ppm_payload, dr.file_data, fe.orig_size);
                }
                if (!ppm_ok) {
                    if (!decompress_zstd(fe.comp_data, dr.file_data, fe.orig_size, global_dict_data, worker_dctx)) {
                        if (!decompress_brotli(fe.comp_data, dr.file_data, fe.orig_size)) {
                            if (fe.comp_data.size() == fe.orig_size) {
                                dr.file_data = fe.comp_data;
                            } else {
                                dr.error = "Failed PPM+Hebbian decompression for: " + fe.rel_path;
                                return;
                            }
                        }
                    }
                }
            } else {
                if (!decompress_zstd(fe.comp_data, dr.file_data, fe.orig_size, global_dict_data, worker_dctx)) {
                    if (!decompress_brotli(fe.comp_data, dr.file_data, fe.orig_size)) {
                        bool ppm_ok = false;
                        if (!fe.comp_data.empty() && fe.comp_data[0] == 0xAA) {
                            std::vector<uint8_t> ppm_payload(fe.comp_data.begin() + 1, fe.comp_data.end());
                            ppm_ok = decompress_ppm_hebbian(ppm_payload, dr.file_data, fe.orig_size);
                        }
                        if (!ppm_ok) {
                            if (fe.comp_data.size() == fe.orig_size) {
                                dr.file_data = fe.comp_data;
                            } else {
                                dr.error = "Failed decompression of file: " + fe.rel_path;
                                return;
                            }
                        }
                    }
                }
            }

            if (fe.file_mode == 4) {
                dr.file_data = unshuffle_bytes(dr.file_data, fe.elem_size, fe.pad_len);
            }

            if (dr.file_data.size() >= 4 && std::memcmp(dr.file_data.data(), "L_WT", 4) == 0) {
                std::vector<uint8_t> tokenized_body(dr.file_data.begin() + 4, dr.file_data.end());
                std::vector<uint8_t> detokenized;
                if (detokenize_words(tokenized_body, detokenized)) {
                    dr.file_data = std::move(detokenized);
                }
            } else if (dr.file_data.size() >= 5 && std::memcmp(dr.file_data.data(), "L_TOK", 5) == 0) {
                std::vector<uint8_t> tokenized_body(dr.file_data.begin() + 5, dr.file_data.end());
                std::vector<uint8_t> detokenized;
                if (detokenize_code(tokenized_body, detokenized)) {
                    dr.file_data = std::move(detokenized);
                }
            }

            dr.success = true;
            uint64_t done = atomic_bytes.fetch_add(fe.orig_size) + fe.orig_size;
            if (m_progress_cb) {
                std::lock_guard<std::mutex> lock(decomp_progress_mutex);
                m_progress_cb(done, total_orig_size, fe.rel_path);
            }
        };

        // Launch parallel decompression with persistent worker threads
        const unsigned actual_workers = std::min<unsigned>(hw_threads, static_cast<unsigned>(entries.size()));
        std::atomic<size_t> file_cursor{0};
        std::vector<std::thread> workers;
        workers.reserve(actual_workers);
        for (unsigned t = 0; t < actual_workers; ++t) {
            workers.emplace_back([&]() {
                ZSTD_DCtx* worker_dctx = ZSTD_createDCtx();
                while (true) {
                    size_t i = file_cursor.fetch_add(1);
                    if (i >= entries.size()) break;
                    decompress_one(i, worker_dctx);
                }
                if (worker_dctx) ZSTD_freeDCtx(worker_dctx);
            });
        }
        for (auto& w : workers) {
            w.join();
        }

        // Sequential file write pass (preserves ordering, creates directories)
        for (size_t idx = 0; idx < entries.size(); ++idx) {
            DecompResult& dr = dresults[idx];
            if (!dr.success) {
                result.error_message = dr.error.empty() ? ("Decompression failed: " + dr.rel_path) : dr.error;
                return result;
            }

            fs::path out_path = fs::path(dest_dir) / dr.rel_path;
            fs::create_directories(out_path.parent_path());
            std::ofstream outfile(out_path, std::ios::binary);
            outfile.write(reinterpret_cast<const char*>(dr.file_data.data()), dr.file_data.size());
            outfile.close();

            total_original_size += dr.file_data.size();
            result.num_files++;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    result.total_original = total_original_size;
    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();
    result.success = true;
    return result;
}

bool LatticeEngine::deduplicate_data(const std::vector<uint8_t>& input_data,
                                     size_t block_size,
                                     std::vector<uint8_t>& unique_data,
                                     std::vector<uint8_t>& match_map_data) {
    if (input_data.empty() || block_size == 0) return false;
    size_t num_blocks = input_data.size() / block_size;
    unique_data.reserve(input_data.size());

    auto compute_block_hash = [](const uint8_t* p, size_t len) -> uint64_t {
        uint64_t hash = 0xFFFFFFFFULL;
    #if defined(__SSE4_2__) || defined(_MSC_VER)
        size_t rem = len;
        for (; rem >= 8; rem -= 8, p += 8) {
            uint64_t word; std::memcpy(&word, p, 8);
            hash = _mm_crc32_u64(hash, word);
        }
        for (; rem > 0; --rem, ++p)
            hash = _mm_crc32_u8((uint32_t)hash, *p);
    #else
        // FNV-1a 64-bit fallback
        hash = 14695981039346656037ULL;
        for (size_t i = 0; i < len; ++i) {
            hash ^= p[i];
            hash *= 1099511628211ULL;
        }
    #endif
        return hash;
    };

    std::unordered_map<uint64_t, uint32_t> hash_table;
    hash_table.reserve(num_blocks);

    write_varint_mem(match_map_data, block_size);
    write_varint_mem(match_map_data, num_blocks);

    for (uint32_t i = 0; i < num_blocks; ++i) {
        const uint8_t* block_ptr = input_data.data() + i * block_size;
        uint64_t h = compute_block_hash(block_ptr, block_size);

        auto it = hash_table.find(h);
        bool found_dup = false;
        uint32_t dup_idx = 0;

        if (it != hash_table.end()) {
            const uint8_t* dup_ptr = input_data.data() + it->second * block_size;
            if (std::memcmp(block_ptr, dup_ptr, block_size) == 0) {
                found_dup = true;
                dup_idx = it->second;
            }
        }

        if (found_dup) {
            match_map_data.push_back(1);
            write_varint_mem(match_map_data, dup_idx);
        } else {
            match_map_data.push_back(0);
            unique_data.insert(unique_data.end(), block_ptr, block_ptr + block_size);
            hash_table[h] = i;
        }
    }
    return true;
}

bool LatticeEngine::reduplicate_data(const std::vector<uint8_t>& dedup_block,
                                     std::vector<uint8_t>& output_data) {
    size_t offset = 0;
    uint64_t block_size;
    if (!read_varint_mem(dedup_block.data(), dedup_block.size(), offset, block_size)) {
        return false;
    }
    uint64_t num_blocks;
    if (!read_varint_mem(dedup_block.data(), dedup_block.size(), offset, num_blocks)) {
        return false;
    }

    size_t temp_offset = offset;
    size_t num_unique_blocks = 0;
    for (uint64_t i = 0; i < num_blocks; ++i) {
        if (temp_offset >= dedup_block.size()) return false;
        uint8_t flag = dedup_block[temp_offset++];
        if (flag == 0) {
            num_unique_blocks++;
        } else if (flag == 1) {
            uint64_t dup_idx;
            if (!read_varint_mem(dedup_block.data(), dedup_block.size(), temp_offset, dup_idx)) {
                return false;
            }
        } else {
            return false;
        }
    }

    size_t unique_data_start = temp_offset;
    size_t expected_unique_size = num_unique_blocks * block_size;
    if (unique_data_start + expected_unique_size > dedup_block.size()) {
        return false;
    }

    output_data.resize(num_blocks * block_size);
    size_t unique_offset = unique_data_start;

    for (uint64_t i = 0; i < num_blocks; ++i) {
        uint8_t flag = dedup_block[offset++];
        uint8_t* target_ptr = output_data.data() + i * block_size;

        if (flag == 0) {
            std::memcpy(target_ptr, dedup_block.data() + unique_offset, block_size);
            unique_offset += block_size;
        } else {
            uint64_t dup_idx;
            read_varint_mem(dedup_block.data(), dedup_block.size(), offset, dup_idx);
            if (dup_idx >= i) {
                return false;
            }
            const uint8_t* src_ptr = output_data.data() + dup_idx * block_size;
            std::memcpy(target_ptr, src_ptr, block_size);
        }
    }

    return true;
}

} // namespace lattice
