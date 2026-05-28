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
#include <unordered_set>
#include <algorithm>
#include <zstd.h>
#include <brotli/encode.h>
#include <brotli/decode.h>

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
        
        return (pad_len & 0x03) | (elem_code << 2) | (0 << 4) | (file_mode << 5);
    }

    void unpack_pk(uint8_t pk, int& pad_len, int& elem_size, int& file_mode) {
        pad_len = pk & 0x03;
        int elem_code = (pk >> 2) & 0x03;
        if (elem_code == 0) elem_size = 1;
        else if (elem_code == 1) elem_size = 2;
        else if (elem_code == 2) elem_size = 4;
        else if (elem_code == 3) elem_size = 3;
        
        file_mode = (pk >> 5) & 0x07;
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
            // Low lane contributes 4 bytes to each of 4 columns
            for (int col = 0; col < 4; col++) {
                for (int e = 0; e < 4; e++) {
                    dst[col * col_size + base_elem + e] = tmp[col * 4 + e];
                }
            }
            // High lane
            for (int col = 0; col < 4; col++) {
                for (int e = 0; e < 4; e++) {
                    dst[col * col_size + base_elem + 4 + e] = tmp[16 + col * 4 + e];
                }
            }
        }

        // Handle remaining elements with scalar
        for (size_t i = simd_elements; i < num_elements; i++) {
            for (int col = 0; col < 4; col++) {
                dst[col * col_size + i] = effective_src[i * 4 + col];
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
            // Low lane: 8 low bytes + 8 high bytes
            for (int e = 0; e < 8; e++) {
                dst[0 * col_size + base_elem + e] = tmp[e];        // low bytes
                dst[1 * col_size + base_elem + e] = tmp[8 + e];    // high bytes
            }
            // High lane
            for (int e = 0; e < 8; e++) {
                dst[0 * col_size + base_elem + 8 + e] = tmp[16 + e];
                dst[1 * col_size + base_elem + 8 + e] = tmp[24 + e];
            }
        }

        for (size_t i = simd_elements; i < num_elements; i++) {
            for (int col = 0; col < 2; col++) {
                dst[col * col_size + i] = effective_src[i * 2 + col];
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
            dst[i * element_size + col] = src[col * col_size + i];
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

    // Column-major transposition: dst[col * num_elements + row] = src[row * elem_size + col]
    for (size_t i = 0; i < num_elements; i++) {
        for (int col = 0; col < element_size; col++) {
            dst[col * num_elements + i] = effective_src[i * element_size + col];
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
            dst[i * element_size + col] = src[col * col_size + i];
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
    // After transposition, the first column (lowest mantissa bytes) occupies
    // bytes [0, len/element_size). We zero this entire region.
    size_t col_size = len / element_size;
    size_t i = 0;

    // Patent Claim 2+4: Combined SIMD zeroing using _mm256_and_si256
    // with a zero vector — processes 32 bytes per cycle
    __m256i zero = _mm256_setzero_si256();
    for (; i + 32 <= col_size; i += 32) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(transposed_data + i), zero);
    }

    // Scalar tail
    for (; i < col_size; i++) {
        transposed_data[i] = 0;
    }
#else
    mask_scalar(transposed_data, len, element_size);
#endif
}

void MantissaMasker::mask_scalar(uint8_t* transposed_data, size_t len,
                                  int element_size) {
    size_t col_size = len / element_size;
    std::memset(transposed_data, 0, col_size);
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
    // Patent Claim 6: FNV-1a hash for O(1) context lookup (right-to-left)
    uint64_t hash = 0xcbf29ce484222325ULL; // FNV offset basis
    for (int i = len - 1; i >= 0; i--) {
        hash ^= data[i];
        hash *= 0x100000001b3ULL;
    }
    hash ^= static_cast<uint64_t>(order);
    hash *= 0x100000001b3ULL;
    return hash;
}

int SuffixTreeMixer::predict(const uint8_t* context, int context_len,
                              float* probs_out) {
    // Patent Claim 6: Multi-order prediction, optimized search order 1 upwards
    int matched_order = 0;
    auto matched_it = m_context_table.end();
    int max_to_check = std::min(context_len, m_max_order);

    for (int order = 1; order <= max_to_check; order++) {
        const uint8_t* ctx_start = context + (context_len - order);
        uint64_t hash = context_hash(ctx_start, order, order);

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
    // Patent Claim 7: Update counts across all applicable orders
    for (int order = 1; order <= std::min(context_len, m_max_order); order++) {
        const uint8_t* ctx_start = context + (context_len - order);
        uint64_t hash = context_hash(ctx_start, order, order);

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
    // Standard CRC-32 (ISO 3309)
    uint32_t crc = 0xFFFFFFFF;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int j = 0; j < 8; j++) {
            crc = (crc >> 1) ^ (0xEDB88320 & (-(crc & 1)));
        }
    }
    return crc ^ 0xFFFFFFFF;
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
            if (it->is_directory()) {
                std::string filename = it->path().filename().string();
                if (filename == ".git" || filename == "node_modules" || filename == ".venv" || 
                    filename == "venv" || filename == ".vs" || filename == "build" || filename == "dist" || 
                    filename == "local_dataset" || filename == "__pycache__") {
                    std::cout << "[Scanner] Skipping ignored directory: " << it->path().string() << std::endl;
                    it.disable_recursion_pending();
                    continue;
                }
            } else if (it->is_regular_file()) {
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
                                    int element_size, bool vl_mode,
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
    static const std::unordered_map<std::string, int> static_map = []() {
        std::unordered_map<std::string, int> m;
        for (int i = 0; i < STATIC_VOCAB_SIZE; ++i) {
            m[STATIC_VOCAB_WORDS[i]] = i;
        }
        return m;
    }();

    output.clear();
    output.reserve(input.size());

    size_t i = 0;
    size_t n = input.size();

    while (i < n) {
        uint8_t c = input[i];
        bool is_alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');

        if (is_alpha) {
            size_t start = i;
            while (i < n) {
                uint8_t curr = input[i];
                if ((curr >= 'a' && curr <= 'z') || (curr >= 'A' && curr <= 'Z')) {
                    i++;
                } else {
                    break;
                }
            }
            std::string word(input.begin() + start, input.begin() + i);
            
            std::string plow = word;
            for (char& ch : plow) {
                if (ch >= 'A' && ch <= 'Z') ch = ch - 'A' + 'a';
            }

            auto it = static_map.find(plow);
            if (it != static_map.end()) {
                int token_id = it->second;

                bool all_upper = true;
                bool all_lower = true;
                bool rest_lower = true;
                
                for (size_t char_idx = 0; char_idx < word.size(); ++char_idx) {
                    char ch = word[char_idx];
                    if (ch >= 'a' && ch <= 'z') {
                        all_upper = false;
                    } else if (ch >= 'A' && ch <= 'Z') {
                        all_lower = false;
                        if (char_idx > 0) {
                            rest_lower = false;
                        }
                    }
                }

                int case_type = -1;
                if (all_lower) {
                    case_type = 0;
                } else if (all_upper) {
                    case_type = 1;
                } else if ((word[0] >= 'A' && word[0] <= 'Z') && rest_lower) {
                    case_type = 2;
                }

                if (case_type != -1) {
                    token_id |= (case_type << 13);
                    output.push_back(0x80 | (token_id >> 8));
                    output.push_back(token_id & 0xFF);
                } else {
                    output.insert(output.end(), word.begin(), word.end());
                }
            } else {
                output.insert(output.end(), word.begin(), word.end());
            }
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

bool LatticeEngine::bwt_encode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, int& primary_idx) {
    int n = input.size();
    if (n == 0) {
        output.clear();
        primary_idx = 0;
        return true;
    }
    std::vector<int> ranks(n);
    for (int i = 0; i < n; ++i) ranks[i] = input[i];
    
    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    
    for (int k = 1; k < n; k *= 2) {
        auto comp = [&](int a, int b) {
            if (ranks[a] != ranks[b]) return ranks[a] < ranks[b];
            int next_a = ranks[(a + k) % n];
            int next_b = ranks[(b + k) % n];
            return next_a < next_b;
        };
        std::stable_sort(indices.begin(), indices.end(), comp);
        
        std::vector<int> new_ranks(n);
        new_ranks[indices[0]] = 0;
        int r = 0;
        for (int i = 1; i < n; ++i) {
            if (comp(indices[i-1], indices[i])) {
                r++;
            }
            new_ranks[indices[i]] = r;
        }
        ranks = new_ranks;
        if (r == n - 1) break;
    }
    
    output.resize(n);
    primary_idx = 0;
    for (int i = 0; i < n; ++i) {
        int idx = indices[i];
        output[i] = input[(idx - 1 + n) % n];
        if (idx == 0) {
            primary_idx = i;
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
    std::vector<uint8_t> symbols(256);
    for (int i = 0; i < 256; ++i) symbols[i] = i;
    
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        uint8_t b = input[i];
        int idx = 0;
        while (idx < 256 && symbols[idx] != b) idx++;
        if (idx == 256) return false;
        output[i] = idx;
        for (int j = idx; j > 0; --j) {
            symbols[j] = symbols[j-1];
        }
        symbols[0] = b;
    }
    return true;
}

bool LatticeEngine::mtf_decode(const std::vector<uint8_t>& input, std::vector<uint8_t>& output) {
    std::vector<uint8_t> symbols(256);
    for (int i = 0; i < 256; ++i) symbols[i] = i;
    
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        uint8_t idx = input[i];
        uint8_t b = symbols[idx];
        output[i] = b;
        for (int j = idx; j > 0; --j) {
            symbols[j] = symbols[j-1];
        }
        symbols[0] = b;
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

std::pair<std::vector<uint8_t>, int> LatticeEngine::shuffle_bytes(const std::vector<uint8_t>& data, int element_size) {
    size_t n = data.size();
    if (n == 0) return {{}, 0};
    int pad_len = (element_size - (n % element_size)) % element_size;
    std::vector<uint8_t> padded_data = data;
    if (pad_len > 0) {
        padded_data.insert(padded_data.end(), pad_len, 0);
    }

    std::vector<uint8_t> shuffled(padded_data.size());
    m_transposer.transpose(padded_data.data(), shuffled.data(), padded_data.size(), element_size);

    std::vector<uint8_t> prefix;
    if (element_size == 1) prefix = {2, 2};
    else if (element_size == 2) prefix = {2, 2};
    else if (element_size == 3) prefix = {3, 3, 3};
    else if (element_size == 4) prefix = {4, 0, 0, 0};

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

    std::vector<uint8_t> shuffled(data.begin() + offset, data.end());
    std::vector<uint8_t> unshuffled(shuffled.size());

    m_transposer.untranspose(shuffled.data(), unshuffled.data(), shuffled.size(), element_size);

    if (pad_len > 0 && unshuffled.size() >= static_cast<size_t>(pad_len)) {
        unshuffled.resize(unshuffled.size() - pad_len);
    }
    return unshuffled;
}

std::pair<int, int> LatticeEngine::choose_file_mode(const std::string& full_path, const std::string& rel_path, bool virtually_lossless) {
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
               ext == ".bin" || ext == ".ckpt" || ext == ".h5" || ext == ".tflite") {
        return {4, 4}; // float32 weights transposition (elem_size = 4)
    }

    if (ext == ".py" || ext == ".cpp" || ext == ".h" || ext == ".java" || ext == ".js" ||
        ext == ".ts" || ext == ".html" || ext == ".css" || ext == ".c" || ext == ".json" ||
        ext == ".md" || ext == ".txt" || ext == ".csv" || ext == ".xml" || ext == ".yaml" ||
        ext == ".yml" || ext == ".ini" || ext == ".toml" || ext == ".log" || ext == ".sh" ||
        ext == ".bat" || ext == ".ps1") {
        return {2, 1}; // Route to Word-Token Coder mode
    } else if (ext == ".jpg" || ext == ".jpeg") {
        return {4, 1};
    } else {
        return {0, 1};
    }
}

std::pair<std::vector<uint8_t>, int> LatticeEngine::mask_and_shuffle(const std::vector<uint8_t>& data, const std::string& ext, int elem_size, bool virtually_lossless) {
    if (!virtually_lossless) {
        return shuffle_bytes(data, elem_size);
    }

    std::vector<uint8_t> arr = data;
    size_t n = arr.size();

    if (ext == ".wav") {
        if (n > 44) {
            for (size_t i = 44; i < n; i += 2) {
                arr[i] &= 0xF0;
            }
        }
        return shuffle_bytes(arr, elem_size);
    } else if (ext == ".bmp" || ext == ".raw_video" || ext == ".yuv") {
        size_t header_len = (ext == ".bmp") ? 54 : 0;
        if (n > header_len) {
            for (size_t i = header_len; i < n; ++i) {
                arr[i] &= 0xF8;
            }
        }
        return shuffle_bytes(arr, elem_size);
    } else if (ext == ".pt" || ext == ".pth" || ext == ".onnx" || ext == ".safetensors" ||
               ext == ".bin" || ext == ".ckpt" || ext == ".h5" || ext == ".tflite") {
        for (size_t i = 0; i < n; i += 4) {
            arr[i] = 0;
        }
        return shuffle_bytes(arr, elem_size);
    } else {
        return shuffle_bytes(data, elem_size);
    }
}

bool LatticeEngine::compress_zstd(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, int level, const std::vector<uint8_t>& dict) {
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    if (!cctx) return false;

    size_t max_size = ZSTD_compressBound(input.size());
    output.resize(max_size);

    size_t comp_size;
    if (!dict.empty()) {
        comp_size = ZSTD_compress_usingDict(cctx, output.data(), output.size(), input.data(), input.size(), dict.data(), dict.size(), level);
    } else {
        comp_size = ZSTD_compressCCtx(cctx, output.data(), output.size(), input.data(), input.size(), level);
    }

    ZSTD_freeCCtx(cctx);

    if (ZSTD_isError(comp_size)) {
        return false;
    }

    output.resize(comp_size);
    return true;
}

bool LatticeEngine::decompress_zstd(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, size_t original_size, const std::vector<uint8_t>& dict) {
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) return false;

    output.resize(original_size);

    size_t decomp_size;
    if (!dict.empty()) {
        decomp_size = ZSTD_decompress_usingDict(dctx, output.data(), output.size(), input.data(), input.size(), dict.data(), dict.size());
    } else {
        decomp_size = ZSTD_decompressDCtx(dctx, output.data(), output.size(), input.data(), input.size());
    }

    ZSTD_freeDCtx(dctx);

    if (ZSTD_isError(decomp_size)) {
        return false;
    }

    output.resize(decomp_size);
    return true;
}

bool LatticeEngine::decompress_zstd_unknown_size(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, const std::vector<uint8_t>& dict) {
    unsigned long long decomp_size_est = ZSTD_getFrameContentSize(input.data(), input.size());
    if (decomp_size_est != ZSTD_CONTENTSIZE_ERROR && decomp_size_est != ZSTD_CONTENTSIZE_UNKNOWN) {
        return decompress_zstd(input, output, static_cast<size_t>(decomp_size_est), dict);
    }

    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) return false;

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
                ZSTD_freeDCtx(dctx);
                return false;
            }
            buffer_size *= 2;
            output.resize(buffer_size);
        } else {
            break;
        }
    }

    ZSTD_freeDCtx(dctx);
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
    m_ppm_mixer.reset();
    m_adapter.reset();

    rangecoder::RangeEncoder encoder;
    PPMHebbianModel ppm_model;
    std::vector<uint8_t> context_buf;

    uint64_t unigram_counts[256];
    for (int j = 0; j < 256; ++j) unigram_counts[j] = 1;
    uint64_t total_unigram_count = 256;

    for (size_t idx = 0; idx < input.size(); ++idx) {
        uint8_t actual_byte = input[idx];
        
        float dynamic_probs[256];
        float inv_total = 1.0f / static_cast<float>(total_unigram_count);
        for (int j = 0; j < 256; ++j) {
            dynamic_probs[j] = static_cast<float>(unigram_counts[j]) * inv_total;
        }

        float ppm_probs[256];
        int matched_order = m_ppm_mixer.predict(context_buf.data(), static_cast<int>(context_buf.size()), ppm_probs);

        float blended_probs[256];
        m_ppm_mixer.ensemble(dynamic_probs, ppm_probs, matched_order, 16, blended_probs);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = context_buf.data() + context_buf.size() - matched_order;
            m_adapter.adapt(blended_probs, ctx_ptr, matched_order);
        }

        ppm_model.update_probs(blended_probs);
        encoder.encode(ppm_model, actual_byte);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = context_buf.data() + context_buf.size() - matched_order;
            m_adapter.update(ctx_ptr, matched_order, actual_byte, blended_probs, 0.0f);
        }
        m_ppm_mixer.update(context_buf.data(), static_cast<int>(context_buf.size()), actual_byte);

        unigram_counts[actual_byte]++;
        total_unigram_count++;

        context_buf.push_back(actual_byte);
        if (context_buf.size() > 256) {
            context_buf.erase(context_buf.begin());
        }
    }

    output = encoder.finish();
    return true;
}

bool LatticeEngine::decompress_ppm_hebbian(const std::vector<uint8_t>& input, std::vector<uint8_t>& output, size_t original_size) {
    m_ppm_mixer.reset();
    m_adapter.reset();

    rangecoder::RangeDecoder decoder;
    decoder.start(input);
    PPMHebbianModel ppm_model;
    std::vector<uint8_t> context_buf;

    output.clear();
    output.reserve(original_size);

    uint64_t unigram_counts[256];
    for (int j = 0; j < 256; ++j) unigram_counts[j] = 1;
    uint64_t total_unigram_count = 256;

    for (size_t idx = 0; idx < original_size; ++idx) {
        float dynamic_probs[256];
        float inv_total = 1.0f / static_cast<float>(total_unigram_count);
        for (int j = 0; j < 256; ++j) {
            dynamic_probs[j] = static_cast<float>(unigram_counts[j]) * inv_total;
        }

        float ppm_probs[256];
        int matched_order = m_ppm_mixer.predict(context_buf.data(), static_cast<int>(context_buf.size()), ppm_probs);

        float blended_probs[256];
        m_ppm_mixer.ensemble(dynamic_probs, ppm_probs, matched_order, 16, blended_probs);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = context_buf.data() + context_buf.size() - matched_order;
            m_adapter.adapt(blended_probs, ctx_ptr, matched_order);
        }

        ppm_model.update_probs(blended_probs);
        int decoded_sym = decoder.decode(ppm_model);
        if (decoded_sym < 0 || decoded_sym > 255) {
            return false; // Decode error
        }
        uint8_t actual_byte = static_cast<uint8_t>(decoded_sym);
        output.push_back(actual_byte);

        if (matched_order > 0) {
            const uint8_t* ctx_ptr = context_buf.data() + context_buf.size() - matched_order;
            m_adapter.update(ctx_ptr, matched_order, actual_byte, blended_probs, 0.0f);
        }
        m_ppm_mixer.update(context_buf.data(), static_cast<int>(context_buf.size()), actual_byte);

        unigram_counts[actual_byte]++;
        total_unigram_count++;

        context_buf.push_back(actual_byte);
        if (context_buf.size() > 256) {
            context_buf.erase(context_buf.begin());
        }
    }

    return true;
}


CompressResult LatticeEngine::compress(const char* input_path,
                                       const char* output_path,
                                       bool virtually_lossless, bool solid,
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

    // Gather dictionary samples (limit to max 100 files for high speed)
    std::vector<std::vector<uint8_t>> dict_samples;
    uint64_t total_text_size = 0;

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

    // Write magic: "LAT!" (4 bytes)
    archive.write(reinterpret_cast<const char*>(MAGIC), 4);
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
        std::vector<std::vector<uint8_t>> solid_list;
        std::vector<uint8_t> index_buf;

        for (size_t idx = 0; idx < files.size(); ++idx) {
            const auto& [abs_path, rel_path] = files[idx];
            std::ifstream f(abs_path, std::ios::binary);
            std::vector<uint8_t> file_data(
                (std::istreambuf_iterator<char>(f)),
                std::istreambuf_iterator<char>());
            f.close();

            std::string ext;
            auto dot = rel_path.rfind('.');
            if (dot != std::string::npos) {
                ext = rel_path.substr(dot);
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            }

            auto [file_mode, elem_size] = choose_file_mode(abs_path, rel_path, virtually_lossless);

            bool is_text_file = (file_mode == 2);
            if (is_text_file) {
                std::vector<uint8_t> tokenized;
                if (tokenize_words(file_data, tokenized)) {
                    std::vector<uint8_t> tok_data = {'L', '_', 'W', 'T'};
                    tok_data.insert(tok_data.end(), tokenized.begin(), tokenized.end());
                    
                    std::vector<uint8_t> comp_tok, comp_orig;
                    static const std::vector<uint8_t> static_dict_vector(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
                    if (compress_zstd(tok_data, comp_tok, 3, static_dict_vector) && compress_zstd(file_data, comp_orig, 3)) {
                        if (comp_tok.size() < comp_orig.size()) {
                            file_data = tok_data;
                        }
                    }
                }
            }

            uint64_t orig_size = file_data.size();
            int pad_len = 0;

            std::vector<uint8_t> processed_data;
            if (file_mode == 4) {
                auto [pd, pl] = mask_and_shuffle(file_data, ext, elem_size, virtually_lossless);
                processed_data = pd;
                pad_len = pl;
                orig_size = processed_data.size();
            } else {
                processed_data = file_data;
            }

            solid_list.push_back(processed_data);

            write_varint_mem(index_buf, rel_path.size());
            index_buf.insert(index_buf.end(), rel_path.begin(), rel_path.end());
            write_varint_mem(index_buf, orig_size);

            uint8_t pk = pack_pk(pad_len, elem_size, file_mode);
            index_buf.push_back(pk);

            bytes_processed += file_data.size();
            if (m_progress_cb) {
                m_progress_cb(bytes_processed, total_original_size, rel_path);
            }
        }

        std::vector<uint8_t> all_data;
        for (const auto& chunk : solid_list) {
            all_data.insert(all_data.end(), chunk.begin(), chunk.end());
        }

        std::vector<uint8_t> comp_zstd_data;
        int zstd_level;
        if (fast_mode) {
            zstd_level = 1;
        } else if (best_mode) {
            zstd_level = (all_data.size() < 20 * 1024 * 1024) ? 22 : 17;
        } else {
            zstd_level = 6; // Balanced default
        }
        
        std::vector<uint8_t> dict_to_use = global_dict_data;
        if (dict_to_use.empty()) {
            dict_to_use.assign(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
        }
        bool has_zstd = compress_zstd(all_data, comp_zstd_data, zstd_level, dict_to_use);

        std::vector<uint8_t> comp_brotli_data;
        bool has_brotli = false;
        if (!fast_mode && all_data.size() < 30 * 1024 * 1024) { // Skip Brotli in fast mode
            int brotli_quality = best_mode ? ((all_data.size() < 2 * 1024 * 1024) ? 11 : 9) : 5;
            has_brotli = compress_brotli(all_data, comp_brotli_data, brotli_quality);
        }

        std::vector<uint8_t> comp_bwt;
        if (!fast_mode && all_data.size() >= 4096 && all_data.size() <= 1500000) { // Skip BWT in fast mode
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
                        compress_zstd(bwt_payload, comp_bwt, best_mode ? 22 : 6);
                    }
                }
            }
        }

        std::vector<uint8_t> comp_data;
        if (!comp_bwt.empty() && comp_bwt.size() < comp_zstd_data.size() && (!has_brotli || comp_bwt.size() < comp_brotli_data.size())) {
            comp_data = std::move(comp_bwt);
            mode_flag = 7;
        } else if (has_brotli && comp_brotli_data.size() < comp_zstd_data.size()) {
            comp_data = std::move(comp_brotli_data);
            mode_flag = 6;
        } else if (has_zstd) {
            comp_data = std::move(comp_zstd_data);
            mode_flag = 6;
        } else {
            result.error_message = "Failed solid block compression (Zstd and Brotli failed)";
            return result;
        }

        std::streampos curr_pos = archive.tellp();
        archive.seekp(mode_flag_pos);
        archive.put(static_cast<char>(mode_flag));
        archive.seekp(curr_pos);

        write_varint(archive, index_buf.size());
        archive.write(reinterpret_cast<const char*>(index_buf.data()), index_buf.size());
        archive.write(reinterpret_cast<const char*>(comp_data.data()), comp_data.size());

    } else { // Non-Solid Mode
        for (size_t idx = 0; idx < files.size(); ++idx) {
            const auto& [abs_path, rel_path] = files[idx];
            std::ifstream f(abs_path, std::ios::binary);
            std::vector<uint8_t> file_data(
                (std::istreambuf_iterator<char>(f)),
                std::istreambuf_iterator<char>());
            f.close();

            std::string ext;
            auto dot = rel_path.rfind('.');
            if (dot != std::string::npos) {
                ext = rel_path.substr(dot);
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            }

            uint64_t orig_size = file_data.size();
            int pad_len = 0;
            auto [file_mode, elem_size] = choose_file_mode(abs_path, rel_path, virtually_lossless);

            std::vector<uint8_t> processed_data;
            if (file_mode == 4) {
                auto [pd, pl] = mask_and_shuffle(file_data, ext, elem_size, virtually_lossless);
                processed_data = pd;
                pad_len = pl;
                orig_size = processed_data.size();
            } else {
                processed_data = file_data;
            }

            std::vector<uint8_t> compressed_payload;
            if (file_mode == 2) {
                std::vector<uint8_t> tokenized;
                if (tokenize_words(processed_data, tokenized)) {
                    std::vector<uint8_t> comp_zstd_normal;
                    static const std::vector<uint8_t> static_dict_vector(STATIC_DICT_DATA, STATIC_DICT_DATA + STATIC_DICT_SIZE);
                    int z_level = fast_mode ? 1 : (best_mode ? 22 : 6);
                    if (compress_zstd(tokenized, comp_zstd_normal, z_level, static_dict_vector)) {
                        std::vector<uint8_t> comp_bwt;
                        if (!fast_mode && tokenized.size() >= 4096 && tokenized.size() <= 1500000) {
                            std::vector<uint8_t> bwt_data;
                            int bwt_p_idx = 0;
                            if (bwt_encode(tokenized, bwt_data, bwt_p_idx)) {
                                std::vector<uint8_t> mtf_data;
                                if (mtf_encode(bwt_data, mtf_data)) {
                                    std::vector<uint8_t> rle_data;
                                    if (rle_encode(mtf_data, rle_data)) {
                                        std::vector<uint8_t> bwt_payload(4);
                                        std::memcpy(bwt_payload.data(), &bwt_p_idx, 4);
                                        bwt_payload.insert(bwt_payload.end(), rle_data.begin(), rle_data.end());
                                        compress_zstd(bwt_payload, comp_bwt, best_mode ? 22 : 6);
                                    }
                                }
                            }
                        }
                        
                        if (!comp_bwt.empty() && comp_bwt.size() < comp_zstd_normal.size()) {
                            compressed_payload = std::move(comp_bwt);
                            file_mode = 3;
                        } else {
                            compressed_payload = std::move(comp_zstd_normal);
                            file_mode = 2;
                        }
                    } else {
                        result.error_message = "Failed Word-Token compression of file: " + rel_path;
                        return result;
                    }
                } else {
                    result.error_message = "Failed Word-Token tokenization of file: " + rel_path;
                    return result;
                }
            } else if (file_mode == 4) {
                std::vector<uint8_t> comp_zstd_payload;
                int tensor_zstd_level = fast_mode ? 1 : (best_mode ? 22 : 6);
                if (compress_zstd(processed_data, comp_zstd_payload, tensor_zstd_level)) {
                    compressed_payload = std::move(comp_zstd_payload);
                    if (!fast_mode && processed_data.size() < 10 * 1024 * 1024) {
                        std::vector<uint8_t> comp_brotli_payload;
                        int brotli_quality = best_mode ? 10 : 5;
                        if (compress_brotli(processed_data, comp_brotli_payload, brotli_quality)) {
                            if (comp_brotli_payload.size() < compressed_payload.size()) {
                                compressed_payload = std::move(comp_brotli_payload);
                            }
                        }
                    }
                } else {
                    result.error_message = "Failed compression of transposed file: " + rel_path;
                    return result;
                }
            } else {
                int comp_level = fast_mode ? 1 : (best_mode ? ((orig_size < 100 * 1024) ? 22 : ((orig_size < 10 * 1024 * 1024) ? 19 : 12)) : 6);
                std::vector<uint8_t> comp_zstd_payload;
                bool has_zstd = compress_zstd(processed_data, comp_zstd_payload, comp_level, global_dict_data);

                if (has_zstd) {
                    compressed_payload = std::move(comp_zstd_payload);
                    if (!fast_mode && orig_size < 10 * 1024 * 1024) {
                        std::vector<uint8_t> comp_brotli_payload;
                        int brotli_quality = best_mode ? ((orig_size < 100 * 1024) ? 11 : 9) : 5;
                        if (compress_brotli(processed_data, comp_brotli_payload, brotli_quality)) {
                            if (comp_brotli_payload.size() < compressed_payload.size()) {
                                compressed_payload = std::move(comp_brotli_payload);
                            }
                        }
                    }
                } else {
                    result.error_message = "Failed compression of file: " + rel_path + " (Zstd failed)";
                    return result;
                }
            }

            write_varint(archive, rel_path.size());
            archive.write(rel_path.c_str(), rel_path.size());
            write_varint(archive, orig_size);
            write_varint(archive, compressed_payload.size());

            uint8_t pk = pack_pk(pad_len, elem_size, file_mode);
            archive.put(static_cast<char>(pk));
            archive.write(reinterpret_cast<const char*>(compressed_payload.data()), compressed_payload.size());

            bytes_processed += file_data.size();
            if (m_progress_cb) {
                m_progress_cb(bytes_processed, total_original_size, rel_path);
            }
        }
    }

    archive.close();

    // Compute CRC32
    std::ifstream check_file(output_path, std::ios::binary);
    if (!check_file.is_open()) {
        result.error_message = "Failed to reopen archive to compute CRC32";
        return result;
    }
    uint32_t crc = 0xFFFFFFFF;
    std::vector<char> buffer(65536);
    while (check_file) {
        check_file.read(buffer.data(), buffer.size());
        std::streamsize bytes_read = check_file.gcount();
        if (bytes_read > 0) {
            for (std::streamsize i = 0; i < bytes_read; ++i) {
                uint8_t byte = static_cast<uint8_t>(buffer[i]);
                crc ^= byte;
                for (int j = 0; j < 8; j++) {
                    crc = (crc >> 1) ^ (0xEDB88320 & (-(crc & 1)));
                }
            }
        }
    }
    check_file.close();
    crc ^= 0xFFFFFFFF;

    // Append LCRC footer
    std::ofstream append_file(output_path, std::ios::binary | std::ios::app);
    if (!append_file.is_open()) {
        result.error_message = "Failed to append CRC32 footer";
        return result;
    }
    append_file.write("LCRC", 4);
    append_file.write(reinterpret_cast<const char*>(&crc), 4);
    append_file.close();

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

    // Compute CRC32 of payload
    archive.seekg(0, std::ios::beg);
    uint32_t computed_crc = 0xFFFFFFFF;
    std::vector<char> buffer(65536);
    uint64_t bytes_to_read = file_size - 8;
    while (bytes_to_read > 0) {
        size_t chunk = std::min(bytes_to_read, static_cast<uint64_t>(buffer.size()));
        archive.read(buffer.data(), chunk);
        std::streamsize read_bytes = archive.gcount();
        if (read_bytes <= 0) break;
        for (std::streamsize i = 0; i < read_bytes; ++i) {
            uint8_t byte = static_cast<uint8_t>(buffer[i]);
            computed_crc ^= byte;
            for (int j = 0; j < 8; j++) {
                computed_crc = (computed_crc >> 1) ^ (0xEDB88320 & (-(computed_crc & 1)));
            }
        }
        bytes_to_read -= read_bytes;
    }
    computed_crc ^= 0xFFFFFFFF;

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

    if (global_mode == 6 || global_mode == 7) { // Solid Mode
        uint64_t idx_len;
        if (!read_varint(archive, idx_len)) {
            result.error_message = "Failed to read index length";
            return result;
        }

        std::vector<uint8_t> index_buf(idx_len);
        archive.read(reinterpret_cast<char*>(index_buf.data()), idx_len);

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

        std::vector<uint8_t> all_data;
        if (global_mode == 7) {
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
                            if (!bwt_decode(bwt_bytes, all_data, p_idx)) {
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
            if (!decompress_zstd(comp_data, all_data, total_orig_size, dict_to_use)) {
                if (!decompress_brotli(comp_data, all_data, total_orig_size)) {
                    if (comp_data.size() == total_orig_size) {
                        all_data = comp_data;
                    } else {
                        result.error_message = "Failed to decompress solid block (Zstd, Brotli, and Raw fallback failed)";
                        return result;
                    }
                }
            }
        }

        size_t all_offset = 0;
        for (size_t idx = 0; idx < entries.size(); ++idx) {
            const auto& entry = entries[idx];
            if (all_offset + entry.orig_size > all_data.size()) {
                result.error_message = "Solid block size mismatch";
                return result;
            }

            std::vector<uint8_t> file_data(all_data.begin() + all_offset, all_data.begin() + all_offset + entry.orig_size);
            all_offset += entry.orig_size;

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

    } else { // Non-Solid Mode
        uint64_t start_of_entries = archive.tellg();
        uint64_t total_orig_size = 0;
        for (uint64_t i = 0; i < num_files; ++i) {
            uint64_t path_len;
            if (!read_varint(archive, path_len)) break;
            archive.seekg(path_len, std::ios::cur);
            uint64_t orig_size, comp_size;
            if (!read_varint(archive, orig_size)) break;
            if (!read_varint(archive, comp_size)) break;
            archive.seekg(1 + comp_size, std::ios::cur); // skip pk and comp_data
            total_orig_size += orig_size;
        }
        archive.clear();
        archive.seekg(start_of_entries, std::ios::beg);

        for (uint64_t idx = 0; idx < num_files; idx++) {
            uint64_t path_len;
            if (!read_varint(archive, path_len)) {
                result.error_message = "Failed to read path_len";
                return result;
            }
            std::string rel_path(static_cast<size_t>(path_len), '\0');
            archive.read(rel_path.data(), path_len);

            uint64_t orig_size, comp_size;
            if (!read_varint(archive, orig_size) || !read_varint(archive, comp_size)) {
                result.error_message = "Failed to read sizes";
                return result;
            }

            uint8_t pk = archive.get();
            int pad_len, elem_size, file_mode;
            unpack_pk(pk, pad_len, elem_size, file_mode);

            std::vector<uint8_t> comp_data(static_cast<size_t>(comp_size));
            archive.read(reinterpret_cast<char*>(comp_data.data()), comp_size);

            std::vector<uint8_t> file_data;
            if (file_mode == 3) {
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
                                std::vector<uint8_t> tokenized;
                                if (bwt_decode(bwt_bytes, tokenized, p_idx)) {
                                    if (!detokenize_words(tokenized, file_data)) {
                                        result.error_message = "Failed word detokenize for file: " + rel_path;
                                        return result;
                                    }
                                } else {
                                    result.error_message = "Failed BWT decode for file: " + rel_path;
                                    return result;
                                }
                            } else {
                                result.error_message = "Failed MTF decode for file: " + rel_path;
                                return result;
                            }
                        } else {
                            result.error_message = "Failed RLE decode for file: " + rel_path;
                            return result;
                        }
                    } else {
                        result.error_message = "Corrupted BWT block for file: " + rel_path;
                        return result;
                    }
                } else {
                    result.error_message = "Failed Zstd decompression for BWT file: " + rel_path;
                    return result;
                }
            } else if (file_mode == 2) {
                if (!decompress_word_token(comp_data, file_data, orig_size)) {
                    result.error_message = "Failed Word-Token decompression of file: " + rel_path;
                    return result;
                }
            } else {
                if (!decompress_zstd(comp_data, file_data, orig_size, global_dict_data)) {
                    if (!decompress_brotli(comp_data, file_data, orig_size)) {
                        if (comp_data.size() == orig_size) {
                            file_data = comp_data;
                        } else {
                            result.error_message = "Failed decompression of file: " + rel_path + " (Zstd, Brotli, and Raw fallback failed)";
                            return result;
                        }
                    }
                }
            }

            if (file_mode == 4) {
                file_data = unshuffle_bytes(file_data, elem_size, pad_len);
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

            fs::path out_path = fs::path(dest_dir) / rel_path;
            fs::create_directories(out_path.parent_path());
            std::ofstream outfile(out_path, std::ios::binary);
            outfile.write(reinterpret_cast<const char*>(file_data.data()), file_data.size());
            outfile.close();

            total_original_size += file_data.size();
            bytes_processed += orig_size;
            if (m_progress_cb) {
                m_progress_cb(bytes_processed, total_orig_size, rel_path);
            }
            result.num_files++;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    result.total_original = total_original_size;
    result.elapsed_seconds = std::chrono::duration<double>(end - start).count();
    result.success = true;
    return result;
}

} // namespace lattice
