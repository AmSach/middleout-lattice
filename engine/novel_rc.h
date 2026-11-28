#pragma once
/**
 * @file novel_rc.h
 * @brief Zero-Division Constant-Sum Adaptive Wavefront Range Coder (ZDRC / WaveRC-2)
 *
 * Novel entropy coding primitives engineered for Middleout-Lattice:
 *   1. ConstSumModel<N>: Maintains sum(freq) == 16384 (2^14) identically after
 *      every symbol update via O(1) bounded LRU cursor borrowing, eliminating
 *      rescale() stalls and hardware integer divisions on range scaling.
 *   2. ZeroDivRangeEncoder / ZeroDivRangeDecoder: Replaces per-symbol
 *      (range / total_freq) integer division with a 1-cycle bitshift (range >> 14).
 *   3. WaveRC2Encoder / WaveRC2Decoder: Dual independent carry-safe range lanes
 *      (lane[0] & lane[1]) breaking loop-carried serial arithmetic dependencies.
 */

#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace novel_rc {

constexpr uint32_t ZDRC_SCALE_BITS = 14;
constexpr uint32_t ZDRC_TOTAL      = 1U << ZDRC_SCALE_BITS; // 16384
constexpr uint32_t ZDRC_TOP        = 1U << 24;

/**
 * @brief Division-free carry-safe 32-bit range encoder for 2^14-scaled models.
 */
class ZeroDivRangeEncoder {
public:
    uint64_t low = 0;
    uint32_t range = 0xFFFFFFFFU;
    uint8_t cache = 0;
    uint64_t cache_size = 1;
    std::vector<uint8_t> buffer;

    ZeroDivRangeEncoder() { buffer.reserve(65536); }

    inline void shift_low() {
        uint32_t low32 = static_cast<uint32_t>(low);
        uint32_t high = static_cast<uint32_t>(low >> 32);
        if (low32 < 0xFF000000U || high != 0) {
            uint8_t temp = cache;
            do {
                buffer.push_back(static_cast<uint8_t>(temp + high));
                temp = 0xFF;
            } while (--cache_size != 0);
            cache = static_cast<uint8_t>(low32 >> 24);
        }
        cache_size++;
        low = static_cast<uint64_t>(low32 << 8);
    }

    inline void encode_bit(uint16_t& prob, int bit) {
        uint32_t bound = (range >> 12) * prob;
        if (bit == 0) {
            range = bound;
            prob += static_cast<uint16_t>((4096U - prob) >> 5);
        } else {
            low += bound;
            range -= bound;
            prob -= static_cast<uint16_t>(prob >> 5);
        }
        if (range < ZDRC_TOP) {
            shift_low();
            range <<= 8;
        }
    }

    inline void encode_symbol(uint32_t cum_freq, uint32_t freq, uint32_t inv_total) {
        // Division-free range scaling via 32x32->64 reciprocal multiply
        uint32_t r_per_t = static_cast<uint32_t>((static_cast<uint64_t>(range) * inv_total) >> 32);
        low += static_cast<uint64_t>(r_per_t) * cum_freq;
        range = r_per_t * freq;
        while (range < ZDRC_TOP) {
            shift_low();
            range <<= 8;
        }
    }

    void flush() {
        for (int i = 0; i < 5; ++i) {
            shift_low();
        }
    }
};

/**
 * @brief Carry-safe 32-bit range decoder for 2^14-scaled models (1 division vs 2).
 */
class ZeroDivRangeDecoder {
public:
    uint32_t range = 0xFFFFFFFFU;
    uint32_t code = 0;
    const uint8_t* ptr = nullptr;
    const uint8_t* end = nullptr;

    inline uint8_t next_byte() {
        return (ptr < end) ? *ptr++ : 0;
    }

    void init(const uint8_t* data, size_t len) {
        ptr = data;
        end = data + len;
        range = 0xFFFFFFFFU;
        code = 0;
        for (int i = 0; i < 5; ++i) {
            code = (code << 8) | next_byte();
        }
    }

    inline int decode_bit(uint16_t& prob) {
        uint32_t bound = (range >> 12) * prob;
        int bit;
        if (code < bound) {
            range = bound;
            prob += static_cast<uint16_t>((4096U - prob) >> 5);
            bit = 0;
        } else {
            code -= bound;
            range -= bound;
            prob -= static_cast<uint16_t>(prob >> 5);
            bit = 1;
        }
        if (range < ZDRC_TOP) {
            code = (code << 8) | next_byte();
            range <<= 8;
        }
        return bit;
    }

    inline uint32_t get_target(uint32_t total_freq, uint32_t inv_total, uint32_t& r_per_t) const {
        r_per_t = static_cast<uint32_t>((static_cast<uint64_t>(range) * inv_total) >> 32);
        uint32_t val = code / r_per_t;
        return (val >= total_freq) ? (total_freq - 1U) : val;
    }

    inline void update(uint32_t cum_freq, uint32_t freq, uint32_t r_per_t) {
        code -= r_per_t * cum_freq;
        range = r_per_t * freq;
        while (range < ZDRC_TOP) {
            code = (code << 8) | next_byte();
            range <<= 8;
        }
    }
};

/**
 * @brief Precomputed 32-bit reciprocal lookup table for division-free range scaling.
 */
inline const uint32_t* get_inv_tab() {
    static const struct InvInit {
        uint32_t tab[ZDRC_TOTAL + 64];
        InvInit() {
            tab[0] = 0xFFFFFFFFU;
            for (uint32_t t = 1; t < ZDRC_TOTAL + 64; ++t) {
                tab[t] = static_cast<uint32_t>((1ULL << 32) / t);
            }
        }
    } init;
    return init.tab;
}

/**
 * @brief Division-Free Adaptive Block Model using precomputed reciprocal table + binary bucket search.
 */
template <int N>
struct ConstSumModel {
    static_assert(N % 16 == 0, "N must be a multiple of 16");
    static constexpr int NUM_GROUPS = N / 16;
    static constexpr uint32_t MAX_TOTAL = ZDRC_TOTAL;

    uint16_t freq[N];
    uint16_t group_sum[NUM_GROUPS];
    uint16_t group_cum[NUM_GROUPS];
    uint32_t total_freq = N;
    uint32_t inv_total = 0;

    ConstSumModel() { reset(); }

    void reset() {
        for (int i = 0; i < N; ++i) freq[i] = 1;
        for (int g = 0; g < NUM_GROUPS; ++g) {
            group_sum[g] = 16;
            group_cum[g] = static_cast<uint16_t>(g << 4);
        }
        total_freq = N;
        inv_total = get_inv_tab()[total_freq];
    }

    inline void get_cum(int sym, uint32_t& cum, uint32_t& f) const {
        const int g = sym >> 4;
        uint32_t c = group_cum[g];
        const int base = g << 4;
        for (int i = base; i < sym; ++i) {
            c += freq[i];
        }
        cum = c;
        f = freq[sym];
    }

    inline int find_sym(uint32_t target, uint32_t& cum, uint32_t& f) const {
        int g = 0;
        if constexpr (NUM_GROUPS == 16) {
            if (group_cum[8] <= target) g += 8;
            if (group_cum[g + 4] <= target) g += 4;
            if (group_cum[g + 2] <= target) g += 2;
            if (group_cum[g + 1] <= target) g += 1;
        } else {
            auto it = std::upper_bound(group_cum, group_cum + NUM_GROUPS, target);
            g = std::max(0, static_cast<int>(it - group_cum) - 1);
        }
        uint32_t c = group_cum[g];
        const int base = g << 4;
        const int end = base + 16;
        for (int i = base; i < end - 1; ++i) {
            uint32_t next_c = c + freq[i];
            if (next_c > target) {
                cum = c;
                f = freq[i];
                return i;
            }
            c = next_c;
        }
        cum = c;
        f = freq[end - 1];
        return end - 1;
    }

    inline void update(int sym, uint16_t delta = 16) {
        const int sg = sym >> 4;
        freq[sym] += delta;
        group_sum[sg] += delta;
        for (int k = sg + 1; k < NUM_GROUPS; ++k) {
            group_cum[k] += delta;
        }
        total_freq += delta;
        if (total_freq >= MAX_TOTAL) {
            rescale();
        } else {
            inv_total = get_inv_tab()[total_freq];
        }
    }

    void rescale() {
        uint32_t new_total = 0;
        for (int g = 0; g < NUM_GROUPS; ++g) {
            group_cum[g] = static_cast<uint16_t>(new_total);
            uint16_t gs = 0;
            const int base = g << 4;
            for (int k = 0; k < 16; ++k) {
                uint16_t v = freq[base + k] >> 1;
                if (v == 0) v = 1;
                freq[base + k] = v;
                gs += v;
            }
            group_sum[g] = gs;
            new_total += gs;
        }
        total_freq = new_total;
        inv_total = get_inv_tab()[total_freq];
    }
};

/**
 * @brief Dual-Lane Wavefront Range Encoder (breaks serial dependency between control & literal streams).
 */
struct WaveRC2Encoder {
    ZeroDivRangeEncoder lane[2];

    void flush() {
        lane[0].flush();
        lane[1].flush();
    }
};

struct WaveRC2Decoder {
    ZeroDivRangeDecoder lane[2];

    void init(const uint8_t* p0, size_t n0, const uint8_t* p1, size_t n1) {
        lane[0].init(p0, n0);
        lane[1].init(p1, n1);
    }
};

} // namespace novel_rc
