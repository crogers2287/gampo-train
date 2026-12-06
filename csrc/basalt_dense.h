// CPU row decoders for Basalt's one-copy dense_i8, head_i8 and hc_fp8 matrices.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::train {
inline float e4m3fn_to_float(uint8_t bits) {
    const unsigned magnitude = bits & 127;
    if (magnitude == 127) return std::numeric_limits<float>::quiet_NaN();
    const int exponent = magnitude >> 3;
    const int fraction = magnitude & 7;
    float value = exponent ? std::ldexp(float(8 + fraction), exponent - 10)
                           : std::ldexp(float(fraction), -9);
    return (bits & 128) ? -value : value;
}

inline void decode_basalt_row(const uint8_t* source, float* dest, int64_t cols, float scale, bool fp8) {
    if (fp8) {
        static const auto table = [] {
            std::array<float, 256> values{};
            for (int i = 0; i < 256; ++i) values[i] = e4m3fn_to_float(static_cast<uint8_t>(i));
            return values;
        }();
        for (int64_t c = 0; c < cols; ++c) dest[c] = table[source[c]] * scale;
    } else {
        const auto* codes = reinterpret_cast<const int8_t*>(source);
        for (int64_t c = 0; c < cols; ++c) dest[c] = float(codes[c]) * scale;
    }
}
}  // namespace strata::train
