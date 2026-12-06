// Basalt v2 expert layout v6, type 40. One block holds four 16-value groups.
#pragma once
#include <math.h>
#include <stdint.h>

namespace strata::train {
constexpr int nvfp4_block_bytes = 36;
constexpr int nvfp4_block_values = 64;

#ifdef __CUDACC__
__host__ __device__
#endif
inline void decode_nvfp4_group(const uint8_t* block, int group, float projection_scale, float out[16]) {
    const unsigned scale = block[group] & 127;
    const int exponent = scale >> 3;
    const int mantissa = scale & 7;
    // UE4M3 subnormals have step 2^-9. Basalt maps the reserved NaN code to zero.
    const float micro_scale = scale == 127 ? 0.0f :
        ldexpf(float(exponent ? 8 + mantissa : mantissa), exponent ? exponent - 10 : -9);
    constexpr float e2m1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    for (int i = 0; i < 8; ++i) {
        const uint8_t codes = block[4 + 8 * group + i];
        out[i]     = (e2m1[codes & 15] * micro_scale) * projection_scale;
        out[i + 8] = (e2m1[codes >> 4] * micro_scale) * projection_scale;
    }
}
}  // namespace strata::train
