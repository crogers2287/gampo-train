// Block-diagonal GPTQ for QEngine's biased, little-endian low4/high2 planes.
// Each worker owns complete rows. U is the upper Cholesky factor of H^-1.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" int pack_int6(const uint16_t* bf16, const float* upper, int rows,
                         int cols, uint32_t* low, uint32_t* high, uint16_t* scales) {
    constexpr int width = 128;
    if (rows <= 0 || cols <= 0 || cols % width != 0) return 1;
    int invalid = 0;
    #pragma omp parallel for reduction(|:invalid) schedule(static)
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < cols / width; ++g) {
            const size_t pos = size_t(r) * cols + g * width;
            const float* u = upper + size_t(g) * width * width;
            alignas(64) float w[width];
            float largest = 0;
            for (int j = 0; j < width; ++j) {
                uint32_t bits = uint32_t(bf16[pos+j]) << 16;
                std::memcpy(&w[j], &bits, sizeof(float));
                invalid |= !std::isfinite(w[j]);
                largest = std::max(largest, std::abs(w[j]));
            }
            const uint16_t half = _cvtss_sh(largest / 31.0f, 0);
            scales[pos / width] = half;
            const float scale = _cvtsh_ss(half);
            invalid |= !std::isfinite(scale) || (largest > 0 && scale == 0);
            uint32_t lo = 0, hi = 0;
            for (int j = 0; j < width; ++j) {
                int q = scale > 0 ? int(std::nearbyint(std::clamp(w[j]/scale, -32.0f, 31.0f))) : 0;
                const uint32_t code = uint32_t(q + 32);
                lo |= (code & 15u) << (4 * (j % 8));
                hi |= (code >> 4) << (2 * (j % 16));
                if (j % 8 == 7) { low[(pos+j)/8] = lo; lo = 0; }
                if (j % 16 == 15) { high[(pos+j)/16] = hi; hi = 0; }
                const float error = (w[j] - q*scale) / u[j*width+j];
                #pragma omp simd
                for (int k = j+1; k < width; ++k) w[k] -= error * u[j*width+k];
            }
        }
    }
    return invalid;
}
