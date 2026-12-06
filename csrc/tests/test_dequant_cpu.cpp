#include "basalt_dense.h"
// csrc/tests/test_dequant_cpu.cpp - Zero-GPU CPU verification of our 16-element dequantizers
// (Q8_0, Q6_K, IQ3_XXS, IQ3_S) against llama.cpp's ggml-quants.c reference dequantizers.
//
// Quantization formats follow llama.cpp / ggml (MIT License).
// Copyright (c) 2023-2026 The ggml authors.
// Copyright (c) 2026 Strata contributors.
#include "gguf_dequant.cuh"
#include "basalt_nvfp4.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "ggml-quants.h"
}

namespace {

// Minimal ggml fp16 <-> fp32 helpers needed by ggml-quants.c when compiled standalone without ggml.c.
extern "C" float ggml_fp16_to_fp32(ggml_fp16_t x) {
    return strata::train::fp16_bits_to_f32(static_cast<uint16_t>(x));
}

extern "C" ggml_fp16_t ggml_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (ggml_fp16_t) sign;
    if (exp >= 31) return (ggml_fp16_t) (sign | 0x7C00u);
    return (ggml_fp16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

extern "C" { float ggml_table_f32_f16[1 << 16] = {}; }

extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "ggml_abort at %s:%d: %s\n", file, line, fmt);
    std::abort();
}
extern "C" size_t ggml_type_size(enum ggml_type) { return 0; }
extern "C" size_t ggml_row_size(enum ggml_type, int64_t) { return 0; }
extern "C" const char* ggml_type_name(enum ggml_type) { return ""; }

void init_fp16_table() {
    for (uint32_t i = 0; i < (1u << 16); ++i) {
        ggml_table_f32_f16[i] = strata::train::fp16_bits_to_f32(static_cast<uint16_t>(i));
    }
}

uint16_t random_finite_fp16(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    return static_cast<uint16_t>(ggml_fp32_to_fp16(dist(rng)));
}

template <int FMT, typename RefFn>
bool check_format(const char* name, int K, const uint32_t* lut, RefFn ref_fn, std::mt19937& rng) {
    const size_t row_bytes = strata::train::weight_row_bytes(FMT, K);
    const int n_rows = 32;
    std::vector<uint8_t> raw((size_t) n_rows * row_bytes);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (uint8_t& b : raw) b = (uint8_t) byte_dist(rng);

    // Replace all fp16 scale fields with clean finite non-NaN fp16 values.
    for (int r = 0; r < n_rows; ++r) {
        uint8_t* row = raw.data() + (size_t) r * row_bytes;
        if constexpr (FMT == STRATA_FMT_Q8_0) {
            for (int ib = 0; ib < K / QK8_0; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_q8_0), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_Q6_K) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_q6_K) + 208, &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ3_XXS) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq3_xxs), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ3_S) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq3_s), &d, 2);
            }
        }
    }

    std::vector<float> ref(K), ours(K);
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* row = raw.data() + (size_t) r * row_bytes;
        ref_fn(row, ref.data(), K);
        for (int k = 0; k < K; k += 16) {
            strata::train::dequant_16_f32<FMT>(row, 1.0f, k, lut, ours.data() + k);
        }
        for (int k = 0; k < K; ++k) {
            const double diff = std::fabs((double) ours[k] - (double) ref[k]);
            max_abs = std::max(max_abs, diff);
            const double denom = std::max(1e-12, std::fabs((double) ref[k]));
            max_rel = std::max(max_rel, diff / denom);
        }
    }
    const bool ok = (max_abs <= 1e-6);
    std::printf("[%s] %-8s (K=%d, %d rows): max_abs=%.3e max_rel=%.3e\n",
                ok ? "PASS" : "FAIL", name, K, n_rows, max_abs, max_rel);
    return ok;
}

// Cover all E2M1 codes, every UE4M3 scale byte and signed-zero results.
// The pinned ggml reference takes seven-bit scales. Basalt masks the high bit.
bool check_nvfp4() {
    static_assert(sizeof(block_nvfp4) == strata::train::nvfp4_block_bytes);
    block_nvfp4 block{};
    for (int j = 0; j < 32; ++j) block.qs[j] = uint8_t(((15 - j % 16) << 4) | (j % 16));
    for (int code = 0; code < 256; ++code) {
        for (int g = 0; g < 4; ++g) block.d[g] = uint8_t(code + g);
        auto reference_block = block;
        for (auto& d : reference_block.d) d &= 127;
        float reference[64];
        dequantize_row_nvfp4(&reference_block, reference, 64);
        const float projection_scale = 0.003174531f;
        for (auto& v : reference) v *= projection_scale;
        for (int group = 0; group < 4; ++group) {
            float actual[16];
            strata::train::decode_nvfp4_group(reinterpret_cast<const uint8_t*>(&block), group, projection_scale, actual);
            if (std::memcmp(actual, reference + group * 16, sizeof(actual)) != 0) {
                std::fprintf(stderr, "NVFP4 bit mismatch: scale case %d group %d\n", code, group);
                return false;
            }
        }
    }
    std::puts("[PASS] Basalt NVFP4 micro-blocks: 16,384 FP32 values bit-exact");
    return true;
}

// Independent polynomial expression of the E4M3FN significand, including both zeros.
bool check_scaled_rows() {
    uint8_t codes[256];
    float actual[256];
    for (int i = 0; i < 256; ++i) codes[i] = static_cast<uint8_t>(i);
    for (const float scale : {0.f, .03125f, 1.f, 1.77539f}) {
        for (bool fp8 : {false, true}) {
            strata::train::decode_basalt_row(codes, actual, 256, scale, fp8);
            for (int i = 0; i < 256; ++i) {
                const int exp = (i / 8) % 16;
                double mag = exp ? std::pow(2., exp - 7) * (1. + (i % 8) / 8.) : (i % 8) / 512.;
                float expected = fp8 ? float(i >= 128 ? -mag : mag) : float(i < 128 ? i : i - 256);
                expected *= scale;
                if (fp8 && (i & 127) == 127) {
                    if (!std::isnan(actual[i])) return false;
                } else if (std::memcmp(&expected, actual+i, sizeof(float)) != 0) return false;
            }
        }
    }
    std::puts("[PASS] Basalt row-scaled int8 and E4M3FN: all codes and 4 scales");
    return true;
}

}  // namespace

int main() {
    init_fp16_table();
    std::mt19937 rng(20261206);
    bool ok = check_nvfp4();
    ok &= check_scaled_rows();
    for (int K : {512, 1536}) {
        ok &= check_format<STRATA_FMT_Q8_0>("Q8_0", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_q8_0((const block_q8_0*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_Q6_K>("Q6_K", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_q6_K((const block_q6_K*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ3_XXS>("IQ3_XXS", K, iq3xxs_grid,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq3_xxs((const block_iq3_xxs*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ3_S>("IQ3_S", K, iq3s_grid,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq3_s((const block_iq3_s*) x, y, k); }, rng);
    }
    return ok ? 0 : 1;
}
