#pragma once

// CUDA device pointers, FP32 residuals [tokens,4,2048]. Weights are FP32
// expansions of the stored FP32 or BF16 tensors for one additional visit.
extern "C" {
int gampo_loop_refine(const float* previous, const float* candidate, const float* down,
                      const float* up, const float* step, const float* gate,
                      float* features, float* output, int tokens, int rank, int bf16, void* stream);
int gampo_loop_complete(float* residual, const float* block, const float* inject,
                        int tokens, int fp8_hc, void* stream);
}
