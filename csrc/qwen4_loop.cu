#include "qwen4_loop.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int width = 2048, streams = 4, threads = 128;

__device__ float stored(float x, bool bf16) {
    return bf16 ? __bfloat162float(__float2bfloat16_rn(x)) : x;
}

__global__ void project(const float* previous, const float* down, const float* step,
                        float* features, int rank, bool bf16) {
    const int r = blockIdx.y, k = blockIdx.x, lane = threadIdx.x;
    float value = 0;
    for (int d = lane; d < width; d += threads)
        value = __fmaf_rn(stored(previous[r * width + d], bf16), down[k * width + d], value);
    __shared__ float sums[threads];
    sums[lane] = value;
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (lane < stride) sums[lane] += sums[lane + stride];
        __syncthreads();
    }
    if (!lane) {
        const float x = stored(stored(sums[0], bf16) + step[k], bf16);
        features[r * rank + k] = stored(x / (1.f + expf(-x)), bf16);
    }
}

__global__ void refine(const float* previous, const float* candidate, const float* up,
                       const float* gate, const float* features, float* output,
                       int rank, bool bf16) {
    const int r = blockIdx.y, d = blockIdx.x * threads + threadIdx.x;
    const int i = r * width + d;
    float adapter = 0;
    for (int k = 0; k < rank; ++k)
        adapter = __fmaf_rn(up[d * rank + k], features[r * rank + k], adapter);
    const float g = stored(tanhf(gate[r % streams]), bf16);
    output[i] = __fmaf_rn(g, (candidate[i] - previous[i]) + stored(adapter, bf16), previous[i]);
}

__global__ void complete(float* residual, const float* block, const float* inject, bool fp8) {
    const int row = blockIdx.y, d = blockIdx.x * threads + threadIdx.x;
    const float x = -.25f * inject[row];
    // The two native HC readers use expf and __expf respectively.
    const float g = 2.f * (1.f / (1.f + (fp8 ? expf(x) : __expf(x))));
    const int i = row * width + d;
    residual[i] = __fmaf_rn(block[(row / streams) * width + d], g, residual[i]);
}
}

extern "C" int gampo_loop_refine(const float* previous, const float* candidate, const float* down,
                                const float* up, const float* step, const float* gate,
                                float* features, float* output, int tokens, int rank, int bf16, void* stream) {
    if (tokens <= 0 || tokens > 65535 / streams || (rank != 16 && rank != 32))
        return cudaErrorInvalidValue;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    project<<<dim3(rank, tokens * streams), threads, 0, cs>>>(previous, down, step, features, rank, bf16);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    refine<<<dim3(width / threads, tokens * streams), threads, 0, cs>>>(previous, candidate, up, gate, features, output, rank, bf16);
    return cudaGetLastError();
}

extern "C" int gampo_loop_complete(float* residual, const float* block, const float* inject,
                                  int tokens, int fp8_hc, void* stream) {
    if (tokens <= 0 || tokens > 65535 / streams) return cudaErrorInvalidValue;
    complete<<<dim3(width / threads, tokens * streams), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, block, inject, fp8_hc);
    return cudaGetLastError();
}
