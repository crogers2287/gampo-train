#include "basalt_nvfp4.h"
#include "strata_train_api.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace strata::train {
int check_cuda(const char* what);

// One CTA stages a 16 x 64 tile. Each producer decodes a whole micro-block;
// the striped stores let adjacent lanes consume adjacent BF16 weights.
constexpr int tile_blocks = 16;
constexpr int tile_threads = tile_blocks * 4;

__global__ void decode_nvfp4_tiles(const uint8_t* blocks, int64_t count, float scale, __nv_bfloat16* out) {
    __shared__ __nv_bfloat16 tile[tile_blocks * nvfp4_block_values];
    for (int64_t first = int64_t(blockIdx.x) * tile_blocks; first < count;
         first += int64_t(gridDim.x) * tile_blocks) {
        const int64_t block = first + threadIdx.x / 4;
        if (block < count) {
            float values[16];
            decode_nvfp4_group(blocks + block * nvfp4_block_bytes, threadIdx.x % 4, scale, values);
            for (int i = 0; i < 16; ++i) tile[16 * threadIdx.x + i] = __float2bfloat16_rn(values[i]);
        }
        __syncthreads();
        const int active = int(count - first < tile_blocks ? count - first : tile_blocks);
        for (int i = threadIdx.x; i < active * nvfp4_block_values; i += tile_threads) {
            out[first * nvfp4_block_values + i] = tile[i];
        }
        __syncthreads();
    }
}
}  // namespace strata::train

extern "C" STRATA_TRAIN_API int strata_basalt_nvfp4_decode(
    const uint8_t* blocks, int64_t count, float scale, void* output, void* stream) {
    if (count < 0 || count > INT64_MAX / strata::train::nvfp4_block_values ||
        !isfinite(scale) || scale <= 0 || (count && (!blocks || !output))) return int(cudaErrorInvalidValue);
    if (!count) return 0;
    const int64_t grid = (count - 1) / strata::train::tile_blocks + 1;
    strata::train::decode_nvfp4_tiles<<<unsigned(grid < 65535 ? grid : 65535), strata::train::tile_threads, 0,
        static_cast<cudaStream_t>(stream)>>>(blocks, count, scale, static_cast<__nv_bfloat16*>(output));
    return strata::train::check_cuda("decode_nvfp4_tiles");
}
