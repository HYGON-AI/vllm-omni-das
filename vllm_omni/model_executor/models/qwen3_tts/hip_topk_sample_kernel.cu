// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/Dispatch.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/cuda/CUDAStream.h>
#include <hip/hip_runtime.h>
#include <hiprand_kernel.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int kBlockThreads = 64;

template <typename scalar_t>
__device__ __forceinline__ float load_weight(const scalar_t* __restrict__ vals,
                                             int64_t idx) {
  return static_cast<float>(vals[idx]);
}

template <typename index_t>
__device__ __forceinline__ index_t sample_from_weights(
    const float* __restrict__ weights,
    const index_t* __restrict__ indices,
    int64_t base,
    int64_t top_k,
    float u) {
  float acc = 0.0f;
  int64_t selected = top_k - 1;
  for (int64_t i = 0; i < top_k; ++i) {
    acc += weights[i];
    if (acc >= u) {
      selected = i;
      break;
    }
  }
  return indices[base + selected];
}

template <typename scalar_t, typename index_t>
__global__ void topk_sample_kernel(const scalar_t* __restrict__ vals,
                                   const index_t* __restrict__ indices,
                                   index_t* __restrict__ out,
                                   int64_t batch_size,
                                   int64_t top_k,
                                   uint64_t seed,
                                   uint64_t offset) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= batch_size) {
    return;
  }

  __shared__ float reduce[kBlockThreads];
  __shared__ float weights[kBlockThreads];

  const int64_t base = static_cast<int64_t>(row) * top_k;
  float local_max = -INFINITY;
  for (int64_t i = tid; i < top_k; i += blockDim.x) {
    local_max = fmaxf(local_max, load_weight(vals, base + i));
  }
  reduce[tid] = local_max;
  __syncthreads();

  for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
    }
    __syncthreads();
  }
  const float row_max = reduce[0];
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t i = tid; i < top_k; i += blockDim.x) {
    const float w = expf(load_weight(vals, base + i) - row_max);
    local_sum += w;
    if (top_k <= kBlockThreads) {
      weights[i] = w;
    }
  }
  reduce[tid] = local_sum;
  __syncthreads();

  for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] += reduce[tid + stride];
    }
    __syncthreads();
  }
  const float row_sum = reduce[0];
  __syncthreads();

  if (tid == 0) {
    hiprandStatePhilox4_32_10_t state;
    hiprand_init(seed, static_cast<uint64_t>(row), offset, &state);
    const float u = hiprand_uniform(&state) * row_sum;
    if (top_k <= kBlockThreads) {
      out[row] = sample_from_weights(weights, indices, base, top_k, u);
    } else {
      float acc = 0.0f;
      int64_t selected = top_k - 1;
      for (int64_t i = 0; i < top_k; ++i) {
        acc += expf(load_weight(vals, base + i) - row_max);
        if (acc >= u) {
          selected = i;
          break;
        }
      }
      out[row] = indices[base + selected];
    }
  }
}

template <typename scalar_t, typename index_t>
void launch_topk_sample(const torch::Tensor& topk_vals,
                        const torch::Tensor& topk_indices,
                        torch::Tensor& out,
                        uint64_t seed,
                        uint64_t offset) {
  const auto batch_size = topk_vals.size(0);
  const auto top_k = topk_vals.size(1);
  const dim3 grid(batch_size);
  const dim3 block(kBlockThreads);
  hipStream_t stream = at::cuda::getCurrentHIPStream();
  topk_sample_kernel<scalar_t, index_t><<<grid, block, 0, stream>>>(
      static_cast<const scalar_t*>(topk_vals.data_ptr()),
      static_cast<const index_t*>(topk_indices.data_ptr()),
      static_cast<index_t*>(out.data_ptr()),
      batch_size,
      top_k,
      seed,
      offset);
}

template <typename scalar_t>
void dispatch_index_type(const torch::Tensor& topk_vals,
                         const torch::Tensor& topk_indices,
                         torch::Tensor& out,
                         uint64_t seed,
                         uint64_t offset) {
  const auto index_type = topk_indices.scalar_type();
  if (index_type == torch::kInt64) {
    launch_topk_sample<scalar_t, int64_t>(topk_vals, topk_indices, out, seed, offset);
  } else if (index_type == torch::kInt32) {
    launch_topk_sample<scalar_t, int32_t>(topk_vals, topk_indices, out, seed, offset);
  } else {
    TORCH_CHECK(false, "topk_indices must be int64 or int32");
  }
}

torch::Tensor topk_sample_impl(torch::Tensor topk_vals,
                               torch::Tensor topk_indices,
                               uint64_t seed,
                               uint64_t offset) {
  TORCH_CHECK(topk_vals.is_cuda(), "topk_vals must be on GPU");
  TORCH_CHECK(topk_indices.is_cuda(), "topk_indices must be on GPU");
  TORCH_CHECK(topk_vals.dim() == 2, "topk_vals must be [B, K]");
  TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be [B, K]");
  TORCH_CHECK(topk_vals.sizes() == topk_indices.sizes(),
              "topk_vals and topk_indices must have the same shape");
  TORCH_CHECK(topk_vals.is_contiguous(), "topk_vals must be contiguous");
  TORCH_CHECK(topk_indices.is_contiguous(), "topk_indices must be contiguous");
  TORCH_CHECK(topk_vals.size(1) > 0 && topk_vals.size(1) <= 1024,
              "top_k must be in [1, 1024]");

  auto out = torch::empty({topk_vals.size(0), 1}, topk_indices.options());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      topk_vals.scalar_type(),
      "qwen3_tts_topk_sample",
      [&] {
        dispatch_index_type<scalar_t>(topk_vals, topk_indices, out, seed, offset);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

torch::Tensor qwen3_tts_topk_sample_forward(torch::Tensor topk_vals,
                                            torch::Tensor topk_indices,
                                            uint64_t seed,
                                            uint64_t offset) {
  return topk_sample_impl(topk_vals, topk_indices, seed, offset);
}
