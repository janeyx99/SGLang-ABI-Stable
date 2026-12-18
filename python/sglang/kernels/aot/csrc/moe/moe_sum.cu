#include <algorithm>

#ifdef TORCH_TARGET_VERSION
#include <cuda_runtime.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/Dispatch.h>
#include <torch/headeronly/core/Layout.h>
#else
#include <ATen/MemoryOverlap.h>
#include <torch/all.h>

#include "utils.h"
#endif

#ifdef USE_MUSA
#include <musa_runtime.h>

#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"
#endif

#include "gguf_moe_weights.cuh"
#include "moe/moe_ops.h"
#include "sgl_kernel_stream.h"
#include "sgl_kernel_warp.h"

template <typename scalar_t, int TOPK>
__global__ void moe_sum_kernel(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., topk, d]
    const int d) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    scalar_t x = 0.0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      x += SGLANG_LDG(&input[token_idx * TOPK * d + k * d + idx]);
    }
    out[token_idx * d + idx] = x;
  }
}

#ifdef TORCH_TARGET_VERSION
using SglLayout = torch::headeronly::Layout;
#define DISPATCH_FLOAT_TYPES(TYPE, NAME, ...)                                                                  \
  THO_DISPATCH_SWITCH(                                                                                         \
      TYPE,                                                                                                    \
      NAME,                                                                                                    \
      THO_DISPATCH_CASE(SglScalarType::Float, __VA_ARGS__) THO_DISPATCH_CASE(SglScalarType::Half, __VA_ARGS__) \
          THO_DISPATCH_CASE(SglScalarType::BFloat16, __VA_ARGS__))
#else
using SglLayout = at::Layout;
#endif

void moe_sum(
    SglTensor& input,   // [num_tokens, topk, hidden_size]
    SglTensor& output)  // [num_tokens, hidden_size]
{
#ifdef TORCH_TARGET_VERSION
  const int64_t input_ndim = input.dim();
  SGL_TORCH_CHECK(input_ndim > 0, "Dimension specified as -1 but tensor has no dimensions");
#endif
  const int hidden_size = input.size(-1);
  const auto num_tokens = output.numel() / hidden_size;
#ifdef TORCH_TARGET_VERSION
  SGL_TORCH_CHECK(input_ndim > 1, "Dimension out of range (expected to be in range of [-1, 0], but got 1)");
#endif
  const int topk = input.size(1);

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const auto device_guard = sgl_kernel::device_guard(output);
  const cudaStream_t stream = sgl_kernel::get_current_cuda_stream();

  switch (topk) {
    case 2:
      DISPATCH_FLOAT_TYPES(input.scalar_type(), "moe_sum_kernel", [&] {
        moe_sum_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), input.const_data_ptr<scalar_t>(), hidden_size);
      });
      break;

    case 3:
      DISPATCH_FLOAT_TYPES(input.scalar_type(), "moe_sum_kernel", [&] {
        moe_sum_kernel<scalar_t, 3><<<grid, block, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), input.const_data_ptr<scalar_t>(), hidden_size);
      });
      break;

    case 4:
      DISPATCH_FLOAT_TYPES(input.scalar_type(), "moe_sum_kernel", [&] {
        moe_sum_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), input.const_data_ptr<scalar_t>(), hidden_size);
      });
      break;

    default: {
#ifdef TORCH_TARGET_VERSION
      SGL_TORCH_CHECK(input.is_cuda(), "CUDAGuardImpl initialized with non-CUDA DeviceType: cpu");
      const int64_t dim = 1;
      const torch::headeronly::IntHeaderOnlyArrayRef dims(&dim, 1);
      torch::stable::sum_out(output, input, dims);
#else
      at::sum_out(output, input, 1);
#endif
      break;
    }
  }
}

#ifdef TORCH_TARGET_VERSION
// ATen only checks byte intervals for non-overlapping dense inputs; it
// deliberately leaves other strided inputs to the caller. Outputs have already
// been checked contiguous. These are rank-two tensors with nonnegative strides.
static void assert_no_dense_overlap(const SglTensor& outputs, const SglTensor& input) {
  if (outputs.numel() == 0 || input.numel() == 0) {
    return;
  }
  const bool dense = input.size(0) <= 1   ? (input.size(1) <= 1 || input.stride(1) == 1)
                     : input.size(1) <= 1 ? input.stride(0) == 1
                                          : (input.stride(1) == 1 && input.stride(0) == input.size(1)) ||
                                                (input.stride(0) == 1 && input.stride(1) == input.size(0));
  if (!dense) {
    return;
  }
  const auto output_begin = reinterpret_cast<uintptr_t>(outputs.const_data_ptr());
  const auto input_begin = reinterpret_cast<uintptr_t>(input.const_data_ptr());
  const auto output_end = output_begin + outputs.numel() * outputs.element_size();
  const auto input_end = input_begin + input.numel() * input.element_size();
  SGL_TORCH_CHECK(
      output_begin >= input_end || input_begin >= output_end,
      "unsupported operation: some elements of the input tensor and "
      "the written-to tensor refer to a single memory location. "
      "Please clone() the tensor before performing the operation.");
}
#endif

void apply_gguf_moe_weights(SglTensor& outputs, const SglTensor& weights, const SglTensor& ids) {
#ifdef USE_MUSA
  SGL_TORCH_CHECK(outputs.device().type() == torch::kMUSA, "outputs must be a MUSA tensor");
#else
  SGL_TORCH_CHECK(outputs.is_cuda(), "outputs must be a CUDA tensor");
#endif

  SGL_TORCH_CHECK(
      weights.device() == outputs.device() && ids.device() == outputs.device(), "tensors must share a device");
  SGL_TORCH_CHECK(
      outputs.layout() == SglLayout::Strided && weights.layout() == SglLayout::Strided &&
          ids.layout() == SglLayout::Strided,
      "tensors must have strided layout");
  SGL_TORCH_CHECK(
      outputs.dim() == 2 && outputs.is_contiguous(), "outputs must be contiguous [tokens * topk, hidden_size]");
  SGL_TORCH_CHECK(weights.dim() == 2 && ids.dim() == 2, "weights and ids must have shape [tokens, topk]");
  SGL_TORCH_CHECK(weights.sizes().equals(ids.sizes()), "weights and ids shapes must match");
  SGL_TORCH_CHECK(outputs.size(0) == weights.numel(), "outputs rows must equal tokens * topk");
  const auto supported_float = [](SglScalarType dtype) {
    return dtype == SglScalarType::Half || dtype == SglScalarType::BFloat16 || dtype == SglScalarType::Float;
  };
  SGL_TORCH_CHECK(supported_float(outputs.scalar_type()), "outputs must be float16, bfloat16, or float32");
  SGL_TORCH_CHECK(supported_float(weights.scalar_type()), "weights must be float16, bfloat16, or float32");
  SGL_TORCH_CHECK(
      ids.scalar_type() == SglScalarType::Int || ids.scalar_type() == SglScalarType::Long,
      "ids must be int32 or int64");
  SGL_TORCH_CHECK(
      weights.stride(0) >= 0 && weights.stride(1) >= 0 && ids.stride(0) >= 0 && ids.stride(1) >= 0,
      "weights and ids strides must be nonnegative");
#ifdef TORCH_TARGET_VERSION
  assert_no_dense_overlap(outputs, weights);
  assert_no_dense_overlap(outputs, ids);
#else
  at::assert_no_overlap(outputs, weights);
  at::assert_no_overlap(outputs, ids);
#endif
  const int64_t numel = outputs.numel();
  if (numel == 0) {
    return;
  }
#ifdef TORCH_TARGET_VERSION
  const torch::stable::accelerator::DeviceGuard device_guard(outputs.get_device_index());
  const cudaStream_t stream = sgl_kernel::get_current_cuda_stream(outputs.get_device_index());
#elif defined(USE_MUSA)
  const c10::musa::OptionalMUSAGuard device_guard(device_of(outputs));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream();
#else
  const auto device_guard = sgl_kernel::device_guard(outputs);
  const cudaStream_t stream = sgl_kernel::get_current_cuda_stream();
#endif

  constexpr int threads = 256;
  // Reuse each route's ID and score across four coalesced column groups.
  constexpr int columns_per_block = threads * 4;
  const dim3 blocks(
      static_cast<unsigned int>(std::min<int64_t>(outputs.size(0), 65535)),
      static_cast<unsigned int>(std::min<int64_t>((outputs.size(1) - 1) / columns_per_block + 1, 65535)));
  DISPATCH_FLOAT_TYPES(outputs.scalar_type(), "apply_gguf_moe_weights_output", [&] {
    using output_t = scalar_t;
    DISPATCH_FLOAT_TYPES(weights.scalar_type(), "apply_gguf_moe_weights_weight", [&] {
      using weight_t = scalar_t;
      const auto launch = [&](auto* id_data) {
        apply_gguf_moe_weights_kernel<<<blocks, threads, 0, stream>>>(
            outputs.mutable_data_ptr<output_t>(),
            weights.const_data_ptr<weight_t>(),
            id_data,
            outputs.size(0),
            outputs.size(1),
            weights.size(1),
            weights.stride(0),
            weights.stride(1),
            ids.stride(0),
            ids.stride(1));
      };
      if (ids.scalar_type() == SglScalarType::Int) {
        launch(ids.const_data_ptr<int32_t>());
      } else {
        launch(ids.const_data_ptr<int64_t>());
      }
    });
  });
#ifdef USE_MUSA
  const auto error = musaGetLastError();
  SGL_TORCH_CHECK(error == musaSuccess, "apply_gguf_moe_weights launch failed: ", musaGetErrorString(error));
#else
  const auto error = cudaGetLastError();
  SGL_TORCH_CHECK(error == cudaSuccess, "apply_gguf_moe_weights launch failed: ", cudaGetErrorString(error));
#endif
}
