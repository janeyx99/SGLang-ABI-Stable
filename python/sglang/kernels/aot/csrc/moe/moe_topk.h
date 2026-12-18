/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#ifndef USE_ROCM
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#else
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#ifdef TORCH_TARGET_VERSION
#include "moe/moe_stable_utils.h"
#else
#include <torch/all.h>
#endif

#include "sgl_kernel_torch_compat.h"

namespace sgl_kernel::moe {

inline void
check_topk_inputs(const SglTensor& topk_weights, const SglTensor& topk_indices, const SglTensor& gating_output) {
  // Check data type
  SGL_TORCH_CHECK(
      gating_output.scalar_type() == SglScalarType::Float || gating_output.scalar_type() == SglScalarType::Half ||
          gating_output.scalar_type() == SglScalarType::BFloat16,
      "gating_output must be float32, float16, or bfloat16");

  // Check dimensions
  SGL_TORCH_CHECK(gating_output.dim() == 2, "gating_output must be 2D tensor [num_tokens, num_experts]");
  SGL_TORCH_CHECK(topk_weights.dim() == 2, "topk_weights must be 2D tensor [num_tokens, topk]");
  SGL_TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D tensor [num_tokens, topk]");

  // Check shapes
  SGL_TORCH_CHECK(
      gating_output.size(0) == topk_weights.size(0),
      "First dimension of topk_weights must match num_tokens in gating_output");
  SGL_TORCH_CHECK(
      gating_output.size(0) == topk_indices.size(0),
      "First dimension of topk_indices must match num_tokens in gating_output");
  SGL_TORCH_CHECK(
      topk_weights.size(-1) == topk_indices.size(-1),
      "Second dimension of topk_indices must match topk in topk_weights");
  SGL_TORCH_CHECK(topk_weights.size(-1) <= gating_output.size(-1), "topk must be less than or equal to num_experts");
}

inline SglTensor topk_workspace(const SglTensor& gating_output, int64_t workspace_size) {
#ifdef TORCH_TARGET_VERSION
  return stable::empty_contiguous_like(gating_output, workspace_size, SglScalarType::Float);
#else
  return torch::empty({workspace_size}, gating_output.options().dtype(SglScalarType::Float));
#endif
}

template <typename Launch>
inline void dispatch_topk(
    const SglTensor& gating_output, int num_experts, const SglOptional<SglTensor>& correction_bias, Launch launch) {
  const SglScalarType dtype = gating_output.scalar_type();

  // Validate correction_bias if provided - must always be float32
  const float* bias_ptr = nullptr;
  if (correction_bias.has_value()) {
    const SglTensor& bias_tensor = correction_bias.value();
    SGL_TORCH_CHECK(bias_tensor.dim() == 1, "correction_bias must be 1D tensor [num_experts]");
    SGL_TORCH_CHECK(bias_tensor.size(0) == num_experts, "correction_bias size must match num_experts");
    SGL_TORCH_CHECK(
        bias_tensor.scalar_type() == SglScalarType::Float,
        "correction_bias must be float32, got ",
        toString(bias_tensor.scalar_type()));
    bias_ptr = bias_tensor.const_data_ptr<float>();
  }

  if (dtype == SglScalarType::Float) {
    launch(gating_output.const_data_ptr<float>(), bias_ptr);
  } else if (dtype == SglScalarType::Half) {
    launch(reinterpret_cast<const __half*>(gating_output.const_data_ptr<SglHalf>()), bias_ptr);
  } else if (dtype == SglScalarType::BFloat16) {
    launch(reinterpret_cast<const __nv_bfloat16*>(gating_output.const_data_ptr<SglBFloat16>()), bias_ptr);
  } else {
    SGL_TORCH_CHECK(false, "Unsupported gating_output dtype: ", toString(dtype));
  }
}

}  // namespace sgl_kernel::moe
