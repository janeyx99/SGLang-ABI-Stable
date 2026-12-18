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

#include <optional>

#ifdef TORCH_TARGET_VERSION
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

using SglTensor = torch::stable::Tensor;
using SglHalf = torch::headeronly::Half;
using SglBFloat16 = torch::headeronly::BFloat16;
using SglScalarType = torch::headeronly::ScalarType;
template <typename T>
using SglOptional = std::optional<T>;
#define SGL_TORCH_CHECK STD_TORCH_CHECK
#else
#include <ATen/ATen.h>

using SglTensor = at::Tensor;
using SglHalf = at::Half;
using SglBFloat16 = at::BFloat16;
using SglScalarType = at::ScalarType;
template <typename T>
using SglOptional = at::optional<T>;
#define SGL_TORCH_CHECK TORCH_CHECK
#endif

namespace sgl_kernel {
inline int device_index(const SglTensor& tensor) {
#ifdef TORCH_TARGET_VERSION
  return tensor.get_device_index();
#else
  return tensor.get_device();
#endif
}
}  // namespace sgl_kernel
