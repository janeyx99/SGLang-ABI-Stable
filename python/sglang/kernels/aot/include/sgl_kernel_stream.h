#pragma once

#include "sgl_kernel_torch_compat.h"

#ifdef TORCH_TARGET_VERSION
#include <torch/csrc/stable/macros.h>

#include "sgl_kernel_cuda_stream.h"
#define SGL_CUDA_CHECK STD_CUDA_CHECK
#define SGL_CUDA_KERNEL_LAUNCH_CHECK STD_CUDA_KERNEL_LAUNCH_CHECK
#else
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#define SGL_CUDA_CHECK C10_CUDA_CHECK
#define SGL_CUDA_KERNEL_LAUNCH_CHECK C10_CUDA_KERNEL_LAUNCH_CHECK
#endif

namespace sgl_kernel {
#ifdef TORCH_TARGET_VERSION
using stable::get_current_cuda_stream;

inline auto device_guard(const SglTensor& tensor) {
  STD_TORCH_CHECK(tensor.is_cuda(), "CUDAGuardImpl initialized with non-CUDA DeviceType: cpu");
  return torch::stable::accelerator::DeviceGuard(tensor.get_device_index());
}
#else
inline cudaStream_t get_current_cuda_stream(int device_index = -1) {
  return at::cuda::getCurrentCUDAStream(device_index).stream();
}

inline auto device_guard(const SglTensor& tensor) {
  return c10::cuda::OptionalCUDAGuard(tensor.device());
}
#endif
}  // namespace sgl_kernel
