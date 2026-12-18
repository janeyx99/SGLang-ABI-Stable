#pragma once

#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/version.h>

namespace sgl_kernel::stable {

// Delete this header and use torch::stable directly once all builds use PyTorch 2.16+ headers.
// The typed shims already exist on our 2.11 runtime target; older headers use boxed dispatch.
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 16)
using torch::stable::new_empty;
using torch::stable::new_zeros;
using torch::stable::zero_;
#else
inline torch::stable::Tensor new_empty(
    const torch::stable::Tensor& self,
    torch::headeronly::IntHeaderOnlyArrayRef size,
    torch::headeronly::ScalarType dtype) {
  auto type = torch::stable::detail::to<int32_t>(torch::stable::detail::from(dtype));
  AtenTensorHandle result = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_aten_new_empty(self.get(), size.data(), size.size(), &type, nullptr, nullptr, 0, nullptr, &result));
  return torch::stable::Tensor(result);
}

inline torch::stable::Tensor new_zeros(
    const torch::stable::Tensor& self,
    torch::headeronly::IntHeaderOnlyArrayRef size,
    torch::headeronly::ScalarType dtype) {
  auto type = torch::stable::detail::to<int32_t>(torch::stable::detail::from(dtype));
  AtenTensorHandle result = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_aten_new_zeros(self.get(), size.data(), size.size(), &type, nullptr, nullptr, 0, nullptr, &result));
  return torch::stable::Tensor(result);
}

inline torch::stable::Tensor zero_(torch::stable::Tensor& self) {
  TORCH_ERROR_CODE_CHECK(aoti_torch_zero_(self.get()));
  return self;
}
#endif

}  // namespace sgl_kernel::stable
