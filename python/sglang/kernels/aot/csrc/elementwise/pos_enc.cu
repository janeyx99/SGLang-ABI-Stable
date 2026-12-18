// Adapted from
// https://github.com/vllm-project/vllm/blob/014ece97c7aa49084a1119dca792af081a18dbc1/csrc/pos_encoding_kernels.cu

#include <algorithm>
#include <type_traits>

#include "elementwise/elementwise_ops.h"
#include "sgl_kernel_stream.h"

#ifdef TORCH_TARGET_VERSION
#include <torch/headeronly/core/Dispatch.h>

#include "sgl_kernel_warp.h"
#else
#include "utils.h"
#endif

template <typename scalar_t, typename cache_t, bool IS_NEOX>
inline __device__ void apply_token_rotary_embedding(
    scalar_t* __restrict__ arr,
    const cache_t* __restrict__ cos_ptr,
    const cache_t* __restrict__ sin_ptr,
    int rot_offset,
    int embed_dim) {
  int x_index, y_index;
  // Round cache values to the query dtype, as in the same-dtype cache path.
  scalar_t cos, sin;
  if (IS_NEOX) {
    // GPT-NeoX style rotary embedding.
    x_index = rot_offset;
    y_index = embed_dim + rot_offset;
    cos = SGLANG_LDG(cos_ptr + x_index);
    sin = SGLANG_LDG(sin_ptr + x_index);
  } else {
    // GPT-J style rotary embedding.
    x_index = 2 * rot_offset;
    y_index = 2 * rot_offset + 1;
    cos = SGLANG_LDG(cos_ptr + x_index / 2);
    sin = SGLANG_LDG(sin_ptr + x_index / 2);
  }

  const scalar_t x = arr[x_index];
  const scalar_t y = arr[y_index];
  arr[x_index] = x * cos - y * sin;
  arr[y_index] = y * cos + x * sin;
}

template <typename scalar_t, typename cache_t, bool IS_NEOX>
inline __device__ void apply_rotary_embedding(
    scalar_t* __restrict__ query,  // [batch_size, seq_len, num_heads,
                                   // head_size] or [num_tokens, num_heads,
                                   // head_size]
    scalar_t* __restrict__ key,    // nullptr or
                                   // [batch_size, seq_len, num_kv_heads,
                                   // head_size] or [num_tokens, num_kv_heads,
                                   // head_size]
    const cache_t* cache_ptr,
    const int head_size,
    const int num_heads,
    const int num_kv_heads,
    const int rot_dim,
    const int token_idx,
    const int64_t query_stride,
    const int64_t key_stride,
    const int64_t head_stride) {
  const int embed_dim = rot_dim / 2;
  const cache_t* cos_ptr = cache_ptr;
  const cache_t* sin_ptr = cache_ptr + embed_dim;

  const int nq = num_heads * embed_dim;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int64_t token_head = token_idx * query_stride + head_idx * head_stride;
    const int rot_offset = i % embed_dim;
    apply_token_rotary_embedding<scalar_t, cache_t, IS_NEOX>(
        query + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim);
  }

  if (key != nullptr) {
    const int nk = num_kv_heads * embed_dim;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
      const int head_idx = i / embed_dim;
      const int64_t token_head = token_idx * key_stride + head_idx * head_stride;
      const int rot_offset = i % embed_dim;
      apply_token_rotary_embedding<scalar_t, cache_t, IS_NEOX>(
          key + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim);
    }
  }
}

template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void rotary_embedding_kernel(
    const int64_t* __restrict__ positions,      // [batch_size, seq_len] or
                                                // [num_tokens]
    scalar_t* __restrict__ query,               // [batch_size, seq_len, num_heads,
                                                // head_size] or [num_tokens, num_heads,
                                                // head_size]
    scalar_t* __restrict__ key,                 // nullptr or
                                                // [batch_size, seq_len, num_kv_heads,
                                                // head_size] or [num_tokens, num_kv_heads,
                                                // head_size]
    const cache_t* __restrict__ cos_sin_cache,  // [max_position, 2, rot_dim //
                                                // 2]
    const int rot_dim,
    const int64_t query_stride,
    const int64_t key_stride,
    const int64_t head_stride,
    const int num_heads,
    const int num_kv_heads,
    const int head_size) {
  // Each thread block is responsible for one token.
  const int token_idx = blockIdx.x;
  int64_t pos = positions[token_idx];
  const cache_t* cache_ptr = cos_sin_cache + pos * rot_dim;

  apply_rotary_embedding<scalar_t, cache_t, IS_NEOX>(
      query,
      key,
      cache_ptr,
      head_size,
      num_heads,
      num_kv_heads,
      rot_dim,
      token_idx,
      query_stride,
      key_stride,
      head_stride);
}

#ifdef TORCH_TARGET_VERSION
#define SGL_DISPATCH_FLOAT_TYPES(TYPE, NAME, ...)                                                              \
  THO_DISPATCH_SWITCH(                                                                                         \
      TYPE,                                                                                                    \
      NAME,                                                                                                    \
      THO_DISPATCH_CASE(SglScalarType::Float, __VA_ARGS__) THO_DISPATCH_CASE(SglScalarType::Half, __VA_ARGS__) \
          THO_DISPATCH_CASE(SglScalarType::BFloat16, __VA_ARGS__))

#else
#define SGL_DISPATCH_FLOAT_TYPES DISPATCH_FLOAT_TYPES
#endif

void rotary_embedding(
    SglTensor& positions,  // [batch_size, seq_len] or [num_tokens]
    SglTensor& query,      // [batch_size, seq_len, num_heads * head_size] or
                           // [num_tokens, num_heads * head_size] or
                           // [batch_size, seq_len, num_heads, head_size] or
                           // [num_tokens, num_heads, head_size]
    SglOptional<SglTensor> key,
    // null or
    // [batch_size, seq_len, num_kv_heads * head_size] or
    // [num_tokens, num_kv_heads * head_size] or
    // [batch_size, seq_len, num_heads, head_size] or
    // [num_tokens, num_heads, head_size]
    int64_t head_size,
    SglTensor& cos_sin_cache,  // [max_position, rot_dim]
    bool is_neox) {
  // num_tokens = batch_size * seq_len
  int64_t num_tokens = positions.numel();
  int positions_ndim = positions.dim();

  // Make sure num_tokens dim is consistent across positions, query, and key
  SGL_TORCH_CHECK(
      positions_ndim == 1 || positions_ndim == 2, "positions must have shape [num_tokens] or [batch_size, seq_len]");
  if (positions_ndim == 1) {
    SGL_TORCH_CHECK(
        query.size(0) == positions.size(0) && (!key.has_value() || key->size(0) == positions.size(0)),
        "query, key and positions must have the same number of tokens");
  }
  if (positions_ndim == 2) {
    SGL_TORCH_CHECK(
        query.size(0) == positions.size(0) && (!key.has_value() || key->size(0) == positions.size(0)) &&
            query.size(1) == positions.size(1) && (!key.has_value() || key->size(1) == positions.size(1)),
        "query, key and positions must have the same batch_size and seq_len");
  }

  // Make sure head_size is valid for query and key
  // hidden_size = num_heads * head_size
  int query_hidden_size = query.numel() / num_tokens;
  int key_hidden_size = key.has_value() ? key->numel() / num_tokens : 0;
  SGL_TORCH_CHECK(
      query_hidden_size % head_size == 0,
      "Expected query_hidden_size % head_size == 0 to be true, but got false.  "
      "(Could this error message be improved?  If so, please report an enhancement request to PyTorch.)");
  SGL_TORCH_CHECK(
      key_hidden_size % head_size == 0,
      "Expected key_hidden_size % head_size == 0 to be true, but got false.  "
      "(Could this error message be improved?  If so, please report an enhancement request to PyTorch.)");

  // Make sure query and key have consistent number of heads
  int num_heads = query_hidden_size / head_size;
  int num_kv_heads = key.has_value() ? key_hidden_size / head_size : num_heads;
  SGL_TORCH_CHECK(
      num_heads % num_kv_heads == 0,
      "Expected num_heads % num_kv_heads == 0 to be true, but got false.  "
      "(Could this error message be improved?  If so, please report an enhancement request to PyTorch.)");

  int rot_dim = cos_sin_cache.size(1);
  int seq_dim_idx = positions_ndim - 1;
  int64_t query_stride = query.stride(seq_dim_idx);
  int64_t key_stride = key.has_value() ? key->stride(seq_dim_idx) : 0;
  // Determine head stride: for [*, heads, head_size] use stride of last dim;
  // for flat [*, heads*head_size], heads blocks are contiguous of size
  // head_size
  int query_ndim = query.dim();
  int64_t head_stride = (query_ndim == positions_ndim + 2) ? query.stride(-2) : head_size;

  dim3 grid(num_tokens);
  dim3 block(std::min<int64_t>(num_heads * rot_dim / 2, 512));
  const auto guard = sgl_kernel::device_guard(query);
  const cudaStream_t stream = sgl_kernel::get_current_cuda_stream();
  SGL_DISPATCH_FLOAT_TYPES(query.scalar_type(), "rotary_embedding", [&] {
    auto launch = [&](auto* cache_ptr) {
      using cache_t = std::remove_cv_t<std::remove_pointer_t<decltype(cache_ptr)>>;
      if (is_neox) {
        rotary_embedding_kernel<scalar_t, cache_t, true><<<grid, block, 0, stream>>>(
            positions.const_data_ptr<int64_t>(),
            query.mutable_data_ptr<scalar_t>(),
            key.has_value() ? key->mutable_data_ptr<scalar_t>() : nullptr,
            cache_ptr,
            rot_dim,
            query_stride,
            key_stride,
            head_stride,
            num_heads,
            num_kv_heads,
            head_size);
      } else {
        rotary_embedding_kernel<scalar_t, cache_t, false><<<grid, block, 0, stream>>>(
            positions.const_data_ptr<int64_t>(),
            query.mutable_data_ptr<scalar_t>(),
            key.has_value() ? key->mutable_data_ptr<scalar_t>() : nullptr,
            cache_ptr,
            rot_dim,
            query_stride,
            key_stride,
            head_stride,
            num_heads,
            num_kv_heads,
            head_size);
      }
    };
    if (cos_sin_cache.scalar_type() == SglScalarType::Float) {
      launch(cos_sin_cache.const_data_ptr<float>());
    } else {
      launch(cos_sin_cache.const_data_ptr<scalar_t>());
    }
  });
}

#undef SGL_DISPATCH_FLOAT_TYPES
#undef SGLANG_LDG
