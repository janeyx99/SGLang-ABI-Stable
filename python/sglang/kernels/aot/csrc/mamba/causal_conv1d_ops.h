/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cstdint>
#include <optional>

#include "sgl_kernel_torch_compat.h"

void causal_conv1d_update(
    const SglTensor& x,
    const SglTensor& conv_state,
    const SglTensor& weight,
    const std::optional<SglTensor>& bias_,
    bool silu_activation,
    const std::optional<SglTensor>& cache_seqlens_,
    const std::optional<SglTensor>& conv_state_indices_,
    int64_t pad_slot_id);

void causal_conv1d_fwd(
    const SglTensor& x,
    const SglTensor& weight,
    const std::optional<SglTensor>& bias_,
    const std::optional<SglTensor>& conv_states,
    const std::optional<SglTensor>& query_start_loc,
    const std::optional<SglTensor>& cache_indices,
    const std::optional<SglTensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id);
