#pragma once

// MIT License
//
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/impls/proxy_ring_unordered.cuh>

#include "../../jit/compiler.hpp"
#include "../../jit/launch_runtime.hpp"

namespace deep_ep::elastic {

// Small-batch (decode) mode of the unordered hybrid kernels, see `hybrid_dispatch_unordered_sb.cuh`.
// A buffer whose capacity (`num_max_tokens_per_rank` at construction) is at most this runs every call
// in the mode; the decision never depends on a call's own token bound
constexpr int kSmallBatchMaxTokens = 256;
// Each of the four small-batch regions (two combine halves, then two dispatch halves) starts aligned
constexpr int64_t kSmallBatchRegionAlignment = 4096;
// From 16 SMs on, 3 channels per SM: the combine block then has 11 warps, which compile for 168
// registers instead of 128, and 16 SMs keep the channel count of 12 SMs x 4
constexpr int kSmallBatchChannelsPerSMFrom16SMs = 3;

// What the small-batch kernels and epilogues need besides the high-throughput arguments
struct UnorderedSmallBatchArgs {
    // Offset of this kernel's parity-0 half in the buffer (combine halves first, then dispatch)
    int64_t buffer_offset;
    // Size of one half: the kernels add their call parity times this
    int64_t buffer_stride;
    // The call sequence lives in the workspace, because CUDA graphs freeze kernel arguments
    void* workspace;
};

// One combine half and one dispatch half at the buffer's capacity, each aligned. The dispatch half is
// sized for the largest token (BF16 payload plus FP8 scales)
template <typename buffer_t>
static std::pair<int64_t, int64_t> get_small_batch_region_bytes(const int& capacity, const int& hidden, const int& num_topk,
                                                                const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                                                const bool& is_scaleup_nvlink,
                                                                const bool& allow_multiple_reduction) {
    const auto combine_bytes = buffer_t::get_combine_buffer_size(
        capacity, hidden, num_topk, num_scaleout_ranks, num_scaleup_ranks, is_scaleup_nvlink, allow_multiple_reduction);
    const auto dispatch_bytes = buffer_t::get_dispatch_buffer_size(
        capacity, hidden, /*num_sf_packs=*/math::ceil_div(hidden, 32), num_topk,
        /*elem_size=*/2, num_scaleout_ranks, num_scaleup_ranks, is_scaleup_nvlink);
    return {math::align<int64_t>(combine_bytes, kSmallBatchRegionAlignment),
            math::align<int64_t>(dispatch_bytes, kSmallBatchRegionAlignment)};
}

// Small-batch combine: scale-up warps per channel. One warp pushes about 14 KB per 3 us to the
// peers (one bulk store at a time), so the send phase of a decode-sized combine is bounded by
// the longest per-warp chain; every channel gets as many sending warps as the shared memory
// and the block size allow, up to 4. The shared memory holds one staging buffer per data warp,
// the proxy rings, the tail publisher's hand-off and every scale-up warp's reordered linked
// lists (see `send_partials` in the kernel).
static int get_small_batch_scaleup_warps_per_channel(const layout::TokenLayout& token_layout,
                                                    const int& num_channels_per_sm,
                                                    const int& num_smem_bytes,
                                                    const int& num_proxy_warps,
                                                    const int& num_scaleout_ranks,
                                                    const int& num_scaleup_ranks,
                                                    const int& num_max_tokens_per_channel) {
    constexpr int kMaxScaleupWarpsPerChannel = 4;
    const auto token_bytes = token_layout.get_num_bytes<true, int64_t>();
    const auto ring_bytes = ProxyRingLayout::get_num_bytes(num_channels_per_sm, kProxyRingDepthSmallBatch);
    const int64_t list_len = static_cast<int64_t>(num_scaleout_ranks) * num_max_tokens_per_channel + 1;
    const auto fits = [&](const int& per_channel) {
        const int64_t num_scaleup_warps = static_cast<int64_t>(per_channel) * num_channels_per_sm;
        const int64_t publisher_bytes = num_scaleup_warps * (2 + num_scaleup_ranks) * static_cast<int64_t>(sizeof(int));
        const int64_t list_bytes = num_scaleup_warps * 3 * num_scaleup_ranks * list_len * static_cast<int64_t>(sizeof(int));
        // A block of at most 12 warps compiles for 168 registers instead of 128, which the
        // forwarders' reduce step needs; a third warp per channel is not worth that
        const int num_warps = (per_channel + 1) * num_channels_per_sm + num_proxy_warps;
        return (num_scaleup_warps + num_channels_per_sm) * token_bytes + ring_bytes + publisher_bytes + list_bytes <= num_smem_bytes and
               num_warps <= 32 and (per_channel <= 2 or num_warps <= 12);
    };
    int per_channel = kMaxScaleupWarpsPerChannel;
    while (per_channel > 1 and not fits(per_channel))
        -- per_channel;
    return std::max(per_channel, 1);
}

// The small-batch arguments of one call, or none when the mode is off. `shape` is the buffer's
// (capacity, hidden, top-k) at construction, capacity 0 when the capacity does not select the mode.
// The regions sit at fixed offsets: two combine halves, then two dispatch halves
template <typename buffer_t>
static std::optional<UnorderedSmallBatchArgs> get_small_batch_args(const bool& use_unordered_hybrid_kernel,
                                                                   const std::tuple<int, int, int>& shape,
                                                                   const bool& is_dispatch,
                                                                   const int& num_max_tokens_per_rank, const int& hidden,
                                                                   const int& num_topk,
                                                                   const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                                                   const bool& is_scaleup_nvlink,
                                                                   const bool& allow_multiple_reduction,
                                                                   const int64_t& num_gpu_buffer_bytes, void* workspace) {
    const auto [capacity, sb_hidden, sb_num_topk] = shape;
    if (not use_unordered_hybrid_kernel or num_scaleout_ranks <= 1 or capacity <= 0)
        return std::nullopt;
    const auto [combine_bytes, dispatch_bytes] = get_small_batch_region_bytes<buffer_t>(
        capacity, sb_hidden, sb_num_topk, num_scaleout_ranks, num_scaleup_ranks, is_scaleup_nvlink, allow_multiple_reduction);
    if (2 * (combine_bytes + dispatch_bytes) > num_gpu_buffer_bytes)
        return std::nullopt;
    EP_HOST_ASSERT(num_max_tokens_per_rank <= capacity and hidden == sb_hidden and num_topk == sb_num_topk and
                   "a small-batch buffer only takes calls within its capacity and construction shape");
    return UnorderedSmallBatchArgs{.buffer_offset = is_dispatch ? 2 * combine_bytes : 0,
                                   .buffer_stride = is_dispatch ? dispatch_bytes : combine_bytes,
                                   .workspace = workspace};
}

// Buffer bytes a small-batch buffer of this capacity needs for its four regions
template <typename buffer_t>
static int64_t get_small_batch_buffer_bytes(const int& capacity, const int& hidden, const int& num_topk,
                                            const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                            const bool& is_scaleup_nvlink, const bool& allow_multiple_reduction) {
    const auto [combine_bytes, dispatch_bytes] = get_small_batch_region_bytes<buffer_t>(
        capacity, hidden, num_topk, num_scaleout_ranks, num_scaleup_ranks, is_scaleup_nvlink, allow_multiple_reduction);
    return 2 * (combine_bytes + dispatch_bytes);
}

// Small-batch dispatch: template arguments and launch, see `DispatchRuntime`. The kernel takes its call
// sequence from the workspace and adds its parity times the stride to the parity-0 half.
// NOTE: keep in sync with the unordered branches of `DispatchRuntime` in dispatch.hpp
template <typename args_t>
static std::string get_small_batch_dispatch_func_name(const args_t& args) {
    return fmt::format("hybrid_unordered_dispatch_impl<true, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                       args.do_cpu_sync,
                       args.reuse_slot_indices,
                       args.unordered->allow_multiple_reduction,
                       args.unordered->do_expand,
                       args.unordered->double_buffer_forward,
                       args.launch_args.grid_dim.first,
                       args.num_notify_warps, args.num_scaleout_warps, args.num_forward_warps,
                       args.num_scaleout_ranks, args.num_scaleup_ranks,
                       args.num_hidden_bytes, args.num_sf_packs,
                       args.num_max_tokens_per_rank,
                       args.num_experts, args.num_topk, args.expert_alignment,
                       args.num_qps, args.num_timeout_cycles,
                       args.unordered->gin_indexed_signals_cnt);
}

template <typename args_t>
static void launch_small_batch_dispatch(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config,
                                        const args_t& args) {
    const auto& sb = args.unordered->use_unordered_small_batch.value();
    EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(
        kernel, config,
        args.x, args.sf, args.topk_idx, args.topk_weights,
        args.copied_topk_idx,
        args.cumulative_local_expert_recv_stats,
        args.psum_num_recv_tokens_per_scaleup_rank,
        args.psum_num_recv_tokens_per_expert,
        args.num_unaligned_recv_tokens_per_expert,
        args.dst_buffer_slot_idx,
        args.token_metadata_at_forward,
        args.unordered->token_map_at_dispatch,
        args.num_tokens,
        args.sf_token_stride, args.sf_hidden_stride,
        args.nccl_dev_comm, args.nccl_window,
        math::advance_ptr(args.buffer, sb.buffer_offset),
        args.workspace, args.mapped_host_workspace,
        args.scaleout_rank_idx, args.scaleup_rank_idx,
        0, sb.buffer_stride));
}

// Small-batch copy epilogue, see `DispatchCopyEpilogueRuntime`.
// NOTE: keep in sync with `DispatchCopyEpilogueRuntime` in dispatch.hpp
template <typename args_t>
static std::string get_small_batch_copy_epilogue_code(const args_t& args) {
    return fmt::format(R"(
#include <deep_ep/impls/dispatch_copy_epilogue_unordered_sb.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch_copy_epilogue_impl_sb<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",
                       args.do_expand, args.cached_mode, args.do_zero_padding,
                       args.launch_args.grid_dim.first, args.num_channels, args.num_warps,
                       args.num_scaleout_ranks, args.num_scaleup_ranks,
                       args.num_hidden_bytes, args.num_sf_packs,
                       args.num_max_tokens_per_rank,
                       args.num_experts, args.num_topk, args.expert_alignment,
                       args.debug_checks);
}

template <typename args_t>
static void launch_small_batch_copy_epilogue(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config,
                                             const args_t& args) {
    const auto& sb = args.use_unordered_small_batch.value();
    EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(kernel, config,
                                             math::advance_ptr(args.buffer, sb.buffer_offset), args.workspace,
                                             args.psum_num_recv_tokens_per_scaleup_rank,
                                             args.psum_num_recv_tokens_per_expert,
                                             args.recv_x, args.recv_sf, args.recv_topk_idx, args.recv_topk_weights,
                                             args.recv_src_metadata,
                                             args.channel_linked_list,
                                             args.num_unaligned_recv_tokens_per_expert,
                                             args.num_recv_tokens,
                                             args.recv_sf_token_stride, args.recv_sf_hidden_stride,
                                             args.scaleout_rank_idx, args.scaleup_rank_idx,
                                             sb.buffer_stride));
}

// Small-batch combine: template arguments and launch, see `CombineRuntime`.
// NOTE: keep in sync with the unordered branches of `CombineRuntime` in combine.hpp
template <typename args_t>
static std::string get_small_batch_combine_func_name(const args_t& args) {
    return fmt::format("hybrid_unordered_combine_impl<true, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                       args.unordered->gin_indexed_signals_cnt,
                       args.use_expanded_layout, args.allow_multiple_reduction,
                       args.launch_args.grid_dim.first,
                       args.num_scaleup_warps, args.num_forward_warps,
                       args.num_scaleout_ranks, args.num_scaleup_ranks,
                       args.hidden,
                       args.num_max_tokens_per_rank,
                       args.num_experts,
                       args.num_topk,
                       args.num_qps,
                       args.num_timeout_cycles);
}

template <typename args_t>
static void launch_small_batch_combine(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config,
                                       const args_t& args) {
    const auto& sb = args.unordered->use_unordered_small_batch.value();
    EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(kernel, config,
                                             args.x, args.topk_weights,
                                             args.src_metadata,
                                             args.psum_num_recv_tokens_per_scaleup_rank,
                                             args.token_metadata_at_forward,
                                             args.channel_linked_list,
                                             args.unordered->token_map_at_dispatch,
                                             args.nccl_dev_comm, args.nccl_window,
                                             math::advance_ptr(args.buffer, sb.buffer_offset), args.workspace,
                                             args.scaleout_rank_idx, args.scaleup_rank_idx,
                                             args.num_reduced_tokens,
                                             args.unordered->num_combined_tokens,
                                             0, sb.buffer_stride));
}

// Small-batch reduce epilogue, see `CombineReduceEpilogueRuntime`.
// NOTE: keep in sync with the unordered branches of `CombineReduceEpilogueRuntime` in combine.hpp
template <typename args_t>
static std::string get_small_batch_reduce_epilogue_code(const args_t& args) {
    return fmt::format(R"(
#include <deep_ep/impls/combine_reduce_epilogue_unordered_sb.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine_reduce_epilogue_impl_sb<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",
                       args.use_expanded_layout, args.allow_multiple_reduction,
                       args.launch_args.grid_dim.first,
                       args.launch_args.num_threads / 32,
                       args.num_scaleout_ranks, args.num_scaleup_ranks,
                       args.hidden,
                       args.num_max_tokens_per_rank,
                       args.num_experts, args.num_topk,
                       args.unordered->num_channels, args.debug_checks);
}

template <typename args_t>
static void launch_small_batch_reduce_epilogue(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config,
                                               const args_t& args) {
    const auto& sb = args.unordered->use_unordered_small_batch.value();
    EP_CUDA_UNIFIED_CHECK(jit::launch_kernel(kernel, config,
                                             args.combined_x,
                                             args.combined_topk_weights,
                                             args.combined_topk_idx,
                                             args.reduce_buffer,
                                             args.bias_0, args.bias_1,
                                             args.unordered->token_map_at_dispatch,
                                             args.num_combined_tokens,
                                             args.scaleout_rank_idx, args.scaleup_rank_idx,
                                             sb.workspace, sb.buffer_stride));
}

}  // namespace deep_ep::elastic
