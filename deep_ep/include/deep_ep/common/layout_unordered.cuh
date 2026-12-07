#pragma once

// MIT License
//
// Copyright (c) 2025 DeepSeek
// Changes and additions copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


#include <cstdint>

#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/math.cuh>

namespace deep_ep {

// Per-channel shared-memory TMA buffer count for the unordered hybrid dispatch kernel:
// 1 for the scale-out send warp + 2 for the forward warp (double-buffered
// loads). The host channel budget and the kernel pool must both use this.
constexpr int kNumDispatchSendBuffers = 1;
constexpr int kNumDispatchFwdBuffers = 2;
constexpr int kNumDispatchBuffersPerChannel = kNumDispatchSendBuffers + kNumDispatchFwdBuffers;

}  // namespace deep_ep

namespace deep_ep::elastic::layout {

// Maximum number of token parts per scale-out channel in the unordered dispatch
static constexpr int kNumMaxParts = 64;

// Scale-out token of the unordered hybrid kernels: the regular token layout followed by an
// 8-byte in-band header, placed after the metadata at the next 8-byte boundary.
struct TokenLayoutUnordered : TokenLayout {
    static constexpr int kHdrBytes = sizeof(int64_t);

    __forceinline__ __device__ __host__
    TokenLayoutUnordered(const int& num_hidden_bytes, const int& num_sf_bytes,
                         const int& num_topk, const bool& with_metadata, void* base = nullptr) :
        TokenLayout(num_hidden_bytes, num_sf_bytes, num_topk, with_metadata, base) {
        num_metadata_bytes = math::align<int>(num_metadata_bytes, sizeof(int64_t)) + kHdrBytes;
    }

    __forceinline__ __device__ __host__ int64_t* get_hdr_ptr() const {
        return math::advance_ptr<int64_t>(get_metadata_ptr(), num_metadata_bytes - kHdrBytes);
    }
};

// `BufferLayout` over `TokenLayoutUnordered`, so that sub-buffers and tokens keep the header
template <bool kWithMBarrier>
struct BufferLayoutUnordered : BufferLayout<kWithMBarrier> {
    using base_t = BufferLayout<kWithMBarrier>;

    __forceinline__ __device__ __host__
    BufferLayoutUnordered(const TokenLayoutUnordered& token_layout,
                          const int& num_ranks,
                          const int& max_num_tokens_per_rank,
                          void* base = nullptr) :
        base_t(token_layout, num_ranks, max_num_tokens_per_rank, base) {}

    __forceinline__ __device__ __host__
    explicit BufferLayoutUnordered(const base_t& buffer) : base_t(buffer) {}

    __forceinline__ __device__ __host__
    BufferLayoutUnordered get_rank_buffer(const int& rank_idx) const {
        return BufferLayoutUnordered(base_t::get_rank_buffer(rank_idx));
    }

    template <int kNumTokensPerChannel>
    __forceinline__ __device__ __host__
    BufferLayoutUnordered get_channel_buffer(const int& channel_idx) const {
        return BufferLayoutUnordered(base_t::template get_channel_buffer<kNumTokensPerChannel>(channel_idx));
    }

    __forceinline__ __device__ __host__
    TokenLayoutUnordered get_token_buffer(const int& token_idx, const bool& global = false) const {
        const auto& token_layout = base_t::token_layout;
        return TokenLayoutUnordered(token_layout.num_hidden_bytes, token_layout.num_sf_bytes,
                                   token_layout.num_topk, token_layout.with_metadata,
                                   base_t::get_token_buffer(token_idx, global).get_base_ptr());
    }
};

// Tail word of a channel's per-peer forward list when the unordered dispatch records two FIFOs
// (an ordered-dispatch tail is a plain non-negative list index):
//   bit 31       tag
//   bits 30..16  number of local tokens, recorded from the list top downward
//   bits 15..0   number of remote tokens, recorded from entry 0 upward
constexpr unsigned kForwardFifoTag = 0x80000000u;
constexpr int kForwardFifoRemoteMask = 0xffff;
constexpr int kForwardFifoLocalShift = 16;
constexpr int kForwardFifoLocalMask = 0x7fff;

template <int kForwardListTop>
__forceinline__ __device__ __host__ int pack_forward_fifo_tails(const int& num_remote, const int& num_local) {
    EP_STATIC_ASSERT(kForwardListTop <= kForwardFifoLocalMask, "The FIFO lengths must fit in 15 bits");
    return static_cast<int>(kForwardFifoTag | static_cast<unsigned>(num_remote) |
                            (static_cast<unsigned>(num_local) << kForwardFifoLocalShift));
}

__forceinline__ __device__ __host__ bool is_forward_fifo_tails(const int& tail) {
    return tail < 0;
}

__forceinline__ __device__ __host__ int forward_fifo_num_remote(const int& tail) {
    return tail & kForwardFifoRemoteMask;
}

__forceinline__ __device__ __host__ int forward_fifo_num_local(const int& tail) {
    return (tail >> kForwardFifoLocalShift) & kForwardFifoLocalMask;
}

}  // namespace deep_ep::elastic::layout

namespace deep_ep::elastic {

// Packing for `token_map_at_dispatch[token][k]`. Written by dispatch, read by the combine epilogue.
// Layout (int32):
//   bits [30:26] — dst_scaleout_rank (5 bits, 0..31)
//   bits [25:12] — slot within `recv[dst_scaleout_rank][channel × slots_per_channel + slot]` (14 bits, 0..16383)
//   bits [11:0]  — channel index (12 bits, 0..4095)
// Field widths add up to 31, leaving bit 31 clear on any valid entry. The epilogue reuses the
// `-1`/`< 0` sentinel convention that `compute_topk_slots` produces for trailing (unused) `topk_slot_idx`
// entries — `combine_reduce` predicates loads via `ldg_with_gez_pred`'s sign check. Keeping bit 31
// clear on valid entries preserves this shared sentinel invariant so no extra masking is needed.
constexpr int kCombineRecvMapChannelBits = 12;
constexpr int kCombineRecvMapSlotBits    = 14;
constexpr int kCombineRecvMapRankBits    = 5;
constexpr int kCombineRecvMapChannelMask = (1 << kCombineRecvMapChannelBits) - 1;
constexpr int kCombineRecvMapSlotMask    = (1 << kCombineRecvMapSlotBits) - 1;
constexpr int kCombineRecvMapRankMask    = (1 << kCombineRecvMapRankBits) - 1;
constexpr int kCombineRecvMapSlotShift    = kCombineRecvMapChannelBits;
constexpr int kCombineRecvMapRankShift    = kCombineRecvMapChannelBits + kCombineRecvMapSlotBits;

__device__ __host__ __forceinline__
int pack_combine_recv_addr(const int& rank, const int& slot, const int& channel) {
    return (rank << kCombineRecvMapRankShift) | (slot << kCombineRecvMapSlotShift) | channel;
}

__device__ __host__ __forceinline__
void unpack_combine_recv_addr(const int& packed, int& rank, int& slot, int& channel) {
    rank    = (packed >> kCombineRecvMapRankShift) & kCombineRecvMapRankMask;
    slot    = (packed >> kCombineRecvMapSlotShift) & kCombineRecvMapSlotMask;
    channel = packed & kCombineRecvMapChannelMask;
}

}  // namespace deep_ep::elastic

namespace deep_ep::elastic::layout {

// Workspace of the unordered hybrid kernels: the shared layout followed by the small-batch slots
struct WorkspaceLayoutUnordered : WorkspaceLayout {
    // Small-batch kernels index their per-channel tails by scale-up rank, capped at 64
    // (both hybrid kernels static-assert `kNumScaleupRanks <= 64`).
    static constexpr int kNumMaxSBScaleupRanks = 64;

    using WorkspaceLayout::WorkspaceLayout;

    static int64_t get_num_bytes() {
        int64_t num_bytes = WorkspaceLayout::get_num_bytes();

        // Small-batch hybrid kernels (no entry/exit barriers). Every slot that a peer writes and
        // the owner later resets exists once per iteration parity, so a peer running one
        // iteration ahead can never collide with the owner's reset. Dispatch slots alternate with
        // the dispatch iteration, combine slots with the combine iteration.
        // Scale-out notify recv counts (rank + expert), 2 parities
        num_bytes += 2 * (kNumMaxRanks + kNumMaxExperts) * sizeof(int);
        // Dispatch linked-list tails (forwarder -> peer epilogue), 2 parities
        num_bytes += 2 * kNumMaxChannels * kNumMaxSBScaleupRanks * sizeof(int);
        // Combine scale-up tails, 2 parities
        num_bytes += 2 * kNumMaxChannels * kNumMaxSBScaleupRanks * sizeof(int);
        // Dispatch done flags (monotonic iteration epochs), one per scale-up peer
        num_bytes += kNumMaxSBScaleupRanks * sizeof(int);
        // Scale-out notify send counts (rank + expert), 2 parities: the dispatch two calls later
        // is the next writer of a parity, so its count puts never need a flush before exit
        num_bytes += 2 * (kNumMaxRanks + kNumMaxExperts) * sizeof(int);
        // Call sequence of the small-batch dispatch and combine (completed count and current call)
        num_bytes += 4 * sizeof(int);

        return num_bytes;
    }

    // Small-batch regions (appended after the base layout's AGRS signals, see `get_num_bytes`)
    __forceinline__ __device__ __host__ int* get_sb_scaleout_count_base_ptr(const int& parity) const {
        const auto base_ptr = math::advance_ptr<int>(
            get_agrs_session_signal_ptr(0), kNumMaxRanks * sizeof(int));
        return base_ptr + parity * (kNumMaxRanks + kNumMaxExperts);
    }

    // Same indexing as the recv side of `get_scaleout_rank_count_ptr` / `get_scaleout_expert_count_ptr`
    __forceinline__ __device__ __host__ int* get_sb_scaleout_rank_count_ptr(
        const int& parity, const int& scaleout_rank_idx = 0, const int& scaleup_rank_idx = 0) const {
        return get_sb_scaleout_count_base_ptr(parity) + scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx;
    }

    __forceinline__ __device__ __host__ int* get_sb_scaleout_expert_count_ptr(
        const int& parity, const int& scaleout_rank_idx = 0, const int& expert_idx = 0) const {
        return get_sb_scaleout_count_base_ptr(parity) + num_ranks +
            scaleout_rank_idx * (num_scaleup_ranks * num_experts_per_rank) + expert_idx;
    }

    __forceinline__ __device__ __host__ int* get_sb_dispatch_ll_tail_ptr(
        const int& parity, const int& channel_idx, const int& scaleup_rank_idx) const {
        const auto base_ptr = get_sb_scaleout_count_base_ptr(2);
        return base_ptr + parity * (kNumMaxChannels * kNumMaxSBScaleupRanks) +
            channel_idx * num_scaleup_ranks + scaleup_rank_idx;
    }

    __forceinline__ __device__ __host__ int* get_sb_combine_tail_ptr(
        const int& parity, const int& channel_idx, const int& scaleup_rank_idx) const {
        const auto base_ptr = get_sb_dispatch_ll_tail_ptr(2, 0, 0);
        return base_ptr + parity * (kNumMaxChannels * kNumMaxSBScaleupRanks) +
            channel_idx * num_scaleup_ranks + scaleup_rank_idx;
    }

    // Written (NVLink `st.release`) by scale-up peer j with its dispatch iteration when its
    // forwarding is complete; polled by the copy epilogue instead of the exit barrier.
    __forceinline__ __device__ __host__ int* get_sb_dispatch_done_flag_ptr(const int& scaleup_rank_idx) const {
        return get_sb_combine_tail_ptr(2, 0, 0) + scaleup_rank_idx;
    }

    // Send side of the scale-out notify counts, laid out like `get_scaleout_rank_expert_count_ptr<true>`
    __forceinline__ __device__ __host__ int* get_sb_scaleout_count_send_base_ptr(const int& parity) const {
        // (no `const int&` on the static member: device code cannot bind a reference to it)
        return get_sb_combine_tail_ptr(2, 0, 0) + static_cast<int>(kNumMaxSBScaleupRanks) +
            parity * (kNumMaxRanks + kNumMaxExperts);
    }

    // Call sequence of the small-batch kernels (`kind` 0 = dispatch, 1 = combine), kept in device
    // memory because a kernel argument is frozen by CUDA graph capture. `get_sb_seq_done_ptr` holds
    // the number of completed calls: the kernel uses that plus one as its sequence (a plain load,
    // nothing else writes the word while it runs) and the call's epilogue, which runs after the
    // kernel and before the next call, stores the sequence it saw. The copy epilogue takes it from
    // the done flag; the combine leaves it in `get_sb_seq_cur_ptr` for the reduce epilogue
    __forceinline__ __device__ __host__ int* get_sb_seq_done_ptr(const int& kind) const {
        return get_sb_scaleout_count_send_base_ptr(2) + kind;
    }

    __forceinline__ __device__ __host__ int* get_sb_seq_cur_ptr(const int& kind) const {
        return get_sb_scaleout_count_send_base_ptr(2) + 2 + kind;
    }
};

#ifdef __CUDACC__
// This call's sequence (see `get_sb_seq_done_ptr`): a plain load, the word changes only between
// kernels
__forceinline__ __device__ int sb_read_seq(const WorkspaceLayoutUnordered& workspace_layout, const int& kind) {
    int done;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(done) : "l"(workspace_layout.get_sb_seq_done_ptr(kind)) : "memory");
    return done + 1;
}

__forceinline__ __device__ void sb_store_seq_word(int* ptr, const int& value) {
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}
#endif

}  // namespace deep_ep::elastic::layout
