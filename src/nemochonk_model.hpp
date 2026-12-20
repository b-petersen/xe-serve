// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native Mistral 5 / NemoChonk (Nano 95B-A7B & Flash 422B-A24B) Xe2 execution engine.
// Supports single-GPU, multi-GPU --pp auto (with P2P hand-off), pure --ep 2 (concurrent 2-GPU
// routed-expert sharding over 768-dim latent AllReduce), 3-tier VRAM->RAM->O_DIRECT NVMe MoE
// streaming, built-in Depth-3 MoE MTP (ndiff = 0), and lineage prefix caching.

#include "dsv41_ep.hpp"
#include "l0_runtime.hpp"
#include "nemochonk_config.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kNemoChonkMtpMaxK = 3;

struct NemoChonkOptions {
    std::string kernel_dir = "kernels";
    int device = 0;
    int max_seq_len = 8192;
    int expert_vram_slots = 0;                 // 0 = auto-size (100% resident when free VRAM suffices)
    uint64_t expert_host_bytes = 16ULL << 30;  // warm pinned RAM tier when spilling experts
    bool host_tier_disabled = false;
    int block_begin = 0;
    int block_end = -1;                        // half-open block range [block_begin, block_end); -1 = all blocks
    uint64_t vram_reserve_bytes = 0;
    bool rollback = false;                     // allocate GDP/conv verify snapshots for MTP rollback()
    bool mtp_disable = false;                  // --no-mtp: skip loading built-in MTP block
    bool use_fp8_dense = true;                 // quantize qscale_weight BF16 linears to FP8 1x32 UE8M0 on load
    std::string moe_hot_profile;               // --moe-hot-profile: preload/save hottest VRAM+RAM experts (.nchp)
    bool verbose = false;
    int ep_size = 1;
    int ep_rank = 0;
    int tp_size = 1;
    int tp_rank = 0;
    Dsv41EpPeer* ep_peer = nullptr;
    bool b8_pages = false;
    bool pair_mode = false;                    // set internally by the TP2 pipeline
    int pair_width = 2;
};

struct NemoChonkStageState {
    int start_pos = 0;
    std::vector<uint16_t> streams;             // [S, 3*dim] BF16 wide residual streams (fallback relay)
    uint16_t* streams_pinned = nullptr;        // optional pinned host input staging buffer
    uint16_t* out_streams_pinned = nullptr;    // optional separate pinned output buffer (for N-stage wave PP prefill)
    size_t streams_pinned_elems = 0;
    bool via_p2p = false;
    bool allow_p2p = true;
};

struct NemoChonkValidateReport {
    NemoChonkSchemaReport schema;
    std::string summary;
};

// Exact GPU top-K readback row for fast zero-full-vocab-D2H sampling (greedy, top_k <= 64, or min_p certificate).
// Every unreturned vocabulary logit is strictly <= tail_bound (max of shard kTopK-th logits).
struct NemoChonkTopKRow {
    static constexpr int kShardK = 64;
    static constexpr int kMaxCand = 128; // 64 on 1 GPU, 128 on TP=2 (two 64-element shards)
    float val[kMaxCand] = {};
    int   idx[kMaxCand] = {};
    int   count = 0;
    float tail_bound = -1e38f;
};

// Strict total order for GPU top-K candidates: descending value, smaller token id on ties, NaNs last.
inline bool nc_topk_better(float av, int aid, float bv, int bid) noexcept {
    const bool a_nan = (av != av);
    const bool b_nan = (bv != bv);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan) return aid < bid;
    if (av != bv) return av > bv;
    return aid < bid;
}

// Sort a NemoChonkTopKRow in-place by nc_topk_better so idx[0] is guaranteed exact argmax.
inline void nc_sort_topk_row(NemoChonkTopKRow& row) noexcept {
    const int n = (row.count < 0) ? 0 : (row.count > NemoChonkTopKRow::kMaxCand ? NemoChonkTopKRow::kMaxCand : row.count);
    row.count = n;
    for (int i = 1; i < n; ++i) {
        const float v = row.val[i];
        const int id = row.idx[i];
        int j = i - 1;
        while (j >= 0 && nc_topk_better(v, id, row.val[j], row.idx[j])) {
            row.val[j + 1] = row.val[j];
            row.idx[j + 1] = row.idx[j];
            --j;
        }
        row.val[j + 1] = v;
        row.idx[j + 1] = id;
    }
}

class NemoChonkModel {
public:
    static constexpr int kMaxVerify = 16;
    static constexpr int kMaxPrefill = 32768;

    NemoChonkModel(const std::string& model_dir, const NemoChonkOptions& opt);
    NemoChonkModel(L0Runtime& rt, const std::string& model_dir, const NemoChonkOptions& opt);
    ~NemoChonkModel();
    NemoChonkModel(const NemoChonkModel&) = delete;
    NemoChonkModel& operator=(const NemoChonkModel&) = delete;

    static NemoChonkValidateReport validate(const std::string& model_dir);

    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                bool all_logits = false, bool skip_logits = false);
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      std::vector<float>* logits, bool all_logits = false, bool skip_logits = false,
                      const std::function<bool()>* abort_fn = nullptr);
    int forward_stage_wide_3tier(const std::vector<int32_t>& tokens, int start_pos, uint16_t* h_streams,
                                 std::vector<float>* logits, bool skip_logits = false,
                                 const std::function<bool()>* abort_fn = nullptr);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                             std::vector<int>& out_toks, std::vector<float>* out_vals = nullptr);
    void forward_topk(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      bool all_rows, std::vector<NemoChonkTopKRow>& out_rows);
    void read_last_logits_row(int row, float* dst_shard);

    // Compact host-RAM checkpoint of the stage's recurrent/ring state (GDP FP32 states + conv rings +
    // MTP hidden state). Large DSA FP8 KV and indexer caches stay in VRAM at 0..pos-1 along token lineage.
    struct StagePrefixSnap {
        int bb = 0, be = 0;
        bool has_mtp = false;
        int cur_pos = 0;
        struct GdpSnap {
            int gdp_idx = 0;
            std::vector<uint8_t> state;        // [n_v_heads, 64, 128] FP32
            std::vector<uint8_t> conv_ring;    // [3, conv_channels] BF16
        };
        std::vector<GdpSnap> gdp;
        std::vector<uint8_t> mtp_last_h;       // [dim] BF16 (last committed target hidden state)
        int mtp_kv_len = 0;
        uint64_t bytes() const {
            uint64_t b = mtp_last_h.size();
            for (const auto& g : gdp) b += g.state.size() + g.conv_ring.size();
            return b;
        }
    };

    StagePrefixSnap capture_prefix_snapshot();
    void restore_prefix_snapshot(const StagePrefixSnap& snap);
    void rollback(int keep_pos);
    void reset();

    // Built-in Depth-3 MoE MTP (last stage; no-op elsewhere).
    bool has_mtp() const;
    void mtp_begin(int n_prompt);
    void mtp_catchup(const std::vector<int32_t>& hist, int up_to_pos);
    int mtp_step(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, std::vector<float>* logits);
    bool mtp_step_topk(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, NemoChonkTopKRow& out_row);
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    using MtpSampleFn = std::function<int(const float* logits, int vocab, std::vector<int>& q_ids, std::vector<float>& q_probs)>;
    using MtpTopKSampleFn = std::function<int(const NemoChonkTopKRow& row, std::vector<int>& q_ids, std::vector<float>& q_probs)>;
    int mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const MtpSampleFn& sample_fn,
                            std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                            std::vector<std::vector<float>>& out_q_probs);
    int mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k, const MtpTopKSampleFn& sample_fn,
                                 std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                                 std::vector<std::vector<float>>& out_q_probs);
    std::string mtp_stats() const;

    void link_producer(NemoChonkModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_consumer(const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev);
    void link_reset();
    bool link_inbox_ready(size_t bytes) const;
    void link_ep_peers();
    bool ep2() const { return opt_.ep_size > 1; }
    bool tp2() const { return opt_.tp_size > 1; }
    float last_argmax_val() const;
    int vocab_shard_offset() const;

    const NemoChonkConfig& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    int block_begin() const { return bb_; }
    int block_end() const { return be_; }
    bool is_last_stage() const { return be_ == cfg_.num_blocks(); }
    bool is_3tier() const;
    void save_hot_profile() const;
    std::string describe() const;
    std::string tier_stats() const;

private:
    friend class NemoChonkPipeline;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    L0Runtime* rt_ = nullptr;
    std::unique_ptr<L0Runtime> owned_rt_;
    NemoChonkConfig cfg_;
    NemoChonkOptions opt_;
    int bb_ = 0, be_ = 0;
};

struct NemoChonkPipelineOptions {
    int pp = 1;                                // 1, 2, or 0 = auto
    int ep = 1;                                // --ep 2: pure expert parallelism across 2 GPUs
    int tp = 1;                                // --tp 2: full 2-GPU tensor parallelism (1,216 GB/s on 2x B70!)
    std::vector<int> devices;
    bool force_spirv = false;
    uint64_t host_budget_bytes = 0;
    bool host_tier_disabled = false;
    NemoChonkOptions model;
    bool pair_mode = false;                    // exclusive packed greedy TP2, host relay
    bool pair_diagnostic_logits = false;       // allow read_last_logits_row after b2_step (1 + drafted rows per segment)
    int pair_width = 2;                        // 4 requires pair_mode; MTP depth at most one
};

namespace detail {
void validate_nc_pair_options(const NemoChonkPipelineOptions& opt);
struct NcPairPositions {
    int expected[4] = {};
    NcPairPositions advance(const std::vector<int32_t>& tokens, const std::vector<int>& slots,
                            const std::vector<int>& positions, int vocab, int limit, int width = 2) const;
};
struct NcB2Teacher { int token, draft = -1; };
struct NcB2Segment {
    int slot, pos, input, depth;
    int row = 0, ring = 0, drafts = 0;
    int size() const { return input + drafts; }
    int draft_hidden_row(int start, int count, int synced) const;
    int committed_ring(int accepted) const;
    void commit(std::vector<int>& history, const std::vector<int>& packed, int accepted) const;
    int resolve(const std::vector<int>& packed, const std::vector<int>& predictions,
                int offset, std::vector<int>& output, NcB2Teacher* teacher = nullptr) const;
};
inline size_t nc_verify_end(const std::vector<NcB2Segment>& s, size_t i) {
    int rows=0; size_t j=i;
    while(j<s.size() && rows+s[j].size()<=4) rows+=s[j++].size();
    if(j==i) throw std::logic_error("invalid verify segment");
    return j;
}
void nc_pair_merge(const std::vector<int> (&ids)[2], const std::vector<float> (&scores)[2],
                   int vocab, std::vector<int>& predictions);
void nc_b3_pack(std::vector<NcB2Segment>& rows, std::vector<int>& packed, const std::vector<int>& drafts);
bool nc_b3_pair(const char* flag, const std::vector<NcB2Segment>& rows);
std::vector<NcB2Segment> nc_b2_plan(const NcPairPositions&, const std::vector<int>& slots,
        const std::vector<int>& positions, const std::vector<std::vector<int>>& inputs,
        const std::vector<int>& depths, int vocab, int limit, bool mtp, int width = 2);
} // namespace detail

class NemoChonkEpWorkers;
class NemoChonkPpWorkers;

class NemoChonkPipeline {
public:
    explicit NemoChonkPipeline(const std::string& model_dir, const NemoChonkPipelineOptions& opt);
    ~NemoChonkPipeline();
    NemoChonkPipeline(const NemoChonkPipeline&) = delete;
    NemoChonkPipeline& operator=(const NemoChonkPipeline&) = delete;

    struct PrefixSnap {
        bool has_mtp = false;
        std::vector<NemoChonkModel::StagePrefixSnap> stages;
        uint64_t bytes() const {
            uint64_t b = 0;
            for (const auto& s : stages) b += s.bytes();
            return b;
        }
    };

    int prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits = nullptr,
                bool capture_mtp = false, const std::function<bool()>& abort_fn = {});
    int prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk, std::vector<float>* logits = nullptr,
                     bool capture_mtp = false, const std::function<bool()>& abort_fn = {},
                     bool skip_output = false);
    PrefixSnap capture_prefix_snapshot();
    void restore_prefix_snapshot(const PrefixSnap& snap);
    int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits = nullptr,
                bool all_logits = false, bool skip_logits = false);
    void forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_toks);
    // Single caller, eager resident TP2 host relay, pair_mode=true. Up to pair_width distinct
    // slots [0,pair_width), each at its next position or zero to recycle. Supply 1..512 tokens
    // at depth zero, or one token at depth 1 (width 2: 1..3) with rollback=true, mtp_disable=false.
    // Draft depth is capped by context and zero at position zero. Results in input
    // order: accepted greedy drafts then one correction/bonus (only the final prediction
    // for prefill). Next position = position + input length + accepted; feed back the
    // last prediction to continue decoding. Execution failures poison the pipeline.
    // B8 (b8_pages): scheduler-managed use only; standalone calls are unsafe.
    // Reserve disjoint KV ranges across dispatches for every live request, including
    // draft writes. Beyond 65536 tokens an even slot aliases the next slot's KV;
    // reserve both even when only one appears in a dispatch. Before reassigning KV,
    // evict overlapping idle entries and invalidate displaced continuations. Restart
    // evicted sequences at position zero; a matching position does not prove ownership.
    void b2_step(const std::vector<int>& slots, const std::vector<int>& positions,
                 const std::vector<std::vector<int>>& inputs, const std::vector<int>& depths,
                 std::vector<std::vector<int>>& outputs, std::vector<int>& drafted, std::vector<int>& accepted);
    // Diagnostic only: at depth one supply the next teacher ID per segment.
    // Returns the proposed draft in-place; accepted counts only committed drafts.
    void b2_step_forced(const std::vector<int>& slots, const std::vector<int>& positions,
                 const std::vector<std::vector<int>>& inputs, const std::vector<int>& depths,
                 std::vector<std::vector<int>>& outputs, std::vector<int>& drafted, std::vector<int>& accepted,
                 std::vector<detail::NcB2Teacher>* teacher);
    // One token per distinct slot [0,pair_width), in packed order. Position zero starts
    // or recycles a request; subsequent positions must be contiguous. Single caller.
    void decode_pair(const std::vector<int32_t>& tokens, const std::vector<int>& slots,
                     const std::vector<int>& positions, std::vector<int>& next);
    void forward_topk(const std::vector<int32_t>& tokens, int pos, bool all_rows,
                      std::vector<NemoChonkTopKRow>& out_rows);
    void read_last_logits_row(int row, std::vector<float>& out_row);
    void rollback(int keep_pos);
    void reset();

    const NemoChonkConfig& config() const;
    int max_seq_len() const;
    int num_stages() const { return (int)stages_.size(); }
    bool has_mtp() const;
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    int mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const NemoChonkModel::MtpSampleFn& sample_fn,
                            std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                            std::vector<std::vector<float>>& out_q_probs);
    int mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k,
                                 const NemoChonkModel::MtpTopKSampleFn& sample_fn,
                                 std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                                 std::vector<std::vector<float>>& out_q_probs);
    std::string mtp_stats() const;
    std::string describe() const;
    std::string tier_stats() const;
    bool ep2() const { return ep_mode_; }
    bool tp2() const { return tp_mode_; }

private:
    int propose_bound(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    void ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job);
    void ensure_decode_pinned(size_t elems, size_t n_bufs = 2);
    void release_pinned();
    bool setup_link();

    std::vector<std::unique_ptr<L0Runtime>> runtimes_;
    std::vector<std::unique_ptr<NemoChonkModel>> stages_;
    NemoChonkPipelineOptions opt_;
    std::vector<void*> decode_pinned_;
    size_t decode_pinned_elems_ = 0;
    std::vector<ze_event_pool_handle_t> link_pools_;
    std::vector<ze_event_handle_t> link_ready_evs_;
    std::vector<ze_event_handle_t> link_free_evs_;
    std::vector<uint8_t> link_p2p_;
    bool peer_p2p_ = false;
    bool ep_mode_ = false;
    bool tp_mode_ = false;
    uint64_t b3_draft_pair_calls_ = 0, b3_draft_pair_rows_ = 0;
    detail::NcPairPositions pair_positions_;
    std::vector<int> pair_history_[4];
    int pair_ring_[4] = {};
    bool pair_failed_ = false;
    int pair_logit_rows_ = 0;
    std::vector<std::vector<float>> saved_verify_rows_;
    Dsv41EpPeer ep_peer_;
    std::unique_ptr<NemoChonkEpWorkers> ep_workers_;
    std::unique_ptr<NemoChonkPpWorkers> pp_workers_;
};

} // namespace xe2
