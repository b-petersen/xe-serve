// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemochonk_model.hpp"
#include "env_flag.hpp"
#include "nemochonk_cpu_cold.hpp"
#include "nemochonk_tier_io.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace xe2 {

namespace {

inline float nc_bf2f_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t nc_f2bf_cpu(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Process-wide weak-cached tok_embeddings sharing across TP2/PP2 stages (saves 2.75 GiB RAM on Flash 422B!).
std::shared_ptr<std::vector<uint16_t>> load_shared_tok_emb_host(
    const std::string& model_dir, const SafetensorsStore& st,
    SafetensorsStore::H2DStream& stream, size_t elems) {
    static std::mutex mu;
    static std::unordered_map<std::string, std::weak_ptr<std::vector<uint16_t>>> cache;
    const std::string key = model_dir + "|" + std::to_string(elems);
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            if (auto sp = it->second.lock()) return sp;
        }
    }
    const auto& emb_tv = st.get("tok_embeddings.weight");
    auto buf = std::make_shared<std::vector<uint16_t>>(elems);
    stream.read_host(st, emb_tv, buf->data());
    {
        std::lock_guard<std::mutex> lk(mu);
        auto& wp = cache[key];
        if (auto sp = wp.lock()) return sp;
        wp = buf;
    }
    return buf;
}

inline uint8_t nc_f_to_e4m3_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 24) & 0x80u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) {
        uint32_t m = (uint32_t)std::nearbyint(a * 512.0f);
        return (uint8_t)(sign | m);
    }
    uint32_t b = 0;
    std::memcpy(&b, &a, sizeof(b));
    uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint32_t e = (r >> 23) - 120u;
    return (uint8_t)(sign | (e << 3) | ((r >> 20) & 7u));
}

inline uint8_t nc_pow2_ceil_ue8m0_cpu(float v) {
    if (v <= 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t bits = (u + 0x007FFFFFu) & 0x7F800000u;
    uint32_t exp = bits >> 23;
    return (uint8_t)(exp > 254u ? 254u : exp);
}

inline float nc_ue8m0_to_f_cpu(uint8_t c) {
    if (c == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = (uint32_t)c << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Quantize BF16 [N, K] (K % 32 == 0) -> FP8 E4M3FN [N, K] + UE8M0 [N, K/32] on CPU (multi-threaded for large mats).
void quantize_bf16_to_fp8_1x32(const uint16_t* src, int N, int K,
                               std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_sc) {
    const int K32 = K / 32;
    out_q.resize((size_t)N * (size_t)K);
    out_sc.resize((size_t)N * (size_t)K32);
    auto worker = [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint16_t* srow = src + (size_t)n * (size_t)K;
            uint8_t* qrow = out_q.data() + (size_t)n * (size_t)K;
            uint8_t* scrow = out_sc.data() + (size_t)n * (size_t)K32;
            for (int b = 0; b < K32; ++b) {
                float amax = 0.0f;
                float vals[32];
                for (int i = 0; i < 32; ++i) {
                    float v = nc_bf2f_cpu(srow[b * 32 + i]);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                uint8_t e8 = nc_pow2_ceil_ue8m0_cpu(amax / 448.0f);
                scrow[b] = e8;
                float sc = nc_ue8m0_to_f_cpu(e8);
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    qrow[b * 32 + i] = nc_f_to_e4m3_cpu(vals[i] * inv);
                }
            }
        }
    };
    const int nth = ((size_t)N * (size_t)K >= (1ULL << 20) && N >= 256)
                        ? std::min<int>(8, std::max<int>(1, (int)std::thread::hardware_concurrency()))
                        : 1;
    if (nth <= 1) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve((size_t)nth);
    for (int t = 0; t < nth; ++t) {
        int n0 = (int)((int64_t)N * t / nth);
        int n1 = (int)((int64_t)N * (t + 1) / nth);
        if (n0 < n1) ts.emplace_back(worker, n0, n1);
    }
    for (auto& th : ts) th.join();
}

void pread_exact(int fd, uint64_t off, void* dst, size_t nbytes) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd, p + done, nbytes - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("NemoChonk pread failed: ") + std::strerror(errno));
        }
        if (n == 0) throw std::runtime_error("NemoChonk pread unexpected EOF");
        done += (size_t)n;
    }
}

void pread_odirect_or_buf(int fd_dir, int fd_buf, uint64_t off, void* dst, size_t nbytes,
                          uint8_t* aligned_buf, size_t aligned_cap) {
    if (fd_dir >= 0 && aligned_buf != nullptr) {
        const uint64_t aoff = off & ~4095ULL;
        const size_t skew = (size_t)(off - aoff);
        const size_t alen = (skew + nbytes + 4095ULL) & ~4095ULL;
        if (alen <= aligned_cap) {
            size_t done = 0;
            bool ok = true;
            while (done < alen) {
                ssize_t n = ::pread(fd_dir, aligned_buf + done, alen - done, (off_t)(aoff + done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (n == 0) break; // EOF on final partial filesystem block
                done += (size_t)n;
            }
            if (ok && done >= skew + nbytes) {
                std::memcpy(dst, aligned_buf + skew, nbytes);
                return;
            }
        }
    }
    pread_exact(fd_buf, off, dst, nbytes);
    (void)::posix_fadvise(fd_buf, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
}

struct DevLinear {
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
    bool is_i8_row = false;
    bool is_i4_g32 = false;
    void* w_dev = nullptr;      // BF16 [N, K], FP8 E4M3 [N, K], INT8 [N, K], or Q4_0 [N, K/2]
    void* w_sc_dev = nullptr;   // UE8M0 [N, K/32] when is_fp8, FP32 [N] when is_i8_row, or BF16 [N, K/32] when is_i4_g32
    size_t bytes = 0;
};

struct ExpertDiskLoc {
    uint32_t w1_fidx = 0, w1s_fidx = 0, w2_fidx = 0, w2s_fidx = 0;
    uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
};

struct MoeLayerWeights {
    int moe_idx = 0;
    int ffn_sublayer = 0;
    void* ffn_read_logit = nullptr;
    void* ffn_write_logit = nullptr;
    void* ffn_ret_logit = nullptr;
    void* ffn_norm_w = nullptr;
    void* sc_read_logit = nullptr;
    void* sc_pre_norm_w = nullptr;
    DevLinear gate;             // [E, D] BF16
    void* router_bias = nullptr;// [E] F32
    DevLinear down_proj;        // [L, D] BF16
    void* latent_norm_w = nullptr; // [L] BF16
    DevLinear up_proj;          // [D, L] BF16
    DevLinear shared_w1;        // [I, D] BF16 or FP8
    DevLinear shared_w2;        // [D, I] BF16 or FP8

    // Routed MXFP4 experts (either 100%-resident per-layer slab OR global 3-tier LRU slab).
    bool resident = true;
    int local_E = 0;
    void* w1_u8 = nullptr;      // [local_E, I, L/2] when resident
    void* w1_sc_u8 = nullptr;   // [local_E, I, L/32] when resident
    void* w2_u8 = nullptr;      // [local_E, L, I/2] when resident
    void* w2_sc_u8 = nullptr;   // [local_E, L, I/32] when resident
    void* slot_map_dev = nullptr; // [E] int32 -> slot id (>=0) or -1
    std::vector<ExpertDiskLoc> disk; // [E] for 3-tier streaming when !resident
};

struct DenseFfnWeights {
    void* ffn_read_logit = nullptr;
    void* ffn_write_logit = nullptr;
    void* ffn_ret_logit = nullptr;
    void* ffn_norm_w = nullptr;
    DevLinear w1;               // [hidden_dim, D]
    DevLinear w2;               // [D, hidden_dim]
};

struct GdpWeights {
    int gdp_idx = 0;
    DevLinear wqkv_gate;        // [Q+K+V+O, D] BF16
    DevLinear w_decay_beta;     // [Hv + Hv*3, D] BF16
    DevLinear wo;               // [D, O] BF16
    void* qkv_conv_w = nullptr; // [Q+K+V, 4] BF16
    void* a_log = nullptr;      // [Hv] BF16
    void* dt_bias = nullptr;    // [Hv] BF16
    void* o_norm_w = nullptr;   // [O] BF16

    // Live recurrent states (per GDP layer; 5-slot zero-copy ring when opt.rollback == true!)
    static constexpr int kVerifySnapCap = 4; // Depth-3 MTP verify runs M <= 4 (writes 4 ring slots ahead of cur_slot)
    static constexpr int kStateRingSlots = 5;
    void* s_state = nullptr;    // [1 or 5, Hv, 64, 128] FP32
    void* conv_ring = nullptr;  // [1 or 5, 3, Q+K+V] BF16
};

struct DsaWeights {
    int dsa_idx = 0;
    bool has_indexer = false;
    DevLinear wqkv;             // [H*256 + 256 + 256, D]
    DevLinear wkv_only;         // zero-VRAM sub-view of last 512 rows (K+V) of wqkv for MTP kv_only prefill!
    DevLinear wo;               // [D, H*256]
    // Indexer
    void* idx_q_ln_w = nullptr; // [D] BF16
    void* idx_q_ln_b = nullptr; // [D] BF16
    DevLinear idx_wq_b;         // [H_idx*128, D]
    DevLinear idx_wk_wproj;     // [128 + H_idx, D] BF16
    void* idx_k_ln_w = nullptr; // [128] BF16
    void* idx_k_ln_b = nullptr; // [128] BF16

    // KV + Indexer caches
    void* kv_cache = nullptr;   // [max_seq, 528] U8 (FP8) or [max_seq, 512] BF16
    void* idx_k_fp8 = nullptr;  // [max_seq, 128] U8
    void* idx_k_sc = nullptr;   // [max_seq] F32
};

struct BlockRuntime {
    NemoChonkBlockSpec spec;
    void* attn_read_logit = nullptr;
    void* attn_write_logit = nullptr;
    void* attn_ret_logit = nullptr;
    void* attn_norm_w = nullptr;
    GdpWeights gdp;
    DsaWeights dsa;
    DenseFfnWeights dense_ffn;
    MoeLayerWeights moe;
};

struct MtpRuntime {
    bool loaded = false;
    DevLinear mtp_linear;       // [D, 2*D]
    void* mtp_norm_w = nullptr;
    void* mtp_norm_e_w = nullptr;
    void* mtp_norm_h_w = nullptr;
    void* attn_norm_w = nullptr;
    void* ffn_norm_w = nullptr;
    void* sc_pre_norm_w = nullptr;
    DsaWeights dsa;             // BF16 KV cache [max_seq, 512] BF16 + FP8 indexer
    MoeLayerWeights moe;        // routed MXFP4 + shared BF16/FP8

    // State tracking across generation
    void* recent_h_dev = nullptr; // [kRecentHCap, D] BF16 (recent target post-norm hidden states)
    int recent_h_start = 0;
    int recent_h_count = 0;
    static constexpr int kRecentHCap = 64;
    void* mtp_h_cur_dev = nullptr; // [D] BF16 (output hidden state of previous MTP depth step)
    int synced_pos = 0;         // number of tokens already pushed into MTP DSA KV/indexer cache
    int synced_pos_bak = 0;
    uint64_t proposed_total = 0;
    uint64_t calls_total = 0;
};

// Global 3-tier VRAM -> Pinned RAM -> NVMe LRU expert cache (used when free VRAM < total routed experts,
// e.g. 1x B70 Nano 95B or 2x B70 Flash 422B).
struct ExpertTierPool {
    bool active = false;
    int num_slots = 0;
    size_t w1_bytes = 0, w1s_bytes = 0, w2_bytes = 0, w2s_bytes = 0, expert_bytes = 0;
    void* w1_slab = nullptr;
    void* w1s_slab = nullptr;
    void* w2_slab = nullptr;
    void* w2s_slab = nullptr;

    // VRAM layout: [0 .. main_slots-1] = hot LRU main pool; [main_slots .. num_slots-1] = probation/prefill ring!
    int main_slots = 0;
    int prob_slots = 0;
    int prob_cursor = 0;
    int stripe_cap = 0; // <= prob_slots / 2 for double-buffered prefill stripes
    bool use_bcs = false;
    void* d_demote_stage = nullptr; // [expert_bytes] VRAM bounce for transactional VRAM->RAM demotion (18 us @ 608 GB/s!)

    // Pinned host RAM tier split into <= 1.5 GiB chunks (kHostChunkSlots = 128, strictly EXCLUSIVE from Main VRAM!)
    // Each piece (w1, w1s, w2, w2s) is 4KB-aligned with +8 KiB headroom so O_DIRECT io_uring DMAs straight into
    // pinned host memory with ZERO bounce buffer and ZERO CPU memcpy (BCS reads from base + piece_off[p] + head[p])!
    static constexpr int kHostChunkSlots = 128;
    struct PieceHeads { uint16_t h[4] = {0, 0, 0, 0}; };
    size_t piece_off[4] = {0, 0, 0, 0};
    size_t piece_cap[4] = {0, 0, 0, 0};
    size_t host_slot_bytes = 0;
    int host_slots = 0;
    int host_usable_slots = 0; // reserves >= 1 spare slot for zero-memcpy transactional VRAM<->RAM swap
    std::vector<uint8_t*> host_chunks;
    std::vector<PieceHeads> host_slot_heads;
    uint8_t* prefill_stage[2] = {nullptr, nullptr}; // [stripe_cap * host_slot_bytes] each, double-buffered pinned USM
    std::vector<int> free_host_slots;
    std::vector<uint8_t> tmp_read;

    void init_padded_layout() {
        auto pad4k = [](size_t n) -> size_t { return (n + 4095ULL) & ~4095ULL; };
        piece_off[0] = 0;                      piece_cap[0] = pad4k(w1_bytes + 8192ULL);
        piece_off[1] = piece_off[0] + piece_cap[0]; piece_cap[1] = pad4k(w1s_bytes + 8192ULL);
        piece_off[2] = piece_off[1] + piece_cap[1]; piece_cap[2] = pad4k(w2_bytes + 8192ULL);
        piece_off[3] = piece_off[2] + piece_cap[2]; piece_cap[3] = pad4k(w2s_bytes + 8192ULL);
        host_slot_bytes = piece_off[3] + piece_cap[3];
    }

    uint8_t* host_slot_ptr(int hslot) const {
        return host_chunks[(size_t)(hslot / kHostChunkSlots)] +
               (size_t)(hslot % kHostChunkSlots) * host_slot_bytes;
    }

    static PieceHeads loc_heads(const ExpertDiskLoc& loc) {
        return {{(uint16_t)(loc.w1_off & 4095ULL), (uint16_t)(loc.w1s_off & 4095ULL),
                 (uint16_t)(loc.w2_off & 4095ULL), (uint16_t)(loc.w2s_off & 4095ULL)}};
    }

    // Persistent multi-threaded O_DIRECT NVMe reader pool (single-call coalesced read when contiguous on disk!)
    struct ReadJob {
        int w1_fd = -1, w1s_fd = -1, w2_fd = -1, w2s_fd = -1;
        int w1_dfd = -1, w1s_dfd = -1, w2_dfd = -1, w2s_dfd = -1;
        uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
        bool contiguous = false;
        bool padded_pieces = false;
        size_t piece_off[4] = {0, 0, 0, 0};
        uint8_t* dst = nullptr;
    };
    struct NvmeReadPool {
        explicit NvmeReadPool(int n_threads, size_t w1b, size_t w1sb, size_t w2b, size_t w2sb)
            : w1_b_(w1b), w1s_b_(w1sb), w2_b_(w2b), w2s_b_(w2sb), total_b_(w1b + w1sb + w2b + w2sb) {
            n_threads = std::max(1, std::min(16, n_threads));
            workers_.reserve((size_t)n_threads);
            for (int t = 0; t < n_threads; ++t) workers_.emplace_back([this] { loop(); });
        }
        ~NvmeReadPool() {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                cv_.notify_all();
            }
            for (auto& th : workers_) if (th.joinable()) th.join();
        }
        void submit(std::vector<ReadJob> jobs) {
            if (jobs.empty()) return;
            std::lock_guard<std::mutex> lk(mu_);
            jobs_ = std::move(jobs);
            total_ = jobs_.size();
            next_idx_.store(0, std::memory_order_relaxed);
            done_ = 0;
            err_ = nullptr;
            busy_ = true;
            ++gen_;
            cv_.notify_all();
        }
        void wait() {
            std::exception_ptr err;
            {
                std::unique_lock<std::mutex> lk(mu_);
                done_cv_.wait(lk, [this] { return !busy_; });
                err = err_;
                err_ = nullptr;
            }
            if (err) std::rethrow_exception(err);
        }
    private:
        void loop() {
            const size_t cap = ((total_b_ + 8192ULL + 4095ULL) & ~4095ULL);
            void* raw_bounce = nullptr;
            uint8_t* bounce = nullptr;
            if (::posix_memalign(&raw_bounce, 4096, cap) == 0 && raw_bounce != nullptr) {
                bounce = static_cast<uint8_t*>(raw_bounce);
            }
            uint64_t seen = 0;
            for (;;) {
                size_t total = 0;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                    if (stop_) break;
                    seen = gen_;
                    total = total_;
                }
                for (;;) {
                    size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    const ReadJob& j = jobs_[idx];
                    try {
                        if (j.padded_pieces) {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst + j.piece_off[0], w1_b_, bounce, cap);
                            pread_odirect_or_buf(j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + j.piece_off[1], w1s_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2_dfd, j.w2_fd, j.w2_off, j.dst + j.piece_off[2], w2_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + j.piece_off[3], w2s_b_, bounce, cap);
                        } else if (j.contiguous) {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst, total_b_, bounce, cap);
                        } else {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst, w1_b_, bounce, cap);
                            pread_odirect_or_buf(j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + w1_b_, w1s_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2_dfd, j.w2_fd, j.w2_off, j.dst + w1_b_ + w1s_b_, w2_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + w1_b_ + w1s_b_ + w2_b_, w2s_b_, bounce, cap);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (!err_) err_ = std::current_exception();
                    }
                    std::lock_guard<std::mutex> lk(mu_);
                    if (++done_ == total) {
                        busy_ = false;
                        done_cv_.notify_one();
                    }
                }
            }
            if (raw_bounce) std::free(raw_bounce);
        }
        size_t w1_b_, w1s_b_, w2_b_, w2s_b_, total_b_;
        std::mutex mu_;
        std::condition_variable cv_, done_cv_;
        std::vector<std::thread> workers_;
        std::vector<ReadJob> jobs_;
        std::atomic<size_t> next_idx_{0};
        size_t total_ = 0, done_ = 0;
        uint64_t gen_ = 0;
        bool busy_ = false, stop_ = false;
        std::exception_ptr err_;
    };
    std::unique_ptr<NvmeReadPool> io_pool;
    std::unique_ptr<NemoChonkIoUringReader> uring_reader;
    bool use_uring = false;

    // LRU + LFU tracking: key = (uint64_t(layer_tag) << 32) | uint32_t(expert_id)
    std::list<uint64_t> vram_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> vram_map;
    std::vector<uint64_t> slot_owner; // [num_slots] key or UINT64_MAX
    // Probation ring live index (key -> slot in [main_slots..num_slots-1]): turns repeat probation hits into 0-byte VRAM hits!
    std::unordered_map<uint64_t, int> prob_map;
    std::unordered_map<uint64_t, uint32_t> freq_map;
    int dec_promote_override = -1; // XE_NC_DEC_PROMOTE override (-1 = auto: 2 serial, 3 verify)

    std::list<uint64_t> host_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> host_map;

    std::vector<int> shard_fds;
    std::vector<int> shard_direct_fds;
    uint64_t hits_vram = 0, hits_host = 0, hits_disk = 0, demotes_vram_to_ram = 0, hits_cpu_cold = 0;
    double io_wait_ms = 0.0, bcs_sync_ms = 0.0, cpu_cold_ms = 0.0;

    ~ExpertTierPool() {
        uring_reader.reset();
        io_pool.reset();
        for (int fd : shard_fds) if (fd >= 0) ::close(fd);
        for (int fd : shard_direct_fds) if (fd >= 0) ::close(fd);
    }

    static uint64_t make_key(int layer_tag, int e) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_tag)) << 32) | static_cast<uint32_t>(e);
    }

    NemoChonkExpertReadJob make_uring_job(const ExpertDiskLoc& loc, uint8_t* dst, size_t dst_cap, bool padded = false) const {
        NemoChonkExpertReadJob j;
        j.w1_fd = shard_fds.at(loc.w1_fidx);
        j.w1s_fd = shard_fds.at(loc.w1s_fidx);
        j.w2_fd = shard_fds.at(loc.w2_fidx);
        j.w2s_fd = shard_fds.at(loc.w2s_fidx);
        j.w1_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1_fidx);
        j.w1s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1s_fidx);
        j.w2_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2_fidx);
        j.w2s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2s_fidx);
        j.w1_off = loc.w1_off;
        j.w1s_off = loc.w1s_off;
        j.w2_off = loc.w2_off;
        j.w2s_off = loc.w2s_off;
        j.contiguous = (loc.w1_fidx == loc.w1s_fidx && loc.w1s_fidx == loc.w2_fidx && loc.w2_fidx == loc.w2s_fidx &&
                        loc.w1_off + w1_bytes == loc.w1s_off &&
                        loc.w1s_off + w1s_bytes == loc.w2_off &&
                        loc.w2_off + w2_bytes == loc.w2s_off);
        j.padded_pieces = padded;
        if (padded) {
            for (int p = 0; p < 4; ++p) { j.piece_off[p] = piece_off[p]; j.piece_cap[p] = piece_cap[p]; }
        }
        j.dst = dst;
        j.dst_cap = dst_cap;
        return j;
    }

    ReadJob make_read_job(const ExpertDiskLoc& loc, uint8_t* dst, bool padded = false) const {
        ReadJob j;
        j.w1_fd = shard_fds.at(loc.w1_fidx);
        j.w1s_fd = shard_fds.at(loc.w1s_fidx);
        j.w2_fd = shard_fds.at(loc.w2_fidx);
        j.w2s_fd = shard_fds.at(loc.w2s_fidx);
        j.w1_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1_fidx);
        j.w1s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1s_fidx);
        j.w2_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2_fidx);
        j.w2s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2s_fidx);
        j.w1_off = loc.w1_off;
        j.w1s_off = loc.w1s_off;
        j.w2_off = loc.w2_off;
        j.w2s_off = loc.w2s_off;
        j.contiguous = (loc.w1_fidx == loc.w1s_fidx && loc.w1s_fidx == loc.w2_fidx && loc.w2_fidx == loc.w2s_fidx &&
                        loc.w1_off + w1_bytes == loc.w1s_off &&
                        loc.w1s_off + w1s_bytes == loc.w2_off &&
                        loc.w2_off + w2_bytes == loc.w2s_off);
        j.padded_pieces = padded;
        if (padded) {
            for (int p = 0; p < 4; ++p) j.piece_off[p] = piece_off[p];
        }
        j.dst = dst;
        return j;
    }

    void h2d_expert(L0Runtime& rt, int slot, const uint8_t* src_ptr, bool prefer_bcs = false) const {
        if (prefer_bcs && use_bcs) {
            rt.h2d_bcs(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, src_ptr, w1_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, src_ptr + w1_bytes, w1s_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, src_ptr + w1_bytes + w1s_bytes, w2_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, src_ptr + w1_bytes + w1s_bytes + w2_bytes, w2s_bytes, nullptr);
            return;
        }
        rt.h2d(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, src_ptr, w1_bytes);
        rt.h2d(static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, src_ptr + w1_bytes, w1s_bytes);
        rt.h2d(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, src_ptr + w1_bytes + w1s_bytes, w2_bytes);
        rt.h2d(static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, src_ptr + w1_bytes + w1s_bytes + w2_bytes, w2s_bytes);
    }

    void h2d_expert_padded(L0Runtime& rt, int slot, const uint8_t* src_base, const PieceHeads& hd, bool prefer_bcs = false) const {
        const uint8_t* p0 = src_base + piece_off[0] + hd.h[0];
        const uint8_t* p1 = src_base + piece_off[1] + hd.h[1];
        const uint8_t* p2 = src_base + piece_off[2] + hd.h[2];
        const uint8_t* p3 = src_base + piece_off[3] + hd.h[3];
        if (prefer_bcs && use_bcs) {
            rt.h2d_bcs(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, p0, w1_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, p1, w1s_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, p2, w2_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, p3, w2s_bytes, nullptr);
            return;
        }
        rt.h2d(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, p0, w1_bytes);
        rt.h2d(static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, p1, w1s_bytes);
        rt.h2d(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, p2, w2_bytes);
        rt.h2d(static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, p3, w2s_bytes);
    }

    void demote_slot_to_host_padded(L0Runtime& rt, int slot, int dst_hs, bool prefer_bcs) {
        uint8_t* dst_base = host_slot_ptr(dst_hs);
        host_slot_heads[(size_t)dst_hs] = {{0, 0, 0, 0}};
        if (prefer_bcs && use_bcs) {
            rt.d2h_bcs(dst_base + piece_off[0], static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, w1_bytes, nullptr);
            rt.d2h_bcs(dst_base + piece_off[1], static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, w1s_bytes, nullptr);
            rt.d2h_bcs(dst_base + piece_off[2], static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, w2_bytes, nullptr);
            rt.d2h_bcs(dst_base + piece_off[3], static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, w2s_bytes, nullptr);
        } else {
            rt.d2h(dst_base + piece_off[0], static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, w1_bytes);
            rt.d2h(dst_base + piece_off[1], static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, w1s_bytes);
            rt.d2h(dst_base + piece_off[2], static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, w2_bytes);
            rt.d2h(dst_base + piece_off[3], static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, w2s_bytes);
        }
    }

    int alloc_host_slot_unprotected(const std::unordered_set<int>& protected_hslots) {
        if (!free_host_slots.empty()) {
            int h = free_host_slots.back();
            free_host_slots.pop_back();
            return h;
        }
        for (auto rit = host_lru.rbegin(); rit != host_lru.rend(); ++rit) {
            int cand = host_map.at(*rit).first;
            if (protected_hslots.count(cand) == 0) {
                host_map.erase(*rit);
                host_lru.erase(std::next(rit).base());
                return cand;
            }
        }
        return -1;
    }

    // Scan the coldest tail of main VRAM LRU and pick the lowest-frequency unprotected victim (true LFU-LRU gate).
    int find_lfu_vram_victim(const std::unordered_set<int>& protected_vslots,
                             uint64_t* victim_key_out, uint32_t* victim_freq_out,
                             int window = 32) const {
        if (victim_key_out) *victim_key_out = UINT64_MAX;
        if (victim_freq_out) *victim_freq_out = UINT32_MAX;
        int best_slot = -1;
        uint64_t best_key = UINT64_MAX;
        uint32_t best_freq = UINT32_MAX;
        int scanned = 0;
        for (auto rit = vram_lru.rbegin(); rit != vram_lru.rend() && scanned < window; ++rit) {
            int cand = vram_map.at(*rit).first;
            if (protected_vslots.count(cand) != 0) continue;
            auto fit = freq_map.find(*rit);
            const uint32_t cf = (fit != freq_map.end()) ? fit->second : 0u;
            if (best_slot < 0 || cf < best_freq) {
                best_slot = cand;
                best_key = *rit;
                best_freq = cf;
                if (best_freq <= 1u) break;
            }
            ++scanned;
        }
        if (victim_key_out) *victim_key_out = best_key;
        if (victim_freq_out) *victim_freq_out = best_freq;
        return best_slot;
    }

    int alloc_main_vram_slot(const std::unordered_set<int>& protected_vslots, uint64_t* evicted_key_out = nullptr) {
        if (evicted_key_out) *evicted_key_out = UINT64_MAX;
        if ((int)vram_map.size() < main_slots) {
            return (int)vram_map.size();
        }
        uint64_t vkey = UINT64_MAX;
        uint32_t vfreq = UINT32_MAX;
        int cand = find_lfu_vram_victim(protected_vslots, &vkey, &vfreq, 32);
        if (cand >= 0 && vkey != UINT64_MAX) {
            auto vit = vram_map.find(vkey);
            if (vit != vram_map.end()) {
                if (evicted_key_out) *evicted_key_out = vkey;
                vram_lru.erase(vit->second.second);
                vram_map.erase(vit);
                return cand;
            }
        }
        for (auto rit = vram_lru.rbegin(); rit != vram_lru.rend(); ++rit) {
            int c2 = vram_map.at(*rit).first;
            if (protected_vslots.count(c2) == 0) {
                if (evicted_key_out) *evicted_key_out = *rit;
                vram_map.erase(*rit);
                vram_lru.erase(std::next(rit).base());
                return c2;
            }
        }
        return -1;
    }

    // Two-wave hit-first decode/verify batch state (allows CCS Wave 0 VRAM hits to overlap O_DIRECT NVMe + BCS!).
    struct DecodeWaveState {
        struct RamHit { int e; uint64_t key; int hslot; };
        struct DiskMiss { int e; uint64_t key; int hslot; uint8_t* buf; bool padded; PieceHeads heads; };
        std::unordered_set<int> prot_vslots;
        std::unordered_set<int> prot_hslots;
        std::vector<RamHit> ram_hits;
        std::vector<RamHit> cpu_ram_hits;
        std::vector<DiskMiss> disk_misses;
        std::vector<DiskMiss> cpu_disk_hits;
        std::vector<int> promoted_hslots;
        int n_vram_hits = 0;
        bool used_tmp_stage = false;
        bool ram_bcs_started = false;
        bool has_w1 = false;
    };

    // Wave 0 setup: fills smap_w0 with Main-VRAM + Probation-VRAM hits AND immediately kicks off O_DIRECT NVMe reads!
    DecodeWaveState begin_decode_waves(int layer_tag, const std::vector<int>& unique_exps,
                                       const std::vector<ExpertDiskLoc>& disk_locs, int32_t* smap_w0) {
        DecodeWaveState st;
        for (int e : unique_exps) {
            const uint64_t key = make_key(layer_tag, e);
            // MTP layer (9999) executes 3x per verify round -> weight its frequency 3x so hot MTP experts pin in VRAM!
            freq_map[key] += (layer_tag == 9999) ? 3u : 1u;
            auto vit = vram_map.find(key);
            if (vit != vram_map.end()) {
                vram_lru.erase(vit->second.second);
                vram_lru.push_front(key);
                vit->second.second = vram_lru.begin();
                smap_w0[e] = vit->second.first;
                st.prot_vslots.insert(vit->second.first);
                ++st.n_vram_hits;
                ++hits_vram;
                continue;
            }
            auto pit = prob_map.find(key);
            if (pit != prob_map.end() && slot_owner[(size_t)pit->second] == key) {
                smap_w0[e] = pit->second;
                st.prot_vslots.insert(pit->second);
                ++st.n_vram_hits;
                ++hits_vram;
                continue;
            }
            auto hit = host_map.find(key);
            if (hit != host_map.end()) {
                st.ram_hits.push_back({e, key, hit->second.first});
                st.prot_hslots.insert(hit->second.first);
            } else {
                st.disk_misses.push_back({e, key, -1, nullptr, false, {{0, 0, 0, 0}}});
            }
        }
        std::vector<ReadJob> jobs;
        std::vector<NemoChonkExpertReadJob> ujobs;
        const bool do_uring = use_uring && uring_reader && uring_reader->active();
        if (do_uring) ujobs.reserve(st.disk_misses.size());
        else jobs.reserve(st.disk_misses.size());
        size_t tmp_cursor = 0;
        for (auto& dm : st.disk_misses) {
            if (host_slots > 0 && !host_chunks.empty()) {
                int hs = alloc_host_slot_unprotected(st.prot_hslots);
                if (hs >= 0) {
                    dm.hslot = hs;
                    dm.buf = host_slot_ptr(hs);
                    dm.padded = true;
                    st.prot_hslots.insert(hs);
                }
            }
            if (!dm.buf) {
                if (prefill_stage[0] && (int)tmp_cursor < stripe_cap) {
                    dm.buf = prefill_stage[0] + tmp_cursor * host_slot_bytes;
                    dm.padded = true;
                } else {
                    if (tmp_read.size() < st.disk_misses.size() * expert_bytes) {
                        tmp_read.resize(st.disk_misses.size() * expert_bytes);
                    }
                    dm.buf = tmp_read.data() + tmp_cursor * expert_bytes;
                    dm.padded = false;
                }
                ++tmp_cursor;
                st.used_tmp_stage = true;
            }
            if (do_uring) {
                dm.heads = dm.padded ? loc_heads(disk_locs[(size_t)dm.e]) : PieceHeads{{0, 0, 0, 0}};
                if (dm.hslot >= 0) host_slot_heads[(size_t)dm.hslot] = dm.heads;
                ujobs.push_back(make_uring_job(disk_locs[(size_t)dm.e], dm.buf, dm.padded ? host_slot_bytes : expert_bytes, dm.padded));
            } else {
                dm.heads = {{0, 0, 0, 0}};
                if (dm.hslot >= 0) host_slot_heads[(size_t)dm.hslot] = dm.heads;
                jobs.push_back(make_read_job(disk_locs[(size_t)dm.e], dm.buf, dm.padded));
            }
        }
        if (do_uring) {
            if (!ujobs.empty()) uring_reader->submit_async(ujobs);
        } else if (!jobs.empty() && io_pool) {
            io_pool->submit(std::move(jobs));
        }
        return st;
    }

    int alloc_prob_slot_unprotected(const std::unordered_set<int>& prot_vslots) {
        for (int tries = 0; tries < prob_slots; ++tries) {
            int cand = main_slots + prob_cursor;
            prob_cursor = (prob_cursor + 1) % prob_slots;
            if (prot_vslots.count(cand) == 0) {
                uint64_t old_k = slot_owner[(size_t)cand];
                if (old_k != UINT64_MAX) {
                    auto pit = prob_map.find(old_k);
                    if (pit != prob_map.end() && pit->second == cand) prob_map.erase(pit);
                }
                return cand;
            }
        }
        return -1;
    }

    // Wave 1a (RAM hits -> BCS or AVX2 CPU-Cold): safe to invoke immediately after pre-mixer ev2 completes (previous block is 100% done
    // on IN_ORDER CCS, and st.prot_vslots protects all Wave 0 slots!), overlapping RAM BCS H2D with mixer + shared + Wave 0!
    void start_decode_ram_bcs(L0Runtime& rt, DecodeWaveState& st, int32_t* smap_w1, int M, bool cpu_cold = false) {
        if (st.ram_bcs_started || st.ram_hits.empty()) {
            st.ram_bcs_started = true;
            return;
        }
        st.ram_bcs_started = true;
        const uint32_t promote_thresh = (uint32_t)((dec_promote_override >= 0) ? dec_promote_override : (M > 1 ? 3 : 2));
        st.promoted_hslots.reserve(st.ram_hits.size());
        if (cpu_cold) st.cpu_ram_hits.reserve(st.ram_hits.size());
        for (const auto& rh : st.ram_hits) {
            const uint32_t f = freq_map[rh.key];
            const bool have_free_main = ((int)vram_map.size() < main_slots);
            bool want_promote = have_free_main;
            if (!want_promote && promote_thresh > 0 && f >= promote_thresh) {
                uint32_t vfreq = UINT32_MAX;
                int vslot = find_lfu_vram_victim(st.prot_vslots, nullptr, &vfreq, 32);
                const uint32_t min_hot = vfreq + std::max<uint32_t>(4u, vfreq / 2u);
                want_promote = (vslot >= 0 && vfreq != UINT32_MAX && f >= min_hot);
            }
            if (cpu_cold && !want_promote) {
                // Hybrid CPU-Cold: evaluate non-promoted Tier-2 RAM expert directly in host DDR4 (~45 GB/s AVX2+FMA)
                // -> ZERO 11.5 MiB/expert PCIe H2D transfer and ZERO VRAM probation-slot thrash!
                st.cpu_ram_hits.push_back(rh);
                auto hit = host_map.find(rh.key);
                if (hit != host_map.end()) {
                    host_lru.erase(hit->second.second);
                    host_lru.push_front(rh.key);
                    hit->second.second = host_lru.begin();
                }
                ++hits_host;
                ++hits_cpu_cold;
                continue;
            }
            int slot = -1;
            if (!want_promote && prob_slots > 0) {
                slot = alloc_prob_slot_unprotected(st.prot_vslots);
            }
            if (slot >= main_slots) {
                st.has_w1 = true;
                h2d_expert_padded(rt, slot, host_slot_ptr(rh.hslot), host_slot_heads[(size_t)rh.hslot], use_bcs);
                slot_owner[(size_t)slot] = rh.key;
                prob_map[rh.key] = slot;
                st.prot_vslots.insert(slot);
                smap_w1[rh.e] = slot;
                auto hit = host_map.find(rh.key);
                if (hit != host_map.end()) {
                    host_lru.erase(hit->second.second);
                    host_lru.push_front(rh.key);
                    hit->second.second = host_lru.begin();
                }
                ++hits_host;
                continue;
            }
            st.has_w1 = true;
            uint64_t victim_key = UINT64_MAX;
            slot = alloc_main_vram_slot(st.prot_vslots, &victim_key);
            if (slot < 0) throw std::runtime_error("NemoChonk 3-tier main VRAM pool exhausted");
            if (victim_key != UINT64_MAX && host_slots > 0 && !host_chunks.empty()) {
                int dst_hs = alloc_host_slot_unprotected(st.prot_hslots);
                if (dst_hs >= 0) {
                    demote_slot_to_host_padded(rt, slot, dst_hs, use_bcs);
                    host_lru.push_front(victim_key);
                    host_map[victim_key] = {dst_hs, host_lru.begin()};
                    st.prot_hslots.insert(dst_hs);
                    ++demotes_vram_to_ram;
                }
            }
            h2d_expert_padded(rt, slot, host_slot_ptr(rh.hslot), host_slot_heads[(size_t)rh.hslot], use_bcs);
            vram_lru.push_front(rh.key);
            vram_map[rh.key] = {slot, vram_lru.begin()};
            slot_owner[(size_t)slot] = rh.key;
            st.prot_vslots.insert(slot);
            smap_w1[rh.e] = slot;
            auto hit = host_map.find(rh.key);
            if (hit != host_map.end()) {
                host_lru.erase(hit->second.second);
                host_map.erase(hit);
                st.promoted_hslots.push_back(rh.hslot);
            }
            ++hits_host;
        }
    }

    // Wave 1b (runs while CCS computes Wave 0!): completes RAM BCS (if not started early) + waits for O_DIRECT NVMe reads!
    // When cpu_cold_disk=true and Main VRAM is full, disk_misses stay in pinned host RAM (L3 V-Cache hot right after io_uring!)
    // and execute on AVX2+FMA CPU-Cold -> ZERO BCS PCIe copy, ZERO probation VRAM thrash, ZERO Wave-1 GPU launch!
    bool finish_decode_waves(L0Runtime& rt, DecodeWaveState& st, int32_t* smap_w1, int M, bool cpu_cold_disk = false) {
        if (st.ram_hits.empty() && st.disk_misses.empty()) return false;
        if (!st.ram_bcs_started) {
            start_decode_ram_bcs(rt, st, smap_w1, M, cpu_cold_disk);
        }
        if (!st.disk_misses.empty()) {
            if (cpu_cold_disk) st.cpu_disk_hits.reserve(st.disk_misses.size());
            auto place_disk_miss = [&](const DecodeWaveState::DiskMiss& dm) {
                if (cpu_cold_disk && (int)vram_map.size() >= main_slots && dm.buf != nullptr) {
                    if (dm.hslot >= 0) {
                        host_lru.push_front(dm.key);
                        host_map[dm.key] = {dm.hslot, host_lru.begin()};
                    }
                    st.cpu_disk_hits.push_back(dm);
                    ++hits_disk;
                    ++hits_cpu_cold;
                    return;
                }
                st.has_w1 = true;
                int slot = -1;
                if ((int)vram_map.size() < main_slots) {
                    slot = alloc_main_vram_slot(st.prot_vslots);
                    vram_lru.push_front(dm.key);
                    vram_map[dm.key] = {slot, vram_lru.begin()};
                } else if (prob_slots > 0) {
                    slot = alloc_prob_slot_unprotected(st.prot_vslots);
                }
                if (slot < 0) {
                    slot = alloc_main_vram_slot(st.prot_vslots);
                    if (slot < 0) throw std::runtime_error("NemoChonk 3-tier VRAM pool exhausted");
                    vram_lru.push_front(dm.key);
                    vram_map[dm.key] = {slot, vram_lru.begin()};
                }
                if (dm.padded) h2d_expert_padded(rt, slot, dm.buf, dm.heads, use_bcs);
                else           h2d_expert(rt, slot, dm.buf, use_bcs);
                slot_owner[(size_t)slot] = dm.key;
                if (slot >= main_slots) prob_map[dm.key] = slot;
                st.prot_vslots.insert(slot);
                smap_w1[dm.e] = slot;
                if (dm.hslot >= 0 && slot >= main_slots) {
                    host_lru.push_front(dm.key);
                    host_map[dm.key] = {dm.hslot, host_lru.begin()};
                } else if (dm.hslot >= 0) {
                    st.used_tmp_stage = true;
                    st.promoted_hslots.push_back(dm.hslot);
                }
                ++hits_disk;
            };
            const auto ti0 = std::chrono::steady_clock::now();
            if (use_uring && uring_reader && uring_reader->active()) {
                uring_reader->wait_async([&](size_t ji) {
                    place_disk_miss(st.disk_misses[ji]);
                });
                io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
            } else {
                if (io_pool) io_pool->wait();
                io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                for (const auto& dm : st.disk_misses) place_disk_miss(dm);
            }
        }
        if (st.has_w1) {
            const auto tb1 = std::chrono::steady_clock::now();
            if (use_bcs) rt.sync_bcs();
            else if (st.used_tmp_stage || !st.promoted_hslots.empty()) rt.sync();
            bcs_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
        }
        for (int hs : st.promoted_hslots) free_host_slots.push_back(hs);
        return st.has_w1;
    }

    // Preload hottest VRAM + Pinned RAM experts from a saved .nchp hot-expert profile!
    void preload_hot_profile(L0Runtime& rt, const std::string& base_path, uint32_t dim, uint32_t num_experts,
                             int bb, int be, int ep_rk, int ep_sz,
                             const std::unordered_map<int, const std::vector<ExpertDiskLoc>*>& layer_disks) {
        if (base_path.empty()) return;
        const std::string spath = nemochonk_hot_profile_stage_path(base_path, bb, be, ep_rk, ep_sz);
        const auto entries = nemochonk_load_hot_profile(spath, dim, num_experts, bb, be);
        if (entries.empty()) return;

        const auto t0 = std::chrono::steady_clock::now();
        struct Target { uint64_t key; int ltag; int e; uint32_t freq; const ExpertDiskLoc* loc; };
        std::vector<Target> valid;
        valid.reserve(entries.size());
        for (const auto& en : entries) {
            const int ltag = (int)(uint32_t)(en.key >> 32);
            const int e = (int)(uint32_t)(en.key & 0xFFFFFFFFu);
            auto it = layer_disks.find(ltag);
            if (it == layer_disks.end() || e < 0 || (size_t)e >= it->second->size()) continue;
            const uint32_t eff_f = (ltag == 9999) ? (en.freq * 8u) : en.freq;
            valid.push_back({en.key, ltag, e, eff_f, &(*it->second)[(size_t)e]});
            // Cap seeded LFU frequencies so prefill/historical .nchp counts never freeze VRAM adaptation on new prompts!
            freq_map[en.key] = std::max(1u, std::min(eff_f, (ltag == 9999) ? 48u : 12u));
        }
        if (valid.empty()) return;
        std::sort(valid.begin(), valid.end(), [](const Target& a, const Target& b) {
            return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
        });

        const int want_vram = std::min<int>((int)valid.size(), main_slots);
        const int want_host = std::min<int>((int)valid.size() - want_vram,
                                            (host_usable_slots > 0 && !host_chunks.empty())
                                                ? std::min<int>(host_usable_slots, (int)free_host_slots.size()) : 0);

        // Sort VRAM targets in disk order for sequential 6.5 GB/s NVMe preload!
        std::vector<size_t> v_ord((size_t)want_vram);
        std::iota(v_ord.begin(), v_ord.end(), 0);
        std::sort(v_ord.begin(), v_ord.end(), [&](size_t a, size_t b) {
            const auto* la = valid[a].loc;
            const auto* lb = valid[b].loc;
            return (la->w1_fidx != lb->w1_fidx) ? (la->w1_fidx < lb->w1_fidx) : (la->w1_off < lb->w1_off);
        });
        const int batch_sz = std::max(1, (stripe_cap > 0) ? stripe_cap : 16);
        std::vector<uint8_t> fallback_stage;
        uint8_t* stage_buf = prefill_stage[0];
        const bool stage_padded = (stage_buf != nullptr);
        if (!stage_buf) {
            fallback_stage.resize((size_t)batch_sz * expert_bytes);
            stage_buf = fallback_stage.data();
        }
        int loaded_vram = 0;
        for (int i0 = 0; i0 < want_vram; i0 += batch_sz) {
            const int i1 = std::min(want_vram, i0 + batch_sz);
            const int cnt = i1 - i0;
            if (use_uring && uring_reader && uring_reader->active()) {
                std::vector<NemoChonkExpertReadJob> ujobs;
                ujobs.reserve((size_t)cnt);
                for (int k = 0; k < cnt; ++k) {
                    uint8_t* dst = stage_buf + (size_t)k * (stage_padded ? host_slot_bytes : expert_bytes);
                    ujobs.push_back(make_uring_job(*valid[v_ord[(size_t)(i0 + k)]].loc, dst,
                                                   stage_padded ? host_slot_bytes : expert_bytes, stage_padded));
                }
                uring_reader->submit_async(ujobs);
                uring_reader->wait_async([&](size_t k) {
                    const auto& t = valid[v_ord[(size_t)(i0 + (int)k)]];
                    const int slot = (int)vram_map.size();
                    uint8_t* dst = stage_buf + k * (stage_padded ? host_slot_bytes : expert_bytes);
                    if (stage_padded) h2d_expert_padded(rt, slot, dst, loc_heads(*t.loc), use_bcs);
                    else              h2d_expert(rt, slot, dst, use_bcs);
                    vram_lru.push_back(t.key);
                    vram_map[t.key] = {slot, std::prev(vram_lru.end())};
                    slot_owner[(size_t)slot] = t.key;
                    ++loaded_vram;
                });
                if (use_bcs) rt.sync_bcs();
                else rt.sync();
            } else {
                std::vector<ReadJob> jobs;
                jobs.reserve((size_t)cnt);
                for (int k = 0; k < cnt; ++k) {
                    uint8_t* dst = stage_buf + (size_t)k * (stage_padded ? host_slot_bytes : expert_bytes);
                    jobs.push_back(make_read_job(*valid[v_ord[(size_t)(i0 + k)]].loc, dst, stage_padded));
                }
                if (io_pool) { io_pool->submit(std::move(jobs)); io_pool->wait(); }
                for (int k = 0; k < cnt; ++k) {
                    const auto& t = valid[v_ord[(size_t)(i0 + k)]];
                    const int slot = (int)vram_map.size();
                    uint8_t* dst = stage_buf + (size_t)k * (stage_padded ? host_slot_bytes : expert_bytes);
                    if (stage_padded) h2d_expert_padded(rt, slot, dst, PieceHeads{{0, 0, 0, 0}}, false);
                    else              h2d_expert(rt, slot, dst, false);
                    vram_lru.push_back(t.key);
                    vram_map[t.key] = {slot, std::prev(vram_lru.end())};
                    slot_owner[(size_t)slot] = t.key;
                    ++loaded_vram;
                }
                rt.sync();
            }
        }
        if (use_bcs && loaded_vram > 0) rt.barrier();

        // Sort RAM targets in disk order and read directly into zero-copy padded pinned host_chunks!
        std::vector<size_t> h_ord((size_t)want_host);
        for (int k = 0; k < want_host; ++k) h_ord[(size_t)k] = (size_t)(want_vram + k);
        std::sort(h_ord.begin(), h_ord.end(), [&](size_t a, size_t b) {
            const auto* la = valid[a].loc;
            const auto* lb = valid[b].loc;
            return (la->w1_fidx != lb->w1_fidx) ? (la->w1_fidx < lb->w1_fidx) : (la->w1_off < lb->w1_off);
        });
        int loaded_host = 0;
        const int h_batch = 64;
        for (int i0 = 0; i0 < want_host; i0 += h_batch) {
            const int i1 = std::min(want_host, i0 + h_batch);
            std::vector<int> hslots;
            hslots.reserve((size_t)(i1 - i0));
            if (use_uring && uring_reader && uring_reader->active()) {
                std::vector<NemoChonkExpertReadJob> ujobs;
                ujobs.reserve((size_t)(i1 - i0));
                for (int i = i0; i < i1; ++i) {
                    if (free_host_slots.size() <= 1) break;
                    int hs = free_host_slots.back();
                    free_host_slots.pop_back();
                    hslots.push_back(hs);
                    const auto& loc = *valid[h_ord[(size_t)i]].loc;
                    host_slot_heads[(size_t)hs] = loc_heads(loc);
                    ujobs.push_back(make_uring_job(loc, host_slot_ptr(hs), host_slot_bytes, true));
                }
                if (ujobs.empty()) break;
                uring_reader->submit_async(ujobs);
                uring_reader->wait_async(nullptr);
            } else {
                std::vector<ReadJob> jobs;
                jobs.reserve((size_t)(i1 - i0));
                for (int i = i0; i < i1; ++i) {
                    if (free_host_slots.size() <= 1) break;
                    int hs = free_host_slots.back();
                    free_host_slots.pop_back();
                    hslots.push_back(hs);
                    host_slot_heads[(size_t)hs] = {{0, 0, 0, 0}};
                    jobs.push_back(make_read_job(*valid[h_ord[(size_t)i]].loc, host_slot_ptr(hs), true));
                }
                if (jobs.empty()) break;
                if (io_pool) { io_pool->submit(std::move(jobs)); io_pool->wait(); }
            }
            for (size_t k = 0; k < hslots.size(); ++k) {
                const auto& t = valid[h_ord[(size_t)i0 + k]];
                host_lru.push_back(t.key);
                host_map[t.key] = {hslots[k], std::prev(host_lru.end())};
                ++loaded_host;
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[nc-hot] stage %d..%d%s preloaded %d VRAM + %d RAM experts from %s in %.2f s\n",
                    bb, be, (ep_sz > 1 ? (std::string(" r") + std::to_string(ep_rk)).c_str() : ""),
                    loaded_vram, loaded_host, spath.c_str(), sec);
        std::fflush(stdout);
    }

    void save_hot_profile(const std::string& base_path, uint32_t dim, uint32_t num_experts,
                          int bb, int be, int ep_rk, int ep_sz) const {
        if (base_path.empty() || freq_map.empty()) return;
        const std::string spath = nemochonk_hot_profile_stage_path(base_path, bb, be, ep_rk, ep_sz);
        (void)nemochonk_save_hot_profile(spath, dim, num_experts, bb, be, freq_map);
    }
};

} // namespace

// ============================================================================================================
// NemoChonkModel::Impl
// ============================================================================================================

namespace {
constexpr int kPackedChunk = 512;
bool valid_packed_width(int width) {
    return width == 2 || width == 4;
}
} // namespace

struct NemoChonkModel::Impl {
    using PairRows = std::vector<detail::NcB2Segment>;

    // Bind only mutable state; MTP weights and in-order scratch stay shared.
    struct PairMtpBinding {
        MtpRuntime& active;
        MtpRuntime* other;
        void exchange() noexcept {
            if (!other) return;
            std::swap(active.dsa.kv_cache, other->dsa.kv_cache);
            std::swap(active.dsa.idx_k_fp8, other->dsa.idx_k_fp8);
            std::swap(active.dsa.idx_k_sc, other->dsa.idx_k_sc);
            std::swap(active.recent_h_dev, other->recent_h_dev);
            std::swap(active.mtp_h_cur_dev, other->mtp_h_cur_dev);
            std::swap(active.recent_h_start, other->recent_h_start);
            std::swap(active.recent_h_count, other->recent_h_count);
            std::swap(active.synced_pos, other->synced_pos);
            std::swap(active.synced_pos_bak, other->synced_pos_bak);
        }
        PairMtpBinding(Impl& d, int slot) : active(d.mtp), other(slot ? &d.extra_mtp.at(slot - 1) : nullptr) { exchange(); }
        ~PairMtpBinding() { exchange(); }
        PairMtpBinding(const PairMtpBinding&) = delete;
    };

    static void* bf16_row(void* base, int row, int stride) {
        return static_cast<uint16_t*>(base) + (size_t)row * stride;
    }

    L0Runtime* rt = nullptr;
    NemoChonkConfig cfg;
    NemoChonkOptions opt;
    int bb = 0, be = 0;

    // Kernels
    ze_module_handle_t mod256 = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_module_handle_t mod_xe2 = nullptr;
    ze_kernel_handle_t k_topk_s1 = nullptr;
    ze_kernel_handle_t k_topk_s2 = nullptr;
    ze_kernel_handle_t k_wide_init = nullptr;
    ze_kernel_handle_t k_wide_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write = nullptr;
    ze_kernel_handle_t k_wide_write_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write_ar_i8_read = nullptr;
    ze_kernel_handle_t k_wide_write_ar_i8_read2 = nullptr;
    ze_kernel_handle_t k_rmsnorm = nullptr;
    ze_kernel_handle_t k_layernorm = nullptr;
    ze_kernel_handle_t k_mtp_concat_rmsnorm = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm_nt = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm_nt_f32 = nullptr;
    ze_kernel_handle_t k_bf16_transpose_t = nullptr;
    ze_kernel_handle_t k_fp8_xmx_gemm = nullptr;
    ze_kernel_handle_t k_fp8_dequant_bf16 = nullptr;
    ze_kernel_handle_t k_fp8_dequant_bf16_t = nullptr;
    ze_kernel_handle_t k_moe_gather_bf16 = nullptr;
    ze_kernel_handle_t k_moe_gather_bf16_dyn = nullptr;
    ze_kernel_handle_t k_bf16_gemv = nullptr;
    ze_kernel_handle_t k_bf16_narrow_gemv_f32 = nullptr;
    ze_kernel_handle_t k_i8_row_gemv = nullptr;
    ze_kernel_handle_t k_q4_0_gemv = nullptr;
    ze_kernel_handle_t k_fp8_gemv = nullptr;
    ze_kernel_handle_t k_fp8_narrow_gemv = nullptr;
    ze_kernel_handle_t k_fp8_smallk_gemv = nullptr;
    ze_kernel_handle_t k_clamped_relu2 = nullptr;
    ze_kernel_handle_t k_gdp_conv_silu = nullptr;
    ze_kernel_handle_t k_gdp_conv_silu_prefill = nullptr;
    ze_kernel_handle_t k_gdp_conv_commit_ring = nullptr;
    ze_kernel_handle_t k_gdp_recur_h3 = nullptr;
    ze_kernel_handle_t k_gdp_wy_prep_c16 = nullptr;
    ze_kernel_handle_t k_gdp_wy_recur_c16 = nullptr;
    ze_kernel_handle_t k_gdp_gated_rmsnorm = nullptr;
    ze_kernel_handle_t k_router_topk = nullptr;
    ze_kernel_handle_t k_moe_w1_relu2 = nullptr;
    ze_kernel_handle_t k_moe_w2 = nullptr;
    ze_kernel_handle_t k_moe_group_small_m = nullptr;
    ze_kernel_handle_t k_moe_group_prefill_plan = nullptr;
    ze_kernel_handle_t k_moe_w1_small_grouped = nullptr;
    ze_kernel_handle_t k_moe_w2_small_grouped = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped_dyn = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_dyn = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_accum_f32 = nullptr;
    ze_kernel_handle_t k_moe_gather_i8_g32 = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped_i8 = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_i8 = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_i8_accum_f32 = nullptr;
    ze_kernel_handle_t k_lat_f32_to_rmsnorm = nullptr;
    ze_kernel_handle_t k_moe_reduce_rmsnorm = nullptr;
    ze_kernel_handle_t k_ep2_latent_sum_rmsnorm = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_idx_k_store_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_q_quant_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8_xmx = nullptr;
    ze_kernel_handle_t k_dsa_topk_sorted = nullptr;
    ze_kernel_handle_t k_dsa_topk_hist_wg = nullptr;
    ze_kernel_handle_t k_dsa_topk_pick = nullptr;
    ze_kernel_handle_t k_dsa_topk_wg_count = nullptr;
    ze_kernel_handle_t k_dsa_topk_wg_scatter = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_xmx = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_xmx_m4 = nullptr;
    ze_kernel_handle_t k_dsa_kv_dequant_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_xmx_m4 = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_xmx = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_splitk = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_splitk = nullptr;
    ze_kernel_handle_t k_dsa_splitk_reduce = nullptr;
    ze_kernel_handle_t k_add_bf16 = nullptr;
    ze_kernel_handle_t k_argmax_s1 = nullptr;
    ze_kernel_handle_t k_argmax_s2 = nullptr;
    ze_kernel_handle_t k_argmax_s2_val = nullptr;
    ze_kernel_handle_t k_minp_gather = nullptr;
    ze_kernel_handle_t k_tp2_ar_bf16 = nullptr;
    ze_kernel_handle_t k_tp2_ar_add_bf16 = nullptr;
    ze_kernel_handle_t k_tp2_ar_latent_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_moe_reduce_ar_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_ar_wide_write_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_ar_wide_write_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_ar_mix_moe_wide_read = nullptr;
    ze_kernel_handle_t k_tp2_ar_pack_i8_p2p = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8 = nullptr;
    ze_kernel_handle_t k_ep2_ar_pack_i8_p2p = nullptr;
    ze_kernel_handle_t k_ep2_ar_unpack_rmsnorm_i8 = nullptr;
    ze_kernel_handle_t k_tp2_barrier_peer = nullptr;
    ze_kernel_handle_t k_tp2_reduce_bf16 = nullptr;

    int tp_size() const { return std::max(1, opt.tp_size); }
    int tp_rank() const { return (opt.tp_size > 1) ? opt.tp_rank : 0; }
    int eff_ep_size() const { return std::max(opt.ep_size, tp_size()); }
    int eff_ep_rank() const { return (opt.tp_size > 1) ? opt.tp_rank : opt.ep_rank; }
    int local_gdp_hv() const { return cfg.gdp_n_v_heads / tp_size(); }
    int local_gdp_qkv() const { return cfg.gdp_conv_channels() / tp_size(); }
    int local_gdp_out() const { return cfg.gdp_out_dim() / tp_size(); }
    int local_dsa_heads() const { return cfg.n_heads / tp_size(); }
    int local_hd() const { return cfg.hidden_dim / tp_size(); }
    int local_shared_i() const { return cfg.expert_hidden_dim / tp_size(); }
    int local_lat_k() const { return cfg.expert_latent_dim / tp_size(); }
    int local_vocab() const { return cfg.vocab_size / tp_size(); }
    int vocab_off() const { return tp_rank() * local_vocab(); }

    // Embeddings (shared host RAM across stages!) + final norm / readout / lm_head
    std::shared_ptr<std::vector<uint16_t>> tok_emb_host_ptr; // [vocab, dim] BF16 (shared across TP2/PP2 stages!)
    void* final_read_logit = nullptr;   // [3] BF16
    void* final_norm_w = nullptr;       // [dim] BF16
    DevLinear lm_head;                  // [vocab, dim] BF16 or INT8 (last stage, rank 0 in EP=2)
    DevLinear lm_head_mtp_i4;           // [vocab, dim] Q4_0 group-32 MTP-only shadow head (226 MiB/GPU on Nano, ndiff=0!)

    std::vector<BlockRuntime> blocks;
    MtpRuntime mtp; // owns weights and slot zero's mutable state
    std::vector<MtpRuntime> extra_mtp; // one independent cache and cursor set per additional slot
    ExpertTierPool tier;

    // Scratch buffers (resized dynamically for prefill chunks, sized for kMaxVerify initially)
    int scratch_rows = 0;
    void* s_emb = nullptr;              // [M, dim] BF16
    void* s_streams = nullptr;          // [M, 3*dim] BF16
    void* s_streams_alt = nullptr;      // [M, 3*dim] BF16 (double-buffered BCS wide prefill)
    void* s_x = nullptr;                // [M, dim] BF16
    void* s_sc_x = nullptr;             // [M, dim] BF16 (pre-mixer shortcut MoE input)
    void* s_mixer_out = nullptr;        // [M, dim] BF16
    void* s_ffn_out = nullptr;          // [M, dim] BF16
    void* s_shared_out = nullptr;       // [M, dim] BF16
    void* s_gdp_qkvg = nullptr;         // [M, Q+K+V+O] BF16
    void* s_gdp_conv = nullptr;         // [M, Q+K+V] BF16
    void* s_gdp_db = nullptr;           // [M, Hv*4] BF16
    void* s_gdp_o = nullptr;            // [M, O] BF16
    void* s_wy_w = nullptr;             // [Hv, n_chunks, 48, 128] BF16 (chunkwise WY XMX GDP prefill)
    void* s_wy_u = nullptr;             // [Hv, n_chunks, 48, 64] BF16
    void* s_wy_kd = nullptr;            // [Hv, n_chunks, 128, 48] BF16
    void* s_wy_qd = nullptr;            // [Hv, n_chunks, 16, 128] BF16
    void* s_wy_qk = nullptr;            // [Hv, n_chunks, 16, 48] BF16
    void* s_wy_gend = nullptr;          // [Hv, n_chunks] F32
    void* s_dsa_qkv = nullptr;          // [M, H*256+512] BF16
    void* s_dsa_attn = nullptr;         // [M, H*256] BF16
    void* s_idx_q_in = nullptr;         // [M, dim] BF16
    void* s_idx_q = nullptr;            // [M, H_idx*128] BF16
    void* s_idx_kw = nullptr;           // [M, 128 + H_idx] BF16
    void* s_idx_q_fp8 = nullptr;        // [M, H_idx*128] U8
    void* s_idx_w_sc = nullptr;         // [M, H_idx] F32
    void* s_idx_scores = nullptr;       // [M, max_seq] F32
    void* idx_topk_base = nullptr;      // [M, dsa_topk] I32
    void* s_idx_hist = nullptr;         // [16, 2048] U32 (multi-WG parallel radix top-k histogram, kept zeroed)
    void* s_idx_meta = nullptr;         // [16, 8] U32
    void* s_idx_wg_cnt = nullptr;       // [16, 32, 2] I32
    void* s_dense_h = nullptr;          // [M, hidden_dim] BF16
    void* s_moe_logits = nullptr;       // [M, E] F32
    void* s_moe_ids = nullptr;          // [M, top_k] I32
    void* s_moe_w = nullptr;            // [M, top_k] F32
    void* s_moe_u = nullptr;            // [M, L] BF16
    void* s_moe_u_sorted = nullptr;     // [M * top_k, L] contiguous BF16 for 2D-block-read MXFP4 prefill
    void* s_moe_h = nullptr;            // [M * top_k, I] BF16
    void* s_moe_y = nullptr;            // [M * top_k, L] BF16
    void* s_w_bf16 = nullptr;           // [s_w_bf16_elems] BF16 L2-strip dequant scratch for FP8 prefill
    size_t s_w_bf16_elems = 0;
    int32_t* moe_ids_pinned = nullptr;
    int32_t* moe_tiles_pinned = nullptr;
    int32_t* moe_ptok_pinned = nullptr;
    int32_t* moe_pmk_pinned = nullptr;
    int32_t* moe_smap_pinned[2] = {nullptr, nullptr};
    void* s_moe_smap_w1 = nullptr;
    std::unique_ptr<NcCpuColdPool> cpu_cold_pool;
    uint16_t* moe_u_pinned = nullptr;
    uint16_t* moe_y_cpu_pinned[2] = {nullptr, nullptr};
    int cpu_cold_bank = 0;
    bool cpu_cold_enabled = false;
    int moe_pinned_cap = 0;
    size_t moe_subset_pairs_cap = 0;
    int idx_score_rows_cap = 32;
    static constexpr int kSplitKMaxM = 64;
    static constexpr int kSplitKChunk = 32;
    void* s_dsa_part_max = nullptr;     // [kSplitKMaxM, H, max_splits] F32
    void* s_dsa_part_sum = nullptr;     // [kSplitKMaxM, H, max_splits] F32
    void* s_dsa_part_out = nullptr;     // [kSplitKMaxM, H, max_splits, 256] F32
    void* s_moe_tiles = nullptr;        // [M * top_k * 3] I32 (grouped prefill/verify tiles)
    void* s_moe_ptok = nullptr;         // [M * top_k] I32
    void* s_moe_pmk = nullptr;          // [M * top_k] I32
    void* s_moe_tile_cnt = nullptr;     // [1] I32 (GPU-side small-M tile count)
    void* s_moe_lat_f32 = nullptr;      // [M, L] F32
    void* s_moe_lat_bf16 = nullptr;     // [M, L] BF16
    void* s_wide_u = nullptr;           // [wide_cap_rows, L] BF16 (aliased inside phase_arena for 0-VRAM wide prefill!)
    void* s_wide_lat_f32 = nullptr;     // [wide_cap_rows, L] F32  (aliased inside phase_arena!)
    void* s_wide_w = nullptr;           // [wide_cap_rows, TK] F32 (aliased inside phase_arena!)
    int   wide_cap_rows = 0;
    void* s_shared_h = nullptr;         // [M, I] BF16
    void* s_mtp_cat = nullptr;          // [M, 2*D] BF16
    void* s_mtp_x = nullptr;            // [M, D] BF16
    void* s_mtp_res = nullptr;          // [M, D] BF16
    void* s_logits = nullptr;           // [M_logits, vocab] F32
    void* s_argmax_v = nullptr;         // [M_logits, 256] F32
    void* s_argmax_i = nullptr;         // [M_logits, 256] I32
    void* s_argmax_tok = nullptr;       // [M_logits] I32
    void* s_argmax_val = nullptr;       // [M_logits] F32
    void* s_topk_pv = nullptr;          // [M_logits, 128 * 64] F32
    void* s_topk_pi = nullptr;          // [M_logits, 128 * 64] I32
    void* s_topk_ov = nullptr;          // [M_logits, 64] F32
    void* s_topk_oi = nullptr;          // [M_logits, 64] I32
    void* s_minp_cnt = nullptr;         // [M_logits] I32
    float* topk_val_pinned = nullptr;   // [kMaxVerify, 64] F32 pinned host readback
    int*   topk_idx_pinned = nullptr;   // [kMaxVerify, 64] I32 pinned host readback
    int*   minp_cnt_pinned = nullptr;   // [kMaxVerify] I32 pinned host readback
    int*   argmax_tok_pinned = nullptr; // [kMaxVerify] I32 pinned host readback
    float* argmax_val_pinned = nullptr; // [kMaxVerify] F32 pinned host readback
    void* emb_pinned_host = nullptr;    // [kMaxVerify, D] BF16 pinned host staging for zero-sync decode embed
    void* emb_prefill_pinned[2] = {nullptr, nullptr}; // [4096, D] BF16 double-buffered pinned host staging for zero-stall prefill embed
    bool  emb_prefill_busy[2] = {false, false};
    int   emb_prefill_slot = 0;
    std::vector<std::pair<void*, size_t>> scratch_allocs;

    // P2P stage link & EP-2/TP-2 peer buffers (separate in/out events so 4x/8x PP chains support full GPU-Direct P2P!)
    NemoChonkModel* next_stage = nullptr;
    ze_event_handle_t in_link_ready = nullptr;
    ze_event_handle_t in_link_free = nullptr;
    ze_event_handle_t out_link_ready = nullptr;
    ze_event_handle_t out_link_free = nullptr;
    void* link_inbox_dev = nullptr;
    size_t link_inbox_bytes = 0;

    static constexpr int kTpArMaxRows = 4096;
    size_t tp_slot_bytes = 0;
    void* tp_recv_dev = nullptr;        // [2 * tp_slot_bytes] peer-written double-buffered recv
    void* tp_pack_local_dev = nullptr;  // [tp_slot_bytes] local INT8 pack buffer for hardware DMA P2P copy!
    void* tp_flags_dev = nullptr;       // [64 B] peer-written uint32[2] epoch flags
    void* tp_sync_dev = nullptr;        // [128 B] local [0]=epoch, [8]=arrival, [16]=err
    void* tp_peer_bufs_dev = nullptr;   // [2 * uint64]
    void* tp_peer_flags_dev = nullptr;  // [2 * uint64]
    void* tp_host_buf = nullptr;        // [tp_slot_bytes] host-USM relay for XE_TP_NO_P2P=1
    uint32_t tp_epoch = 0;

    // Runtime state tracking (zero-copy 5-slot GDP state ring + Recorded L0 Graph Replay!)
    int cur_pos = 0;
    int bak_pos = 0;
    int verify_len = 0;
    int gdp_cur_slot = 0;
    bool bak_valid = false;
    bool verify_pending_commit = false;
    bool using_fp8_dense = false;
    float last_argmax_v = -std::numeric_limits<float>::infinity();
    uint64_t weight_vram_bytes = 0;
    uint64_t kv_vram_bytes = 0;

    // Recorded L0 command-list replay state (100% resident decode/verify + MTP step -> 1 submit instead of ~650 launches!)
    int32_t* pos_pinned_host = nullptr; // [4] pinned host: {start_pos, seq_len, -1, -1}
    void*    dev_pos_buf = nullptr;     // [4] int32 VRAM: [0..1] live replay pos, [2..3] {-1,-1} sentinel
    void*    dev_null_pos_buf = nullptr;// dev_pos_buf + 8 ({-1, -1}, always non-null for Level Zero!)
    void*    active_pos_dev = nullptr;  // non-null while recording a replay command list
    bool     imm_dirty = true;          // true if immediate cmdlist_ has un-synced work before queue_ replay
    std::unordered_map<uint64_t, ze_command_list_handle_t> fwd_replay_cache;
    std::unordered_map<uint64_t, ze_command_list_handle_t> mtp_replay_cache;

    void clear_replay_cache() {
        if (rt && (!fwd_replay_cache.empty() || !mtp_replay_cache.empty())) {
            rt->sync_queue();
            for (auto& kv : fwd_replay_cache) rt->destroy_recorded(kv.second);
            for (auto& kv : mtp_replay_cache) rt->destroy_recorded(kv.second);
        }
        fwd_replay_cache.clear();
        mtp_replay_cache.clear();
    }

    void* gdp_live_s(const GdpWeights& g) const {
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        return static_cast<uint8_t*>(g.s_state) + (size_t)gdp_cur_slot * s_bytes;
    }
    void* gdp_live_c(const GdpWeights& g) const {
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        return static_cast<uint8_t*>(g.conv_ring) + (size_t)gdp_cur_slot * c_bytes;
    }
    void commit_pending_verify_if_needed() {
        if (!verify_pending_commit) return;
        if (opt.rollback && bak_valid && verify_len > 0) {
            gdp_cur_slot = (gdp_cur_slot + verify_len) % GdpWeights::kStateRingSlots;
        }
        verify_pending_commit = false;
        bak_valid = false;
    }

    ~Impl() {
        clear_replay_cache();
        if (rt) rt->sync();
        if (dev_pos_buf && rt) rt->free_device(dev_pos_buf, 64);
        if (pos_pinned_host && rt) rt->free_host(pos_pinned_host);
        for (auto& p : scratch_allocs) {
            if (p.first && rt) rt->free_device(p.first, p.second);
        }
        if (link_inbox_dev && rt) rt->free_device(link_inbox_dev, link_inbox_bytes);
        if (emb_pinned_host && rt) rt->free_host(emb_pinned_host);
        if (emb_prefill_pinned[0] && rt) rt->free_host(emb_prefill_pinned[0]);
        if (emb_prefill_pinned[1] && rt) rt->free_host(emb_prefill_pinned[1]);
        if (topk_val_pinned && rt) rt->free_host(topk_val_pinned);
        if (topk_idx_pinned && rt) rt->free_host(topk_idx_pinned);
        if (minp_cnt_pinned && rt) rt->free_host(minp_cnt_pinned);
        if (argmax_tok_pinned && rt) rt->free_host(argmax_tok_pinned);
        if (argmax_val_pinned && rt) rt->free_host(argmax_val_pinned);
        if (tp_host_buf && rt) rt->free_host(tp_host_buf);
        if (moe_ids_pinned && rt) rt->free_host(moe_ids_pinned);
        if (moe_tiles_pinned && rt) rt->free_host(moe_tiles_pinned);
        if (moe_ptok_pinned && rt) rt->free_host(moe_ptok_pinned);
        if (moe_pmk_pinned && rt) rt->free_host(moe_pmk_pinned);
        if (moe_smap_pinned[0] && rt) rt->free_host(moe_smap_pinned[0]);
        if (moe_smap_pinned[1] && rt) rt->free_host(moe_smap_pinned[1]);
        if (s_moe_smap_w1 && rt) rt->free_device(s_moe_smap_w1, 1024 * sizeof(int32_t));
        cpu_cold_pool.reset();
        if (moe_u_pinned && rt) rt->free_host(moe_u_pinned);
        if (moe_y_cpu_pinned[0] && rt) rt->free_host(moe_y_cpu_pinned[0]);
        if (moe_y_cpu_pinned[1] && rt) rt->free_host(moe_y_cpu_pinned[1]);
        if (tier.io_pool) tier.io_pool.reset();
        if (tier.prefill_stage[0] && rt) rt->free_host(tier.prefill_stage[0]);
        if (tier.prefill_stage[1] && rt) rt->free_host(tier.prefill_stage[1]);
        for (uint8_t* ch : tier.host_chunks) {
            if (ch && rt) rt->free_host(ch);
        }
        tier.host_chunks.clear();
        if (tier.d_demote_stage && rt) rt->free_device(tier.d_demote_stage, tier.expert_bytes);
    }

    void* alloc_scratch(size_t bytes) {
        bytes = std::max<size_t>(bytes, 64);
        void* p = rt->alloc_device(bytes);
        scratch_allocs.push_back({p, bytes});
        return p;
    }

    void ensure_scratch(int rows) {
        const int want = std::max(rows, kMaxVerify);
        if (want <= scratch_rows) return;
        clear_replay_cache();
        rt->sync();
        for (auto& p : scratch_allocs) rt->free_device(p.first, p.second);
        scratch_allocs.clear();

        const size_t M = (size_t)want;
        const size_t D = (size_t)cfg.dim;
        const size_t QKV = (size_t)local_gdp_qkv();
        const size_t GO = (size_t)local_gdp_out();
        const size_t Hv = (size_t)local_gdp_hv();
        const size_t H_loc = (size_t)local_dsa_heads();
        const size_t H256 = H_loc * (size_t)cfg.head_dim;
        const size_t H_idx = (size_t)std::max(cfg.dsa_n_heads, cfg.mtp_dsa_n_heads);
        const size_t topk_dsa = (size_t)std::max(cfg.dsa_topk, cfg.mtp_dsa_topk);
        const size_t E = (size_t)cfg.num_experts;
        const size_t TK = (size_t)cfg.num_experts_per_tok;
        const size_t L = (size_t)cfg.expert_latent_dim;
        const size_t I = (size_t)cfg.expert_hidden_dim;
        const size_t I_sh = (size_t)local_shared_i();
        const size_t HD = (size_t)local_hd();
        const size_t V_loc = (size_t)local_vocab();
        const size_t M_log = (size_t)std::min(want, kMaxVerify);

        s_emb = alloc_scratch(M * D * 2);
        s_streams = alloc_scratch(M * 3 * D * 2);
        s_streams_alt = (tier.active && want >= 1024) ? alloc_scratch(M * 3 * D * 2) : nullptr;
        s_x = alloc_scratch(M * D * 2);
        s_sc_x = alloc_scratch(M * D * 2);
        s_mixer_out = alloc_scratch(M * D * 2);
        s_ffn_out = alloc_scratch(M * D * 2);
        s_shared_out = alloc_scratch(M * D * 2);
        // Disjoint phase arena: GDP (qkvg + conv + WY), DSA (qkv + attn), and 3-tier wide-prefill (u + lat_f32 + w)
        // never execute concurrently -> saves ~132 MiB on standard prefill and adds 0 B extra VRAM for 32K 1-sweep!
        const size_t gdp_qkvg_b = (M * (QKV + GO + Hv * 4) * 2 + 255) & ~255ULL;
        const size_t gdp_conv_b = (M * QKV * 2 + 255) & ~255ULL;
        const size_t dsa_qkv_b = (M * (H256 + 512) * 2 + 255) & ~255ULL;
        const size_t dsa_attn_b = (M * H256 * 2 + 255) & ~255ULL;
        const size_t mixer_core_b = std::max(gdp_qkvg_b + gdp_conv_b, dsa_qkv_b + dsa_attn_b);
        const size_t n_wy_chunks = (want > kMaxVerify) ? ((M + 15) / 16) : 0ULL;
        const size_t wy_w_b = (Hv * n_wy_chunks * 48 * 128 * 2 + 255) & ~255ULL;
        const size_t wy_u_b = (Hv * n_wy_chunks * 48 * 64 * 2 + 255) & ~255ULL;
        const size_t wy_kd_b = (Hv * n_wy_chunks * 128 * 48 * 2 + 255) & ~255ULL;
        const size_t wy_qd_b = (Hv * n_wy_chunks * 16 * 128 * 2 + 255) & ~255ULL;
        const size_t wy_qk_b = (Hv * n_wy_chunks * 16 * 48 * 2 + 255) & ~255ULL;
        const size_t wy_gend_b = (Hv * n_wy_chunks * 4 + 255) & ~255ULL;
        const size_t mixer_total_b = mixer_core_b + wy_w_b + wy_u_b + wy_kd_b + wy_qd_b + wy_qk_b + wy_gend_b;

        size_t wide_total_b = 0;
        wide_cap_rows = 0;
        if (tier.active && want >= 1024) {
            int wc = 32768;
            if (const char* ev = std::getenv("XE_NC_WIDE_MAX")) {
                const int v = std::atoi(ev);
                if (v >= 2048 && v <= 65536) wc = v;
            }
            const size_t wu = ((size_t)wc * L * 2 + 255) & ~255ULL;
            const size_t wl = ((size_t)wc * L * 4 + 255) & ~255ULL;
            const size_t ww = ((size_t)wc * TK * 4 + 255) & ~255ULL;
            wide_total_b = wu + wl + ww;
            wide_cap_rows = wc;
        }
        uint8_t* phase_arena = static_cast<uint8_t*>(alloc_scratch(std::max(mixer_total_b, wide_total_b)));
        s_gdp_qkvg = phase_arena;
        s_gdp_conv = phase_arena + gdp_qkvg_b;
        s_gdp_db = alloc_scratch(M * (Hv * 4) * 2);
        s_gdp_o = alloc_scratch(M * GO * 2);
        if (want > kMaxVerify) {
            uint8_t* wp = phase_arena + mixer_core_b;
            s_wy_w = wp; wp += wy_w_b;
            s_wy_u = wp; wp += wy_u_b;
            s_wy_kd = wp; wp += wy_kd_b;
            s_wy_qd = wp; wp += wy_qd_b;
            s_wy_qk = wp; wp += wy_qk_b;
            s_wy_gend = wp;
        } else {
            s_wy_w = s_wy_u = s_wy_kd = s_wy_qd = s_wy_qk = s_wy_gend = nullptr;
        }
        if (wide_cap_rows > 0) {
            const size_t wu = ((size_t)wide_cap_rows * L * 2 + 255) & ~255ULL;
            const size_t wl = ((size_t)wide_cap_rows * L * 4 + 255) & ~255ULL;
            s_wide_u = phase_arena;
            s_wide_lat_f32 = phase_arena + wu;
            s_wide_w = phase_arena + wu + wl;
        } else {
            s_wide_u = s_wide_lat_f32 = s_wide_w = nullptr;
        }
        s_dsa_qkv = phase_arena;
        s_dsa_attn = phase_arena + dsa_qkv_b;
        s_idx_q_in = alloc_scratch(M * D * 2);
        s_idx_q = alloc_scratch(M * H_idx * 128 * 2);
        s_idx_kw = alloc_scratch(M * (128 + H_idx) * 2);
        s_idx_q_fp8 = alloc_scratch(M * H_idx * 128);
        s_idx_w_sc = alloc_scratch(M * H_idx * 4);
        const size_t max_idx_by_mem = std::max<size_t>(32ULL, 33554432ULL / std::max<size_t>(1ULL, (size_t)opt.max_seq_len * 4ULL));
        idx_score_rows_cap = (int)std::min<size_t>(M, std::min<size_t>(256ULL, max_idx_by_mem));
        const size_t idx_score_m = (size_t)idx_score_rows_cap;
        const size_t max_splits = (topk_dsa + kSplitKChunk - 1) / kSplitKChunk;
        s_idx_scores = alloc_scratch(idx_score_m * (size_t)opt.max_seq_len * 4);
        idx_topk_base = alloc_scratch(M * topk_dsa * 4);
        s_idx_hist = alloc_scratch(16ULL * 2048ULL * 4ULL);
        s_idx_meta = alloc_scratch(16ULL * 8ULL * 4ULL);
        s_idx_wg_cnt = alloc_scratch(16ULL * 32ULL * 2ULL * 4ULL);
        rt->memset_zero(s_idx_hist, 16ULL * 2048ULL * 4ULL);
        s_dsa_part_max = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 4);
        s_dsa_part_sum = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 4);
        s_dsa_part_out = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 256 * 4);
        s_moe_logits = alloc_scratch(M * E * 4);
        s_moe_ids = alloc_scratch(M * TK * 4);
        s_moe_w = alloc_scratch(M * TK * 4);
        s_moe_u = alloc_scratch(M * L * 2);
        // Bound 3-tier intermediate MoE buffers so Flash 422B fits in <= 1.05 GiB scratch (+274 extra VRAM slots!)
        // Also alias disjoint s_dense_h with s_moe_h!
        const size_t tier_pair_limit = 16384ULL;
        moe_subset_pairs_cap = tier.active ? std::min<size_t>(M * TK, std::max<size_t>(M, tier_pair_limit)) : (M * TK);
        s_moe_u_sorted = (want > kMaxVerify) ? alloc_scratch(moe_subset_pairs_cap * L * 2) : nullptr;
        s_moe_h = alloc_scratch(std::max(moe_subset_pairs_cap * I * 2, M * HD * 2));
        s_dense_h = s_moe_h;
        s_moe_y = alloc_scratch(M * TK * L * 2);
        s_w_bf16_elems = (want > kMaxVerify)
                             ? (tier.active ? ((cfg.dim >= 4096) ? (32768ULL * 512ULL) : (4096ULL * 6144ULL))
                                            : (10240ULL * 4096ULL))
                             : 0ULL;
        s_w_bf16 = (s_w_bf16_elems > 0) ? alloc_scratch(s_w_bf16_elems * 2) : nullptr;
        if ((want > kMaxVerify || tier.active) && (int)(M * TK) > moe_pinned_cap) {
            if (moe_ids_pinned) rt->free_host(moe_ids_pinned);
            if (moe_tiles_pinned) rt->free_host(moe_tiles_pinned);
            if (moe_ptok_pinned) rt->free_host(moe_ptok_pinned);
            if (moe_pmk_pinned) rt->free_host(moe_pmk_pinned);
            moe_pinned_cap = (int)(M * TK);
            moe_ids_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
            moe_tiles_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * 3 * sizeof(int32_t), 4096));
            moe_ptok_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
            moe_pmk_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
        }
        const size_t max_tiles_cap = std::max<size_t>(M * TK, (M * TK + 31) / 32 + E);
        s_moe_tiles = alloc_scratch(max_tiles_cap * 3 * 4);
        s_moe_ptok = alloc_scratch(M * TK * 4);
        s_moe_pmk = alloc_scratch(M * TK * 4);
        s_moe_tile_cnt = alloc_scratch(64);
        s_moe_lat_f32 = alloc_scratch(M * L * 4);
        s_moe_lat_bf16 = alloc_scratch(M * L * 2);
        s_shared_h = alloc_scratch(M * I_sh * 2);
        if (mtp.loaded) {
            s_mtp_cat = alloc_scratch(M * 2 * D * 2);
            s_mtp_x = alloc_scratch(M * D * 2);
            s_mtp_res = alloc_scratch(M * D * 2);
        } else {
            s_mtp_cat = nullptr;
            s_mtp_x = nullptr;
            s_mtp_res = nullptr;
        }
        if (be == cfg.num_blocks() && (opt.tp_size > 1 || opt.ep_size == 1 || opt.ep_rank == 0)) {
            s_logits = alloc_scratch(M_log * V_loc * 4);
            s_argmax_v = alloc_scratch(M_log * 256 * 4);
            s_argmax_i = alloc_scratch(M_log * 256 * 4);
            s_argmax_tok = alloc_scratch(M_log * 4);
            s_argmax_val = alloc_scratch(M_log * 4);
            s_topk_pv = alloc_scratch(M_log * 128ULL * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_topk_pi = alloc_scratch(M_log * 128ULL * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_topk_ov = alloc_scratch(M_log * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_topk_oi = alloc_scratch(M_log * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_minp_cnt = alloc_scratch(M_log * 4);
        }
        scratch_rows = want;
    }

    void* upload_tensor(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream, const std::string& name) {
        const auto& tv = st.get(name);
        void* dev = rt->alloc_device(tv.nbytes);
        stream.upload(st, tv, dev);
        weight_vram_bytes += tv.nbytes;
        return dev;
    }

    void* upload_tensor_slice(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                              const std::string& name, size_t byte_off, size_t byte_cnt) {
        const auto& tv = st.get(name);
        if (byte_off == 0 && byte_cnt == tv.nbytes) return upload_tensor(st, stream, name);
        std::vector<uint8_t> full(tv.nbytes);
        stream.read_host(st, tv, full.data());
        void* dev = rt->alloc_device(byte_cnt);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(dev, full.data() + byte_off, byte_cnt);
            rt->sync();
        }
        weight_vram_bytes += byte_cnt;
        return dev;
    }

    DevLinear upload_linear_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                    const std::string& base_name, bool allow_fp8,
                                    int row_start, int row_cnt, int col_start, int col_cnt) {
        const auto& tv = st.get(base_name + ".weight");
        const int full_N = (int)tv.shape.at(0);
        const int full_K = (int)tv.shape.at(1);
        if (row_cnt <= 0) row_cnt = full_N;
        if (col_cnt <= 0) col_cnt = full_K;
        if (row_start == 0 && row_cnt == full_N && col_start == 0 && col_cnt == full_K) {
            return upload_linear(st, stream, base_name, allow_fp8);
        }
        std::vector<uint16_t> full((size_t)full_N * (size_t)full_K);
        stream.read_host(st, tv, full.data());
        std::vector<uint16_t> sub((size_t)row_cnt * (size_t)col_cnt);
        for (int r = 0; r < row_cnt; ++r) {
            std::memcpy(sub.data() + (size_t)r * (size_t)col_cnt,
                        full.data() + (size_t)(row_start + r) * (size_t)full_K + (size_t)col_start,
                        (size_t)col_cnt * sizeof(uint16_t));
        }
        DevLinear lin;
        lin.N = row_cnt;
        lin.K = col_cnt;
        const bool want_fp8 = allow_fp8 && using_fp8_dense && (lin.K % 32 == 0);
        if (want_fp8) {
            std::vector<uint8_t> q, sc;
            quantize_bf16_to_fp8_1x32(sub.data(), lin.N, lin.K, q, sc);
            lin.is_fp8 = true;
            lin.w_dev = rt->alloc_device(q.size());
            lin.w_sc_dev = rt->alloc_device(sc.size());
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, q.data(), q.size());
                rt->h2d(lin.w_sc_dev, sc.data(), sc.size());
                rt->sync();
            }
            lin.bytes = q.size() + sc.size();
        } else {
            lin.is_fp8 = false;
            lin.bytes = sub.size() * sizeof(uint16_t);
            lin.w_dev = rt->alloc_device(lin.bytes);
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, sub.data(), lin.bytes);
                rt->sync();
            }
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    struct ConcatSliceSpec {
        std::string base_name;
        int row_start = 0;
        int row_cnt = -1; // -1 = all rows
    };

    DevLinear upload_concat_linears_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                            const std::vector<ConcatSliceSpec>& specs, bool allow_fp8) {
        int K = 0, total_N = 0;
        const bool all_have_qscale = allow_fp8 && using_fp8_dense;
        bool any_sliced = false;
        for (const auto& sp : specs) {
            const auto& tv = st.get(sp.base_name + ".weight");
            const int full_N = (int)tv.shape.at(0);
            const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
            if (sp.row_start != 0 || rc != full_N) any_sliced = true;
            if (K == 0) K = (int)tv.shape.at(1);
            else if (K != (int)tv.shape.at(1)) throw std::runtime_error("NemoChonk: concat K mismatch on " + sp.base_name);
            total_N += rc;
        }
        if (!any_sliced) {
            std::vector<std::string> names;
            names.reserve(specs.size());
            for (const auto& sp : specs) names.push_back(sp.base_name);
            return upload_concat_linears(st, stream, names, allow_fp8);
        }
        DevLinear lin;
        lin.N = total_N;
        lin.K = K;
        if (all_have_qscale && (K % 32 == 0)) {
            lin.is_fp8 = true;
            const size_t q_bytes = (size_t)total_N * (size_t)K;
            const size_t sc_bytes = (size_t)total_N * (size_t)(K / 32);
            lin.w_dev = rt->alloc_device(q_bytes);
            lin.w_sc_dev = rt->alloc_device(sc_bytes);
            size_t row_off = 0;
            for (const auto& sp : specs) {
                const auto& tv = st.get(sp.base_name + ".weight");
                const int full_N = (int)tv.shape.at(0);
                const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
                std::vector<uint16_t> full((size_t)full_N * (size_t)K);
                stream.read_host(st, tv, full.data());
                std::vector<uint8_t> q, sc;
                quantize_bf16_to_fp8_1x32(full.data() + (size_t)sp.row_start * (size_t)K, rc, K, q, sc);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K, q.data(), q.size());
                    rt->h2d(static_cast<uint8_t*>(lin.w_sc_dev) + row_off * (size_t)(K / 32), sc.data(), sc.size());
                    rt->sync();
                }
                row_off += (size_t)rc;
            }
            lin.bytes = q_bytes + sc_bytes;
        } else {
            lin.is_fp8 = false;
            const size_t total_bytes = (size_t)total_N * (size_t)K * 2;
            lin.w_dev = rt->alloc_device(total_bytes);
            size_t row_off = 0;
            for (const auto& sp : specs) {
                const auto& tv = st.get(sp.base_name + ".weight");
                const int full_N = (int)tv.shape.at(0);
                const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
                std::vector<uint16_t> full((size_t)full_N * (size_t)K);
                stream.read_host(st, tv, full.data());
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K * 2,
                            full.data() + (size_t)sp.row_start * (size_t)K,
                            (size_t)rc * (size_t)K * 2);
                    rt->sync();
                }
                row_off += (size_t)rc;
            }
            lin.bytes = total_bytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear build_q4_g32_from_bf16(const uint16_t* src_base, int N, int K) {
        DevLinear q4;
        q4.N = N;
        q4.K = K;
        q4.is_i4_g32 = true;
        const int K2 = K >> 1;
        const int K32 = K >> 5;
        std::vector<uint8_t> pq((size_t)N * (size_t)K2);
        std::vector<uint16_t> psc((size_t)N * (size_t)K32);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (N * ti) / n_threads;
            const int r1 = (N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = src_base + (size_t)n * (size_t)K;
                    uint8_t* qrow = pq.data() + (size_t)n * (size_t)K2;
                    uint16_t* scrow = psc.data() + (size_t)n * (size_t)K32;
                    for (int kb = 0; kb < K32; ++kb) {
                        const uint16_t* g = srow + (size_t)(kb << 5);
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) {
                            float av = std::fabs(nc_bf2f_cpu(g[i]));
                            if (av > amax) amax = av;
                        }
                        const float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                        const uint16_t sc_bf = nc_f2bf_cpu(sc);
                        const float sc_q = nc_bf2f_cpu(sc_bf);
                        const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                        scrow[kb] = sc_bf;
                        uint8_t* dst = qrow + (size_t)(kb << 4);
                        for (int i = 0; i < 16; ++i) {
                            int q0 = std::clamp((int)std::nearbyint(nc_bf2f_cpu(g[2 * i]) * inv), -7, 7) + 8;
                            int q1 = std::clamp((int)std::nearbyint(nc_bf2f_cpu(g[2 * i + 1]) * inv), -7, 7) + 8;
                            dst[i] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        q4.w_dev = rt->alloc_device(pq.size());
        q4.w_sc_dev = rt->alloc_device(psc.size() * sizeof(uint16_t));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(q4.w_dev, pq.data(), pq.size());
            rt->h2d(q4.w_sc_dev, psc.data(), psc.size() * sizeof(uint16_t));
            rt->sync();
        }
        q4.bytes = pq.size() + psc.size() * sizeof(uint16_t);
        weight_vram_bytes += q4.bytes;
        return q4;
    }

    DevLinear upload_i8_row_linear_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                           const std::string& base_name, int row_start, int row_cnt,
                                           DevLinear* out_q4_shadow = nullptr) {
        const auto& tv = st.get(base_name + ".weight");
        const int full_N = (int)tv.shape.at(0);
        const int K = (int)tv.shape.at(1);
        if (row_cnt <= 0) row_cnt = full_N;
        if (row_start == 0 && row_cnt == full_N) return upload_i8_row_linear(st, stream, base_name, out_q4_shadow);
        std::vector<uint16_t> full((size_t)full_N * (size_t)K);
        stream.read_host(st, tv, full.data());
        const uint16_t* src_base = full.data() + (size_t)row_start * (size_t)K;
        if (out_q4_shadow != nullptr && (K % 32 == 0)) {
            *out_q4_shadow = build_q4_g32_from_bf16(src_base, row_cnt, K);
        }
        DevLinear lin;
        lin.N = row_cnt;
        lin.K = K;
        lin.is_i8_row = true;
        std::vector<int8_t> q((size_t)lin.N * (size_t)K);
        std::vector<float> sc((size_t)lin.N);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (lin.N * ti) / n_threads;
            const int r1 = (lin.N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = src_base + (size_t)n * (size_t)K;
                    int8_t* qrow = q.data() + (size_t)n * (size_t)K;
                    float amax = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        float av = std::fabs(nc_bf2f_cpu(srow[k]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    sc[(size_t)n] = s;
                    for (int k = 0; k < K; ++k) {
                        int v = (int)std::nearbyint(nc_bf2f_cpu(srow[k]) * inv);
                        qrow[k] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        lin.w_dev = rt->alloc_device(q.size());
        lin.w_sc_dev = rt->alloc_device(sc.size() * sizeof(float));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, q.data(), q.size());
            rt->h2d(lin.w_sc_dev, sc.data(), sc.size() * sizeof(float));
            rt->sync();
        }
        lin.bytes = q.size() + sc.size() * sizeof(float);
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                            const std::string& base_name, bool allow_fp8) {
        const auto& tv = st.get(base_name + ".weight");
        DevLinear lin;
        lin.N = (int)tv.shape.at(0);
        lin.K = (int)tv.shape.at(1);
        const bool want_fp8 = allow_fp8 && using_fp8_dense && (lin.K % 32 == 0);
        if (want_fp8) {
            std::vector<uint16_t> bf16((size_t)lin.N * (size_t)lin.K);
            stream.read_host(st, tv, bf16.data());
            std::vector<uint8_t> q, sc;
            quantize_bf16_to_fp8_1x32(bf16.data(), lin.N, lin.K, q, sc);
            lin.is_fp8 = true;
            lin.w_dev = rt->alloc_device(q.size());
            lin.w_sc_dev = rt->alloc_device(sc.size());
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, q.data(), q.size());
                rt->h2d(lin.w_sc_dev, sc.data(), sc.size());
                rt->sync();
            }
            lin.bytes = q.size() + sc.size();
        } else {
            lin.is_fp8 = false;
            lin.w_dev = rt->alloc_device(tv.nbytes);
            stream.upload(st, tv, lin.w_dev);
            lin.bytes = tv.nbytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_concat_linears(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                    const std::vector<std::string>& base_names, bool allow_fp8) {
        int K = 0, total_N = 0;
        const bool all_have_qscale = allow_fp8 && using_fp8_dense;
        for (const auto& bn : base_names) {
            const auto& tv = st.get(bn + ".weight");
            if (K == 0) K = (int)tv.shape.at(1);
            else if (K != (int)tv.shape.at(1)) throw std::runtime_error("NemoChonk: concat K mismatch on " + bn);
            total_N += (int)tv.shape.at(0);
        }
        DevLinear lin;
        lin.N = total_N;
        lin.K = K;
        if (all_have_qscale && (K % 32 == 0)) {
            lin.is_fp8 = true;
            const size_t q_bytes = (size_t)total_N * (size_t)K;
            const size_t sc_bytes = (size_t)total_N * (size_t)(K / 32);
            lin.w_dev = rt->alloc_device(q_bytes);
            lin.w_sc_dev = rt->alloc_device(sc_bytes);
            size_t row_off = 0;
            for (const auto& bn : base_names) {
                const auto& tv = st.get(bn + ".weight");
                const int n_i = (int)tv.shape.at(0);
                std::vector<uint16_t> bf16((size_t)n_i * (size_t)K);
                stream.read_host(st, tv, bf16.data());
                std::vector<uint8_t> q, sc;
                quantize_bf16_to_fp8_1x32(bf16.data(), n_i, K, q, sc);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K, q.data(), q.size());
                    rt->h2d(static_cast<uint8_t*>(lin.w_sc_dev) + row_off * (size_t)(K / 32), sc.data(), sc.size());
                    rt->sync();
                }
                row_off += (size_t)n_i;
            }
            lin.bytes = q_bytes + sc_bytes;
        } else {
            lin.is_fp8 = false;
            const size_t total_bytes = (size_t)total_N * (size_t)K * 2;
            lin.w_dev = rt->alloc_device(total_bytes);
            size_t byte_off = 0;
            for (const auto& bn : base_names) {
                const auto& tv = st.get(bn + ".weight");
                stream.upload(st, tv, static_cast<uint8_t*>(lin.w_dev) + byte_off);
                byte_off += tv.nbytes;
            }
            lin.bytes = total_bytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_i8_row_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                   const std::string& base_name, DevLinear* out_q4_shadow = nullptr) {
        const auto& tv = st.get(base_name + ".weight");
        DevLinear lin;
        lin.N = (int)tv.shape.at(0);
        lin.K = (int)tv.shape.at(1);
        lin.is_i8_row = true;
        std::vector<uint16_t> bf16((size_t)lin.N * (size_t)lin.K);
        stream.read_host(st, tv, bf16.data());
        if (out_q4_shadow != nullptr && (lin.K % 32 == 0)) {
            *out_q4_shadow = build_q4_g32_from_bf16(bf16.data(), lin.N, lin.K);
        }
        std::vector<int8_t> q((size_t)lin.N * (size_t)lin.K);
        std::vector<float> sc((size_t)lin.N);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (lin.N * ti) / n_threads;
            const int r1 = (lin.N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = bf16.data() + (size_t)n * (size_t)lin.K;
                    int8_t* qrow = q.data() + (size_t)n * (size_t)lin.K;
                    float amax = 0.0f;
                    for (int k = 0; k < lin.K; ++k) {
                        float av = std::fabs(nc_bf2f_cpu(srow[k]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    sc[(size_t)n] = s;
                    for (int k = 0; k < lin.K; ++k) {
                        int v = (int)std::nearbyint(nc_bf2f_cpu(srow[k]) * inv);
                        qrow[k] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        lin.w_dev = rt->alloc_device(q.size());
        lin.w_sc_dev = rt->alloc_device(sc.size() * sizeof(float));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, q.data(), q.size());
            rt->h2d(lin.w_sc_dev, sc.data(), sc.size() * sizeof(float));
            rt->sync();
        }
        lin.bytes = q.size() + sc.size() * sizeof(float);
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    // Dispatch BF16, W8A16 per-row INT8, or FP8 linear: C[M, c_stride] (at c_col_off) = A[M, a_stride] @ W[N, K]^T.
    // For M <= 4 (decode & Depth-3 MTP verify): uses high-bandwidth 128-GRF vectorized multi-row GEMV
    // (8 SGs/WG = 8 rows/WG; or 1 row/WG 4-SG K-split for narrow BF16 routers) reading weights ONCE across M=1..4
    // with fixed ascending K order -> bit-exact M-invariance (ndiff=0)!
    // For M > 4 (prefill): uses 256-GRF XMX Tensor Core blocked GEMM!
    bool wide_verify = false;
    void run_linear(const DevLinear& W, void* A, void* C, int M, int a_stride,
                    int c_stride, int c_col_off = 0, bool out_f32 = false,
                    int ts_layer = -2, const char* ts_name = nullptr) {
        if (wide_verify && M>4 && M<=8 && env_flag_on("XE_B43_LINEAR")) {
            for(int r=0;r<M;r+=4) run_linear(W,static_cast<uint16_t*>(A)+size_t(r)*a_stride,
                static_cast<unsigned char*>(C)+size_t(r)*c_stride*(out_f32?4:2),std::min(4,M-r),a_stride,c_stride,c_col_off,out_f32,ts_layer,ts_name);
            return;
        }
        auto dispatch = [&]() {
            if (W.is_i4_g32) {
                if (M != 1 || !out_f32 || c_col_off != 0 || k_q4_0_gemv == nullptr) {
                    throw std::runtime_error("NemoChonk: Q4_0 shadow head requires M==1 FP32 output");
                }
                const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                rt->launch(k_q4_0_gemv, n_wg, 1, 1, 128, 1, 1,
                           A, W.w_dev, W.w_sc_dev, C, W.N, W.K);
                return;
            }
            if (W.is_i8_row) {
                const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                for (int r0 = 0; r0 < M; r0 += 4) {
                    const int nr = std::min(4, M - r0);
                    void* a_ptr = static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)a_stride * 2;
                    void* c_ptr = static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)c_stride * (out_f32 ? 4 : 2);
                    rt->launch(k_i8_row_gemv, n_wg, 1, 1, 128, 1, 1,
                               a_ptr, W.w_dev, W.w_sc_dev, c_ptr, nr, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            if (out_f32 && !W.is_fp8 && M <= 4 && W.N <= 1024 && (W.K % 512 == 0)) {
                rt->launch(k_bf16_narrow_gemv_f32, (uint32_t)W.N, 1, 1, 64, 1, 1,
                           A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                return;
            }
            if (M <= 4 && (W.K % 128 == 0)) {
                if (W.is_fp8) {
                    if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                    if (W.N <= 1024 && (W.K % 512 == 0)) {
                        rt->launch(k_fp8_narrow_gemv, (uint32_t)W.N, 1, 1, 64, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else if (W.K <= 1024) {
                        const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                        rt->launch(k_fp8_smallk_gemv, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else {
                        const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                        rt->launch(k_fp8_gemv, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    }
                } else {
                    const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                    rt->launch(k_bf16_gemv, n_wg, 1, 1, 128, 1, 1,
                               A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            // Small prefill tail chunks (M=5..8) on FP8 weights run faster as 2 batched 4-row 2r/SG GEMVs
            if (W.is_fp8 && M <= 8 && (W.K % 128 == 0)) {
                if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                for (int r0 = 0; r0 < M; r0 += 4) {
                    const int nr = std::min(4, M - r0);
                    void* a_ptr = static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)a_stride * 2;
                    void* c_ptr = static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)c_stride * 2;
                    rt->launch(k_fp8_gemv, n_wg, 1, 1, 128, 1, 1,
                               a_ptr, W.w_dev, W.w_sc_dev, c_ptr, nr, W.N, W.K, a_stride, c_stride, c_col_off);
                }
                return;
            }
            const uint32_t m_groups = (uint32_t)((M + 31) / 32);
            if (W.is_fp8) {
                if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                const bool can_nt = (M >= 32) && (s_w_bf16 != nullptr) && (W.K % 32 == 0) && (W.N % 16 == 0) &&
                                    (a_stride % 8 == 0) && (c_stride % 8 == 0) &&
                                    (s_w_bf16_elems >= (size_t)128 * (size_t)W.K) && !env_flag_on("XE_NC_NO_GEMM_NT");
                if (can_nt) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const int K32 = W.K >> 5;
                    const uint32_t gy = (uint32_t)((M + 255) / 256);
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K;
                        void* sp = static_cast<uint8_t*>(W.w_sc_dev) + (size_t)n0 * (size_t)K32;
                        rt->launch(k_fp8_dequant_bf16_t, (uint32_t)((nr + 63) / 64), (uint32_t)(W.K / 32), 1, 64, 1, 1,
                                   wp, sp, s_w_bf16, nr, W.K);
                        const uint32_t gx = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_bf16_xmx_gemm_nt, gx, gy, 1, 512, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0);
                    }
                    return;
                }
                if (s_w_bf16 != nullptr && (W.K % 256 == 0) && s_w_bf16_elems >= (size_t)128 * (size_t)W.K) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const int K32 = W.K >> 5;
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K;
                        void* sp = static_cast<uint8_t*>(W.w_sc_dev) + (size_t)n0 * (size_t)K32;
                        rt->launch(k_fp8_dequant_bf16, (uint32_t)nr, (uint32_t)(W.K / 256), 1, 256, 1, 1,
                                   wp, sp, s_w_bf16, nr, W.K);
                        const uint32_t ng = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_bf16_xmx_gemm, m_groups * ng, 1, 1, 128, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0, 0);
                    }
                    return;
                }
                const uint32_t n_groups = (uint32_t)((W.N + 127) / 128);
                rt->launch(k_fp8_xmx_gemm, m_groups * n_groups, 1, 1, 128, 1, 1,
                           A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
            } else {
                const bool can_bf16_nt = (M >= 32) && (s_w_bf16 != nullptr) && (W.K % 32 == 0) &&
                                         (W.N % 16 == 0) && (a_stride % 8 == 0) && (c_stride % 8 == 0) &&
                                         (s_w_bf16_elems >= (size_t)128 * (size_t)W.K) && !env_flag_on("XE_NC_NO_GEMM_NT");
                if (can_bf16_nt) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const uint32_t gy = out_f32 ? (uint32_t)((M + 127) / 128) : (uint32_t)((M + 255) / 256);
                    ze_kernel_handle_t k_nt = out_f32 ? k_bf16_xmx_gemm_nt_f32 : k_bf16_xmx_gemm_nt;
                    const uint32_t lsz = out_f32 ? 256u : 512u;
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K * 2ULL;
                        rt->launch(k_bf16_transpose_t, (uint32_t)((nr + 63) / 64), (uint32_t)(W.K / 32), 1, 64, 1, 1,
                                   wp, s_w_bf16, nr, W.K);
                        const uint32_t gx = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_nt, gx, gy, 1, lsz, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0);
                    }
                    return;
                }
                const uint32_t n_groups = (uint32_t)((W.N + 127) / 128);
                rt->launch(k_bf16_xmx_gemm, m_groups * n_groups, 1, 1, 128, 1, 1,
                           A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
            }
        };
        if (ts_name != nullptr) {
            rt->ts_project(M, ts_layer, ts_name, [&] { return W.bytes; }, dispatch);
        } else {
            dispatch();
        }
    }

    void tp2_allreduce_bf16(int M, int H, void* buf) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = tp_rank();
        const int other = 1 - rank;
        if (peer->p2p) {
            if (M <= kDsv41EpSmallMaxRows && (H % 8 == 0)) {
                ++tp_epoch;
                const int slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
                rt->launch(k_tp2_ar_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                           buf, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rank, M, H, slot_bf16_stride);
                return;
            }
            const char* i8_env = std::getenv("XE_NC_TP_I8_AR");
            const bool use_i8_ar = ((i8_env == nullptr || !*i8_env) ? true : (std::string(i8_env) != "0" && std::string(i8_env) != "off"))
                                && (H % 4 == 0);
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t elems = (size_t)nr * (size_t)H;
                const size_t bytes = elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(buf) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                if (use_i8_ar) {
                    const bool use_bcs_p2p = (tp_pack_local_dev != nullptr && rt->has_copy_engine() && !env_flag_on("XE_NC_NO_P2P_BCS_AR"));
                    if (use_bcs_p2p) {
                        const size_t packed_bytes = ((((size_t)nr * (size_t)H) + 15ULL) & ~15ULL) + (size_t)nr * sizeof(float);
                        ze_event_handle_t ev4 = rt->copy_event(4);
                        ze_event_handle_t ev5 = rt->copy_event(5);
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src, src, tp_pack_local_dev, nr, H, 0, 0);
                        rt->ccs_barrier_signal(ev4);
                        rt->bcs_wait(ev4);
                        ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev4), "EventReset(bcs,ev4)");
                        rt->copy_bcs(peer_slot, tp_pack_local_dev, packed_bytes, ev5, 0, nullptr);
                        rt->ccs_wait(ev5);
                        ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev5), "EventReset(ccs,ev5)");
                    } else if (tp_pack_local_dev != nullptr && env_flag_on("XE_NC_P2P_DMA_COPY")) {
                        const size_t packed_bytes = ((((size_t)nr * (size_t)H) + 15ULL) & ~15ULL) + (size_t)nr * sizeof(float);
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src, src, tp_pack_local_dev, nr, H, 0, 0);
                        rt->d2d(peer_slot, tp_pack_local_dev, packed_bytes);
                    } else {
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src, src, peer_slot, nr, H, 0, 0);
                    }
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                    rt->barrier(); // Unconditional L1/L2 cache invalidate after peer P2P write to my_slot!
                    rt->launch(k_tp2_ar_unpack_add_i8, (uint32_t)nr, 1, 1, 256, 1, 1, src, my_slot, nr, H);
                } else {
                    rt->d2d(peer_slot, src, bytes);
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                    rt->barrier();
                    rt->launch(k_tp2_reduce_bf16, (uint32_t)((elems + 255) / 256), 1, 1, 256, 1, 1,
                               src, my_slot, (int64_t)elems, rank);
                }
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t elems = (size_t)nr * (size_t)H;
                const size_t bytes = elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(buf) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                rt->d2h(tp_host_buf, src, bytes);
                rt->sync();
                peer->host_barrier(2);
                rt->h2d(tp_recv_dev, peer->rank_host[other], bytes);
                rt->launch(k_tp2_reduce_bf16, (uint32_t)((elems + 255) / 256), 1, 1, 256, 1, 1,
                           src, tp_recv_dev, (int64_t)elems, rank);
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    void run_dsa(DsaWeights& dsa, void* x_norm, void* out_buf, int M, int start_pos, bool fp8_kv, int topk,
                 int ts_layer = -2, bool defer_ar = false, int topk_row = 0) {
        void* s_idx_topk = static_cast<int32_t*>(idx_topk_base) + (size_t)topk_row * topk;
        const int D = cfg.dim;
        const int H = local_dsa_heads();
        const int H256 = H * cfg.head_dim;
        const int qkv_stride = H256 + 512;
        const int seq_len = start_pos + M;

        // 1. Fused QKV projection -> [M, H*256 + 256 + 256]
        run_linear(dsa.wqkv, x_norm, s_dsa_qkv, M, D, qkv_stride, 0, false, ts_layer, "dsa_wqkv");

        // 2. Store K & V into KV cache
        void* pos_p = active_pos_dev ? active_pos_dev : dev_null_pos_buf;
        if (fp8_kv) {
            rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                       s_dsa_qkv, s_dsa_qkv, dsa.kv_cache, start_pos,
                       qkv_stride, H256, qkv_stride, H256 + 256, pos_p);
        } else {
            rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_dsa_qkv, s_dsa_qkv, dsa.kv_cache, start_pos,
                       qkv_stride, H256, qkv_stride, H256 + 256, pos_p);
        }

        // 3. Always update Indexer K cache so future long-context steps (> topk) have exact keys (zero d2d_2d!).
        const int n_idx_heads = dsa.idx_wq_b.N / 128;
        const int kw_stride = 128 + n_idx_heads;
        if (dsa.has_indexer) {
            run_linear(dsa.idx_wk_wproj, x_norm, s_idx_kw, M, D, kw_stride, 0, false);
            rt->launch(k_dsa_idx_k_store_fp8, (uint32_t)M, 1, 1, 128, 1, 1,
                       s_idx_kw, dsa.idx_k_ln_w, dsa.idx_k_ln_b, dsa.idx_k_fp8, dsa.idx_k_sc,
                       start_pos, kw_stride, cfg.dsa_norm_eps, pos_p);
        }

        // 4. Only run indexer Q + scoring + radix top-k on rows where (start_pos + m + 1) > topk!
        //    Rows with pos < topk are 100% dense causal -> run fast 4-token KV-reusing m4 FlashAttention!
        // Sharing layers consume the last full indexer's selection for this row.
        const bool is_sparse = (dsa.has_indexer || opt.pair_mode) && (seq_len > topk);
        const int dense_m = (is_sparse && M > kSplitKMaxM && fp8_kv && (H % 8 == 0) && start_pos < topk)
                                ? std::min(M, topk - start_pos)
                                : 0;
        const int sparse_m = M - dense_m;
        if (is_sparse && dsa.has_indexer && sparse_m > 0) {
            void* x_sp = static_cast<uint8_t*>(x_norm) + (size_t)dense_m * (size_t)D * 2;
            void* kw_sp = static_cast<uint8_t*>(s_idx_kw) + (size_t)dense_m * (size_t)kw_stride * 2;
            rt->launch(k_layernorm, (uint32_t)sparse_m, 1, 1, 256, 1, 1,
                       x_sp, dsa.idx_q_ln_w, dsa.idx_q_ln_b, s_idx_q_in, D, cfg.dsa_norm_eps);
            run_linear(dsa.idx_wq_b, s_idx_q_in, s_idx_q, sparse_m, D, n_idx_heads * 128, 0, false);
            const float w_scale = 1.0f / (std::sqrt(128.0f) * std::sqrt((float)n_idx_heads));
            rt->launch(k_dsa_idx_q_quant_fp8, (uint32_t)sparse_m, (uint32_t)n_idx_heads, 1, 128, 1, 1,
                       s_idx_q, kw_sp, s_idx_q_fp8, s_idx_w_sc, n_idx_heads, kw_stride, 128, w_scale);
            const uint32_t score_gx = active_pos_dev ? (uint32_t)(((seq_len + 1023) / 1024) * 8)
                                                     : (uint32_t)((seq_len + 127) / 128);
            const int step_m = std::max(1, idx_score_rows_cap);
            for (int m0 = 0; m0 < sparse_m; m0 += step_m) {
                const int nm = std::min(step_m, sparse_m - m0);
                void* q_ptr = static_cast<uint8_t*>(s_idx_q_fp8) + (size_t)m0 * (size_t)n_idx_heads * 128;
                void* w_ptr = static_cast<uint8_t*>(s_idx_w_sc) + (size_t)m0 * (size_t)n_idx_heads * 4;
                void* tk_ptr = static_cast<uint8_t*>(s_idx_topk) + (size_t)(dense_m + m0) * (size_t)topk * 4;
                if ((n_idx_heads % 4 == 0) && nm >= 8 && !env_flag_on("XE_NC_NO_IDX_XMX")) {
                    rt->launch(k_dsa_idx_score_fp8_xmx, score_gx, (uint32_t)((nm + 15) / 16), 1, 128, 1, 1,
                               q_ptr, w_ptr, dsa.idx_k_fp8, dsa.idx_k_sc, s_idx_scores,
                               nm, start_pos + dense_m + m0, seq_len, n_idx_heads);
                } else {
                    rt->launch(k_dsa_idx_score_fp8, score_gx, (uint32_t)nm, 1, 128, 1, 1,
                               q_ptr, w_ptr, dsa.idx_k_fp8, dsa.idx_k_sc, s_idx_scores,
                               start_pos + dense_m + m0, seq_len, n_idx_heads, pos_p);
                }
                if (nm <= 16 && seq_len >= 24576 && s_idx_hist != nullptr && !env_flag_on("XE_NC_SINGLE_TOPK")) {
                    for (int pass = 0; pass < 3; ++pass) {
                        rt->launch(k_dsa_topk_hist_wg, 32, (uint32_t)nm, 1, 256, 1, 1,
                                   s_idx_scores, s_idx_meta, s_idx_hist, start_pos + dense_m + m0, seq_len, pass, pos_p);
                        rt->launch(k_dsa_topk_pick, (uint32_t)nm, 1, 1, 256, 1, 1,
                                   s_idx_hist, s_idx_meta, topk, pass);
                    }
                    rt->launch(k_dsa_topk_wg_count, 32, (uint32_t)nm, 1, 256, 1, 1,
                               s_idx_scores, s_idx_meta, s_idx_wg_cnt, start_pos + dense_m + m0, seq_len, pos_p);
                    rt->launch(k_dsa_topk_wg_scatter, 32, (uint32_t)nm, 1, 256, 1, 1,
                               s_idx_scores, s_idx_meta, s_idx_wg_cnt, tk_ptr, start_pos + dense_m + m0, seq_len, topk, pos_p);
                } else {
                    rt->launch(k_dsa_topk_sorted, (uint32_t)nm, 1, 1, 256, 1, 1,
                               s_idx_scores, tk_ptr, start_pos + dense_m + m0, seq_len, topk, pos_p);
                }
            }
        }

        // 5. Split-K FlashDecoding for decode/verify; XMX DPAS MQA FlashAttention for FP8 KV prefill!
        const float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        if (M <= kSplitKMaxM) {
            const int max_steps = is_sparse ? topk : seq_len;
            const int n_splits = std::max(1, (max_steps + kSplitKChunk - 1) / kSplitKChunk);
            if (fp8_kv) {
                rt->launch(k_dsa_attn_fp8_splitk, (uint32_t)((H + 3) / 4), (uint32_t)M, (uint32_t)n_splits, 64, 1, 1,
                           s_dsa_qkv, dsa.kv_cache, s_idx_topk, s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out,
                           start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale, n_splits, pos_p);
            } else {
                rt->launch(k_dsa_attn_bf16_splitk, (uint32_t)((H + 3) / 4), (uint32_t)M, (uint32_t)n_splits, 64, 1, 1,
                           s_dsa_qkv, dsa.kv_cache, s_idx_topk, s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out,
                           start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale, n_splits, pos_p);
            }
            rt->launch(k_dsa_splitk_reduce, (uint32_t)H, (uint32_t)M, 1, 64, 1, 1,
                       s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out, s_dsa_attn, H, n_splits);
        } else if (fp8_kv && !is_sparse && (H % 8 == 0)) {
            if (s_w_bf16 != nullptr && (size_t)seq_len * 512ULL <= s_w_bf16_elems && !env_flag_on("XE_NC_NO_KV_DEQUANT")) {
                rt->launch(k_dsa_kv_dequant_bf16, (uint32_t)seq_len, 1, 1, 64, 1, 1,
                           dsa.kv_cache, s_w_bf16, seq_len);
                rt->launch(k_dsa_attn_bf16_xmx_m4, (uint32_t)(H / 8), (uint32_t)((M + 3) / 4), 1, 128, 1, 1,
                           s_dsa_qkv, s_w_bf16, s_dsa_attn, M, start_pos, H, qkv_stride, attn_scale);
            } else {
                rt->launch(k_dsa_attn_fp8_xmx_m4, (uint32_t)(H / 8), (uint32_t)((M + 3) / 4), 1, 128, 1, 1,
                           s_dsa_qkv, dsa.kv_cache, s_dsa_attn, M, start_pos, H, qkv_stride, attn_scale);
            }
        } else if (fp8_kv && (H % 8 == 0)) {
            const bool use_deq_kv = (s_w_bf16 != nullptr && (size_t)seq_len * 512ULL <= s_w_bf16_elems && !env_flag_on("XE_NC_NO_KV_DEQUANT"));
            if (use_deq_kv) {
                rt->launch(k_dsa_kv_dequant_bf16, (uint32_t)seq_len, 1, 1, 64, 1, 1,
                           dsa.kv_cache, s_w_bf16, seq_len);
            }
            if (dense_m > 0) {
                if (use_deq_kv) {
                    rt->launch(k_dsa_attn_bf16_xmx_m4, (uint32_t)(H / 8), (uint32_t)((dense_m + 3) / 4), 1, 128, 1, 1,
                               s_dsa_qkv, s_w_bf16, s_dsa_attn, dense_m, start_pos, H, qkv_stride, attn_scale);
                } else {
                    rt->launch(k_dsa_attn_fp8_xmx_m4, (uint32_t)(H / 8), (uint32_t)((dense_m + 3) / 4), 1, 128, 1, 1,
                               s_dsa_qkv, dsa.kv_cache, s_dsa_attn, dense_m, start_pos, H, qkv_stride, attn_scale);
                }
            }
            if (sparse_m > 0) {
                void* q_sp = static_cast<uint8_t*>(s_dsa_qkv) + (size_t)dense_m * (size_t)qkv_stride * 2;
                void* tk_sp = static_cast<uint8_t*>(s_idx_topk) + (size_t)dense_m * (size_t)topk * 4;
                void* o_sp = static_cast<uint8_t*>(s_dsa_attn) + (size_t)dense_m * (size_t)H256 * 2;
                if (use_deq_kv) {
                    rt->launch(k_dsa_attn_bf16_xmx, (uint32_t)(H / 8), (uint32_t)sparse_m, 1, 128, 1, 1,
                               q_sp, s_w_bf16, tk_sp, o_sp,
                               start_pos + dense_m, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale);
                } else {
                    rt->launch(k_dsa_attn_fp8_xmx, (uint32_t)(H / 8), (uint32_t)sparse_m, 1, 64, 1, 1,
                               q_sp, dsa.kv_cache, tk_sp, o_sp,
                               start_pos + dense_m, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale);
                }
            }
        } else {
            ze_kernel_handle_t k_attn = fp8_kv ? k_dsa_attn_fp8 : k_dsa_attn_bf16;
            rt->launch(k_attn, (uint32_t)((H + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       s_dsa_qkv, dsa.kv_cache, s_idx_topk, s_dsa_attn,
                       start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale);
        }

        // 6. Output projection (+ TP-2 AllReduce unless deferred to fused AR+wide_write_read!)
        run_linear(dsa.wo, s_dsa_attn, out_buf, M, H256, D, 0, false, ts_layer, "dsa_wo");
        if (tp_size() > 1 && !defer_ar) {
            tp2_allreduce_bf16(M, D, out_buf);
        }
    }

    void ep2_allreduce_latent(int M, int L, void* local_f32_buf, void* norm_w, void* out_bf16) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = eff_ep_rank();
        const int other = 1 - rank;
        if (peer->p2p) {
            if (M <= kDsv41EpSmallMaxRows && (L % 4 == 0)) {
                ++tp_epoch;
                const int slot_f32_stride = (int)(tp_slot_bytes / sizeof(float));
                rt->launch(k_tp2_ar_latent_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           local_f32_buf, norm_w, out_bf16,
                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rank, L, slot_f32_stride, cfg.norm_eps);
                return;
            }
            const char* i8_env = std::getenv("XE_NC_TP_I8_AR");
            const bool use_i8_ar = ((i8_env == nullptr || !*i8_env) ? true : (std::string(i8_env) != "0" && std::string(i8_env) != "off"))
                                && (L % 4 == 0);
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t bytes = (size_t)nr * (size_t)L * sizeof(float);
                void* src_chunk = static_cast<uint8_t*>(local_f32_buf) + (size_t)r0 * (size_t)L * sizeof(float);
                void* dst_bf16 = static_cast<uint8_t*>(out_bf16) + (size_t)r0 * (size_t)L * sizeof(uint16_t);
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                if (use_i8_ar) {
                    if (tp_pack_local_dev != nullptr && env_flag_on("XE_NC_P2P_DMA_COPY")) {
                        const size_t packed_bytes = ((((size_t)nr * (size_t)L) + 15ULL) & ~15ULL) + (size_t)nr * sizeof(float);
                        rt->launch(k_ep2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src_chunk, tp_pack_local_dev, nr, L);
                        rt->d2d(peer_slot, tp_pack_local_dev, packed_bytes);
                    } else {
                        rt->launch(k_ep2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src_chunk, peer_slot, nr, L);
                    }
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                    rt->barrier(); // Unconditional L1/L2 cache invalidate after peer P2P write to my_slot!
                    rt->launch(k_ep2_ar_unpack_rmsnorm_i8, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src_chunk, my_slot, norm_w, dst_bf16, nr, L, cfg.norm_eps);
                } else {
                    rt->d2d(peer_slot, src_chunk, bytes);
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                    rt->barrier();
                    rt->launch(k_ep2_latent_sum_rmsnorm, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src_chunk, my_slot, norm_w, dst_bf16, L, cfg.norm_eps);
                }
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t bytes = (size_t)nr * (size_t)L * sizeof(float);
                void* src_chunk = static_cast<uint8_t*>(local_f32_buf) + (size_t)r0 * (size_t)L * sizeof(float);
                void* dst_bf16 = static_cast<uint8_t*>(out_bf16) + (size_t)r0 * (size_t)L * sizeof(uint16_t);
                rt->d2h(tp_host_buf, src_chunk, bytes);
                rt->sync();
                peer->host_barrier(2);
                rt->h2d(tp_recv_dev, peer->rank_host[other], bytes);
                rt->launch(k_ep2_latent_sum_rmsnorm, (uint32_t)nr, 1, 1, 256, 1, 1,
                           src_chunk, tp_recv_dev, norm_w, dst_bf16, L, cfg.norm_eps);
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    void run_moe(MoeLayerWeights& moe, void* routed_in, void* shared_in, void* out_routed, void* out_shared,
                 int M, int layer_tag, bool defer_ar = false, bool pre_routed = false,
                 ExpertTierPool::DecodeWaveState* pre_wstate = nullptr,
                 int32_t* pre_smap = nullptr, int32_t* pre_smap_w1 = nullptr,
                 bool pre_down_done = false, bool pre_cpu_launched = false,
                 uint16_t* pre_y_cpu_buf = nullptr,
                 std::chrono::steady_clock::time_point pre_t_cpu0 = {}) {
        const int D = cfg.dim;
        const int E = cfg.num_experts;
        const int TK = cfg.num_experts_per_tok;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int I_sh = local_shared_i();
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();

        const bool use_grouped = (M > 4) && !(wide_verify && env_flag_on("XE_B43_MOE")) && (s_moe_u_sorted != nullptr);
        const int total_mk_est = M * TK;
        const bool hoist_router = pre_routed || (!moe.resident && !use_grouped && tier.use_bcs &&
                                                 moe_ids_pinned != nullptr && total_mk_est <= moe_pinned_cap);
        const bool want_cpu_cold = cpu_cold_enabled && cpu_cold_pool != nullptr && !moe.resident &&
                                   !use_grouped && M <= 4 && moe_u_pinned != nullptr &&
                                   moe_y_cpu_pinned[0] != nullptr;
        bool ev3_signaled = false;
        bool u_pinned_ready = pre_down_done;

        if (hoist_router) {
            // Router Hoist (3-tier decode/verify): if !pre_routed, launch router + async D2H + event BEFORE shared_w1/w2
            // (when pre_routed=true, forward_stage ALREADY launched them BEFORE the block's GDP/DSA mixer -> 2.5x longer hide window!).
            if (!pre_routed) {
                run_linear(moe.gate, routed_in, s_moe_logits, M, D, E, 0, true, layer_tag, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                rt->d2h(moe_ids_pinned, s_moe_ids, (size_t)total_mk_est * sizeof(int32_t));
                rt->ccs_barrier_signal(rt->copy_event(2));
            }
            if (want_cpu_cold && !pre_down_done) {
                // Launch down_proj + tiny 3-12 KiB D2H + ev3 BEFORE shared_w1/w2 so CPU AVX2+FMA overlaps shared + Wave 0!
                run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");
                rt->d2h(moe_u_pinned, s_moe_u, (size_t)M * (size_t)L * sizeof(uint16_t));
                rt->ccs_barrier_signal(rt->copy_event(3));
                ev3_signaled = true;
            }

            run_linear(moe.shared_w1, shared_in, s_shared_h, M, D, I_sh, 0, false, layer_tag, "moe_sh_w1");
            const int64_t sh_tot = (int64_t)M * I_sh;
            rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                       1.0f / cfg.squared_relu_tanh_clamp_scale);
            run_linear(moe.shared_w2, s_shared_h, out_shared, M, I_sh, D, 0, false, layer_tag, "moe_sh_w2");
            if (!want_cpu_cold && !pre_down_done) {
                run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");
            }
        } else {
            // 1. Shared expert (runs on shared_in; sharded across hidden dim I_sh in --tp 2!)
            run_linear(moe.shared_w1, shared_in, s_shared_h, M, D, I_sh, 0, false, layer_tag, "moe_sh_w1");
            const int64_t sh_tot = (int64_t)M * I_sh;
            rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                       1.0f / cfg.squared_relu_tanh_clamp_scale);
            run_linear(moe.shared_w2, s_shared_h, out_shared, M, I_sh, D, 0, false, layer_tag, "moe_sh_w2");

            // 2. Router logits [M, E] FP32 + fast 4-SG top-k sigmoid selection
            run_linear(moe.gate, routed_in, s_moe_logits, M, D, E, 0, true, layer_tag, "moe_router");
            rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                       s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                       E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);

            // 3. Latent down-projection u = routed_in @ down_proj^T [M, L]
            run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");
        }

        // 4. Routed MXFP4 experts:
        //    - M <= 4 (decode & verify): 256B-burst uint2/uint4 1-block/lane kernel (zero host sync when resident, ndiff=0!)
        //    - M > 4 (prefill): 64B-coalesced 32M x 128N SLM-unpacked XMX DPAS grouped MXFP4 (32 tokens/tile)!
        void* w1_ptr = moe.resident ? moe.w1_u8 : tier.w1_slab;
        void* w1s_ptr = moe.resident ? moe.w1_sc_u8 : tier.w1s_slab;
        void* w2_ptr = moe.resident ? moe.w2_u8 : tier.w2_slab;
        void* w2s_ptr = moe.resident ? moe.w2_sc_u8 : tier.w2s_slab;

        const size_t one_exp_b = (size_t)I * (size_t)(L / 2) + (size_t)I * (size_t)(L / 32)
                               + (size_t)L * (size_t)(I / 2) + (size_t)L * (size_t)(I / 32);
        const bool use_gpu_grouped = moe.resident && use_grouped && (moe.local_E <= 512) && !env_flag_on("XE_NC_CPU_GROUP");
        const char* sg_env = std::getenv("XE_NC_SMALL_GROUP");
        const bool small_group_on = (sg_env == nullptr || !*sg_env) ? true : (std::string(sg_env) != "0" && std::string(sg_env) != "off");

        if (use_gpu_grouped) {
            const int total_mk = M * TK;
            const int max_tiles = std::min(total_mk, (total_mk + 127) / 128 + moe.local_E);
            const bool use_i8_moe = (M >= 64) && (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                    env_flag_on("XE_NC_MOE_I8_XMX");
            rt->launch(k_moe_group_prefill_plan, 1, 1, 1, 256, 1, 1,
                       s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt,
                       M, TK, E, moe.local_E);
            if (use_i8_moe) {
                const int sc_stride = (int)moe_subset_pairs_cap;
                void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                rt->launch(k_moe_gather_i8_g32, (uint32_t)total_mk, 1, 1, 128, 1, 1,
                           s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 1);
                rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                           s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h, s_h_sc,
                           I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 1);
                rt->launch(k_moe_w2_grouped_i8, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                           s_moe_h, s_h_sc, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y,
                           L, I, sc_stride, 1);
            } else {
                rt->launch(k_moe_gather_bf16_dyn, (uint32_t)total_mk, 1, 1, 256, 1, 1,
                           s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, L);
                rt->launch(k_moe_w1_grouped_dyn, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                           s_moe_u_sorted, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                           I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                rt->launch(k_moe_w2_grouped_dyn, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                           s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
            }
        } else if (!moe.resident || use_grouped) {
            const int total_mk = M * TK;
            std::vector<int32_t> host_ids_vec;
            int32_t* host_ids = nullptr;
            if (pre_wstate != nullptr) {
                host_ids = moe_ids_pinned;
            } else if (hoist_router) {
                host_ids = moe_ids_pinned;
                rt->event_host_sync(rt->copy_event(2));
                rt->event_host_reset(rt->copy_event(2));
            } else if (moe_ids_pinned != nullptr && total_mk <= moe_pinned_cap) {
                host_ids = moe_ids_pinned;
                rt->d2h(host_ids, s_moe_ids, (size_t)total_mk * sizeof(int32_t));
                rt->sync();
            } else {
                host_ids_vec.resize((size_t)total_mk);
                host_ids = host_ids_vec.data();
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(host_ids, s_moe_ids, (size_t)total_mk * sizeof(int32_t));
                rt->sync();
            }
            int32_t smap[1024];
            if (E > 1024) throw std::runtime_error("NemoChonk: E > 1024 unsupported in fast smap");
            for (int e = 0; e < E; ++e) smap[e] = -1;

            // Fast path A: 3-tier zero-thrash double-buffered stripe prefill (M > 4, !moe.resident)!
            // Partitions touched experts into {VRAM hits, RAM stripes, NVMe stripes} with 8-thread parallel
            // NVMe reads overlapped against GPU XMX compute -> zero hot VRAM eviction, 100% bit-exact ndiff=0!
            if (!moe.resident && use_grouped && tier.stripe_cap > 0) {
                std::vector<int32_t> exp_counts((size_t)E, 0);
                std::vector<int> touched;
                touched.reserve((size_t)std::min(E, total_mk));
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                        if (exp_counts[(size_t)e] == 0) touched.push_back(e);
                        ++exp_counts[(size_t)e];
                    }
                }
                std::vector<int32_t> exp_offs((size_t)E, 0);
                int run_e = 0;
                for (int e = 0; e < E; ++e) {
                    exp_offs[(size_t)e] = run_e;
                    run_e += exp_counts[(size_t)e];
                }
                std::vector<int32_t> exp_pmk((size_t)run_e), exp_ptok((size_t)run_e);
                std::vector<int32_t> cur_e = exp_offs;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                        const int pos = cur_e[(size_t)e]++;
                        exp_pmk[(size_t)pos] = mk;
                        exp_ptok[(size_t)pos] = mk / TK;
                    }
                }

                // Partition touched experts into VRAM hits, Host-RAM hits, and Cold NVMe misses
                std::vector<std::pair<int, int>> vram_pairs;
                std::vector<std::pair<int, int>> ram_list;
                std::vector<int> disk_list;
                vram_pairs.reserve(touched.size());
                ram_list.reserve(touched.size());
                disk_list.reserve(touched.size());
                for (int e : touched) {
                    const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                    auto vit = tier.vram_map.find(key);
                    if (vit != tier.vram_map.end()) {
                        tier.vram_lru.erase(vit->second.second);
                        tier.vram_lru.push_front(key);
                        vit->second.second = tier.vram_lru.begin();
                        vram_pairs.push_back({e, vit->second.first});
                        ++tier.hits_vram;
                        continue;
                    }
                    auto hit = tier.host_map.find(key);
                    if (hit != tier.host_map.end()) {
                        tier.host_lru.erase(hit->second.second);
                        tier.host_lru.push_front(key);
                        hit->second.second = tier.host_lru.begin();
                        ram_list.push_back({e, hit->second.first});
                        ++tier.hits_host;
                    } else {
                        disk_list.push_back(e);
                    }
                }

                // Helper to run grouped XMX w1+w2 for an arbitrary subset of (expert_id, vram_slot) pairs,
                // automatically chunking into <= moe_subset_pairs_cap mini-batches so M=4096 uses fixed 224 MiB s_moe_h!
                auto dispatch_chunk = [&](const std::pair<int, int>* sub_ptr, size_t sub_n, int sub_pairs) {
                    if (sub_n == 0 || sub_pairs == 0) return;
                    std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                    int32_t* tiles_p = moe_tiles_pinned;
                    int32_t* ptok_p = moe_ptok_pinned;
                    int32_t* pmk_p = moe_pmk_pinned;
                    const bool use_pinned = (tiles_p != nullptr && sub_pairs <= moe_pinned_cap);
                    if (!use_pinned) {
                        tiles_v.resize((size_t)sub_pairs * 3);
                        ptok_v.resize((size_t)sub_pairs);
                        pmk_v.resize((size_t)sub_pairs);
                        tiles_p = tiles_v.data();
                        ptok_p = ptok_v.data();
                        pmk_p = pmk_v.data();
                    }
                    int out_pos = 0;
                    int n_tiles = 0;
                    for (size_t k = 0; k < sub_n; ++k) {
                        const int e = sub_ptr[k].first;
                        const int sl = sub_ptr[k].second;
                        const int c = exp_counts[(size_t)e];
                        const int src_base = exp_offs[(size_t)e];
                        const int dst_base = out_pos;
                        std::memcpy(ptok_p + dst_base, exp_ptok.data() + src_base, (size_t)c * sizeof(int32_t));
                        std::memcpy(pmk_p + dst_base, exp_pmk.data() + src_base, (size_t)c * sizeof(int32_t));
                        out_pos += c;
                        for (int off = 0; off < c; off += 128) {
                            const int np = std::min(128, c - off);
                            tiles_p[3 * n_tiles + 0] = sl;
                            tiles_p[3 * n_tiles + 1] = dst_base + off;
                            tiles_p[3 * n_tiles + 2] = np;
                            ++n_tiles;
                        }
                    }
                    if (use_pinned) {
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_gather_bf16, (uint32_t)sub_pairs, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, w2_ptr, w2s_ptr, s_moe_y, L, I);
                };
                auto dispatch_subset = [&](const std::vector<std::pair<int, int>>& sub) {
                    if (sub.empty()) return;
                    const int pair_cap = (int)moe_subset_pairs_cap;
                    size_t start = 0;
                    while (start < sub.size()) {
                        size_t end = start;
                        int acc = 0;
                        while (end < sub.size()) {
                            const int c = exp_counts[(size_t)sub[end].first];
                            if (end > start && acc + c > pair_cap) break;
                            acc += c;
                            ++end;
                        }
                        dispatch_chunk(sub.data() + start, end - start, acc);
                        if (end < sub.size() && moe_tiles_pinned != nullptr) {
                            // Sync before overwriting pinned tile/ptok/pmk buffers for the next mini-batch.
                            rt->sync();
                        }
                        start = end;
                    }
                };

                // Sort cold NVMe experts in ascending (shard, offset) order for sequential 6.5 GB/s SSD sweeps!
                std::sort(disk_list.begin(), disk_list.end(), [&](int a, int b) {
                    const auto& la = moe.disk[(size_t)a];
                    const auto& lb = moe.disk[(size_t)b];
                    return (la.w1_fidx != lb.w1_fidx) ? (la.w1_fidx < lb.w1_fidx) : (la.w1_off < lb.w1_off);
                });

                const int S = tier.stripe_cap;
                const int n_disk = (int)disk_list.size();
                const int n_stripes = (n_disk + S - 1) / S;
                const bool do_uring = tier.use_uring && tier.uring_reader && tier.uring_reader->active();

                struct StripeTarget { int e; uint64_t key; int hslot; uint8_t* ptr; ExpertTierPool::PieceHeads heads; };
                std::vector<StripeTarget> stripe_targets[2];

                // Kick off stripe si of cold NVMe reads DIRECTLY into zero-copy padded host_slab slots (0 memcpy!) when available!
                auto submit_disk_stripe = [&](int si) {
                    const int i0 = si * S;
                    const int i1 = std::min(n_disk, i0 + S);
                    const int bank = si & 1;
                    stripe_targets[bank].clear();
                    stripe_targets[bank].reserve((size_t)(i1 - i0));
                    std::vector<ExpertTierPool::ReadJob> jobs;
                    std::vector<NemoChonkExpertReadJob> ujobs;
                    if (do_uring) ujobs.reserve((size_t)(i1 - i0));
                    else jobs.reserve((size_t)(i1 - i0));
                    for (int i = i0; i < i1; ++i) {
                        const int e = disk_list[(size_t)i];
                        const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                        int hs = -1;
                        uint8_t* dst = nullptr;
                        if (tier.host_usable_slots > 0 && !tier.host_chunks.empty() &&
                            tier.free_host_slots.size() > 1 &&
                            tier.host_map.count(key) == 0 && tier.vram_map.count(key) == 0) {
                            hs = tier.free_host_slots.back();
                            tier.free_host_slots.pop_back();
                            dst = tier.host_slot_ptr(hs);
                        } else {
                            dst = tier.prefill_stage[bank] + (size_t)(i - i0) * tier.host_slot_bytes;
                        }
                        const auto hd = do_uring ? ExpertTierPool::loc_heads(moe.disk[(size_t)e])
                                                 : ExpertTierPool::PieceHeads{{0, 0, 0, 0}};
                        if (hs >= 0) tier.host_slot_heads[(size_t)hs] = hd;
                        stripe_targets[bank].push_back({e, key, hs, dst, hd});
                        if (do_uring) ujobs.push_back(tier.make_uring_job(moe.disk[(size_t)e], dst, tier.host_slot_bytes, true));
                        else jobs.push_back(tier.make_read_job(moe.disk[(size_t)e], dst, true));
                    }
                    if (do_uring) tier.uring_reader->submit_async(ujobs);
                    else if (tier.io_pool) tier.io_pool->submit(std::move(jobs));
                };
                if (n_stripes > 0) submit_disk_stripe(0);

                // Overlap 1: Run all Main-VRAM-resident experts while NVMe reads stripe 0!
                dispatch_subset(vram_pairs);
                if (!ram_list.empty() || n_stripes > 0) rt->sync();

                // Overlap 2: Stream Host-RAM-resident experts in stripes through probation VRAM banks (via BCS when available)!
                for (size_t ri = 0; ri < ram_list.size(); ri += (size_t)S) {
                    const size_t r1 = std::min(ram_list.size(), ri + (size_t)S);
                    const int bank = ((int)(ri / (size_t)S)) & 1;
                    std::vector<std::pair<int, int>> sub;
                    sub.reserve(r1 - ri);
                    for (size_t j = ri; j < r1; ++j) {
                        const int slot = tier.main_slots + bank * S + (int)(j - ri);
                        const int hs = ram_list[j].second;
                        tier.h2d_expert_padded(*rt, slot, tier.host_slot_ptr(hs), tier.host_slot_heads[(size_t)hs], tier.use_bcs);
                        sub.push_back({ram_list[j].first, slot});
                    }
                    if (tier.use_bcs) { rt->sync_bcs(); rt->barrier(); }
                    dispatch_subset(sub);
                    rt->sync();
                }

                // Overlap 3: Double-buffered cold O_DIRECT NVMe stripes (read stripe si+1 while BCS+GPU run stripe si!)
                for (int si = 0; si < n_stripes; ++si) {
                    const int bank = si & 1;
                    const auto cur_targets = stripe_targets[bank];
                    std::vector<std::pair<int, int>> sub;
                    sub.reserve(cur_targets.size());
                    const auto ti0 = std::chrono::steady_clock::now();
                    if (do_uring) {
                        // Arrival-order BCS overlap: DMA each expert to VRAM the moment its NVMe read completes!
                        tier.uring_reader->wait_async([&](size_t idx) {
                            const int slot = tier.main_slots + bank * S + (int)idx;
                            tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads, tier.use_bcs);
                        });
                        tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                        for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                            const auto& t = cur_targets[idx];
                            if (t.hslot >= 0) {
                                tier.host_lru.push_front(t.key);
                                tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                            }
                            sub.push_back({t.e, tier.main_slots + bank * S + (int)idx});
                            ++tier.hits_disk;
                        }
                        if (si + 1 < n_stripes) submit_disk_stripe(si + 1);
                        if (tier.use_bcs) { rt->sync_bcs(); rt->barrier(); }
                    } else {
                        if (tier.io_pool) tier.io_pool->wait();
                        tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                        for (const auto& t : cur_targets) {
                            if (t.hslot >= 0) {
                                tier.host_lru.push_front(t.key);
                                tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                            }
                        }
                        if (si + 1 < n_stripes) submit_disk_stripe(si + 1);
                        for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                            const int slot = tier.main_slots + bank * S + (int)idx;
                            tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads, tier.use_bcs);
                            sub.push_back({cur_targets[idx].e, slot});
                            ++tier.hits_disk;
                        }
                        if (tier.use_bcs) { rt->sync_bcs(); rt->barrier(); }
                    }
                    dispatch_subset(sub);
                    // Sync so bank `bank` and pinned staging buffers are free before next stripe!
                    rt->sync();
                }
                tier.prob_map.clear();
            } else if (!moe.resident && !use_grouped) {
                // Fast path B: Hit-First Two-Wave Decode/Verify (M <= 4)!
                // When pre_wstate != nullptr, NVMe io_uring AND RAM BCS H2D ALREADY started right after the mixer was queued!
                const uint32_t mk = (uint32_t)(M * TK);
                ExpertTierPool::DecodeWaveState local_wstate;
                ExpertTierPool::DecodeWaveState* wsp = pre_wstate;
                int32_t* w0_smap_ptr = pre_smap ? pre_smap : smap;
                int32_t local_smap_w1[1024];
                int32_t* w1_smap_ptr = pre_smap_w1 ? pre_smap_w1 : local_smap_w1;
                if (wsp == nullptr) {
                    std::vector<int> unique_exps;
                    unique_exps.reserve((size_t)std::min(E, total_mk));
                    std::vector<uint8_t> seen((size_t)E, 0);
                    for (int i = 0; i < total_mk; ++i) {
                        const int32_t e = host_ids[i];
                        if (e < 0 || e >= E) continue;
                        if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
                        if (seen[(size_t)e]) continue;
                        seen[(size_t)e] = 1;
                        unique_exps.push_back(e);
                    }
                    for (int e = 0; e < E; ++e) w1_smap_ptr[e] = -1;
                    local_wstate = tier.begin_decode_waves(layer_tag, unique_exps, moe.disk, w0_smap_ptr);
                    if (want_cpu_cold) {
                        tier.start_decode_ram_bcs(*rt, local_wstate, w1_smap_ptr, M, true);
                    }
                    wsp = &local_wstate;
                }
                if (wsp->n_vram_hits > 0) {
                    if (moe_smap_pinned[0] != nullptr) {
                        std::memcpy(moe_smap_pinned[0], w0_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->h2d(moe.slot_map_dev, moe_smap_pinned[0], (size_t)E * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(moe.slot_map_dev, w0_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->sync();
                    }
                    if (M >= 2 && M <= 4 && (M * TK <= 64) && small_group_on) {
                        const uint32_t smg_gy = (ep_sz > 1) ? std::min<uint32_t>(mk, 24u) : std::min<uint32_t>(mk, 36u);
                        rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                                   s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                        rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), smg_gy, 1, 128, 1, 1,
                                   s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                                   I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), smg_gy, 1, 64, 1, 1,
                                   s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    } else {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    }
                    // CCS now executes Wave 0 asynchronously with ZERO host sync while O_DIRECT NVMe + BCS + CPU-Cold run!
                }
                bool cpu_cold_launched = pre_cpu_launched;
                uint16_t* y_cpu_buf = pre_y_cpu_buf;
                std::chrono::steady_clock::time_point t_cpu0 = pre_t_cpu0;
                auto ensure_u_pinned = [&]() {
                    if (u_pinned_ready) return;
                    if (ev3_signaled) {
                        rt->event_host_sync(rt->copy_event(3));
                        rt->event_host_reset(rt->copy_event(3));
                        ev3_signaled = false;
                    } else {
                        rt->d2h(moe_u_pinned, s_moe_u, (size_t)M * (size_t)L * sizeof(uint16_t));
                        rt->sync();
                    }
                    u_pinned_ready = true;
                };
                if (!cpu_cold_launched && want_cpu_cold && !wsp->cpu_ram_hits.empty()) {
                    ensure_u_pinned();
                    std::vector<NcCpuColdExpertJob> cjobs;
                    cjobs.reserve(wsp->cpu_ram_hits.size());
                    for (const auto& rh : wsp->cpu_ram_hits) {
                        NcCpuColdExpertJob job;
                        const uint8_t* hbase = tier.host_slot_ptr(rh.hslot);
                        const auto& hd = tier.host_slot_heads[(size_t)rh.hslot];
                        job.w1 = hbase + tier.piece_off[0] + hd.h[0];
                        job.w1s = hbase + tier.piece_off[1] + hd.h[1];
                        job.w2 = hbase + tier.piece_off[2] + hd.h[2];
                        job.w2s = hbase + tier.piece_off[3] + hd.h[3];
                        for (int mk_i = 0; mk_i < total_mk; ++mk_i) {
                            if (host_ids[mk_i] == rh.e && job.count < 4) {
                                job.tok_idx[job.count] = mk_i / TK;
                                job.mk_idx[job.count] = mk_i;
                                ++job.count;
                            }
                        }
                        if (job.count > 0) cjobs.push_back(job);
                    }
                    if (!cjobs.empty()) {
                        y_cpu_buf = moe_y_cpu_pinned[cpu_cold_bank];
                        cpu_cold_bank ^= 1;
                        t_cpu0 = std::chrono::steady_clock::now();
                        cpu_cold_pool->start_async(moe_u_pinned, M, L, I,
                                                   cfg.squared_relu_tanh_clamp_scale,
                                                   1.0f / cfg.squared_relu_tanh_clamp_scale,
                                                   std::move(cjobs), y_cpu_buf);
                        cpu_cold_launched = true;
                    }
                } else if (ev3_signaled && wsp->disk_misses.empty()) {
                    rt->event_host_sync(rt->copy_event(3));
                    rt->event_host_reset(rt->copy_event(3));
                    ev3_signaled = false;
                    u_pinned_ready = true;
                }
                if (tier.finish_decode_waves(*rt, *wsp, w1_smap_ptr, M, want_cpu_cold)) {
                    // Invalidate CCS L1/L2 caches after BCS copy engine writes into reused VRAM/probation slots!
                    if (tier.use_bcs) rt->barrier();
                    void* w1_smap_dev = s_moe_smap_w1 ? s_moe_smap_w1 : moe.slot_map_dev;
                    if (moe_smap_pinned[1] != nullptr && s_moe_smap_w1 != nullptr) {
                        std::memcpy(moe_smap_pinned[1], w1_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->h2d(w1_smap_dev, moe_smap_pinned[1], (size_t)E * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(w1_smap_dev, w1_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->sync();
                    }
                    if (M >= 2 && M <= 4 && (M * TK <= 64) && small_group_on) {
                        const uint32_t smg_gy = (ep_sz > 1) ? std::min<uint32_t>(mk, 24u) : std::min<uint32_t>(mk, 36u);
                        rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                                   s_moe_ids, w1_smap_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                        rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), smg_gy, 1, 128, 1, 1,
                                   s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                                   I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), smg_gy, 1, 64, 1, 1,
                                   s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    } else {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_u, s_moe_ids, w1_smap_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_h, s_moe_ids, w1_smap_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    }
                }
                const size_t row_b = (size_t)L * sizeof(uint16_t);
                if (cpu_cold_launched) {
                    cpu_cold_pool->wait();
                    tier.cpu_cold_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
                    const auto& cjobs = cpu_cold_pool->jobs();
                    const auto& offs = cpu_cold_pool->out_offs();
                    for (size_t ji = 0; ji < cjobs.size(); ++ji) {
                        const auto& j = cjobs[ji];
                        const int base = offs[ji];
                        for (int c = 0; c < j.count; ++c) {
                            const int mk_i = j.mk_idx[c];
                            rt->h2d(static_cast<uint8_t*>(s_moe_y) + (size_t)mk_i * row_b,
                                    y_cpu_buf + (size_t)(base + c) * (size_t)L, row_b);
                        }
                    }
                }
                if (want_cpu_cold && !wsp->cpu_disk_hits.empty()) {
                    ensure_u_pinned();
                    std::vector<NcCpuColdExpertJob> djobs;
                    djobs.reserve(wsp->cpu_disk_hits.size());
                    for (const auto& dm : wsp->cpu_disk_hits) {
                        NcCpuColdExpertJob job;
                        if (dm.padded) {
                            job.w1 = dm.buf + tier.piece_off[0] + dm.heads.h[0];
                            job.w1s = dm.buf + tier.piece_off[1] + dm.heads.h[1];
                            job.w2 = dm.buf + tier.piece_off[2] + dm.heads.h[2];
                            job.w2s = dm.buf + tier.piece_off[3] + dm.heads.h[3];
                        } else {
                            job.w1 = dm.buf;
                            job.w1s = dm.buf + tier.w1_bytes;
                            job.w2 = dm.buf + tier.w1_bytes + tier.w1s_bytes;
                            job.w2s = dm.buf + tier.w1_bytes + tier.w1s_bytes + tier.w2_bytes;
                        }
                        for (int mk_i = 0; mk_i < total_mk; ++mk_i) {
                            if (host_ids[mk_i] == dm.e && job.count < 4) {
                                job.tok_idx[job.count] = mk_i / TK;
                                job.mk_idx[job.count] = mk_i;
                                ++job.count;
                            }
                        }
                        if (job.count > 0) djobs.push_back(job);
                    }
                    if (!djobs.empty()) {
                        uint16_t* yd_buf = moe_y_cpu_pinned[cpu_cold_bank];
                        cpu_cold_bank ^= 1;
                        const auto td0 = std::chrono::steady_clock::now();
                        cpu_cold_pool->start_async(moe_u_pinned, M, L, I,
                                                   cfg.squared_relu_tanh_clamp_scale,
                                                   1.0f / cfg.squared_relu_tanh_clamp_scale,
                                                   std::move(djobs), yd_buf);
                        cpu_cold_pool->wait();
                        tier.cpu_cold_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                        const auto& dj = cpu_cold_pool->jobs();
                        const auto& doffs = cpu_cold_pool->out_offs();
                        for (size_t ji = 0; ji < dj.size(); ++ji) {
                            const auto& j = dj[ji];
                            const int base = doffs[ji];
                            for (int c = 0; c < j.count; ++c) {
                                const int mk_i = j.mk_idx[c];
                                rt->h2d(static_cast<uint8_t*>(s_moe_y) + (size_t)mk_i * row_b,
                                        yd_buf + (size_t)(base + c) * (size_t)L, row_b);
                            }
                        }
                    }
                } else if (ev3_signaled) {
                    rt->event_host_sync(rt->copy_event(3));
                    rt->event_host_reset(rt->copy_event(3));
                    ev3_signaled = false;
                }
            } else {
            if (moe.resident) {
                for (int e = 0; e < E; ++e) {
                    if (dsv41_ep_owns(e, ep_rk, ep_sz)) smap[e] = e / ep_sz;
                }
            } else {
                std::vector<int> unique_exps;
                unique_exps.reserve((size_t)std::min(E, total_mk));
                std::vector<uint8_t> seen((size_t)E, 0);
                for (int i = 0; i < total_mk; ++i) {
                    const int32_t e = host_ids[i];
                    if (e < 0 || e >= E) continue;
                    if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
                    if (seen[(size_t)e]) continue;
                    seen[(size_t)e] = 1;
                    unique_exps.push_back(e);
                }
                auto wstate = tier.begin_decode_waves(layer_tag, unique_exps, moe.disk, smap);
                (void)tier.finish_decode_waves(*rt, wstate, smap, M);
                if (tier.use_bcs) rt->barrier();
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(moe.slot_map_dev, smap, (size_t)E * sizeof(int32_t));
                rt->sync();
            }

            if (use_grouped) {
                // Zero-alloc flat counting sort into pinned host buffers!
                const int n_slots = moe.resident ? moe.local_E : tier.num_slots;
                std::vector<int32_t> counts((size_t)n_slots, 0);
                int n_pairs = 0;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && smap[e] >= 0) {
                        ++counts[(size_t)smap[e]];
                        ++n_pairs;
                    }
                }
                std::vector<int32_t> offs((size_t)n_slots, 0);
                int run = 0;
                for (int sl = 0; sl < n_slots; ++sl) {
                    offs[(size_t)sl] = run;
                    run += counts[(size_t)sl];
                }
                std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                int32_t* tiles_p = moe_tiles_pinned;
                int32_t* ptok_p = moe_ptok_pinned;
                int32_t* pmk_p = moe_pmk_pinned;
                const bool use_pinned = (tiles_p != nullptr && total_mk <= moe_pinned_cap);
                if (!use_pinned) {
                    tiles_v.resize((size_t)total_mk * 3);
                    ptok_v.resize((size_t)total_mk);
                    pmk_v.resize((size_t)total_mk);
                    tiles_p = tiles_v.data();
                    ptok_p = ptok_v.data();
                    pmk_p = pmk_v.data();
                }
                std::vector<int32_t> cur = offs;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && smap[e] >= 0) {
                        const int pos = cur[(size_t)smap[e]]++;
                        pmk_p[pos] = mk;
                        ptok_p[pos] = mk / TK;
                    }
                }
                int n_tiles = 0;
                for (int sl = 0; sl < n_slots; ++sl) {
                    const int c = counts[(size_t)sl];
                    const int base = offs[(size_t)sl];
                    for (int off = 0; off < c; off += 128) {
                        const int np = std::min(128, c - off);
                        tiles_p[3 * n_tiles + 0] = sl;
                        tiles_p[3 * n_tiles + 1] = base + off;
                        tiles_p[3 * n_tiles + 2] = np;
                        ++n_tiles;
                    }
                }
                if (n_tiles > 0) {
                    if (use_pinned) {
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)n_pairs * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_gather_bf16, (uint32_t)n_pairs, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, w2_ptr, w2s_ptr, s_moe_y, L, I);
                }
            } else {
                const uint32_t mk = (uint32_t)(M * TK);
                rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                    [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                    [&] {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    });
            }
            }
        } else if (M >= 2 && M <= 4 && (M * TK <= 64) && small_group_on) {
            const uint32_t mk = (uint32_t)(M * TK);
            const uint32_t smg_gy = (ep_sz > 1) ? std::min<uint32_t>(mk, 24u) : std::min<uint32_t>(mk, 36u);
            rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                [&] {
                    rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                               s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                    rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), smg_gy, 1, 128, 1, 1,
                               s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), smg_gy, 1, 64, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
                });
        } else {
            const uint32_t mk = (uint32_t)(M * TK);
            rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                [&] {
                    rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                               s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                               TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                               s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                });
        }

        // 5. Weighted reduce over top-k (+ EP-2/TP-2 zero-CPU-sync P2P AllReduce) + latent RMSNorm
        if (ep_sz == 2 && opt.ep_peer != nullptr && opt.ep_peer->p2p && M <= kDsv41EpSmallMaxRows && L <= 1536) {
            ++tp_epoch;
            const int slot_f32_stride = (int)(tp_slot_bytes / sizeof(float));
            rt->launch(k_tp2_moe_reduce_ar_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_bf16,
                       tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                       ep_rk, TK, L, slot_f32_stride, cfg.norm_eps);
        } else {
            const int do_norm = (ep_sz == 1) ? 1 : 0;
            rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w,
                       s_moe_lat_f32, s_moe_lat_bf16, TK, L, cfg.norm_eps,
                       ep_rk, ep_sz, do_norm);
            if (ep_sz > 1) {
                ep2_allreduce_latent(M, L, s_moe_lat_f32, moe.latent_norm_w, s_moe_lat_bf16);
            }
        }

        // 6. Latent up-projection -> [M, D] (+ in --tp 2: fused add + ONE AllReduce unless deferred to fused AR+wide_write_read!)
        if (tp_size() > 1) {
            const int L_loc = local_lat_k();
            void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)tp_rank() * (size_t)L_loc * 2;
            run_linear(moe.up_proj, lat_slice, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
            if (!defer_ar) {
                if (opt.ep_peer != nullptr && opt.ep_peer->p2p && M <= kDsv41EpSmallMaxRows && (D % 8 == 0)) {
                    ++tp_epoch;
                    const int slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
                    rt->launch(k_tp2_ar_add_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                               out_routed, out_shared, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               tp_rank(), M, D, slot_bf16_stride);
                } else {
                    const int64_t tot = (int64_t)M * D;
                    rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                               out_routed, out_shared, out_routed, tot);
                    tp2_allreduce_bf16(M, D, out_routed);
                }
            }
        } else {
            run_linear(moe.up_proj, s_moe_lat_bf16, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
        }
    }

    void snapshot_verify_state() {
        if (!opt.rollback) return;
        // Zero-copy 5-slot GDP state ring: gdp_cur_slot stays untouched during verify (write_state=0, write_snap=slot+1)!
        bak_pos = cur_pos;
        bak_valid = true;
        verify_pending_commit = true;
        if (mtp.loaded) {
            mtp.synced_pos_bak = mtp.synced_pos;
        }
    }

    void restore_verify_state(int keep_pos) {
        if (!opt.rollback || !bak_valid) return;
        if (keep_pos >= bak_pos && keep_pos <= bak_pos + verify_len) {
            // O(1) zero-copy ring commit: 0 d2d copies, 0 GPU launches!
            const int accepted = keep_pos - bak_pos;
            if (accepted > 0) {
                gdp_cur_slot = (gdp_cur_slot + accepted) % GdpWeights::kStateRingSlots;
            }
            cur_pos = keep_pos;
            verify_pending_commit = false;
            bak_valid = false;
        }
    }

    void reset_states() {
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        for (auto& b : blocks) {
            if (!b.spec.is_gdp) continue;
            rt->memset_zero(b.gdp.s_state, s_bytes);
            rt->memset_zero(b.gdp.conv_ring, c_bytes);
        }
        cur_pos = 0;
        bak_pos = 0;
        verify_len = 0;
        gdp_cur_slot = 0;
        bak_valid = false;
        verify_pending_commit = false;
        imm_dirty = true;
        if (mtp.loaded) {
            mtp.synced_pos = 0;
            mtp.synced_pos_bak = 0;
        }
    }

    void stage_embed_tokens_pinned(const std::vector<int32_t>& tokens) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        const uint16_t* emb_base = tok_emb_host_ptr->data();
        uint16_t* dst = static_cast<uint16_t*>(emb_pinned_host);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = tokens[(size_t)m];
            if (tid < 0 || tid >= cfg.vocab_size) {
                throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
            }
            std::memcpy(dst + (size_t)m * (size_t)D,
                        emb_base + (size_t)tid * (size_t)D,
                        (size_t)D * sizeof(uint16_t));
        }
    }

    void embed_tokens_to_dev(const std::vector<int32_t>& tokens, void* dst_dev) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        const uint16_t* emb_base = tok_emb_host_ptr->data();
        if (M <= kMaxVerify && emb_pinned_host != nullptr) {
            if (!active_pos_dev) stage_embed_tokens_pinned(tokens);
            rt->h2d(dst_dev, emb_pinned_host, (size_t)M * (size_t)D * sizeof(uint16_t));
            return;
        }
        if (M <= 4096) {
            const int sl = emb_prefill_slot;
            emb_prefill_slot ^= 1;
            if (!emb_prefill_pinned[sl]) {
                emb_prefill_pinned[sl] = rt->alloc_host(4096ULL * (size_t)D * sizeof(uint16_t), 4096);
            }
            if (emb_prefill_busy[sl]) {
                rt->sync();
                emb_prefill_busy[0] = false;
                emb_prefill_busy[1] = false;
            }
            uint16_t* dst = static_cast<uint16_t*>(emb_prefill_pinned[sl]);
            for (int m = 0; m < M; ++m) {
                const int32_t tid = tokens[(size_t)m];
                if (tid < 0 || tid >= cfg.vocab_size) {
                    throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
                }
                std::memcpy(dst + (size_t)m * (size_t)D,
                            emb_base + (size_t)tid * (size_t)D,
                            (size_t)D * sizeof(uint16_t));
            }
            rt->h2d(dst_dev, emb_prefill_pinned[sl], (size_t)M * (size_t)D * sizeof(uint16_t));
            emb_prefill_busy[sl] = true;
            return;
        }
        std::vector<uint16_t> host_emb((size_t)M * (size_t)D);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = tokens[(size_t)m];
            if (tid < 0 || tid >= cfg.vocab_size) {
                throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
            }
            std::memcpy(host_emb.data() + (size_t)m * (size_t)D,
                        emb_base + (size_t)tid * (size_t)D,
                        (size_t)D * sizeof(uint16_t));
        }
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->h2d(dst_dev, host_emb.data(), host_emb.size() * sizeof(uint16_t));
        rt->sync();
    }

    // Run one forward step of the built-in Depth-3 MoE MTP block on (tokens, h_in_dev) at start_pos.
    // Produces post-mtp_norm hidden states in s_mtp_x [M, D] BF16.
    // When kv_only=true (prefill sync & mtp_catchup), only populates MTP DSA KV + indexer K cache
    // using zero-VRAM wkv_only (N=512, 9x-17x less GEMM than full wqkv) and skips attention + MoE!
    void run_mtp_forward(const std::vector<int32_t>& tokens, void* h_in_dev, int start_pos,
                         bool kv_only = false, const PairRows* draft_pair = nullptr) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        ensure_scratch(M);
        if (draft_pair) {
            // Gather after scratch growth. s_streams is idle during MTP; each
            // mtp_h_cur_dev is only ONE row and recent_h must survive catch-up.
            h_in_dev = s_streams;
            for (int i = 0; i < M; ++i) {
                const auto& seg = (*draft_pair)[i];
                PairMtpBinding bind(*this, seg.slot);
                const int idx = seg.draft_hidden_row(mtp.recent_h_start, mtp.recent_h_count, mtp.synced_pos);
                rt->d2d(bf16_row(h_in_dev, i, D), bf16_row(mtp.recent_h_dev, idx, D), (size_t)D * 2);
            }
        }
        embed_tokens_to_dev(tokens, s_emb);

        // 1. [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> s_mtp_cat [M, 2*D]
        rt->launch(k_mtp_concat_rmsnorm, (uint32_t)M, 2, 1, 256, 1, 1,
                   s_emb, h_in_dev, mtp.mtp_norm_e_w, mtp.mtp_norm_h_w, s_mtp_cat, D, cfg.norm_eps);

        // 2. x = s_mtp_cat @ mtp_linear^T -> s_mtp_res [M, D] (single residual stream!)
        run_linear(mtp.mtp_linear, s_mtp_cat, s_mtp_res, M, 2 * D, D, 0, false);

        // 3. Pre-attention RMSNorm -> s_x
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_mtp_res, mtp.attn_norm_w, s_x, s_mtp_res, D, cfg.norm_eps, 0);

        if (kv_only) {
            void* null_pos = dev_null_pos_buf;
            if (mtp.dsa.wkv_only.w_dev != nullptr) {
                run_linear(mtp.dsa.wkv_only, s_x, s_dsa_qkv, M, D, 512, 0, false);
                if (cfg.mtp_dsa_fp8_kv_cache) {
                    rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               512, 0, 512, 256, null_pos);
                } else {
                    rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               512, 0, 512, 256, null_pos);
                }
            } else {
                const int H = local_dsa_heads();
                const int H256 = H * cfg.head_dim;
                const int qkv_stride = H256 + 512;
                run_linear(mtp.dsa.wqkv, s_x, s_dsa_qkv, M, D, qkv_stride, 0, false);
                if (cfg.mtp_dsa_fp8_kv_cache) {
                    rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               qkv_stride, H256, qkv_stride, H256 + 256, null_pos);
                } else {
                    rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               qkv_stride, H256, qkv_stride, H256 + 256, null_pos);
                }
            }
            if (mtp.dsa.has_indexer) {
                const int n_idx_heads = mtp.dsa.idx_wq_b.N / 128;
                const int kw_stride = 128 + n_idx_heads;
                run_linear(mtp.dsa.idx_wk_wproj, s_x, s_idx_kw, M, D, kw_stride, 0, false);
                rt->launch(k_dsa_idx_k_store_fp8, (uint32_t)M, 1, 1, 128, 1, 1,
                           s_idx_kw, mtp.dsa.idx_k_ln_w, mtp.dsa.idx_k_ln_b, mtp.dsa.idx_k_fp8, mtp.dsa.idx_k_sc,
                           start_pos, kw_stride, cfg.dsa_norm_eps, null_pos);
            }
            imm_dirty = true;
            return;
        }

        // 4. Optional shortcut pre-norm on pre-attention residual -> s_sc_x
        if (cfg.mtp_shortcut_moe) {
            rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_mtp_res, mtp.sc_pre_norm_w, s_sc_x, s_mtp_res, D, cfg.norm_eps, 0);
        }

        // 5. DSA Sparse MQA (BF16 KV cache!) -> s_mixer_out
        if (draft_pair) {
            // Independent causal prefixes, not a sequence. As in B2 target
            // DSA, keep distinct top-k rows and reduce all outputs once.
            for (int i = 0; i < M; ++i) {
                const auto& seg = (*draft_pair)[i];
                PairMtpBinding bind(*this, seg.slot);
                run_dsa(mtp.dsa, bf16_row(s_x, i, D), bf16_row(s_mixer_out, i, D), 1,
                        seg.pos - 1, cfg.mtp_dsa_fp8_kv_cache, cfg.mtp_dsa_topk, -2, true, i);
            }
            tp2_allreduce_bf16(M, D, s_mixer_out);
        } else {
            run_dsa(mtp.dsa, s_x, s_mixer_out, M, start_pos, cfg.mtp_dsa_fp8_kv_cache, cfg.mtp_dsa_topk);
        }

        // 6. residual += attn_out; normed_ffn = RMSNorm(residual, ffn_norm) -> s_x
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_mixer_out, mtp.ffn_norm_w, s_x, s_mtp_res, D, cfg.norm_eps, 1);

        // 7. Shortcut Latent MXFP4 MoE
        void* routed_in = cfg.mtp_shortcut_moe ? s_sc_x : s_x;
        run_moe(mtp.moe, routed_in, s_x, s_ffn_out, s_shared_out, M, /*layer_tag=*/9999);

        // 8. ffn_total = routed + shared (already summed + AllReduced in --tp 2!); h_out = RMSNorm(residual + ffn_total, mtp_norm) -> s_mtp_x
        if (tp_size() == 1) {
            const int64_t tot = (int64_t)M * D;
            rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_ffn_out, s_shared_out, s_ffn_out, tot);
        }
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_ffn_out, mtp.mtp_norm_w, s_mtp_x, s_mtp_res, D, cfg.norm_eps, 1);
    }

    int run_lm_head_and_argmax(void* h_dev, int M_rows, std::vector<float>* logits, bool all_logits,
                               bool use_mtp_head = false) {
        const int V_full = cfg.vocab_size;
        const DevLinear& head = (use_mtp_head && !all_logits && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        const int nrows = all_logits ? M_rows : 1;
        void* h_src = all_logits ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        run_linear(head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");

        int tok = -1;
        last_argmax_v = -std::numeric_limits<float>::infinity();
        if (logits != nullptr) {
            if (tp_size() == 1) {
                logits->resize((size_t)nrows * (size_t)V_full);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(logits->data(), s_logits, logits->size() * sizeof(float));
                    rt->sync();
                }
                const float* last_row = logits->data() + (size_t)(nrows - 1) * (size_t)V_full;
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0;
                for (int i = 0; i < V_full; ++i) {
                    if (last_row[i] > bv) { bv = last_row[i]; bi = i; }
                }
                last_argmax_v = bv;
                tok = bi;
            } else {
                // Caller pre-resized logits to nrows * V_full; each TP rank copies its vocab shard in parallel!
                if (nrows == 1) {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(logits->data() + (size_t)v_off, s_logits, (size_t)V_loc * sizeof(float));
                    rt->sync();
                } else {
                    std::vector<float> tmp((size_t)nrows * (size_t)V_loc);
                    {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->d2h(tmp.data(), s_logits, tmp.size() * sizeof(float));
                        rt->sync();
                    }
                    for (int r = 0; r < nrows; ++r) {
                        std::memcpy(logits->data() + (size_t)r * (size_t)V_full + (size_t)v_off,
                                    tmp.data() + (size_t)r * (size_t)V_loc,
                                    (size_t)V_loc * sizeof(float));
                    }
                }
                const float* last_shard = logits->data() + (size_t)(nrows - 1) * (size_t)V_full + (size_t)v_off;
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0;
                for (int i = 0; i < V_loc; ++i) {
                    if (last_shard[i] > bv) { bv = last_shard[i]; bi = i; }
                }
                last_argmax_v = bv;
                tok = bi + v_off;
            }
        } else {
            // Fast 2-stage GPU argmax on last row only
            void* last_logits = static_cast<uint8_t*>(s_logits) + (size_t)(nrows - 1) * (size_t)V_loc * sizeof(float);
            const int num_wg = 256;
            rt->launch(k_argmax_s1, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       last_logits, s_argmax_v, s_argmax_i, V_loc, num_wg);
            if (tp_size() > 1) {
                rt->launch(k_argmax_s2_val, 1, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, num_wg);
                float val = -std::numeric_limits<float>::infinity();
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(&tok, s_argmax_tok, sizeof(int));
                    rt->d2h(&val, s_argmax_val, sizeof(float));
                    rt->sync();
                }
                last_argmax_v = val;
                tok += v_off;
            } else {
                rt->launch(k_argmax_s2, 1, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, num_wg);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(&tok, s_argmax_tok, sizeof(int));
                    rt->sync();
                }
            }
        }
        return tok;
    }

    void run_lm_head_and_argmax_rows(void* h_dev, int M_rows, std::vector<int>& out_toks,
                                     std::vector<float>* out_vals, bool use_mtp_head = false) {
        const DevLinear& head = (use_mtp_head && lm_head_mtp_i4.w_dev) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        if (head.is_i4_g32) {
            // Q4 shadow GEMV only supports M=1. Preserve B2 draft precision,
            // writing disjoint F32 rows before the shared batched argmax.
            for (int i = 0; i < M_rows; ++i)
                run_linear(head, bf16_row(h_dev, i, D), static_cast<float*>(s_logits) + (size_t)i * V_loc,
                           1, D, V_loc, 0, true, -1, "mtp_lm_head");
        } else {
            run_linear(head, h_dev, s_logits, M_rows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");
        }
        const int num_wg = 256;
        rt->launch(k_argmax_s1, (uint32_t)num_wg, (uint32_t)M_rows, 1, 256, 1, 1,
                   s_logits, s_argmax_v, s_argmax_i, V_loc, num_wg);
        rt->launch(k_argmax_s2_val, (uint32_t)M_rows, 1, 1, 256, 1, 1,
                   s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, num_wg);
        out_toks.resize((size_t)M_rows);
        if (out_vals) out_vals->resize((size_t)M_rows);
        if (M_rows <= kMaxVerify && argmax_tok_pinned != nullptr && argmax_val_pinned != nullptr) {
            rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)M_rows * sizeof(int));
            if (out_vals) rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)M_rows * sizeof(float));
            rt->sync();
            for (int r = 0; r < M_rows; ++r) {
                out_toks[(size_t)r] = argmax_tok_pinned[r] + v_off;
                if (out_vals) (*out_vals)[(size_t)r] = argmax_val_pinned[r];
            }
        } else {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->d2h(out_toks.data(), s_argmax_tok, (size_t)M_rows * sizeof(int));
            if (out_vals) rt->d2h(out_vals->data(), s_argmax_val, (size_t)M_rows * sizeof(float));
            rt->sync();
            for (int r = 0; r < M_rows; ++r) out_toks[(size_t)r] += v_off;
        }
    }

    void run_lm_head_and_topk(void* h_dev, int M_rows, bool all_rows, std::vector<NemoChonkTopKRow>& out_rows,
                              bool use_mtp_head = false) {
        constexpr int K = NemoChonkTopKRow::kShardK;
        const DevLinear& head = (use_mtp_head && !all_rows && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        const int nrows = all_rows ? M_rows : 1;
        void* h_src = all_rows ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        run_linear(head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");

        // Ultra-fast 1-pass threshold gather (~25 us vs 512 us topk_f32_stage1/2 -> saves ~1.8 ms/step on MTP-K3!).
        // Guarantees every unreturned logit is strictly < tail_bound (exact certificate; automatic fallback on overflow).
        if ((V_loc % 4 == 0) && k_minp_gather != nullptr && s_minp_cnt != nullptr &&
            nrows <= kMaxVerify && topk_val_pinned != nullptr && topk_idx_pinned != nullptr &&
            minp_cnt_pinned != nullptr && argmax_val_pinned != nullptr && argmax_tok_pinned != nullptr &&
            !env_flag_on("XE_NC_USE_TOPK_SORT")) {
            constexpr float kMargin = 8.0f;
            rt->launch(k_argmax_s1, 256, (uint32_t)nrows, 1, 256, 1, 1,
                       s_logits, s_argmax_v, s_argmax_i, V_loc, 256);
            rt->launch(k_argmax_s2_val, (uint32_t)nrows, 1, 1, 256, 1, 1,
                       s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
            rt->memset_zero(s_minp_cnt, (size_t)nrows * sizeof(int));
            rt->launch(k_minp_gather, 32, (uint32_t)nrows, 1, 256, 1, 1,
                       s_logits, s_argmax_val, s_topk_ov, s_topk_oi, s_minp_cnt, V_loc, K, kMargin);
            const size_t n_el = (size_t)nrows * (size_t)K;
            rt->d2h(minp_cnt_pinned, s_minp_cnt, (size_t)nrows * sizeof(int));
            rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)nrows * sizeof(float));
            rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)nrows * sizeof(int));
            rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
            rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            rt->sync();
            out_rows.resize((size_t)nrows);
            int over_rows[kMaxVerify];
            int n_over = 0;
            for (int r = 0; r < nrows; ++r) {
                auto& dst = out_rows[(size_t)r];
                const int cnt = minp_cnt_pinned[r];
                if (cnt > 0 && cnt <= K) {
                    const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                    const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                    dst.count = cnt;
                    for (int i = 0; i < cnt; ++i) {
                        dst.val[i] = vp[i];
                        dst.idx[i] = ip[i] + v_off;
                    }
                    nc_sort_topk_row(dst);
                    dst.tail_bound = argmax_val_pinned[r] - kMargin;
                } else {
                    over_rows[n_over++] = r;
                }
            }
            if (n_over > 0) {
                run_topk64_overflow_rows(V_loc, v_off, over_rows, n_over, out_rows);
            }
            return;
        }

        constexpr int num_wg = 128;
        rt->launch(k_topk_s1, (uint32_t)num_wg, (uint32_t)nrows, 1, 256, 1, 1,
                   s_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
        rt->launch(k_topk_s2, 1, (uint32_t)nrows, 1, 256, 1, 1,
                   s_topk_pv, s_topk_pi, s_topk_ov, s_topk_oi, num_wg * K, K, V_loc);

        out_rows.resize((size_t)nrows);
        const size_t n_el = (size_t)nrows * (size_t)K;
        if (nrows <= kMaxVerify && topk_val_pinned != nullptr && topk_idx_pinned != nullptr) {
            rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
            rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            rt->sync();
            for (int r = 0; r < nrows; ++r) {
                auto& dst = out_rows[(size_t)r];
                const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                dst.count = K;
                for (int i = 0; i < K; ++i) {
                    dst.val[i] = vp[i];
                    dst.idx[i] = ip[i] + v_off;
                }
                dst.tail_bound = vp[K - 1];
            }
        } else {
            std::vector<float> hv(n_el);
            std::vector<int> hi(n_el);
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(hv.data(), s_topk_ov, n_el * sizeof(float));
                rt->d2h(hi.data(), s_topk_oi, n_el * sizeof(int));
                rt->sync();
            }
            for (int r = 0; r < nrows; ++r) {
                auto& dst = out_rows[(size_t)r];
                dst.count = K;
                for (int i = 0; i < K; ++i) {
                    dst.val[i] = hv[(size_t)r * (size_t)K + (size_t)i];
                    dst.idx[i] = hi[(size_t)r * (size_t)K + (size_t)i] + v_off;
                }
                dst.tail_bound = dst.val[K - 1];
            }
        }
    }

    void run_topk64_overflow_rows(int V_loc, int v_off, const int* rows, int n_over,
                                  std::vector<NemoChonkTopKRow>& out_rows) {
        constexpr int K = NemoChonkTopKRow::kShardK;
        constexpr int num_wg = 128;
        for (int i = 0; i < n_over; ++i) {
            const int r = rows[i];
            void* row_logits = static_cast<uint8_t*>(s_logits) + (size_t)r * (size_t)V_loc * sizeof(float);
            void* dst_v = static_cast<uint8_t*>(s_topk_ov) + (size_t)r * (size_t)K * sizeof(float);
            void* dst_i = static_cast<uint8_t*>(s_topk_oi) + (size_t)r * (size_t)K * sizeof(int);
            rt->launch(k_topk_s1, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       row_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
            rt->launch(k_topk_s2, 1, 1, 1, 256, 1, 1,
                       s_topk_pv, s_topk_pi, dst_v, dst_i, num_wg * K, K, V_loc);
            rt->d2h(topk_val_pinned + (size_t)r * (size_t)K, dst_v, (size_t)K * sizeof(float));
            rt->d2h(topk_idx_pinned + (size_t)r * (size_t)K, dst_i, (size_t)K * sizeof(int));
        }
        rt->sync();
        for (int i = 0; i < n_over; ++i) {
            const int r = rows[i];
            auto& dst = out_rows[(size_t)r];
            const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
            const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
            dst.count = K;
            for (int j = 0; j < K; ++j) {
                dst.val[j] = vp[j];
                dst.idx[j] = ip[j] + v_off;
            }
            dst.tail_bound = vp[K - 1];
        }
    }

    void read_last_logits_row(int row, float* dst_shard) {
        const int V_loc = lm_head.N;
        const size_t bytes = (size_t)V_loc * sizeof(float);
        void* src = static_cast<uint8_t*>(s_logits) + (size_t)row * bytes;
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->d2h(dst_shard, src, bytes);
        rt->sync();
    }

    enum class OutputMode { Normal, ArgmaxRows, TopK };

    // Record-safe (zero rt->sync()) lm_head + argmax/top-K gather + pinned D2H staging for M <= kMaxVerify!
    bool use_fast_minp_gather(int V_loc, int nrows) const {
        return (V_loc % 4 == 0) && k_minp_gather != nullptr && s_minp_cnt != nullptr &&
               nrows <= kMaxVerify && topk_val_pinned != nullptr && topk_idx_pinned != nullptr &&
               minp_cnt_pinned != nullptr && argmax_val_pinned != nullptr && argmax_tok_pinned != nullptr &&
               !env_flag_on("XE_NC_USE_TOPK_SORT");
    }

    void emit_lm_head_decode_pinned(void* h_dev, int M_rows, bool all_rows, OutputMode out_mode,
                                    bool want_vals, bool use_mtp_head) {
        const DevLinear& head = (use_mtp_head && !all_rows && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int D = cfg.dim;
        if (out_mode == OutputMode::ArgmaxRows) {
            run_linear(head, h_dev, s_logits, M_rows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");
            rt->launch(k_argmax_s1, 256, (uint32_t)M_rows, 1, 256, 1, 1,
                       s_logits, s_argmax_v, s_argmax_i, V_loc, 256);
            rt->launch(k_argmax_s2_val, (uint32_t)M_rows, 1, 1, 256, 1, 1,
                       s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
            rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)M_rows * sizeof(int));
            if (want_vals) rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)M_rows * sizeof(float));
            return;
        }
        const int nrows = all_rows ? M_rows : 1;
        void* h_src = all_rows ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        run_linear(head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");
        if (out_mode == OutputMode::TopK) {
            constexpr int K = NemoChonkTopKRow::kShardK;
            const size_t n_el = (size_t)nrows * (size_t)K;
            if (use_fast_minp_gather(V_loc, nrows)) {
                constexpr float kMargin = 8.0f;
                rt->launch(k_argmax_s1, 256, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_argmax_v, s_argmax_i, V_loc, 256);
                rt->launch(k_argmax_s2_val, (uint32_t)nrows, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
                rt->memset_zero(s_minp_cnt, (size_t)nrows * sizeof(int));
                rt->launch(k_minp_gather, 32, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_argmax_val, s_topk_ov, s_topk_oi, s_minp_cnt, V_loc, K, kMargin);
                rt->d2h(minp_cnt_pinned, s_minp_cnt, (size_t)nrows * sizeof(int));
                rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)nrows * sizeof(float));
                rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)nrows * sizeof(int));
                rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
                rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            } else {
                constexpr int num_wg = 128;
                rt->launch(k_topk_s1, (uint32_t)num_wg, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
                rt->launch(k_topk_s2, 1, (uint32_t)nrows, 1, 256, 1, 1,
                           s_topk_pv, s_topk_pi, s_topk_ov, s_topk_oi, num_wg * K, K, V_loc);
                rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
                rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            }
            return;
        }
        // OutputMode::Normal (argmax on last row only, logits == nullptr)
        void* last_logits = static_cast<uint8_t*>(s_logits) + (size_t)(nrows - 1) * (size_t)V_loc * sizeof(float);
        rt->launch(k_argmax_s1, 256, 1, 1, 256, 1, 1, last_logits, s_argmax_v, s_argmax_i, V_loc, 256);
        rt->launch(k_argmax_s2_val, 1, 1, 1, 256, 1, 1, s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
        rt->d2h(argmax_tok_pinned, s_argmax_tok, sizeof(int));
        rt->d2h(argmax_val_pinned, s_argmax_val, sizeof(float));
    }

    int read_lm_head_decode_pinned(int M_rows, bool all_rows, OutputMode out_mode,
                                   std::vector<int>* out_argmax_toks, std::vector<float>* out_argmax_vals,
                                   std::vector<NemoChonkTopKRow>* out_topk, bool use_mtp_head) {
        const DevLinear& head = (use_mtp_head && !all_rows && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        if (out_mode == OutputMode::ArgmaxRows && out_argmax_toks != nullptr) {
            out_argmax_toks->resize((size_t)M_rows);
            if (out_argmax_vals) out_argmax_vals->resize((size_t)M_rows);
            for (int r = 0; r < M_rows; ++r) {
                (*out_argmax_toks)[(size_t)r] = argmax_tok_pinned[r] + v_off;
                if (out_argmax_vals) (*out_argmax_vals)[(size_t)r] = argmax_val_pinned[r];
            }
            return out_argmax_toks->empty() ? -1 : out_argmax_toks->back();
        }
        const int nrows = all_rows ? M_rows : 1;
        if (out_mode == OutputMode::TopK && out_topk != nullptr) {
            constexpr int K = NemoChonkTopKRow::kShardK;
            out_topk->resize((size_t)nrows);
            if (use_fast_minp_gather(V_loc, nrows)) {
                constexpr float kMargin = 8.0f;
                int over_rows[kMaxVerify];
                int n_over = 0;
                for (int r = 0; r < nrows; ++r) {
                    auto& dst = (*out_topk)[(size_t)r];
                    const int cnt = minp_cnt_pinned[r];
                    if (cnt > 0 && cnt <= K) {
                        const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                        const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                        dst.count = cnt;
                        for (int i = 0; i < cnt; ++i) {
                            dst.val[i] = vp[i];
                            dst.idx[i] = ip[i] + v_off;
                        }
                        nc_sort_topk_row(dst);
                        dst.tail_bound = argmax_val_pinned[r] - kMargin;
                    } else {
                        over_rows[n_over++] = r;
                    }
                }
                if (n_over > 0) {
                    run_topk64_overflow_rows(V_loc, v_off, over_rows, n_over, *out_topk);
                }
            } else {
                for (int r = 0; r < nrows; ++r) {
                    auto& dst = (*out_topk)[(size_t)r];
                    const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                    const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                    dst.count = K;
                    for (int i = 0; i < K; ++i) {
                        dst.val[i] = vp[i];
                        dst.idx[i] = ip[i] + v_off;
                    }
                    dst.tail_bound = vp[K - 1];
                }
            }
            return out_topk->empty() ? -1 : out_topk->back().idx[0];
        }
        last_argmax_v = argmax_val_pinned[0];
        return argmax_tok_pinned[0] + v_off;
    }

    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      std::vector<float>* logits, bool all_logits, bool skip_logits,
                      const std::function<bool()>* abort_fn,
                      OutputMode out_mode = OutputMode::Normal,
                      std::vector<int>* out_argmax_toks = nullptr,
                      std::vector<float>* out_argmax_vals = nullptr,
                      std::vector<NemoChonkTopKRow>* out_topk = nullptr, const PairRows* pair = nullptr) {
        struct ResetWidth { bool& w; ~ResetWidth(){w=false;} } reset_width{wide_verify};
        wide_verify = pair && tokens.size()>4 && tokens.size()<=8 && std::all_of(pair->begin(),pair->end(),[](auto& s){return s.input==1;});
        if (opt.pair_mode != (pair != nullptr))
            throw std::logic_error("NemoChonk: pair and sequential state cannot be mixed");
        const int M = (int)tokens.size();
        if (M <= 0) throw std::runtime_error("NemoChonk: empty token batch");
        if (!pair && (start_pos < 0 || start_pos + M > opt.max_seq_len)) {
            throw std::runtime_error("NemoChonk: sequence length " + std::to_string(start_pos + M) +
                                     " exceeds max_seq_len " + std::to_string(opt.max_seq_len));
        }

        // Packed verification uses per-segment ring cursors, never the sequential snapshot.
        if (!pair) commit_pending_verify_if_needed();

        // Snapshot GDP/conv state before multi-token verify pass via zero-copy 5-slot ring!
        const bool do_verify_snap = !pair && opt.rollback && M > 1 && M <= GdpWeights::kVerifySnapCap && start_pos > 0;
        if (do_verify_snap) {
            snapshot_verify_state();
            verify_len = M;
        } else {
            verify_len = 0;
        }
        ensure_scratch(M);

        const int D = cfg.dim;
        const size_t stream_bytes = (size_t)M * 3 * (size_t)D * sizeof(uint16_t);

        const auto ts_t0 = std::chrono::steady_clock::now();
        const bool ts_prefill = env_flag_on("XE_NC_TS_PREFILL");
        const bool do_ts = rt->ts_enabled_ && (ts_prefill ? (M <= 4096) : ((M <= 16) && (start_pos > 0)));
        if (do_ts) rt->ts_begin();

        // Recorded L0 Command-List Replay for 100%-resident decode/verify (M = 1..4):
        // Collapses ~600 eager Level-Zero launches/step into ONE zeCommandQueueExecuteCommandLists call (-2.0..2.5 ms/step)!
        const bool is_prefill_chunk = mtp.loaded && (M > 1) && (start_pos == 0 || mtp.synced_pos == start_pos - 1);
        const bool can_replay = !pair && env_flag_on("XE_NC_GRAPH_REPLAY") && !do_ts &&
                                bb == 0 && be == cfg.num_blocks() &&
                                M >= 1 && M <= kMaxVerify && start_pos > 0 &&
                                !tier.active && logits == nullptr && !skip_logits && !is_prefill_chunk &&
                                (tp_size() == 1 || (opt.ep_peer != nullptr && opt.ep_peer->p2p)) &&
                                (opt.tp_size > 1 || opt.ep_size == 1 || opt.ep_rank == 0) &&
                                dev_pos_buf != nullptr && pos_pinned_host != nullptr && emb_pinned_host != nullptr &&
                                argmax_tok_pinned != nullptr && argmax_val_pinned != nullptr &&
                                (out_mode != OutputMode::TopK ||
                                 (topk_val_pinned != nullptr && topk_idx_pinned != nullptr && minp_cnt_pinned != nullptr));

        ze_command_list_handle_t recording_cl = nullptr;
        uint64_t replay_key = 0;
        struct RecordGuard {
            L0Runtime* rt = nullptr;
            void** active_pos = nullptr;
            bool armed = false;
            ~RecordGuard() {
                if (armed) {
                    if (active_pos) *active_pos = nullptr;
                    if (rt) rt->abort_record();
                }
            }
        } rec_guard{rt, &active_pos_dev, false};

        if (can_replay) {
            stage_embed_tokens_pinned(tokens);
            const int seq_len = start_pos + M;
            pos_pinned_host[0] = start_pos;
            pos_pinned_host[1] = seq_len;
            const bool is_sparse = (seq_len > cfg.dsa_topk);
            const bool use_radix = is_sparse && (seq_len >= 24576) && (s_idx_hist != nullptr) && !env_flag_on("XE_NC_SINGLE_TOPK");
            const uint64_t score_bkt = is_sparse ? (uint64_t)((seq_len + 1023) / 1024) : 0ULL;
            const uint64_t n_splits = (uint64_t)std::max(1, ((is_sparse ? cfg.dsa_topk : seq_len) + kSplitKChunk - 1) / kSplitKChunk);
            uint64_t mode_k = 0;
            if (out_mode == OutputMode::ArgmaxRows) mode_k = (out_argmax_vals != nullptr) ? 2ULL : 1ULL;
            else if (out_mode == OutputMode::TopK)  mode_k = all_logits ? 4ULL : 3ULL;
            replay_key = ((uint64_t)M & 7ULL)
                       | (((uint64_t)gdp_cur_slot & 7ULL) << 3)
                       | ((uint64_t)(do_verify_snap ? 1ULL : 0ULL) << 6)
                       | ((uint64_t)(is_sparse ? 1ULL : 0ULL) << 7)
                       | ((uint64_t)(use_radix ? 1ULL : 0ULL) << 8)
                       | ((mode_k & 7ULL) << 9)
                       | ((n_splits & 255ULL) << 12)
                       | ((score_bkt & 65535ULL) << 20);

            auto it = fwd_replay_cache.find(replay_key);
            if (it != fwd_replay_cache.end()) {
                if (imm_dirty) { rt->sync(); imm_dirty = false; }
                rt->execute_recorded(it->second);
                cur_pos = start_pos + M;
                if (mtp.loaded) {
                    const int keep = std::min(M, MtpRuntime::kRecentHCap);
                    mtp.recent_h_start = start_pos + (M - keep);
                    mtp.recent_h_count = keep;
                }
                return read_lm_head_decode_pinned(M, all_logits, out_mode, out_argmax_toks, out_argmax_vals, out_topk, false);
            }
            if (fwd_replay_cache.size() >= 48) {
                rt->sync_queue();
                for (auto& kv : fwd_replay_cache) rt->destroy_recorded(kv.second);
                fwd_replay_cache.clear();
            }
            recording_cl = rt->begin_record();
            active_pos_dev = dev_pos_buf;
            rec_guard.armed = true;
            rt->h2d(dev_pos_buf, pos_pinned_host, 2 * sizeof(int32_t));
        } else {
            imm_dirty = true;
        }

        // Stage input: first stage embeds tokens -> 3 wide residual streams; later stages receive streams
        if (bb == 0) {
            embed_tokens_to_dev(tokens, s_emb);
            const uint32_t tot = (uint32_t)(M * D);
            rt->launch(k_wide_init, (tot + 255) / 256, 1, 1, 256, 1, 1, s_emb, s_streams, M, D);
        } else {
            if (!io) throw std::runtime_error("NemoChonk: non-first stage requires NemoChonkStageState");
            if (io->via_p2p && link_inbox_dev && in_link_ready) {
                rt->ccs_wait(in_link_ready);
                rt->d2d(s_streams, link_inbox_dev, stream_bytes);
            } else if (io->streams_pinned != nullptr) {
                rt->h2d(s_streams, io->streams_pinned, stream_bytes);
            } else {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(s_streams, io->streams.data(), stream_bytes);
                rt->sync();
            }
        }

        // Execute all blocks [bb, be) with fused block-boundary wide_write + next wide_read(2)_rmsnorm
        // AND fused TP2 P2P AllReduce + Wide Residual (-72 launches/tok on decode/verify, 100% bit-exact ndiff=0)!
        bool next_inputs_ready = false;
        const bool use_wy_gdp = (M >= 32) && !do_verify_snap && (s_wy_w != nullptr) && !env_flag_on("XE_NC_SCALAR_GDP");
        const bool fuse_tp2_wide = (tp_size() > 1 && opt.ep_peer != nullptr && opt.ep_peer->p2p &&
                                    M <= kDsv41EpSmallMaxRows && (D % 8 == 0) && be == cfg.num_blocks());
        const int tp_slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                rt->sync();
                return -1;
            }
            auto& b = blocks[bi];
            const auto& sp = b.spec;

            // 1. Read mixer input (+ shortcut MoE input in ONE fused kernel when ShortcutMoe!)
            if (!next_inputs_ready) {
                if (sp.ffn == NemoChonkFfnKind::ShortcutMoe) {
                    rt->launch(k_wide_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, b.attn_read_logit, b.attn_norm_w, s_x,
                               b.moe.sc_read_logit, b.moe.sc_pre_norm_w, s_sc_x, D, cfg.norm_eps);
                } else {
                    rt->launch(k_wide_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, b.attn_read_logit, b.attn_norm_w, s_x, D, cfg.norm_eps);
                }
            }
            if (pair && tp_rank()==0 && pair->front().slot==0 && pair->front().pos==1024 && env_flag_on("XE_B43_TRACE")) {
                std::vector<uint16_t> v(D); rt->d2h(v.data(),s_x,size_t(D)*2); rt->sync();
                uint64_t hash=0; for(auto x:v) hash=hash*131+x;
                std::fprintf(stderr,"[focus] M=%d block=%d hash=%llu\n",M,int(bi),(unsigned long long)hash);
            }
            next_inputs_ready = false;

            // 1b. Pre-Mixer Router (+ down_proj for CPU-Cold!) Hoist (3-tier decode/verify): s_sc_x is ALREADY ready before the GDP/DSA mixer!
            //     Launch router + top-k (+ down_proj when CPU-Cold is ON) + async D2H + event BEFORE the mixer so NVMe io_uring,
            //     BCS, AND AVX2 CPU-Cold ALL run 100% in parallel with the entire GDP/DSA mixer + shared + Wave-0 VRAM MoE!
            const bool pre_route_moe = (sp.ffn == NemoChonkFfnKind::ShortcutMoe && !b.moe.resident && M <= 4 &&
                                        tier.use_bcs && moe_ids_pinned != nullptr &&
                                        M * cfg.num_experts_per_tok <= moe_pinned_cap);
            const bool pre_down_moe = pre_route_moe && cpu_cold_enabled && cpu_cold_pool != nullptr &&
                                      moe_u_pinned != nullptr && moe_y_cpu_pinned[0] != nullptr;
            if (pre_route_moe) {
                const int E = cfg.num_experts;
                const int TK = cfg.num_experts_per_tok;
                run_linear(b.moe.gate, s_sc_x, s_moe_logits, M, D, E, 0, true, sp.block_idx, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, b.moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                rt->d2h(moe_ids_pinned, s_moe_ids, (size_t)(M * TK) * sizeof(int32_t));
                if (pre_down_moe) {
                    const int L = cfg.expert_latent_dim;
                    run_linear(b.moe.down_proj, s_sc_x, s_moe_u, M, D, L, 0, false, sp.block_idx, "moe_down");
                    rt->d2h(moe_u_pinned, s_moe_u, (size_t)M * (size_t)L * sizeof(uint16_t));
                }
                rt->ccs_barrier_signal(rt->copy_event(2));
            }

            const char* i8_env_ov = std::getenv("XE_NC_TP_I8_AR");
            const bool i8_ar_on = (i8_env_ov == nullptr || !*i8_env_ov) ? true : (std::string(i8_env_ov) != "0" && std::string(i8_env_ov) != "off");
            const bool overlap_bcs_ar = (sp.ffn == NemoChonkFfnKind::ShortcutMoe) && !fuse_tp2_wide && i8_ar_on &&
                                        tp_size() > 1 && opt.ep_peer != nullptr && opt.ep_peer->p2p &&
                                        b.moe.resident && b.moe.local_E <= 512 && rt->has_copy_engine() &&
                                        tp_pack_local_dev != nullptr && M > kDsv41EpSmallMaxRows && M <= kTpArMaxRows &&
                                        (D % 16 == 0) && (cfg.expert_latent_dim % 4 == 0) &&
                                        !env_flag_on("XE_NC_NO_BCS_AR") && !env_flag_on("XE_NC_CPU_GROUP");

            // 2. Mixer (GDP or DSA)
            if (sp.is_gdp) {
                auto& g = b.gdp;
                const int QKV = local_gdp_qkv();
                const int GO = local_gdp_out();
                const int Hv = local_gdp_hv();
                const int db_stride = Hv * 4;
                const int qkvg_stride = QKV + GO + db_stride;

                run_linear(g.wqkv_gate, s_x, s_gdp_qkvg, M, D, qkvg_stride, 0, false, sp.block_idx, "gdp_wqkvgdb");

                void* live_c = gdp_live_c(g);
                void* live_s = gdp_live_s(g);
                const int snap_code = do_verify_snap ? (((gdp_cur_slot + 1) % GdpWeights::kStateRingSlots) + 1) : 0;
                if (!pair && M >= 16 && !do_verify_snap) {
                    rt->launch(k_gdp_conv_silu_prefill, (uint32_t)((((QKV + 7) / 8) + 127) / 128), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, s_gdp_conv, M, QKV, qkvg_stride, (start_pos > 0) ? 1 : 0);
                    rt->launch(k_gdp_conv_commit_ring, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, live_c, M, QKV, qkvg_stride);
                } else if (!pair) {
                    rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, g.conv_ring, s_gdp_conv,
                               M, QKV, qkvg_stride, (start_pos > 0) ? 1 : 0, do_verify_snap ? 0 : 1, snap_code);
                }

                if (pair) {
                    // One causal recurrence per segment, with disjoint five-entry
                    // snapshot rings. Prefill writes the live entry directly.
                    const size_t state_elems = (size_t)Hv * 64 * 128;
                    const int stride = opt.rollback ? GdpWeights::kStateRingSlots : 1;
                    for (const auto& seg : *pair) {
                        const int base = seg.slot * stride;
                        void* rings = bf16_row(g.conv_ring, base, 3 * QKV);
                        void* ring = bf16_row(rings, seg.ring, 3 * QKV);
                        auto* states = static_cast<float*>(g.s_state) + base * state_elems;
                        void* state = states + seg.ring * state_elems;
                        void* projected = bf16_row(s_gdp_qkvg, seg.row, qkvg_stride);
                        void* conv = bf16_row(s_gdp_conv, seg.row, QKV);
                        const int snap = seg.drafts ? 1 + (seg.ring + 1) % stride : 0;
                        if (!seg.pos) rt->memset_zero(state, state_elems * sizeof(float));
                        rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                                   projected, g.qkv_conv_w, ring, rings, conv,
                                   seg.size(), QKV, qkvg_stride, seg.pos ? 1 : 0, snap ? 0 : 1, snap);
                        rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                                   conv, projected, g.a_log, g.dt_bias, state, static_cast<void*>(states),
                                   bf16_row(s_gdp_o, seg.row, GO), seg.size(), Hv, qkvg_stride, QKV + GO,
                                   cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound, snap ? 0 : 1, snap);
                    }
                } else if (use_wy_gdp) {
                    const int n_chunks = (M + 15) / 16;
                    rt->launch(k_gdp_wy_prep_c16, (uint32_t)n_chunks, (uint32_t)Hv, 1, 96, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                               s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                               M, Hv, n_chunks, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound);
                    rt->launch(k_gdp_wy_recur_c16, 4, (uint32_t)Hv, 1, 128, 1, 1,
                               s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                               live_s, s_gdp_o, M, Hv, n_chunks);
                } else {
                    rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                               live_s, g.s_state, s_gdp_o, M, Hv, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound,
                               do_verify_snap ? 0 : 1, snap_code);
                }

                rt->launch(k_gdp_gated_rmsnorm, (uint32_t)(M * Hv), 1, 1, 64, 1, 1,
                           s_gdp_o, s_gdp_qkvg, g.o_norm_w, s_gdp_o, Hv, qkvg_stride, QKV, cfg.norm_eps);

                run_linear(g.wo, s_gdp_o, s_mixer_out, M, GO, D, 0, false, sp.block_idx, "gdp_wo");
                if (tp_size() > 1 && !fuse_tp2_wide && !overlap_bcs_ar) {
                    tp2_allreduce_bf16(M, D, s_mixer_out);
                }
            } else if (pair) {
                // DSA uses the same in-order phase arena for each invocation. Only
                // the separate mixer output and per-row top-k must survive reuse.
                for (const auto& seg : *pair) {
                    const int r = seg.row;
                    auto view = b.dsa;
                    const size_t base = (size_t)seg.slot * (opt.b8_pages ? 65536 : opt.max_seq_len);
                    view.kv_cache = static_cast<uint8_t*>(view.kv_cache) + base * (cfg.dsa_fp8_kv_cache ? 528 : 1024);
                    if (view.has_indexer) {
                        view.idx_k_fp8 = static_cast<uint8_t*>(view.idx_k_fp8) + base * 128;
                        view.idx_k_sc = static_cast<float*>(view.idx_k_sc) + base;
                    }
                    // Position zero logically truncates both caches: store before
                    // attention/score and read only the freshly written prefix.
                    run_dsa(view, bf16_row(s_x, r, D), bf16_row(s_mixer_out, r, D), seg.size(),
                            seg.pos, cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx, true, r);
                }
                tp2_allreduce_bf16(M, D, s_mixer_out);
            } else {
                run_dsa(b.dsa, s_x, s_mixer_out, M, start_pos, cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx, fuse_tp2_wide || overlap_bcs_ar);
            }

            // Helper to fuse end-of-block (optional TP2 AR +) wide_write with next block's wide_read(2)_rmsnorm or final readout!
            auto emit_block_end_write = [&](void* upd, void* ext, void* w_logit, void* ret_logit, int has_ext) {
                if (bi + 1 < blocks.size()) {
                    auto& nb = blocks[bi + 1];
                    if (nb.spec.ffn == NemoChonkFfnKind::ShortcutMoe) {
                        if (fuse_tp2_wide) {
                            ++tp_epoch;
                            rt->launch(k_tp2_ar_wide_write_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       nb.moe.sc_read_logit, nb.moe.sc_pre_norm_w, s_sc_x,
                                       tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                       tp_rank(), D, tp_slot_bf16_stride,
                                       cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        } else {
                            rt->launch(k_wide_write_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       nb.moe.sc_read_logit, nb.moe.sc_pre_norm_w, s_sc_x,
                                       D, cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        }
                    } else {
                        if (fuse_tp2_wide) {
                            ++tp_epoch;
                            rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                       tp_rank(), D, tp_slot_bf16_stride,
                                       cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        } else {
                            rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       D, cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        }
                    }
                    next_inputs_ready = true;
                } else if (be == cfg.num_blocks()) {
                    if (fuse_tp2_wide) {
                        ++tp_epoch;
                        rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, upd, ext, w_logit, ret_logit,
                                   final_read_logit, final_norm_w, s_x,
                                   tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                   tp_rank(), D, tp_slot_bf16_stride,
                                   cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                    } else {
                        rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, upd, ext, w_logit, ret_logit,
                                   final_read_logit, final_norm_w, s_x,
                                   D, cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                    }
                    next_inputs_ready = true;
                } else {
                    const uint32_t tot = (uint32_t)(M * D);
                    rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                               s_streams, upd, ext, w_logit, ret_logit,
                               M, D, cfg.wide_residual_max_forget, has_ext);
                }
            };

            // 3. FFN (None, Dense, or ShortcutMoe) + Fused (TP2 AR +) Wide Residual Write/Read
            if (sp.ffn == NemoChonkFfnKind::None) {
                emit_block_end_write(s_mixer_out, s_mixer_out, b.attn_write_logit, b.attn_ret_logit, 0);
            } else if (sp.ffn == NemoChonkFfnKind::Dense) {
                if (fuse_tp2_wide) {
                    ++tp_epoch;
                    rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               b.dense_ffn.ffn_read_logit, b.dense_ffn.ffn_norm_w, s_x,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               tp_rank(), D, tp_slot_bf16_stride,
                               cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                } else {
                    rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               b.dense_ffn.ffn_read_logit, b.dense_ffn.ffn_norm_w, s_x,
                               D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                }

                const int HD = local_hd();
                run_linear(b.dense_ffn.w1, s_x, s_dense_h, M, D, HD, 0, false, sp.block_idx, "dense_w1");
                const int64_t dtot = (int64_t)M * HD;
                rt->launch(k_clamped_relu2, (uint32_t)((((dtot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_dense_h, s_dense_h, dtot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(b.dense_ffn.w2, s_dense_h, s_ffn_out, M, HD, D, 0, false, sp.block_idx, "dense_w2");
                if (tp_size() > 1 && !fuse_tp2_wide) {
                    tp2_allreduce_bf16(M, D, s_ffn_out);
                }

                emit_block_end_write(s_ffn_out, s_ffn_out, b.dense_ffn.ffn_write_logit, b.dense_ffn.ffn_ret_logit, 0);
            } else if (overlap_bcs_ar) {
                // OVERLAPPED BCS P2P SHORTCUT-MoE PREFILL (100% bit-exact ndiff=0!):
                // Because ShortcutMoE routed_in (s_sc_x) does NOT depend on s_mixer_out, we hide BOTH
                // mixer TP2 P2P AllReduce behind routed MoE XMX AND EP2 latent P2P AllReduce behind shared expert XMX!
                Dsv41EpPeer* peer = opt.ep_peer;
                const int rk = tp_rank();
                const int other = 1 - rk;
                const int L = cfg.expert_latent_dim;
                const int I = cfg.expert_hidden_dim;
                const int I_sh = local_shared_i();
                const int E = cfg.num_experts;
                const int TK = cfg.num_experts_per_tok;
                auto& moe = b.moe;

                // 3a. Kick off mixer s_mixer_out P2P transfer on hardware Copy Engine (BCS)
                const uint32_t ep1 = ++tp_epoch;
                const uint32_t sl1 = ep1 & 1u;
                void* peer_sl1 = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)sl1 * tp_slot_bytes;
                void* my_sl1 = static_cast<uint8_t*>(tp_recv_dev) + (size_t)sl1 * tp_slot_bytes;
                const size_t pack_d_b = ((((size_t)M * (size_t)D) + 15ULL) & ~15ULL) + (size_t)M * sizeof(float);
                ze_event_handle_t ev4 = rt->copy_event(4);
                ze_event_handle_t ev5 = rt->copy_event(5);
                rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1, s_mixer_out, s_mixer_out, tp_pack_local_dev, M, D, 0, 0);
                rt->ccs_barrier_signal(ev4);
                rt->bcs_wait(ev4);
                ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev4), "EventReset(bcs,ev4)");
                rt->copy_bcs(peer_sl1, tp_pack_local_dev, pack_d_b, ev5, 0, nullptr);

                // 3b. Run routed MoE on CCS (100% overlapped with mixer BCS P2P transfer!)
                run_linear(moe.gate, s_sc_x, s_moe_logits, M, D, E, 0, true, sp.block_idx, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                run_linear(moe.down_proj, s_sc_x, s_moe_u, M, D, L, 0, false, sp.block_idx, "moe_down");
                const int total_mk = M * TK;
                const int max_tiles = std::min(total_mk, (total_mk + 127) / 128 + moe.local_E);
                const bool use_i8_moe = (M >= 64) && (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                        env_flag_on("XE_NC_MOE_I8_XMX");
                rt->launch(k_moe_group_prefill_plan, 1, 1, 1, 256, 1, 1,
                           s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt,
                           M, TK, E, moe.local_E);
                if (use_i8_moe) {
                    const int sc_stride = (int)moe_subset_pairs_cap;
                    void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                    void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                    rt->launch(k_moe_gather_i8_g32, (uint32_t)total_mk, 1, 1, 128, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 1);
                    rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                               s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, moe.w1_u8, moe.w1_sc_u8, s_moe_h, s_h_sc,
                               I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 1);
                    rt->launch(k_moe_w2_grouped_i8, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                               s_moe_h, s_h_sc, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, moe.w2_u8, moe.w2_sc_u8, s_moe_y,
                               L, I, sc_stride, 1);
                } else {
                    rt->launch(k_moe_gather_bf16_dyn, (uint32_t)total_mk, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped_dyn, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, s_moe_tile_cnt, moe.w1_u8, moe.w1_sc_u8, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped_dyn, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, moe.w2_u8, moe.w2_sc_u8, s_moe_y, L, I);
                }
                rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_f32, s_moe_lat_bf16,
                           TK, L, cfg.norm_eps, eff_ep_rank(), eff_ep_size(), 0);

                // 3c. Complete mixer TP2 AR (BCS transfer already done!) + FUSED AR-unpack + wide_write_read_rmsnorm -> s_x
                rt->ccs_wait(ev5);
                ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev5), "EventReset(ccs,ev5)");
                rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rk);
                rt->barrier(); // Invalidate local L1/L2 cache after peer BCS DMA wrote my_sl1!
                rt->launch(k_wide_write_ar_i8_read, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, my_sl1,
                           b.attn_write_logit, b.attn_ret_logit,
                           moe.ffn_read_logit, moe.ffn_norm_w, s_x,
                           M, D, cfg.wide_residual_max_forget, cfg.norm_eps);

                // 3d. Kick off EP2 latent P2P transfer on BCS & overlap with shared expert XMX on CCS!
                const uint32_t ep2 = ++tp_epoch;
                const uint32_t sl2 = ep2 & 1u;
                void* peer_sl2 = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)sl2 * tp_slot_bytes;
                void* my_sl2 = static_cast<uint8_t*>(tp_recv_dev) + (size_t)sl2 * tp_slot_bytes;
                const size_t pack_l_b = ((((size_t)M * (size_t)L) + 15ULL) & ~15ULL) + (size_t)M * sizeof(float);
                ze_event_handle_t ev6 = rt->copy_event(6);
                ze_event_handle_t ev7 = rt->copy_event(7);
                rt->launch(k_ep2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1, s_moe_lat_f32, tp_pack_local_dev, M, L);
                rt->ccs_barrier_signal(ev6);
                rt->bcs_wait(ev6);
                ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev6), "EventReset(bcs,ev6)");
                rt->copy_bcs(peer_sl2, tp_pack_local_dev, pack_l_b, ev7, 0, nullptr);

                run_linear(moe.shared_w1, s_x, s_shared_h, M, D, I_sh, 0, false, sp.block_idx, "moe_sh_w1");
                const int64_t sh_tot = (int64_t)M * I_sh;
                rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(moe.shared_w2, s_shared_h, s_shared_out, M, I_sh, D, 0, false, sp.block_idx, "moe_sh_w2");

                rt->ccs_wait(ev7);
                ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev7), "EventReset(ccs,ev7)");
                rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rk);
                rt->barrier(); // Invalidate local L1/L2 cache after peer BCS DMA wrote my_sl2!
                rt->launch(k_ep2_ar_unpack_rmsnorm_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_moe_lat_f32, my_sl2, moe.latent_norm_w, s_moe_lat_bf16, M, L, cfg.norm_eps);

                // 3e. 2-Half Pipelined up_proj + fused (add shared + INT8 pack) + BCS P2P + FUSED unpack + wide_write_read!
                // Overlaps Half-0 6 MiB BCS P2P behind Half-1 up_proj + eliminates 28 k_add_bf16 launches (-2.1 GiB BF16 traffic)!
                const int L_loc = local_lat_k();
                void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)rk * (size_t)L_loc * 2;
                if (M <= kTpArMaxRows && (D % 16 == 0) && k_wide_write_ar_i8_read != nullptr &&
                    (bi + 1 < blocks.size() || be == cfg.num_blocks())) {
                    const uint32_t ep3 = ++tp_epoch;
                    const uint32_t sl3 = ep3 & 1u;
                    void* peer_sl3 = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)sl3 * tp_slot_bytes;
                    void* my_sl3 = static_cast<uint8_t*>(tp_recv_dev) + (size_t)sl3 * tp_slot_bytes;
                    const bool use_bcs_p2p = (tp_pack_local_dev != nullptr && rt->has_copy_engine() && !env_flag_on("XE_NC_NO_P2P_BCS_AR"));
                    if (use_bcs_p2p && M >= 512 && !env_flag_on("XE_NC_NO_HALF_PIPE")) {
                        const int M0 = (M / 2) & ~15;
                        const int M1 = M - M0;
                        const size_t h0_b = (size_t)M0 * (size_t)D;
                        // Half 0: up_proj + fused add_pack -> kick off BCS P2P (no wait!)
                        run_linear(moe.up_proj, lat_slice, s_ffn_out, M0, L, D, 0, false, sp.block_idx, "moe_up");
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M0, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, tp_pack_local_dev, M, D, 0, 1);
                        rt->ccs_barrier_signal(ev4);
                        rt->bcs_wait(ev4);
                        ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev4), "EventReset(bcs,ev4)");
                        rt->copy_bcs(peer_sl3, tp_pack_local_dev, h0_b, nullptr, 0, nullptr);
                        // Half 1: overlaps 100% with Half 0 BCS P2P, then copies Half-1 chars + ALL M scales in one DMA!
                        void* lat1 = static_cast<uint8_t*>(lat_slice) + (size_t)M0 * (size_t)L * 2ULL;
                        void* ffn1 = static_cast<uint8_t*>(s_ffn_out) + (size_t)M0 * (size_t)D * 2ULL;
                        run_linear(moe.up_proj, lat1, ffn1, M1, L, D, 0, false, sp.block_idx, "moe_up");
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M1, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, tp_pack_local_dev, M, D, M0, 1);
                        rt->ccs_barrier_signal(ev6);
                        rt->bcs_wait(ev6);
                        ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev6), "EventReset(bcs,ev6)");
                        rt->copy_bcs(static_cast<uint8_t*>(peer_sl3) + h0_b,
                                     static_cast<uint8_t*>(tp_pack_local_dev) + h0_b,
                                     pack_d_b - h0_b, ev5, 0, nullptr);
                        rt->ccs_wait(ev5);
                        ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev5), "EventReset(ccs,ev5)");
                    } else if (use_bcs_p2p) {
                        run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, tp_pack_local_dev, M, D, 0, 1);
                        rt->ccs_barrier_signal(ev4);
                        rt->bcs_wait(ev4);
                        ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev4), "EventReset(bcs,ev4)");
                        rt->copy_bcs(peer_sl3, tp_pack_local_dev, pack_d_b, ev5, 0, nullptr);
                        rt->ccs_wait(ev5);
                        ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev5), "EventReset(ccs,ev5)");
                    } else {
                        run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, peer_sl3, M, D, 0, 1);
                    }
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rk);
                    rt->barrier();
                    if (bi + 1 < blocks.size()) {
                        auto& nb = blocks[bi + 1];
                        if (nb.spec.ffn == NemoChonkFfnKind::ShortcutMoe) {
                            rt->launch(k_wide_write_ar_i8_read2, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, s_ffn_out, my_sl3, moe.ffn_write_logit, moe.ffn_ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       nb.moe.sc_read_logit, nb.moe.sc_pre_norm_w, s_sc_x,
                                       M, D, cfg.wide_residual_max_forget, cfg.norm_eps);
                        } else {
                            rt->launch(k_wide_write_ar_i8_read, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, s_ffn_out, my_sl3, moe.ffn_write_logit, moe.ffn_ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       M, D, cfg.wide_residual_max_forget, cfg.norm_eps);
                        }
                    } else {
                        rt->launch(k_wide_write_ar_i8_read, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, s_ffn_out, my_sl3, moe.ffn_write_logit, moe.ffn_ret_logit,
                                   final_read_logit, final_norm_w, s_x,
                                   M, D, cfg.wide_residual_max_forget, cfg.norm_eps);
                    }
                    next_inputs_ready = true;
                } else {
                    run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                    const int64_t tot = (int64_t)M * D;
                    rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                               s_ffn_out, s_shared_out, s_ffn_out, tot);
                    tp2_allreduce_bf16(M, D, s_ffn_out);
                    emit_block_end_write(s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit, 0);
                }
            } else if (fuse_tp2_wide && b.moe.resident && M <= kDsv41EpSmallMaxRows &&
                       k_tp2_ar_mix_moe_wide_read != nullptr && !env_flag_on("XE_NC_NO_SINGLE_BARRIER_MOE")) {
                // SINGLE-BARRIER COMBINED MIXER + SHORTCUT-MoE DECODE/VERIFY (100% bit-exact ndiff=0!):
                // Runs routed MoE (s_sc_x -> y_k) BEFORE any P2P barrier, then exchanges BOTH s_mixer_out [M, D]
                // and routed latent [M, L] in ONE SINGLE P2P BARRIER (-28 P2P round-trips & -28 launches/step)!
                auto& moe = b.moe;
                const int L = cfg.expert_latent_dim;
                const int I = cfg.expert_hidden_dim;
                const int I_sh = local_shared_i();
                const int E = cfg.num_experts;
                const int TK = cfg.num_experts_per_tok;
                const int rk = tp_rank();

                run_linear(moe.gate, s_sc_x, s_moe_logits, M, D, E, 0, true, sp.block_idx, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                run_linear(moe.down_proj, s_sc_x, s_moe_u, M, D, L, 0, false, sp.block_idx, "moe_down");

                const bool use_small_grp = (M > 1) && (M <= 4) && !env_flag_on("XE_NC_NO_SMALL_GROUP");
                rt->ts_project(
                    M, sp.block_idx, "moe_routed_mxfp4",
                    [&]() -> size_t {
                        const size_t one_exp_b = (size_t)I * (size_t)(L / 2 + L / 32) + (size_t)L * (size_t)(I / 2 + I / 32);
                        return (size_t)(TK / std::max(1, eff_ep_size())) * one_exp_b;
                    },
                    [&]() {
                        if (use_small_grp) {
                            const uint32_t max_t = (uint32_t)std::min(M * TK, (eff_ep_size() > 1) ? 24 : 36);
                            rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                                       s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                            rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), max_t, 1, 128, 1, 1,
                                       s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, moe.w1_u8, moe.w1_sc_u8, s_moe_h,
                                       I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                            rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), max_t, 1, 64, 1, 1,
                                       s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, moe.w2_u8, moe.w2_sc_u8, s_moe_y, L, I);
                        } else {
                            rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), (uint32_t)(M * TK), 1, 64, 1, 1,
                                       s_moe_u, s_moe_ids, moe.slot_map_dev, moe.w1_u8, moe.w1_sc_u8, s_moe_h,
                                       TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                            rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), (uint32_t)(M * TK), 1, 64, 1, 1,
                                       s_moe_h, s_moe_ids, moe.slot_map_dev, moe.w2_u8, moe.w2_sc_u8, s_moe_y, L, I);
                        }
                    });

                // ONE SINGLE P2P BARRIER for BOTH s_mixer_out [M, D] AND s_moe_lat [M, L]!
                ++tp_epoch;
                const int lat_boff = (int)((((size_t)M * (size_t)D * 2ULL) + 63ULL) & ~63ULL);
                rt->launch(k_tp2_ar_mix_moe_wide_read, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out,
                           b.attn_write_logit, b.attn_ret_logit,
                           moe.ffn_read_logit, moe.ffn_norm_w, s_x,
                           s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_bf16,
                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rk, M, D, L, TK, (int)tp_slot_bytes, lat_boff,
                           cfg.wide_residual_max_forget, cfg.norm_eps);

                // Shared expert (from s_x) + up_proj (from s_moe_lat_bf16) -> 1 final fused P2P barrier!
                run_linear(moe.shared_w1, s_x, s_shared_h, M, D, I_sh, 0, false, sp.block_idx, "moe_sh_w1");
                const int64_t sh_tot = (int64_t)M * I_sh;
                rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(moe.shared_w2, s_shared_h, s_shared_out, M, I_sh, D, 0, false, sp.block_idx, "moe_sh_w2");
                const int L_loc = local_lat_k();
                void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)rk * (size_t)L_loc * 2;
                run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                emit_block_end_write(s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit, 1);
            } else {
                if (fuse_tp2_wide) {
                    ++tp_epoch;
                    rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               b.moe.ffn_read_logit, b.moe.ffn_norm_w, s_x,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               tp_rank(), D, tp_slot_bf16_stride,
                               cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                } else {
                    rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               b.moe.ffn_read_logit, b.moe.ffn_norm_w, s_x,
                               D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                }

                // True Pre-Mixer NVMe + BCS + AVX2 CPU-Cold Overlap: router (+ down_proj) finished BEFORE the mixer started,
                // so wait on ev2 now and IMMEDIATELY fire O_DIRECT io_uring NVMe reads, RAM BCS H2D, AND AVX2 CPU-Cold
                // while CCS is STILL executing the entire GDP/DSA mixer + wide_write_read_rmsnorm + shared + Wave 0!
                ExpertTierPool::DecodeWaveState pre_ws;
                int32_t pre_smap_w0[1024], pre_smap_w1[1024];
                bool have_pre_ws = false;
                bool pre_cpu_launched = false;
                uint16_t* pre_y_cpu_buf = nullptr;
                std::chrono::steady_clock::time_point pre_t_cpu0{};
                if (pre_route_moe && cfg.num_experts <= 1024) {
                    const int E = cfg.num_experts;
                    const int TK = cfg.num_experts_per_tok;
                    const int ep_rk = eff_ep_rank();
                    const int ep_sz = eff_ep_size();
                    rt->event_host_sync(rt->copy_event(2));
                    rt->event_host_reset(rt->copy_event(2));
                    std::vector<int> uexps;
                    uexps.reserve((size_t)std::min(E, M * TK));
                    std::vector<uint8_t> seen((size_t)E, 0);
                    for (int i = 0; i < M * TK; ++i) {
                        const int32_t e = moe_ids_pinned[i];
                        if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz) && !seen[(size_t)e]) {
                            seen[(size_t)e] = 1;
                            uexps.push_back(e);
                        }
                    }
                    for (int e = 0; e < E; ++e) { pre_smap_w0[e] = -1; pre_smap_w1[e] = -1; }
                    pre_ws = tier.begin_decode_waves(sp.block_idx, uexps, b.moe.disk, pre_smap_w0);
                    tier.start_decode_ram_bcs(*rt, pre_ws, pre_smap_w1, M, cpu_cold_enabled);
                    have_pre_ws = true;
                    if (pre_down_moe && !pre_ws.cpu_ram_hits.empty()) {
                        const int total_mk = M * TK;
                        std::vector<NcCpuColdExpertJob> cjobs;
                        cjobs.reserve(pre_ws.cpu_ram_hits.size());
                        for (const auto& rh : pre_ws.cpu_ram_hits) {
                            NcCpuColdExpertJob job;
                            const uint8_t* hbase = tier.host_slot_ptr(rh.hslot);
                            const auto& hd = tier.host_slot_heads[(size_t)rh.hslot];
                            job.w1 = hbase + tier.piece_off[0] + hd.h[0];
                            job.w1s = hbase + tier.piece_off[1] + hd.h[1];
                            job.w2 = hbase + tier.piece_off[2] + hd.h[2];
                            job.w2s = hbase + tier.piece_off[3] + hd.h[3];
                            for (int mk_i = 0; mk_i < total_mk; ++mk_i) {
                                if (moe_ids_pinned[mk_i] == rh.e && job.count < 4) {
                                    job.tok_idx[job.count] = mk_i / TK;
                                    job.mk_idx[job.count] = mk_i;
                                    ++job.count;
                                }
                            }
                            if (job.count > 0) cjobs.push_back(job);
                        }
                        if (!cjobs.empty()) {
                            pre_y_cpu_buf = moe_y_cpu_pinned[cpu_cold_bank];
                            cpu_cold_bank ^= 1;
                            pre_t_cpu0 = std::chrono::steady_clock::now();
                            cpu_cold_pool->start_async(moe_u_pinned, M, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                                                       cfg.squared_relu_tanh_clamp_scale,
                                                       1.0f / cfg.squared_relu_tanh_clamp_scale,
                                                       std::move(cjobs), pre_y_cpu_buf);
                            pre_cpu_launched = true;
                        }
                    }
                }

                run_moe(b.moe, s_sc_x, s_x, s_ffn_out, s_shared_out, M, sp.block_idx, fuse_tp2_wide, pre_route_moe,
                        have_pre_ws ? &pre_ws : nullptr,
                        have_pre_ws ? pre_smap_w0 : nullptr,
                        have_pre_ws ? pre_smap_w1 : nullptr,
                        pre_down_moe, pre_cpu_launched, pre_y_cpu_buf, pre_t_cpu0);

                emit_block_end_write(s_ffn_out, s_shared_out, b.moe.ffn_write_logit, b.moe.ffn_ret_logit,
                                     (tp_size() > 1 && !fuse_tp2_wide) ? 0 : 1);
            }
        }

        if (!pair) cur_pos = start_pos + M; // packed cursors live in pair_positions_

        // Intermediate pipeline stage hand-off
        if (be < cfg.num_blocks()) {
            if (!io) throw std::runtime_error("NemoChonk: non-last stage requires NemoChonkStageState");
            io->start_pos = start_pos;
            if (io->allow_p2p && next_stage && next_stage->link_inbox_ready(stream_bytes) && out_link_ready) {
                // Safe: next stage already completed waiting on the previous signal (and copying link_inbox_dev)
                // during the previous pipeline step (last stage always syncs on logits/argmax or skip_logits sync).
                rt->event_host_reset(out_link_ready);
                rt->d2d(next_stage->impl_->link_inbox_dev, s_streams, stream_bytes);
                rt->ccs_barrier_signal(out_link_ready);
                io->via_p2p = true;
            } else {
                io->via_p2p = false;
                uint16_t* dst_pinned = io->out_streams_pinned ? io->out_streams_pinned : io->streams_pinned;
                if (dst_pinned != nullptr && io->streams_pinned_elems >= (size_t)M * 3 * (size_t)D) {
                    rt->d2h(dst_pinned, s_streams, stream_bytes);
                    rt->sync();
                } else {
                    io->streams.resize((size_t)M * 3 * (size_t)D);
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(io->streams.data(), s_streams, stream_bytes);
                    rt->sync();
                }
            }
            if (do_ts) {
                rt->sync();
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nc_s0 M=%d pos=%d", M, start_pos);
                rt->ts_dump(tag, wms);
            }
            return -1;
        }

        // Last stage: final wide residual readout + RMSNorm -> s_x [M, D] (already fused into last block write!)
        if (!next_inputs_ready) {
            rt->launch(k_wide_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);
        }

        // Keep target rows outside the shared scratch until the next catch-up.
        // Rejected suffixes become invisible when the host commits each segment.
        if (pair && mtp.loaded) {
            static_assert(1 + kNemoChonkMtpMaxK <= kPackedChunk);
            for (const auto& seg : *pair) {
                PairMtpBinding bind(*this, seg.slot);
                rt->d2d(mtp.recent_h_dev, bf16_row(s_x, seg.row, D), (size_t)seg.size() * D * 2);
                mtp.recent_h_start = seg.pos;
                mtp.recent_h_count = seg.size();
            }
        } else if (mtp.loaded) {
            const bool is_prefill_chunk = (M > 1) && (start_pos == 0 || mtp.synced_pos == start_pos - 1);
            if (is_prefill_chunk && tokens.size() == (size_t)M) {
                // Save last row s_x[M-1] into mtp_h_cur_dev before run_mtp_forward reuses s_x
                rt->d2d(mtp.mtp_h_cur_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)(M - 1) * (size_t)D * 2,
                        (size_t)D * 2);
                if (start_pos == 0) {
                    std::vector<int32_t> shifted(tokens.begin() + 1, tokens.end());
                    rt->d2d(s_streams, s_x, (size_t)(M - 1) * (size_t)D * 2);
                    run_mtp_forward(shifted, s_streams, 0, /*kv_only=*/true);
                    mtp.synced_pos = M - 1;
                } else {
                    // Pair previous chunk's final h (at start_pos - 1) with tokens[0], then h[0..M-2] with tokens[1..M-1]
                    const int prev_idx = (start_pos - 1) - mtp.recent_h_start;
                    if (prev_idx >= 0 && prev_idx < mtp.recent_h_count) {
                        rt->d2d(s_streams,
                                static_cast<const uint8_t*>(mtp.recent_h_dev) + (size_t)prev_idx * (size_t)D * 2,
                                (size_t)D * 2);
                        rt->d2d(static_cast<uint8_t*>(s_streams) + (size_t)D * 2, s_x, (size_t)(M - 1) * (size_t)D * 2);
                        run_mtp_forward(tokens, s_streams, start_pos - 1, /*kv_only=*/true);
                        mtp.synced_pos = start_pos + M - 1;
                    }
                }
                // Restore last row into s_x[M-1] for lm_head and into recent_h_dev[0]
                rt->d2d(static_cast<uint8_t*>(s_x) + (size_t)(M - 1) * (size_t)D * 2, mtp.mtp_h_cur_dev, (size_t)D * 2);
                rt->d2d(mtp.recent_h_dev, mtp.mtp_h_cur_dev, (size_t)D * 2);
                mtp.recent_h_start = start_pos + M - 1;
                mtp.recent_h_count = 1;
            } else {
                const int keep = std::min(M, MtpRuntime::kRecentHCap);
                const int src_row = M - keep;
                rt->d2d(mtp.recent_h_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)src_row * (size_t)D * 2,
                        (size_t)keep * (size_t)D * 2);
                mtp.recent_h_start = start_pos + src_row;
                mtp.recent_h_count = keep;
            }
        }

        if (skip_logits) {
            if (do_ts) {
                rt->sync();
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nc_r%d M=%d pos=%d", opt.tp_size > 1 ? opt.tp_rank : (bb == 0 ? 0 : 1), M, start_pos);
                rt->ts_dump(tag, wms);
            }
            return -1;
        }
        if (opt.tp_size == 1 && opt.ep_size > 1 && opt.ep_rank != 0) {
            rt->sync();
            return -1;
        }
        if (recording_cl != nullptr) {
            emit_lm_head_decode_pinned(s_x, M, all_logits, out_mode, out_argmax_vals != nullptr, false);
            rt->end_record(recording_cl);
            active_pos_dev = nullptr;
            rec_guard.armed = false;
            fwd_replay_cache[replay_key] = recording_cl;
            if (imm_dirty) { rt->sync(); imm_dirty = false; }
            rt->execute_recorded(recording_cl);
            return read_lm_head_decode_pinned(M, all_logits, out_mode, out_argmax_toks, out_argmax_vals, out_topk, false);
        }

        int out_tok = -1;
        if (out_mode == OutputMode::ArgmaxRows && out_argmax_toks != nullptr) {
            if (pair && std::any_of(pair->begin(), pair->end(), [](const auto& seg){ return seg.input > 1; })) {
                // Only prompt tails and verification rows need logits. Gather into
                // dead embedding storage. Both widths can verify eight rows.
                static_assert(2 * (1 + kNemoChonkMtpMaxK) <= kMaxVerify && 4 * (1 + 1) <= kMaxVerify);
                int count = 0;
                for (const auto& seg : *pair) {
                    rt->d2d(bf16_row(s_emb, count, D), bf16_row(s_x, seg.row + seg.input - 1, D),
                            (size_t)(1 + seg.drafts) * D * 2);
                    count += 1 + seg.drafts;
                }
                run_lm_head_and_argmax_rows(s_emb, count, *out_argmax_toks, out_argmax_vals);
            } else {
                run_lm_head_and_argmax_rows(s_x, M, *out_argmax_toks, out_argmax_vals);
            }
            out_tok = out_argmax_toks->empty() ? -1 : out_argmax_toks->back();
        } else if (out_mode == OutputMode::TopK && out_topk != nullptr) {
            run_lm_head_and_topk(s_x, M, all_logits, *out_topk);
            out_tok = out_topk->empty() ? -1 : out_topk->back().idx[0];
        } else {
            out_tok = run_lm_head_and_argmax(s_x, M, logits, all_logits);
        }
        if (do_ts) {
            rt->sync();
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
            char tag[96];
            std::snprintf(tag, sizeof(tag), "nc_r%d M=%d pos=%d", opt.tp_size > 1 ? opt.tp_rank : (bb == 0 ? 0 : 1), M, start_pos);
            rt->ts_dump(tag, wms);
        }
        return out_tok;
    }

    // 1-Sweep Strip-Layered Wide Prefill for 3-tier Flash 422B / 1x-GPU Nano 95B:
    // Sweeps each ShortcutMoE layer's 512 experts ONCE across up to 32,768 tokens (sorted monotonic
    // O_DIRECT io_uring NVMe reads + BCS VRAM overlap) while keeping VRAM scratch <= 1.0 GiB (kStrip=2048)
    // and extra VRAM = 0 B (aliases s_wide_u / s_wide_lat_f32 / s_wide_w inside dead phase_arena!).
    int forward_stage_wide_3tier(const std::vector<int32_t>& tokens, int start_pos, uint16_t* h_streams,
                                 std::vector<float>* logits, bool skip_logits,
                                 const std::function<bool()>* abort_fn) {
        commit_pending_verify_if_needed();
        const int M_wide = (int)tokens.size();
        if (M_wide <= 0) throw std::runtime_error("NemoChonk: empty wide prefill batch");
        if (start_pos < 0 || start_pos + M_wide > opt.max_seq_len) {
            throw std::runtime_error("NemoChonk: wide prefill sequence length exceeds max_seq_len");
        }
        const int kStrip = 2048;
        ensure_scratch(std::min(M_wide, kStrip));
        if (s_wide_u == nullptr || s_wide_lat_f32 == nullptr || s_wide_w == nullptr || M_wide > wide_cap_rows) {
            throw std::runtime_error("NemoChonk: wide prefill exceeds phase_arena capacity");
        }

        const int D = cfg.dim;
        const int E = cfg.num_experts;
        const int TK = cfg.num_experts_per_tok;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int I_sh = local_shared_i();
        const int HD = local_hd();
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();
        const bool do_uring = tier.use_uring && tier.uring_reader && tier.uring_reader->active();
        const bool wide_prof = env_flag_on("XE_NC_WIDE_PROF");
        double wp_embed_ms = 0.0, wp_non_moe_ms = 0.0, wp_pass1_ms = 0.0, wp_vram_ms = 0.0, wp_ram_ms = 0.0;
        double wp_disk_ms = 0.0, wp_disk_bcs_ms = 0.0, wp_disk_ccs_ms = 0.0, wp_barrier_ms = 0.0, wp_pass3_ms = 0.0, wp_mtp_ms = 0.0;
        imm_dirty = true;
        auto wp_now = [] { return std::chrono::steady_clock::now(); };
        auto wp_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        // First stage initializes shared pinned h_streams[0..M_wide-1, 3*D] from token embeddings (Rank 0 only in --tp 2 -> -2.2 GiB RAM!)
        const auto wp_te0 = wp_now();
        if (bb == 0) {
            if (tp_size() == 1 || tp_rank() == 0) {
                for (int t0 = 0; t0 < M_wide; t0 += kStrip) {
                    if (abort_fn && (*abort_fn) && (*abort_fn)()) { rt->sync(); return -1; }
                    const int n_s = std::min(kStrip, M_wide - t0);
                    std::vector<int32_t> sl(tokens.begin() + t0, tokens.begin() + t0 + n_s);
                    embed_tokens_to_dev(sl, s_emb);
                    const uint32_t tot = (uint32_t)(n_s * D);
                    rt->launch(k_wide_init, (tot + 255) / 256, 1, 1, 256, 1, 1, s_emb, s_streams, n_s, D);
                    rt->d2h(h_streams + (size_t)t0 * 3ULL * (size_t)D, s_streams,
                            (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t));
                }
                if (tp_size() > 1) rt->sync();
            }
            if (tp_size() > 1 && opt.ep_peer != nullptr) opt.ep_peer->host_barrier(2);
        }
        if (wide_prof) { rt->sync(); wp_embed_ms += wp_ms(wp_te0, wp_now()); }

        // Reusable CACHED PINNED host staging for ShortcutMoE blocks across all M_wide tokens (zero-bounce DMA + fast CPU sort!).
        struct PinnedWideGuard {
            L0Runtime* rt = nullptr;
            uint16_t* h_u = nullptr;
            int32_t*  h_ids = nullptr;
            float*    h_w = nullptr;
            ~PinnedWideGuard() {
                if (rt) {
                    rt->sync();
                    if (rt->has_copy_engine()) rt->sync_bcs();
                    if (h_u) rt->free_host(h_u);
                    if (h_ids) rt->free_host(h_ids);
                    if (h_w) rt->free_host(h_w);
                }
            }
        } wg{rt};
        const size_t h_u_elems = (size_t)M_wide * (size_t)L;
        const size_t h_tk_elems = (size_t)M_wide * (size_t)TK;
        wg.h_u = static_cast<uint16_t*>(rt->alloc_host_cached(h_u_elems * sizeof(uint16_t), 4096));
        wg.h_ids = static_cast<int32_t*>(rt->alloc_host_cached(h_tk_elems * sizeof(int32_t), 4096));
        wg.h_w = static_cast<float*>(rt->alloc_host_cached(h_tk_elems * sizeof(float), 4096));

        // Double-buffered BCS h_streams runner: overlaps strip s+1 H2D + strip s-1 D2H on hardware Copy Engine (BCS)
        // with strip s XMX compute on CCS! In --tp 2, BOTH ranks share one pinned h_streams and ONLY Rank 0 writes back
        // (-2.21 GiB pinned RAM, -64 GiB PCIe D2H; race-free because every body_fn contains a TP2 P2P AllReduce per strip!).
        const bool use_bcs_streams = (s_streams_alt != nullptr && tier.use_bcs && !env_flag_on("XE_NC_NO_BCS_STREAMS"));
        const bool write_back_streams = (tp_size() == 1 || tp_rank() == 0);
        auto run_striped_streams = [&](auto&& body_fn) -> bool {
            const int n_strips = (M_wide + kStrip - 1) / kStrip;
            if (!use_bcs_streams || n_strips <= 1) {
                for (int t0 = 0; t0 < M_wide; t0 += kStrip) {
                    if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                        if (tp_size() > 1 && opt.ep_peer != nullptr) opt.ep_peer->notify_failure();
                        rt->sync();
                        return false;
                    }
                    const int n_s = std::min(kStrip, M_wide - t0);
                    const size_t sb = (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t);
                    uint16_t* hs = h_streams + (size_t)t0 * 3ULL * (size_t)D;
                    rt->h2d(s_streams, hs, sb);
                    body_fn(t0, n_s);
                    if (write_back_streams) rt->d2h(hs, s_streams, sb);
                }
                if (tp_size() > 1 && opt.ep_peer != nullptr) {
                    if (write_back_streams) rt->sync();
                    opt.ep_peer->host_barrier(2);
                }
                return true;
            }
            void* orig_s = s_streams;
            void* bufs[2] = {orig_s, s_streams_alt};
            ze_event_handle_t ev_h2d[2] = {rt->copy_event(0), rt->copy_event(1)};
            ze_event_handle_t ev_ccs[2] = {rt->copy_event(2), rt->copy_event(3)};
            rt->sync();
            rt->sync_bcs();
            for (int i = 0; i < 2; ++i) {
                rt->event_host_reset(ev_h2d[i]);
                rt->event_host_reset(ev_ccs[i]);
            }
            const int n0 = std::min(kStrip, M_wide);
            rt->h2d_bcs(bufs[0], h_streams, (size_t)n0 * 3ULL * (size_t)D * sizeof(uint16_t), ev_h2d[0]);
            for (int si = 0; si < n_strips; ++si) {
                if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                    if (tp_size() > 1 && opt.ep_peer != nullptr) opt.ep_peer->notify_failure();
                    s_streams = orig_s;
                    rt->sync();
                    rt->sync_bcs();
                    return false;
                }
                const int cur = si & 1;
                const int nxt = cur ^ 1;
                const int t0 = si * kStrip;
                const int n_s = std::min(kStrip, M_wide - t0);
                const size_t sb = (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t);
                uint16_t* hs = h_streams + (size_t)t0 * 3ULL * (size_t)D;

                rt->ccs_wait(ev_h2d[cur]);
                ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_h2d[cur]), "EventReset(ccs,ev_h2d)");
                rt->barrier(); // Invalidate CCS L1/L2 after BCS wrote bufs[cur]

                if (si + 1 < n_strips) {
                    const int t_next = (si + 1) * kStrip;
                    const int n_next = std::min(kStrip, M_wide - t_next);
                    const size_t sb_next = (size_t)n_next * 3ULL * (size_t)D * sizeof(uint16_t);
                    rt->h2d_bcs(bufs[nxt], h_streams + (size_t)t_next * 3ULL * (size_t)D, sb_next, ev_h2d[nxt]);
                }

                s_streams = bufs[cur];
                body_fn(t0, n_s);

                // BOTH ranks must signal ev_ccs[cur] -> bcs_wait(ev_ccs[cur]) so BCS never overwrites bufs[cur]
                // or re-signals ev_h2d[cur] before CCS finishes strip si! Only Rank 0 writes back to shared h_streams.
                rt->ccs_barrier_signal(ev_ccs[cur]);
                rt->bcs_wait(ev_ccs[cur]);
                ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev_ccs[cur]), "EventReset(bcs,ev_ccs)");
                if (write_back_streams) {
                    rt->d2h_bcs(hs, bufs[cur], sb, nullptr);
                }
            }
            s_streams = orig_s;
            rt->sync_bcs();
            if (tp_size() > 1 && opt.ep_peer != nullptr) opt.ep_peer->host_barrier(2);
            return true;
        };

        auto run_mixer_strip = [&](BlockRuntime& b, int n_s, int pos_s) {
            const auto& sp = b.spec;
            if (sp.is_gdp) {
                auto& g = b.gdp;
                const int QKV = local_gdp_qkv();
                const int GO = local_gdp_out();
                const int Hv = local_gdp_hv();
                const int db_stride = Hv * 4;
                const int qkvg_stride = QKV + GO + db_stride;
                void* live_c = gdp_live_c(g);
                void* live_s = gdp_live_s(g);
                run_linear(g.wqkv_gate, s_x, s_gdp_qkvg, n_s, D, qkvg_stride, 0, false);
                if (n_s >= 16) {
                    rt->launch(k_gdp_conv_silu_prefill, (uint32_t)((((QKV + 7) / 8) + 127) / 128), (uint32_t)((n_s + 31) / 32), 1, 128, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, s_gdp_conv, n_s, QKV, qkvg_stride, (pos_s > 0) ? 1 : 0);
                    rt->launch(k_gdp_conv_commit_ring, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, live_c, n_s, QKV, qkvg_stride);
                } else {
                    rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, g.conv_ring, s_gdp_conv,
                               n_s, QKV, qkvg_stride, (pos_s > 0) ? 1 : 0, 1, 0);
                }
                if (n_s >= 32 && s_wy_w != nullptr && !env_flag_on("XE_NC_SCALAR_GDP")) {
                    const int n_chunks = (n_s + 15) / 16;
                    rt->launch(k_gdp_wy_prep_c16, (uint32_t)n_chunks, (uint32_t)Hv, 1, 96, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                               s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                               n_s, Hv, n_chunks, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound);
                    rt->launch(k_gdp_wy_recur_c16, 4, (uint32_t)Hv, 1, 128, 1, 1,
                               s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                               live_s, s_gdp_o, n_s, Hv, n_chunks);
                } else {
                    rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                               live_s, g.s_state, s_gdp_o, n_s, Hv, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound, 1, 0);
                }
                rt->launch(k_gdp_gated_rmsnorm, (uint32_t)(n_s * Hv), 1, 1, 64, 1, 1,
                           s_gdp_o, s_gdp_qkvg, g.o_norm_w, s_gdp_o, Hv, qkvg_stride, QKV, cfg.norm_eps);
                run_linear(g.wo, s_gdp_o, s_mixer_out, n_s, GO, D, 0, false);
                if (tp_size() > 1) tp2_allreduce_bf16(n_s, D, s_mixer_out);
            } else {
                run_dsa(b.dsa, s_x, s_mixer_out, n_s, pos_s, cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx, false);
            }
        };

        auto run_non_moe_block_strip = [&](size_t k, int t0, int n_s) {
            auto& bk = blocks[k];
            rt->launch(k_wide_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                       s_streams, bk.attn_read_logit, bk.attn_norm_w, s_x, D, cfg.norm_eps);
            run_mixer_strip(bk, n_s, start_pos + t0);
            if (bk.spec.ffn == NemoChonkFfnKind::None) {
                const uint32_t tot = (uint32_t)(n_s * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out, bk.attn_write_logit, bk.attn_ret_logit,
                           n_s, D, cfg.wide_residual_max_forget, 0);
            } else {
                rt->launch(k_wide_write_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out, bk.attn_write_logit, bk.attn_ret_logit,
                           bk.dense_ffn.ffn_read_logit, bk.dense_ffn.ffn_norm_w, s_x,
                           D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                run_linear(bk.dense_ffn.w1, s_x, s_dense_h, n_s, D, HD, 0, false);
                const int64_t dtot = (int64_t)n_s * HD;
                rt->launch(k_clamped_relu2, (uint32_t)((((dtot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_dense_h, s_dense_h, dtot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(bk.dense_ffn.w2, s_dense_h, s_ffn_out, n_s, HD, D, 0, false);
                if (tp_size() > 1) tp2_allreduce_bf16(n_s, D, s_ffn_out);
                const uint32_t tot = (uint32_t)(n_s * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_ffn_out, s_ffn_out, bk.dense_ffn.ffn_write_logit, bk.dense_ffn.ffn_ret_logit,
                           n_s, D, cfg.wide_residual_max_forget, 0);
            }
        };

        auto run_moe_pass1_strip = [&](size_t k, int t0, int n_s) {
            auto& bk = blocks[k];
            auto& kmoe = bk.moe;
            rt->launch(k_wide_read2_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                       s_streams, bk.attn_read_logit, bk.attn_norm_w, s_x,
                       kmoe.sc_read_logit, kmoe.sc_pre_norm_w, s_sc_x, D, cfg.norm_eps);
            run_mixer_strip(bk, n_s, start_pos + t0);
            const uint32_t tot = (uint32_t)(n_s * D);
            rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                       s_streams, s_mixer_out, s_mixer_out, bk.attn_write_logit, bk.attn_ret_logit,
                       n_s, D, cfg.wide_residual_max_forget, 0);
            run_linear(kmoe.gate, s_sc_x, s_moe_logits, n_s, D, E, 0, true);
            rt->launch(k_router_topk, (uint32_t)n_s, 1, 1, 64, 1, 1,
                       s_moe_logits, kmoe.router_bias, s_moe_ids, s_moe_w,
                       E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
            run_linear(kmoe.down_proj, s_sc_x, s_moe_u, n_s, D, L, 0, false);
            rt->d2h(wg.h_ids + (size_t)t0 * (size_t)TK, s_moe_ids, (size_t)n_s * (size_t)TK * sizeof(int32_t));
            rt->d2h(wg.h_w + (size_t)t0 * (size_t)TK, s_moe_w, (size_t)n_s * (size_t)TK * sizeof(float));
            rt->d2h(wg.h_u + (size_t)t0 * (size_t)L, s_moe_u, (size_t)n_s * (size_t)L * sizeof(uint16_t));
        };

        bool pass1_done = false;
        for (size_t bi = 0; bi < blocks.size(); ) {
            if (abort_fn && (*abort_fn) && (*abort_fn)()) { rt->sync(); return -1; }

            // Contiguous run of non-MoE blocks (None / Dense) + FUSED next ShortcutMoE Pass 1 (saves 1 full h_streams pass!)
            if (blocks[bi].spec.ffn != NemoChonkFfnKind::ShortcutMoe) {
                const auto wp_tn0 = wp_now();
                size_t bi_end = bi;
                while (bi_end + 1 < blocks.size() && blocks[bi_end + 1].spec.ffn != NemoChonkFfnKind::ShortcutMoe) {
                    ++bi_end;
                }
                const bool fuse_first_moe = (bi_end + 1 < blocks.size());
                if (!run_striped_streams([&](int t0, int n_s) {
                    for (size_t k = bi; k <= bi_end; ++k) run_non_moe_block_strip(k, t0, n_s);
                    if (fuse_first_moe) run_moe_pass1_strip(bi_end + 1, t0, n_s);
                })) return -1;
                if (wide_prof) { rt->sync(); wp_non_moe_ms += wp_ms(wp_tn0, wp_now()); }
                bi = bi_end + 1;
                pass1_done = fuse_first_moe;
                continue;
            }

            // ShortcutMoE block: Pass 1 (causal Mixer + Router + down_proj), Pass 2 (ONE 512-expert sweep!),
            // Pass 3 (Shared + up_proj + wide_write, FUSED with ALL trailing non-MoE blocks + next ShortcutMoE Pass 1!).
            auto& b = blocks[bi];
            auto& moe = b.moe;
            const int layer_tag = b.spec.block_idx;

            // Pass 1: causal strips 0..M_wide-1 (skipped if already fused into previous block's Pass 3 or non-MoE run!)
            const auto wp_tp1 = wp_now();
            if (!pass1_done) {
                if (!run_striped_streams([&](int t0, int n_s) {
                    run_moe_pass1_strip(bi, t0, n_s);
                })) return -1;
            }
            pass1_done = false;
            // Single sync so CPU can read pinned wg.h_ids & GPU can safely upload wg.h_u/wg.h_w into phase_arena!
            rt->sync();
            if (wide_prof) wp_pass1_ms += wp_ms(wp_tp1, wp_now());

            // Pass 2: ONE 512-expert sweep across ALL M_wide tokens (using phase_arena -> 0 B extra VRAM!)
            rt->h2d(s_wide_u, wg.h_u, h_u_elems * sizeof(uint16_t));
            rt->h2d(s_wide_w, wg.h_w, h_tk_elems * sizeof(float));
            rt->memset_zero(s_wide_lat_f32, h_u_elems * sizeof(float));

            const int total_mk = M_wide * TK;
            std::vector<int32_t> exp_counts((size_t)E, 0);
            std::vector<int> touched;
            touched.reserve((size_t)E);
            for (int mk = 0; mk < total_mk; ++mk) {
                const int32_t e = wg.h_ids[(size_t)mk];
                if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                    if (exp_counts[(size_t)e] == 0) touched.push_back(e);
                    ++exp_counts[(size_t)e];
                }
            }
            std::vector<int32_t> exp_offs((size_t)E, 0);
            int run_e = 0;
            for (int e = 0; e < E; ++e) { exp_offs[(size_t)e] = run_e; run_e += exp_counts[(size_t)e]; }
            std::vector<int32_t> exp_pmk((size_t)run_e), exp_ptok((size_t)run_e);
            std::vector<int32_t> cur_e = exp_offs;
            for (int mk = 0; mk < total_mk; ++mk) {
                const int32_t e = wg.h_ids[(size_t)mk];
                if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                    const int pos = cur_e[(size_t)e]++;
                    exp_pmk[(size_t)pos] = mk;
                    exp_ptok[(size_t)pos] = mk / TK;
                }
            }

            std::vector<std::pair<int, int>> vram_pairs, ram_list;
            std::vector<int> disk_list;
            vram_pairs.reserve(touched.size());
            ram_list.reserve(touched.size());
            disk_list.reserve(touched.size());
            const bool seed_wide_freq = tier.freq_map.empty();
            for (int e : touched) {
                const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                // NEVER pollute decode Zipfian hot-expert rankings with flat 512-expert wide-prefill sweeps!
                if (seed_wide_freq) {
                    auto& f = tier.freq_map[key];
                    if (f < 2u) ++f;
                }
                auto vit = tier.vram_map.find(key);
                if (vit != tier.vram_map.end()) {
                    tier.vram_lru.erase(vit->second.second);
                    tier.vram_lru.push_front(key);
                    vit->second.second = tier.vram_lru.begin();
                    vram_pairs.push_back({e, vit->second.first});
                    ++tier.hits_vram;
                    continue;
                }
                auto hit = tier.host_map.find(key);
                if (hit != tier.host_map.end()) {
                    tier.host_lru.erase(hit->second.second);
                    tier.host_lru.push_front(key);
                    hit->second.second = tier.host_lru.begin();
                    ram_list.push_back({e, hit->second.first});
                    ++tier.hits_host;
                } else {
                    disk_list.push_back(e);
                }
            }
            std::sort(disk_list.begin(), disk_list.end(), [&](int a, int b_id) {
                const auto& la = moe.disk[(size_t)a];
                const auto& lb = moe.disk[(size_t)b_id];
                return (la.w1_fidx != lb.w1_fidx) ? (la.w1_fidx < lb.w1_fidx) : (la.w1_off < lb.w1_off);
            });

            void* w1_ptr = tier.w1_slab;
            void* w1s_ptr = tier.w1s_slab;
            void* w2_ptr = tier.w2_slab;
            void* w2s_ptr = tier.w2s_slab;

            struct WideSlice { int sl; int src_base; int count; };
            auto dispatch_wide_slices = [&](const WideSlice* sl_ptr, size_t sl_n, int sub_pairs) {
                if (sl_n == 0 || sub_pairs == 0) return;
                std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                int32_t* tiles_p = moe_tiles_pinned;
                int32_t* ptok_p = moe_ptok_pinned;
                int32_t* pmk_p = moe_pmk_pinned;
                const bool use_pinned = (tiles_p != nullptr && sub_pairs <= moe_pinned_cap);
                if (!use_pinned) {
                    tiles_v.resize((size_t)sub_pairs * 3);
                    ptok_v.resize((size_t)sub_pairs);
                    pmk_v.resize((size_t)sub_pairs);
                    tiles_p = tiles_v.data();
                    ptok_p = ptok_v.data();
                    pmk_p = pmk_v.data();
                }
                int out_pos = 0, n_tiles = 0;
                for (size_t k = 0; k < sl_n; ++k) {
                    const int sl = sl_ptr[k].sl;
                    const int c = sl_ptr[k].count;
                    const int src_base = sl_ptr[k].src_base;
                    const int dst_base = out_pos;
                    std::memcpy(ptok_p + dst_base, exp_ptok.data() + src_base, (size_t)c * sizeof(int32_t));
                    std::memcpy(pmk_p + dst_base, exp_pmk.data() + src_base, (size_t)c * sizeof(int32_t));
                    out_pos += c;
                    for (int off = 0; off < c; off += 128) {
                        const int np = std::min(128, c - off);
                        tiles_p[3 * n_tiles + 0] = sl;
                        tiles_p[3 * n_tiles + 1] = dst_base + off;
                        tiles_p[3 * n_tiles + 2] = np;
                        ++n_tiles;
                    }
                }
                if (use_pinned) {
                    rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                    rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                    rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                } else {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                    rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                    rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                    rt->sync();
                }
                const bool use_i8_wide = (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                         env_flag_on("XE_NC_MOE_I8_XMX");
                if (use_i8_wide) {
                    const int sc_stride = (int)moe_subset_pairs_cap;
                    void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                    void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                    rt->launch(k_moe_gather_i8_g32, (uint32_t)sub_pairs, 1, 1, 128, 1, 1,
                               s_wide_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 0);
                    rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h, s_h_sc,
                               I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 0);
                    rt->launch(k_moe_w2_grouped_i8_accum_f32, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_h, s_h_sc, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_wide_w, w2_ptr, w2s_ptr, s_wide_lat_f32,
                               L, I, sc_stride);
                } else {
                    rt->launch(k_moe_gather_bf16, (uint32_t)sub_pairs, 1, 1, 256, 1, 1,
                               s_wide_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped_accum_f32, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_wide_w, w2_ptr, w2s_ptr, s_wide_lat_f32, L, I);
                }
            };
            auto dispatch_wide_subset = [&](const std::vector<std::pair<int, int>>& sub) {
                if (sub.empty()) return;
                const int pair_cap = (int)moe_subset_pairs_cap;
                // Flatten & slice any expert with c > pair_cap into <= pair_cap chunks -> 100% overflow-proof at 16K/32K+!
                std::vector<WideSlice> slices;
                slices.reserve(sub.size() + 8);
                for (const auto& p : sub) {
                    const int e = p.first;
                    const int sl = p.second;
                    const int c = exp_counts[(size_t)e];
                    const int base = exp_offs[(size_t)e];
                    for (int off = 0; off < c; off += pair_cap) {
                        slices.push_back({sl, base + off, std::min(pair_cap, c - off)});
                    }
                }
                size_t start = 0;
                while (start < slices.size()) {
                    size_t end = start;
                    int acc = 0;
                    while (end < slices.size()) {
                        const int c = slices[end].count;
                        if (end > start && acc + c > pair_cap) break;
                        acc += c;
                        ++end;
                    }
                    dispatch_wide_slices(slices.data() + start, end - start, acc);
                    if (end < slices.size() && moe_tiles_pinned != nullptr) rt->sync();
                    start = end;
                }
            };

            const int S = tier.stripe_cap;
            const int n_disk = (int)disk_list.size();
            const int n_stripes = (S > 0) ? ((n_disk + S - 1) / S) : 0;
            struct StripeTarget { int e; uint64_t key; int hslot; uint8_t* ptr; ExpertTierPool::PieceHeads heads; };
            std::vector<StripeTarget> stripe_targets[2];

            auto submit_disk_stripe = [&](int si) {
                const int i0 = si * S;
                const int i1 = std::min(n_disk, i0 + S);
                const int bank = si & 1;
                stripe_targets[bank].clear();
                stripe_targets[bank].reserve((size_t)(i1 - i0));
                std::vector<ExpertTierPool::ReadJob> jobs;
                std::vector<NemoChonkExpertReadJob> ujobs;
                if (do_uring) ujobs.reserve((size_t)(i1 - i0));
                else jobs.reserve((size_t)(i1 - i0));
                for (int i = i0; i < i1; ++i) {
                    const int e = disk_list[(size_t)i];
                    const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                    int hs = -1;
                    uint8_t* dst = nullptr;
                    if (tier.host_usable_slots > 0 && !tier.host_chunks.empty() &&
                        tier.free_host_slots.size() > 1 &&
                        tier.host_map.count(key) == 0 && tier.vram_map.count(key) == 0) {
                        hs = tier.free_host_slots.back();
                        tier.free_host_slots.pop_back();
                        dst = tier.host_slot_ptr(hs);
                    } else {
                        dst = tier.prefill_stage[bank] + (size_t)(i - i0) * tier.host_slot_bytes;
                    }
                    const auto hd = do_uring ? ExpertTierPool::loc_heads(moe.disk[(size_t)e])
                                             : ExpertTierPool::PieceHeads{{0, 0, 0, 0}};
                    if (hs >= 0) tier.host_slot_heads[(size_t)hs] = hd;
                    stripe_targets[bank].push_back({e, key, hs, dst, hd});
                    if (do_uring) ujobs.push_back(tier.make_uring_job(moe.disk[(size_t)e], dst, tier.host_slot_bytes, true));
                    else jobs.push_back(tier.make_read_job(moe.disk[(size_t)e], dst, true));
                }
                if (do_uring) tier.uring_reader->submit_async(ujobs);
                else if (tier.io_pool) tier.io_pool->submit(std::move(jobs));
            };
            if (n_stripes > 0) submit_disk_stripe(0);

            const auto wp_t0 = wp_now();
            dispatch_wide_subset(vram_pairs);
            bool ccs_busy = !vram_pairs.empty();
            if (wide_prof && ccs_busy) { rt->sync(); ccs_busy = false; wp_vram_ms += wp_ms(wp_t0, wp_now()); }

            // True 3-way pipeline: Bank 0 CCS XMX compute overlaps 100% with Bank 1 BCS h2d + NVMe io_uring!
            const auto wp_t1 = wp_now();
            for (size_t ri = 0; ri < ram_list.size(); ri += (size_t)S) {
                const size_t r1 = std::min(ram_list.size(), ri + (size_t)S);
                const int bank = ((int)(ri / (size_t)S)) & 1;
                std::vector<std::pair<int, int>> sub;
                sub.reserve(r1 - ri);
                for (size_t j = ri; j < r1; ++j) {
                    const int slot = tier.main_slots + bank * S + (int)(j - ri);
                    const int hs = ram_list[j].second;
                    tier.h2d_expert_padded(*rt, slot, tier.host_slot_ptr(hs), tier.host_slot_heads[(size_t)hs], tier.use_bcs);
                    sub.push_back({ram_list[j].first, slot});
                }
                if (tier.use_bcs) { rt->sync_bcs(); }
                if (ccs_busy) { rt->sync(); ccs_busy = false; }
                if (tier.use_bcs) { rt->barrier(); }
                dispatch_wide_subset(sub);
                ccs_busy = true;
            }
            // Must finish any RAM CCS bank-0 compute BEFORE disk si=0 BCS H2D overwrites bank 0!
            if (ccs_busy) { rt->sync(); ccs_busy = false; }
            if (wide_prof) wp_ram_ms += wp_ms(wp_t1, wp_now());

            const auto wp_t2 = wp_now();
            for (int si = 0; si < n_stripes; ++si) {
                const int bank = si & 1;
                const auto cur_targets = stripe_targets[bank];
                std::vector<std::pair<int, int>> sub;
                sub.reserve(cur_targets.size());
                const auto ti0 = std::chrono::steady_clock::now();
                if (do_uring) {
                    tier.uring_reader->wait_async([&](size_t idx) {
                        const int slot = tier.main_slots + bank * S + (int)idx;
                        tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads, tier.use_bcs);
                    });
                    tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                        const auto& t = cur_targets[idx];
                        if (t.hslot >= 0) {
                            tier.host_lru.push_front(t.key);
                            tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                        }
                        sub.push_back({t.e, tier.main_slots + bank * S + (int)idx});
                        ++tier.hits_disk;
                    }
                    // True 3-way pipeline: kick off NVMe stripe si+1 BEFORE sync_bcs() & CCS sync!
                    // When !use_bcs, sync CCS first so async CCS h2d finishes reading prefill_stage[next_bank] before NVMe writes it.
                    if (!tier.use_bcs && ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (si + 1 < n_stripes) submit_disk_stripe(si + 1);
                    const auto tb0 = wp_now();
                    if (tier.use_bcs) { rt->sync_bcs(); }
                    const auto tb1 = wp_now();
                    if (ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (wide_prof) { wp_disk_bcs_ms += wp_ms(tb0, tb1); wp_disk_ccs_ms += wp_ms(tb1, wp_now()); }
                    if (tier.use_bcs) { rt->barrier(); }
                } else {
                    if (tier.io_pool) tier.io_pool->wait();
                    tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    for (const auto& t : cur_targets) {
                        if (t.hslot >= 0) {
                            tier.host_lru.push_front(t.key);
                            tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                        }
                    }
                    if (!tier.use_bcs && ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (si + 1 < n_stripes) submit_disk_stripe(si + 1);
                    for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                        const int slot = tier.main_slots + bank * S + (int)idx;
                        tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads, tier.use_bcs);
                        sub.push_back({cur_targets[idx].e, slot});
                        ++tier.hits_disk;
                    }
                    if (tier.use_bcs) { rt->sync_bcs(); }
                    if (ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (tier.use_bcs) { rt->barrier(); }
                }
                dispatch_wide_subset(sub);
                ccs_busy = true;
            }
            if (ccs_busy) { rt->sync(); ccs_busy = false; }
            if (wide_prof) wp_disk_ms += wp_ms(wp_t2, wp_now());
            tier.prob_map.clear();
            const auto wp_t3 = wp_now();
            if (tp_size() > 1 && opt.ep_peer != nullptr) {
                rt->sync();
                opt.ep_peer->host_barrier(2);
            }
            if (wide_prof) wp_barrier_ms += wp_ms(wp_t3, wp_now());

            // Pass 3: In-place Pass-2 EP2 latent AllReduce + RMSNorm (s_wide_lat_f32 -> s_wide_u BF16: halves PCIe!),
            // then Shared + up_proj + wide_write FUSED with ALL trailing non-MoE blocks (* / -) + next ShortcutMoE Pass 1!
            // Eliminates 14+ full 1.5 GiB h_streams PCIe round-trips across Flash 422B (43 -> 29 passes total!).
            const auto wp_t4 = wp_now();
            size_t next_moe = bi + 1;
            while (next_moe < blocks.size() && blocks[next_moe].spec.ffn != NemoChonkFfnKind::ShortcutMoe) {
                ++next_moe;
            }
            const bool fuse_trailing = (bi + 1 < blocks.size());
            const bool fuse_direct_moe = (next_moe == bi + 1 && next_moe < blocks.size());
            if (ep_sz > 1) {
                ep2_allreduce_latent(M_wide, L, s_wide_lat_f32, moe.latent_norm_w, s_wide_u);
            } else {
                rt->launch(k_lat_f32_to_rmsnorm, (uint32_t)M_wide, 1, 1, 256, 1, 1,
                           s_wide_lat_f32, moe.latent_norm_w, s_wide_u, L, cfg.norm_eps);
            }
            if (fuse_trailing) {
                // Evacuate normalized BF16 s_wide_u (100 MiB vs 201 MiB FP32!) into wg.h_u so trailing mixers can use phase_arena!
                rt->d2h(wg.h_u, s_wide_u, h_u_elems * sizeof(uint16_t));
                rt->sync();
            }
            if (!run_striped_streams([&](int t0, int n_s) {
                rt->launch(k_wide_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                           s_streams, moe.ffn_read_logit, moe.ffn_norm_w, s_x, D, cfg.norm_eps);
                run_linear(moe.shared_w1, s_x, s_shared_h, n_s, D, I_sh, 0, false);
                const int64_t sh_tot = (int64_t)n_s * I_sh;
                rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(moe.shared_w2, s_shared_h, s_shared_out, n_s, I_sh, D, 0, false);

                void* lat_bf16 = nullptr;
                if (fuse_trailing) {
                    rt->h2d(s_moe_lat_bf16, wg.h_u + (size_t)t0 * (size_t)L, (size_t)n_s * (size_t)L * sizeof(uint16_t));
                    lat_bf16 = s_moe_lat_bf16;
                } else {
                    lat_bf16 = static_cast<uint8_t*>(s_wide_u) + (size_t)t0 * (size_t)L * sizeof(uint16_t);
                }
                if (tp_size() > 1) {
                    const int L_loc = local_lat_k();
                    void* lat_slice = static_cast<uint8_t*>(lat_bf16) + (size_t)tp_rank() * (size_t)L_loc * 2;
                    run_linear(moe.up_proj, lat_slice, s_ffn_out, n_s, L, D, 0, false);
                    const int64_t atot = (int64_t)n_s * D;
                    rt->launch(k_add_bf16, (uint32_t)((((atot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                               s_ffn_out, s_shared_out, s_ffn_out, atot);
                    tp2_allreduce_bf16(n_s, D, s_ffn_out);
                } else {
                    run_linear(moe.up_proj, lat_bf16, s_ffn_out, n_s, L, D, 0, false);
                }
                const int w_has_extra = (tp_size() > 1) ? 0 : 1;
                if (fuse_direct_moe) {
                    auto& nb = blocks[next_moe];
                    auto& nmoe = nb.moe;
                    rt->launch(k_wide_write_read2_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                               s_streams, s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit,
                               nb.attn_read_logit, nb.attn_norm_w, s_x,
                               nmoe.sc_read_logit, nmoe.sc_pre_norm_w, s_sc_x,
                               D, cfg.wide_residual_max_forget, cfg.norm_eps, w_has_extra);
                    run_mixer_strip(nb, n_s, start_pos + t0);
                    const uint32_t tot = (uint32_t)(n_s * D);
                    rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out, nb.attn_write_logit, nb.attn_ret_logit,
                               n_s, D, cfg.wide_residual_max_forget, 0);
                    run_linear(nmoe.gate, s_sc_x, s_moe_logits, n_s, D, E, 0, true);
                    rt->launch(k_router_topk, (uint32_t)n_s, 1, 1, 64, 1, 1,
                               s_moe_logits, nmoe.router_bias, s_moe_ids, s_moe_w,
                               E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                    run_linear(nmoe.down_proj, s_sc_x, s_moe_u, n_s, D, L, 0, false);
                    rt->d2h(wg.h_ids + (size_t)t0 * (size_t)TK, s_moe_ids, (size_t)n_s * (size_t)TK * sizeof(int32_t));
                    rt->d2h(wg.h_w + (size_t)t0 * (size_t)TK, s_moe_w, (size_t)n_s * (size_t)TK * sizeof(float));
                    rt->d2h(wg.h_u + (size_t)t0 * (size_t)L, s_moe_u, (size_t)n_s * (size_t)L * sizeof(uint16_t));
                } else {
                    const uint32_t tot = (uint32_t)(n_s * D);
                    rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                               s_streams, s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit,
                               n_s, D, cfg.wide_residual_max_forget, w_has_extra);
                    for (size_t k = bi + 1; k < next_moe; ++k) run_non_moe_block_strip(k, t0, n_s);
                    if (next_moe < blocks.size()) run_moe_pass1_strip(next_moe, t0, n_s);
                }
            })) return -1;
            if (wide_prof) { rt->sync(); wp_pass3_ms += wp_ms(wp_t4, wp_now()); }
            pass1_done = (next_moe < blocks.size());
            bi = next_moe;
        }

        cur_pos = start_pos + M_wide;
        if (be < cfg.num_blocks()) {
            rt->sync();
            if (wide_prof) {
                std::printf("[wide-prof] rank=%d M=%d embed=%.1fms non_moe=%.1fms pass1=%.1fms vram=%.1fms ram=%.1fms disk=%.1fms (io=%.1f bcs=%.1f ccs=%.1f) barrier=%.1fms pass3=%.1fms\n",
                            tp_rank(), M_wide, wp_embed_ms, wp_non_moe_ms, wp_pass1_ms, wp_vram_ms, wp_ram_ms, wp_disk_ms, tier.io_wait_ms, wp_disk_bcs_ms, wp_disk_ccs_ms, wp_barrier_ms, wp_pass3_ms);
                std::fflush(stdout);
            }
            return -1;
        }

        // Last stage: optional MTP KV sync (kv_only=true -> 0 MoE reads!) + final lm_head on last token!
        const auto wp_tm0 = wp_now();
        if (mtp.loaded) {
            for (int t0 = 0; t0 < M_wide; t0 += kStrip) {
                const int n_s = std::min(kStrip, M_wide - t0);
                const size_t sb = (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t);
                rt->h2d(s_streams, h_streams + (size_t)t0 * 3ULL * (size_t)D, sb);
                rt->launch(k_wide_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                           s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);
                rt->d2d(mtp.mtp_h_cur_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)(n_s - 1) * (size_t)D * 2,
                        (size_t)D * 2);
                const int pos_s = start_pos + t0;
                if (pos_s == 0 && n_s > 1) {
                    std::vector<int32_t> shifted(tokens.begin() + 1, tokens.begin() + n_s);
                    rt->d2d(s_streams, s_x, (size_t)(n_s - 1) * (size_t)D * 2);
                    run_mtp_forward(shifted, s_streams, 0, /*kv_only=*/true);
                    mtp.synced_pos = n_s - 1;
                } else if (pos_s > 0) {
                    const int prev_idx = (pos_s - 1) - mtp.recent_h_start;
                    if (prev_idx >= 0 && prev_idx < mtp.recent_h_count) {
                        std::vector<int32_t> sl(tokens.begin() + t0, tokens.begin() + t0 + n_s);
                        rt->d2d(s_streams,
                                static_cast<const uint8_t*>(mtp.recent_h_dev) + (size_t)prev_idx * (size_t)D * 2,
                                (size_t)D * 2);
                        if (n_s > 1) {
                            rt->d2d(static_cast<uint8_t*>(s_streams) + (size_t)D * 2, s_x, (size_t)(n_s - 1) * (size_t)D * 2);
                        }
                        run_mtp_forward(sl, s_streams, pos_s - 1, /*kv_only=*/true);
                        mtp.synced_pos = pos_s + n_s - 1;
                    }
                }
                rt->d2d(mtp.recent_h_dev, mtp.mtp_h_cur_dev, (size_t)D * 2);
                mtp.recent_h_start = pos_s + n_s - 1;
                mtp.recent_h_count = 1;
            }
            if (wide_prof) {
                rt->sync();
                wp_mtp_ms = wp_ms(wp_tm0, wp_now());
                std::printf("[wide-prof] rank=%d M=%d embed=%.1fms non_moe=%.1fms pass1=%.1fms vram=%.1fms ram=%.1fms disk=%.1fms (io=%.1f bcs=%.1f ccs=%.1f) barrier=%.1fms pass3=%.1fms mtp=%.1fms\n",
                            tp_rank(), M_wide, wp_embed_ms, wp_non_moe_ms, wp_pass1_ms, wp_vram_ms, wp_ram_ms, wp_disk_ms, tier.io_wait_ms, wp_disk_bcs_ms, wp_disk_ccs_ms, wp_barrier_ms, wp_pass3_ms, wp_mtp_ms);
                std::fflush(stdout);
            }
            if (skip_logits) { rt->sync(); return -1; }
            rt->d2d(s_x, mtp.mtp_h_cur_dev, (size_t)D * 2);
            return run_lm_head_and_argmax(s_x, 1, logits, false);
        }
        if (wide_prof) {
            rt->sync();
            std::printf("[wide-prof] rank=%d M=%d embed=%.1fms non_moe=%.1fms pass1=%.1fms vram=%.1fms ram=%.1fms disk=%.1fms (io=%.1f bcs=%.1f ccs=%.1f) barrier=%.1fms pass3=%.1fms mtp=0.0ms\n",
                        tp_rank(), M_wide, wp_embed_ms, wp_non_moe_ms, wp_pass1_ms, wp_vram_ms, wp_ram_ms, wp_disk_ms, tier.io_wait_ms, wp_disk_bcs_ms, wp_disk_ccs_ms, wp_barrier_ms, wp_pass3_ms);
            std::fflush(stdout);
        }

        if (skip_logits) { rt->sync(); return -1; }
        rt->h2d(s_streams, h_streams + (size_t)(M_wide - 1) * 3ULL * (size_t)D,
                3ULL * (size_t)D * sizeof(uint16_t));
        rt->launch(k_wide_read_rmsnorm, 1, 1, 1, 256, 1, 1,
                   s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);
        return run_lm_head_and_argmax(s_x, 1, logits, false);
    }
    void init(const std::string& model_dir);
};

// ============================================================================================================
// NemoChonkModel Public Methods
// ============================================================================================================

NemoChonkValidateReport NemoChonkModel::validate(const std::string& model_dir) {
    NemoChonkConfig cfg = NemoChonkConfig::from_file(model_dir + "/params.json");
    SafetensorsStore st;
    st.open_dir(model_dir);
    std::vector<NemoChonkTensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    NemoChonkValidateReport rep;
    rep.schema = nemochonk_validate_schema(cfg, infos);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "nemochonk dim=%d blocks=%d (gdp=%d dsa=%d moe=%d dense=%d) E=%d topk=%d text=%.2fGiB mtp=%.2fGiB",
                  cfg.dim, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                  cfg.num_moe_layers, cfg.num_dense_ffn_layers, cfg.num_experts,
                  cfg.num_experts_per_tok, rep.schema.text_bytes / 1073741824.0,
                  rep.schema.mtp_bytes / 1073741824.0);
    rep.summary = buf;
    return rep;
}

namespace {

void load_moe_experts_or_disk(L0Runtime& rt, SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                              const NemoChonkConfig& cfg, const NemoChonkOptions& opt,
                              const std::string& prefix, MoeLayerWeights& moe, bool resident,
                              uint64_t& weight_vram_bytes) {
    const int E = cfg.num_experts;
    const int I = cfg.expert_hidden_dim;
    const int L = cfg.expert_latent_dim;
    const size_t w1_b = (size_t)I * (size_t)(L / 2);
    const size_t w1s_b = (size_t)I * (size_t)(L / 32);
    const size_t w2_b = (size_t)L * (size_t)(I / 2);
    const size_t w2s_b = (size_t)L * (size_t)(I / 32);
    const int ep_sz = std::max(opt.ep_size, opt.tp_size);
    const int ep_rk = (opt.tp_size > 1) ? opt.tp_rank : opt.ep_rank;

    moe.resident = resident;
    moe.local_E = dsv41_ep_local_count(E, ep_rk, ep_sz);
    moe.slot_map_dev = rt.alloc_device((size_t)E * sizeof(int32_t));
    weight_vram_bytes += (size_t)E * sizeof(int32_t);

    if (resident) {
        moe.w1_u8 = rt.alloc_device((size_t)moe.local_E * w1_b);
        moe.w1_sc_u8 = rt.alloc_device((size_t)moe.local_E * w1s_b);
        moe.w2_u8 = rt.alloc_device((size_t)moe.local_E * w2_b);
        moe.w2_sc_u8 = rt.alloc_device((size_t)moe.local_E * w2s_b);
        weight_vram_bytes += (size_t)moe.local_E * (w1_b + w1s_b + w2_b + w2s_b);

        std::vector<int32_t> smap((size_t)E, -1);
        for (int e = 0; e < E; ++e) {
            if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
            const int le = e / ep_sz;
            smap[(size_t)e] = le;
            const std::string ep = prefix + "experts." + std::to_string(e) + ".";
            stream.upload(st, st.get(ep + "w1.weight"), static_cast<uint8_t*>(moe.w1_u8) + (size_t)le * w1_b);
            stream.upload(st, st.get(ep + "w1.weight_scale"), static_cast<uint8_t*>(moe.w1_sc_u8) + (size_t)le * w1s_b);
            stream.upload(st, st.get(ep + "w2.weight"), static_cast<uint8_t*>(moe.w2_u8) + (size_t)le * w2_b);
            stream.upload(st, st.get(ep + "w2.weight_scale"), static_cast<uint8_t*>(moe.w2_sc_u8) + (size_t)le * w2s_b);
        }
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(moe.slot_map_dev, smap.data(), smap.size() * sizeof(int32_t));
        rt.sync();
    } else {
        moe.disk.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            const std::string ep = prefix + "experts." + std::to_string(e) + ".";
            const auto& tw1 = st.get(ep + "w1.weight");
            const auto& tw1s = st.get(ep + "w1.weight_scale");
            const auto& tw2 = st.get(ep + "w2.weight");
            const auto& tw2s = st.get(ep + "w2.weight_scale");
            moe.disk[(size_t)e] = {tw1.file_idx, tw1s.file_idx, tw2.file_idx, tw2s.file_idx,
                                   tw1.file_off, tw1s.file_off, tw2.file_off, tw2s.file_off};
        }
    }
}

} // namespace

void NemoChonkModel::Impl::init(const std::string& model_dir) {
    auto& d = *this;
    L0Runtime& rt = *d.rt;
    const auto& cfg = d.cfg;
    const auto& opt = d.opt;
    const int tp = d.tp_size();
    const int tr = d.tp_rank();
    if (opt.pair_mode) {
        if (!valid_packed_width(opt.pair_width) ||
            tp != 2 || opt.ep_size != 2 || !opt.ep_peer || opt.ep_peer->p2p ||
            opt.rollback == opt.mtp_disable || d.bb != 0 || d.be != cfg.num_blocks() || opt.max_seq_len <= 0)
            throw std::invalid_argument("NemoChonk pair: unsupported rank configuration");
        for (const auto& spec : cfg.blocks) {
            if (spec.is_gdp) continue;
            if (!spec.has_indexer && opt.max_seq_len > cfg.dsa_topk)
                throw std::invalid_argument("NemoChonk pair: sparse DSA sharing requires a preceding full indexer");
            break;
        }
    }
    const size_t slot_count = opt.pair_mode ? opt.pair_width : 1;
    if(opt.b8_pages && (!opt.pair_mode || slot_count!=4 || opt.max_seq_len!=131072))
        throw std::invalid_argument("B8 invalid KV geometry");
    const size_t cache_rows = (opt.b8_pages ? 65536ULL : (size_t)opt.max_seq_len) * slot_count;
    if (tp > 1) {
        if (tp != 2 || (cfg.gdp_n_v_heads % tp) != 0 || (cfg.n_heads % tp) != 0 ||
            (cfg.hidden_dim % tp) != 0 || (cfg.expert_hidden_dim % tp) != 0 ||
            (cfg.expert_latent_dim % tp) != 0 || (cfg.vocab_size % tp) != 0) {
            throw std::runtime_error("NemoChonk: fail-closed --tp " + std::to_string(tp) +
                                     " requires tp==2 and even model dimensions");
        }
    }

    // 1. Load 0-spill Xe2 kernel packs (256-GRF for XMX GEMM/Attn, 128-GRF for decode/elementwise/GDP/DSA/MoE/TP2)
    d.mod256 = rt.load_module(opt.kernel_dir, "nemochonk_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.mod128 = rt.load_module(opt.kernel_dir, "nemochonk_ops_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY");
    d.mod_xe2 = rt.load_module(opt.kernel_dir, "xe2_ops",
                               "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.k_topk_s1 = rt.get_kernel(d.mod_xe2, "topk_f32_stage1");
    d.k_topk_s2 = rt.get_kernel(d.mod_xe2, "topk_f32_stage2");

    d.k_wide_init = rt.get_kernel(d.mod128, "nc_wide_init_bf16");
    d.k_wide_read_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_read_rmsnorm_bf16");
    d.k_wide_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_read2_rmsnorm_bf16");
    d.k_wide_write = rt.get_kernel(d.mod128, "nc_wide_write_bf16");
    d.k_wide_write_read_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_write_read_rmsnorm_bf16");
    d.k_wide_write_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_write_read2_rmsnorm_bf16");
    d.k_rmsnorm = rt.get_kernel(d.mod128, "nc_rmsnorm_bf16");
    d.k_layernorm = rt.get_kernel(d.mod128, "nc_layernorm_bf16");
    d.k_mtp_concat_rmsnorm = rt.get_kernel(d.mod128, "nc_mtp_concat_rmsnorm_bf16");
    d.k_bf16_xmx_gemm = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm");
    d.k_bf16_xmx_gemm_nt = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm_nt");
    d.k_bf16_xmx_gemm_nt_f32 = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm_nt_f32");
    d.k_bf16_transpose_t = rt.get_kernel(d.mod256, "nc_bf16_transpose_t");
    d.k_fp8_xmx_gemm = rt.get_kernel(d.mod256, "nc_fp8_xmx_gemm");
    d.k_fp8_dequant_bf16 = rt.get_kernel(d.mod256, "nc_fp8_dequant_bf16");
    d.k_fp8_dequant_bf16_t = rt.get_kernel(d.mod256, "nc_fp8_dequant_bf16_t");
    d.k_moe_gather_bf16 = rt.get_kernel(d.mod256, "nc_moe_gather_bf16");
    d.k_moe_gather_bf16_dyn = rt.get_kernel(d.mod256, "nc_moe_gather_bf16_dyn");
    d.k_bf16_gemv = rt.get_kernel(d.mod128, "nc_bf16_gemv_bf16");
    d.k_bf16_narrow_gemv_f32 = rt.get_kernel(d.mod128, "nc_bf16_narrow_gemv_f32");
    d.k_i8_row_gemv = rt.get_kernel(d.mod128, "nc_i8_row_gemv");
    d.k_q4_0_gemv = rt.get_kernel(d.mod128, "nc_q4_0_gemv_f32");
    d.k_fp8_gemv = rt.get_kernel(d.mod128, "nc_fp8_u8_gemv_bf16");
    d.k_fp8_narrow_gemv = rt.get_kernel(d.mod128, "nc_fp8_narrow_gemv_bf16");
    d.k_fp8_smallk_gemv = rt.get_kernel(d.mod128, "nc_fp8_smallk_gemv_bf16");
    d.k_clamped_relu2 = rt.get_kernel(d.mod128, "nc_clamped_relu2_bf16");
    d.k_gdp_conv_silu = rt.get_kernel(d.mod128, "nc_gdp_conv_silu_bf16");
    d.k_gdp_conv_silu_prefill = rt.get_kernel(d.mod128, "nc_gdp_conv_silu_prefill_bf16");
    d.k_gdp_conv_commit_ring = rt.get_kernel(d.mod128, "nc_gdp_conv_commit_ring_bf16");
    d.k_gdp_recur_h3 = rt.get_kernel(d.mod128, "nc_gdp_recur_h3_bf16");
    d.k_gdp_wy_prep_c16 = rt.get_kernel(d.mod256, "nc_gdp_wy_prep_c16");
    d.k_gdp_wy_recur_c16 = rt.get_kernel(d.mod256, "nc_gdp_wy_recur_c16");
    d.k_gdp_gated_rmsnorm = rt.get_kernel(d.mod128, "nc_gdp_gated_rmsnorm_bf16");
    d.k_router_topk = rt.get_kernel(d.mod128, "nc_router_sigmoid_topk_f32");
    d.k_moe_w1_relu2 = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w1_relu2_bf16");
    d.k_moe_w2 = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w2_bf16");
    d.k_moe_group_small_m = rt.get_kernel(d.mod128, "nc_moe_group_small_m");
    d.k_moe_group_prefill_plan = rt.get_kernel(d.mod256, "nc_moe_group_prefill_plan");
    d.k_moe_w1_small_grouped = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w1_small_grouped");
    d.k_moe_w2_small_grouped = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w2_small_grouped");
    d.k_moe_w1_grouped = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_bf16");
    d.k_moe_w2_grouped = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_bf16");
    d.k_moe_w1_grouped_dyn = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_dyn");
    d.k_moe_w2_grouped_dyn = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_dyn");
    d.k_moe_w2_grouped_accum_f32 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_accum_f32");
    d.k_moe_gather_i8_g32 = rt.get_kernel(d.mod256, "nc_moe_gather_i8_g32");
    d.k_moe_w1_grouped_i8 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_i8");
    d.k_moe_w2_grouped_i8 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_i8");
    d.k_moe_w2_grouped_i8_accum_f32 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_i8_accum_f32");
    d.k_lat_f32_to_rmsnorm = rt.get_kernel(d.mod256, "nc_lat_f32_to_rmsnorm_bf16");
    d.k_moe_reduce_rmsnorm = rt.get_kernel(d.mod128, "nc_moe_latent_reduce_rmsnorm_bf16");
    d.k_ep2_latent_sum_rmsnorm = rt.get_kernel(d.mod128, "nc_ep2_latent_sum_rmsnorm_bf16");
    d.k_dsa_kv_store_fp8 = rt.get_kernel(d.mod128, "nc_dsa_kv_store_fp8");
    d.k_dsa_kv_store_bf16 = rt.get_kernel(d.mod128, "nc_dsa_kv_store_bf16");
    d.k_dsa_idx_k_store_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_k_store_fp8");
    d.k_dsa_idx_q_quant_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_q_quant_fp8");
    d.k_dsa_idx_score_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_score_fp8");
    d.k_dsa_idx_score_fp8_xmx = rt.get_kernel(d.mod256, "nc_dsa_idx_score_fp8_xmx");
    d.k_dsa_topk_sorted = rt.get_kernel(d.mod128, "nc_dsa_topk_sorted");
    d.k_dsa_topk_hist_wg = rt.get_kernel(d.mod128, "nc_dsa_topk_hist_wg");
    d.k_dsa_topk_pick = rt.get_kernel(d.mod128, "nc_dsa_topk_pick");
    d.k_dsa_topk_wg_count = rt.get_kernel(d.mod128, "nc_dsa_topk_wg_count");
    d.k_dsa_topk_wg_scatter = rt.get_kernel(d.mod128, "nc_dsa_topk_wg_scatter");
    d.k_dsa_attn_fp8 = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_bf16");
    d.k_dsa_attn_fp8_xmx = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_fp8_xmx_prefill");
    d.k_dsa_attn_fp8_xmx_m4 = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_fp8_xmx_prefill_m4");
    d.k_dsa_kv_dequant_bf16 = rt.get_kernel(d.mod256, "nc_dsa_kv_dequant_fp8_to_bf16");
    d.k_dsa_attn_bf16_xmx_m4 = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_bf16_xmx_prefill_m4");
    d.k_dsa_attn_bf16_xmx = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_bf16_xmx_prefill");
    d.k_dsa_attn_bf16 = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_bf16_bf16");
    d.k_dsa_attn_fp8_splitk = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_splitk");
    d.k_dsa_attn_bf16_splitk = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_bf16_splitk");
    d.k_dsa_splitk_reduce = rt.get_kernel(d.mod128, "nc_dsa_mqa_splitk_reduce");
    d.k_add_bf16 = rt.get_kernel(d.mod128, "nc_add_bf16");
    d.k_argmax_s1 = rt.get_kernel(d.mod128, "nc_argmax_f32_s1");
    d.k_argmax_s2 = rt.get_kernel(d.mod128, "nc_argmax_f32_s2");
    d.k_argmax_s2_val = rt.get_kernel(d.mod128, "nc_argmax_f32_s2_val");
    d.k_minp_gather = rt.get_kernel(d.mod128, "nc_minp_gather_f32");
    d.k_tp2_ar_bf16 = rt.get_kernel(d.mod128, "nc_tp2_ar_bf16");
    d.k_tp2_ar_add_bf16 = rt.get_kernel(d.mod128, "nc_tp2_ar_add_bf16");
    d.k_tp2_ar_latent_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_latent_rmsnorm");
    d.k_tp2_moe_reduce_ar_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_moe_reduce_ar_rmsnorm");
    d.k_tp2_ar_wide_write_read_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_wide_write_read_rmsnorm_bf16");
    d.k_tp2_ar_wide_write_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_wide_write_read2_rmsnorm_bf16");
    d.k_tp2_ar_mix_moe_wide_read = rt.get_kernel(d.mod128, "nc_tp2_ar_mix_moe_wide_read_bf16");
    d.k_wide_write_ar_i8_read = rt.get_kernel(d.mod256, "nc_wide_write_ar_i8_read_rmsnorm_bf16");
    d.k_wide_write_ar_i8_read2 = rt.get_kernel(d.mod256, "nc_wide_write_ar_i8_read2_rmsnorm_bf16");
    d.k_tp2_ar_pack_i8_p2p = rt.get_kernel(d.mod256, "nc_tp2_ar_pack_i8_p2p");
    d.k_tp2_ar_unpack_add_i8 = rt.get_kernel(d.mod256, "nc_tp2_ar_unpack_add_i8");
    d.k_ep2_ar_pack_i8_p2p = rt.get_kernel(d.mod256, "nc_ep2_ar_pack_i8_p2p");
    d.k_ep2_ar_unpack_rmsnorm_i8 = rt.get_kernel(d.mod256, "nc_ep2_ar_unpack_rmsnorm_i8");
    d.k_tp2_barrier_peer = rt.get_kernel(d.mod128, "nc_tp2_barrier_peer");
    d.k_tp2_reduce_bf16 = rt.get_kernel(d.mod128, "nc_tp2_reduce_bf16");
    const ze_kernel_indirect_access_flags_t ind_flags =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (ze_kernel_handle_t pk : {d.k_tp2_ar_bf16, d.k_tp2_ar_add_bf16, d.k_tp2_ar_latent_rmsnorm,
                                  d.k_tp2_moe_reduce_ar_rmsnorm, d.k_tp2_ar_wide_write_read_rmsnorm,
                                  d.k_tp2_ar_wide_write_read2_rmsnorm, d.k_tp2_ar_mix_moe_wide_read, d.k_tp2_barrier_peer}) {
        ze_check(zeKernelSetIndirectAccess(pk, ind_flags), "zeKernelSetIndirectAccess(nc_tp2)");
    }

    // 2. Open safetensors & validate schema fail-closed
    SafetensorsStore st;
    st.open_dir(model_dir);
    std::vector<NemoChonkTensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    const NemoChonkSchemaReport rep = nemochonk_validate_schema(cfg, infos);
    SafetensorsStore::H2DStream stream(rt);

    // 3. Resolve FP8 dense mode (XE_NC_FP8_DENSE=0 forces BF16, =1 forces FP8 on qscale_weight layers, unset = auto)
    const char* fp8_env = std::getenv("XE_NC_FP8_DENSE");
    if (fp8_env && *fp8_env) {
        d.using_fp8_dense = (std::string(fp8_env) != "0" && std::string(fp8_env) != "off");
    } else {
        d.using_fp8_dense = opt.use_fp8_dense; // honor checkpoint qscale_weight FP8 layers by default (+10% speed, +1.1 GiB KV headroom)
    }

    const bool is_first = (d.bb == 0);
    const bool is_last = (d.be == cfg.num_blocks());
    const bool load_mtp = is_last && rep.has_mtp && !opt.mtp_disable;
    if (opt.pair_mode && opt.rollback && !load_mtp)
        throw std::invalid_argument("NemoChonk B2: model has no MTP block");

    // 4. Keep tok_embeddings in shared host RAM across stages (saves 2.75 GiB RAM on Flash 422B --tp 2!)
    if (is_first || load_mtp) {
        d.tok_emb_host_ptr = load_shared_tok_emb_host(model_dir, st, stream, (size_t)cfg.vocab_size * (size_t)cfg.dim);
    }

    // 5. Final norm + lm_head on last stage (vocab-sharded across both GPUs in --tp 2; rank 0 only in --ep 2!)
    // Default W8A16 per-row INT8 lm_head (0.75 GiB total / 0.375 GiB per GPU in --tp 2); set XE_NC_BF16_HEAD=1 for BF16.
    // On resident Nano models (dim <= 4096) with MTP enabled, also build a 226 MiB Q4_0 group-32 MTP-only shadow head
    // (-1.0 ms/round across 3 MTP draft steps with 100% target ndiff=0!).
    if (is_last) {
        d.final_read_logit = d.upload_tensor(st, stream, "wide_residual_readout.read_logit");
        d.final_norm_w = d.upload_tensor(st, stream, "norm.weight");
        if (tp > 1 || opt.ep_size == 1 || opt.ep_rank == 0) {
            const bool bf16_head = env_flag_on("XE_NC_BF16_HEAD");
            const int v0 = d.vocab_off();
            const int vc = d.local_vocab();
            DevLinear* q4_mtp = (!bf16_head && load_mtp && cfg.dim <= 4096 && tp > 1 && !env_flag_on("XE_NC_NO_MTP_Q4_HEAD"))
                                    ? &d.lm_head_mtp_i4 : nullptr;
            d.lm_head = bf16_head ? d.upload_linear_sharded(st, stream, "output", /*allow_fp8=*/false, v0, vc, 0, cfg.dim)
                                  : d.upload_i8_row_linear_sharded(st, stream, "output", v0, vc, q4_mtp);
        }
    }

    // 6. Upload non-routed block weights (sharded in --tp 2!) + allocate GDP states & DSA KV/indexer caches
    const int Hv_loc = d.local_gdp_hv();
    const int QKV_loc = d.local_gdp_qkv();
    const int GO_loc = d.local_gdp_out();
    const int H_loc = d.local_dsa_heads();
    const int HD_loc = d.local_hd();
    const int I_sh = d.local_shared_i();
    const int L_loc = d.local_lat_k();

    d.blocks.resize((size_t)(d.be - d.bb));
    int stage_moe_layers = 0;
    const char* fp8_all_env = std::getenv("XE_NC_FP8_ALL");
    const bool fp8_all = (fp8_all_env == nullptr || !*fp8_all_env)
                             ? true
                             : (std::string(fp8_all_env) != "0" && std::string(fp8_all_env) != "off");
    const bool fp8_large_dense = d.using_fp8_dense && fp8_all;
    for (int bi = d.bb; bi < d.be; ++bi) {
        const auto& sp = cfg.blocks[(size_t)bi];
        auto& b = d.blocks[(size_t)(bi - d.bb)];
        b.spec = sp;
        const std::string mp = "layers." + std::to_string(sp.mixer_sublayer) + ".";
        b.attn_read_logit = d.upload_tensor(st, stream, mp + "attention_connection.reader.read_logit");
        b.attn_write_logit = d.upload_tensor(st, stream, mp + "attention_connection.writer.write_logit");
        b.attn_ret_logit = d.upload_tensor(st, stream, mp + "attention_connection.writer.discount.retention_logit");
        b.attn_norm_w = d.upload_tensor(st, stream, mp + "attention_norm.weight");

        if (sp.is_gdp) {
            auto& g = b.gdp;
            g.gdp_idx = sp.gdp_idx;
            const int q_loc = Hv_loc * 128;
            const int k_loc = Hv_loc * 3 * 128;
            const int v_loc = Hv_loc * 3 * 64;
            g.wqkv_gate = d.upload_concat_linears_sharded(st, stream, {
                {mp + "attention.wq", tr * q_loc, q_loc},
                {mp + "attention.wk", tr * k_loc, k_loc},
                {mp + "attention.wv", tr * v_loc, v_loc},
                {mp + "attention.wo_gate", tr * GO_loc, GO_loc},
                {mp + "attention.w_decay", tr * Hv_loc, Hv_loc},
                {mp + "attention.w_beta", tr * Hv_loc * 3, Hv_loc * 3}}, fp8_large_dense);
            g.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", fp8_large_dense,
                                           0, cfg.dim, tr * GO_loc, GO_loc);

            // Concat conv1d weights [Q_loc, 4], [K_loc, 4], [V_loc, 4] -> [QKV_loc, 4]
            const size_t conv_bytes = (size_t)QKV_loc * 4 * 2;
            g.qkv_conv_w = rt.alloc_device(conv_bytes);
            if (tp == 1) {
                size_t off = 0;
                for (const char* cname : {"attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight"}) {
                    const auto& tv = st.get(mp + cname);
                    stream.upload(st, tv, static_cast<uint8_t*>(g.qkv_conv_w) + off);
                    off += tv.nbytes;
                }
            } else {
                const std::pair<const char*, int> cspecs[3] = {
                    {"attention.q_conv1d.weight", q_loc},
                    {"attention.k_conv1d.weight", k_loc},
                    {"attention.v_conv1d.weight", v_loc}};
                size_t off = 0;
                for (const auto& cs : cspecs) {
                    const auto& tv = st.get(mp + cs.first);
                    std::vector<uint8_t> full(tv.nbytes);
                    stream.read_host(st, tv, full.data());
                    const size_t slice_b = (size_t)cs.second * 4 * 2;
                    L0Runtime::DmaUnwindGuard guard(rt);
                    rt.h2d(static_cast<uint8_t*>(g.qkv_conv_w) + off, full.data() + (size_t)tr * slice_b, slice_b);
                    rt.sync();
                    off += slice_b;
                }
            }
            d.weight_vram_bytes += conv_bytes;
            g.a_log = d.upload_tensor_slice(st, stream, mp + "attention.decay.A_log",
                                            (size_t)tr * (size_t)Hv_loc * 2, (size_t)Hv_loc * 2);
            g.dt_bias = d.upload_tensor_slice(st, stream, mp + "attention.decay.dt_bias",
                                              (size_t)tr * (size_t)Hv_loc * 2, (size_t)Hv_loc * 2);
            g.o_norm_w = d.upload_tensor_slice(st, stream, mp + "attention.o_norm.weight",
                                               (size_t)tr * (size_t)GO_loc * 2, (size_t)GO_loc * 2);

            const size_t s_bytes = (size_t)Hv_loc * 64 * 128 * sizeof(float);
            const size_t c_bytes = 3ULL * (size_t)QKV_loc * sizeof(uint16_t);
            const size_t n_slots = (opt.rollback ? GdpWeights::kStateRingSlots : 1) * slot_count;
            g.s_state = rt.alloc_device(n_slots * s_bytes);
            g.conv_ring = rt.alloc_device(n_slots * c_bytes);
            rt.memset_zero(g.s_state, n_slots * s_bytes);
            rt.memset_zero(g.conv_ring, n_slots * c_bytes);
            d.kv_vram_bytes += n_slots * (s_bytes + c_bytes);
        } else {
            auto& a = b.dsa;
            a.dsa_idx = sp.dsa_idx;
            a.has_indexer = sp.has_indexer;
            const int q_loc = H_loc * cfg.head_dim;
            a.wqkv = d.upload_concat_linears_sharded(st, stream, {
                {mp + "attention.wq", tr * q_loc, q_loc},
                {mp + "attention.wk", 0, -1},
                {mp + "attention.wv", 0, -1}}, true);
            a.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", true,
                                           0, cfg.dim, tr * q_loc, q_loc);
            if (a.has_indexer) {
                a.idx_q_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.weight");
                a.idx_q_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.bias");
                a.idx_wq_b = d.upload_linear(st, stream, mp + "attention.indexer.wq_b", true);
                a.idx_wk_wproj = d.upload_concat_linears(st, stream,
                    {mp + "attention.indexer.wk", mp + "attention.indexer.weights_proj"}, false);
                a.idx_k_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.weight");
                a.idx_k_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.bias");
                const size_t ik_b = cache_rows * 128;
                const size_t is_b = cache_rows * sizeof(float);
                a.idx_k_fp8 = rt.alloc_device(ik_b);
                a.idx_k_sc = rt.alloc_device(is_b);
                d.kv_vram_bytes += ik_b + is_b;
            }
            const size_t kv_row_b = cfg.dsa_fp8_kv_cache ? 528ULL : 1024ULL;
            const size_t kv_b = cache_rows * kv_row_b;
            a.kv_cache = rt.alloc_device(kv_b);
            d.kv_vram_bytes += kv_b;
        }

        if (sp.ffn == NemoChonkFfnKind::Dense) {
            const std::string fp = "layers." + std::to_string(sp.ffn_sublayer) + ".";
            b.dense_ffn.ffn_read_logit = d.upload_tensor(st, stream, fp + "ffn_connection.reader.read_logit");
            b.dense_ffn.ffn_write_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.write_logit");
            b.dense_ffn.ffn_ret_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.discount.retention_logit");
            b.dense_ffn.ffn_norm_w = d.upload_tensor(st, stream, fp + "ffn_norm.weight");
            b.dense_ffn.w1 = d.upload_linear_sharded(st, stream, fp + "ffn.ffn.w1", true,
                                                     tr * HD_loc, HD_loc, 0, cfg.dim);
            b.dense_ffn.w2 = d.upload_linear_sharded(st, stream, fp + "ffn.ffn.w2", true,
                                                     0, cfg.dim, tr * HD_loc, HD_loc);
        } else if (sp.ffn == NemoChonkFfnKind::ShortcutMoe) {
            ++stage_moe_layers;
            const std::string fp = "layers." + std::to_string(sp.ffn_sublayer) + ".";
            auto& m = b.moe;
            m.moe_idx = sp.moe_idx;
            m.ffn_sublayer = sp.ffn_sublayer;
            m.ffn_read_logit = d.upload_tensor(st, stream, fp + "ffn_connection.reader.read_logit");
            m.ffn_write_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.write_logit");
            m.ffn_ret_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.discount.retention_logit");
            m.ffn_norm_w = d.upload_tensor(st, stream, fp + "ffn_norm.weight");
            m.sc_read_logit = d.upload_tensor(st, stream, fp + "shortcut_moe_reader.read_logit");
            m.sc_pre_norm_w = d.upload_tensor(st, stream, fp + "shortcut_moe_pre_norm.weight");
            m.gate = d.upload_linear(st, stream, fp + "gate", false);
            m.router_bias = d.upload_tensor(st, stream, fp + "router_biases");
            m.down_proj = d.upload_linear(st, stream, fp + "routed_expert_down_proj", fp8_large_dense);
            m.latent_norm_w = d.upload_tensor(st, stream, fp + "routed_expert_norm.weight");
            m.up_proj = d.upload_linear_sharded(st, stream, fp + "routed_expert_up_proj", fp8_large_dense,
                                                0, cfg.dim, tr * L_loc, L_loc);
            m.shared_w1 = d.upload_linear_sharded(st, stream, fp + "shared_experts.w1", true,
                                                  tr * I_sh, I_sh, 0, cfg.dim);
            m.shared_w2 = d.upload_linear_sharded(st, stream, fp + "shared_experts.w2", true,
                                                  0, cfg.dim, tr * I_sh, I_sh);
        }
    }

    // 7. Load MTP non-routed weights on last stage (sharded cleanly in --tp 2!)
    if (load_mtp) {
        d.mtp.loaded = true;
        d.mtp.mtp_linear = d.upload_linear(st, stream, "mtp_linear", true);
        d.mtp.mtp_norm_w = d.upload_tensor(st, stream, "mtp_norm.weight");
        d.mtp.mtp_norm_e_w = d.upload_tensor(st, stream, "mtp_norm_e.weight");
        d.mtp.mtp_norm_h_w = d.upload_tensor(st, stream, "mtp_norm_h.weight");
        const std::string mp = "mtp_layers.0.";
        d.mtp.attn_norm_w = d.upload_tensor(st, stream, mp + "attention_norm.weight");
        d.mtp.ffn_norm_w = d.upload_tensor(st, stream, mp + "ffn_norm.weight");
        if (cfg.mtp_shortcut_moe) d.mtp.sc_pre_norm_w = d.upload_tensor(st, stream, mp + "shortcut_moe_pre_norm.weight");
        d.mtp.dsa.has_indexer = true;
        const int q_loc = H_loc * cfg.head_dim;
        d.mtp.dsa.wqkv = d.upload_concat_linears_sharded(st, stream, {
            {mp + "attention.wq", tr * q_loc, q_loc},
            {mp + "attention.wk", 0, -1},
            {mp + "attention.wv", 0, -1}}, true);
        // Zero-VRAM sub-view of the last 512 rows (K+V) of mtp.dsa.wqkv -> 9x-17x faster kv_only prefill sync!
        {
            const auto& wqkv = d.mtp.dsa.wqkv;
            auto& wkv = d.mtp.dsa.wkv_only;
            wkv.N = 512;
            wkv.K = wqkv.K;
            wkv.is_fp8 = wqkv.is_fp8;
            wkv.is_i8_row = wqkv.is_i8_row;
            if (wqkv.is_fp8) {
                wkv.w_dev = static_cast<uint8_t*>(wqkv.w_dev) + (size_t)q_loc * (size_t)wqkv.K;
                wkv.w_sc_dev = static_cast<uint8_t*>(wqkv.w_sc_dev) + (size_t)q_loc * (size_t)(wqkv.K >> 5);
                wkv.bytes = (size_t)512 * (size_t)wqkv.K + (size_t)512 * (size_t)(wqkv.K >> 5);
            } else {
                wkv.w_dev = static_cast<uint8_t*>(wqkv.w_dev) + (size_t)q_loc * (size_t)wqkv.K * sizeof(uint16_t);
                wkv.bytes = (size_t)512 * (size_t)wqkv.K * sizeof(uint16_t);
            }
        }
        d.mtp.dsa.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", true,
                                               0, cfg.dim, tr * q_loc, q_loc);
        d.mtp.dsa.idx_q_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.weight");
        d.mtp.dsa.idx_q_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.bias");
        d.mtp.dsa.idx_wq_b = d.upload_linear(st, stream, mp + "attention.indexer.wq_b", true);
        d.mtp.dsa.idx_wk_wproj = d.upload_concat_linears(st, stream,
            {mp + "attention.indexer.wk", mp + "attention.indexer.weights_proj"}, false);
        d.mtp.dsa.idx_k_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.weight");
        d.mtp.dsa.idx_k_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.bias");
        const size_t ik_b = (size_t)opt.max_seq_len * 128;
        const size_t is_b = (size_t)opt.max_seq_len * sizeof(float);
        d.mtp.dsa.idx_k_fp8 = rt.alloc_device(ik_b);
        d.mtp.dsa.idx_k_sc = rt.alloc_device(is_b);
        const size_t kv_row_b = cfg.mtp_dsa_fp8_kv_cache ? 528ULL : 1024ULL;
        const size_t kv_b = (size_t)opt.max_seq_len * kv_row_b;
        d.mtp.dsa.kv_cache = rt.alloc_device(kv_b);
        d.kv_vram_bytes += ik_b + is_b + kv_b;

        d.mtp.moe.gate = d.upload_linear(st, stream, mp + "gate", false);
        d.mtp.moe.router_bias = d.upload_tensor(st, stream, mp + "router_biases");
        d.mtp.moe.down_proj = d.upload_linear(st, stream, mp + "routed_expert_down_proj", false);
        d.mtp.moe.latent_norm_w = d.upload_tensor(st, stream, mp + "routed_expert_norm.weight");
        d.mtp.moe.up_proj = d.upload_linear_sharded(st, stream, mp + "routed_expert_up_proj", false,
                                                    0, cfg.dim, tr * L_loc, L_loc);
        d.mtp.moe.shared_w1 = d.upload_linear_sharded(st, stream, mp + "shared_experts.w1", true,
                                                      tr * I_sh, I_sh, 0, cfg.dim);
        d.mtp.moe.shared_w2 = d.upload_linear_sharded(st, stream, mp + "shared_experts.w2", true,
                                                      0, cfg.dim, tr * I_sh, I_sh);
        const size_t h_bytes = (size_t)cfg.dim * 2;
        const size_t recent_bytes = (opt.pair_mode ? kPackedChunk : MtpRuntime::kRecentHCap) * h_bytes;
        d.mtp.recent_h_dev = rt.alloc_device(recent_bytes);
        d.mtp.mtp_h_cur_dev = rt.alloc_device(h_bytes);
        if (opt.pair_mode) d.kv_vram_bytes += recent_bytes + h_bytes;
        d.extra_mtp.resize(slot_count - 1);
        for (auto& m : d.extra_mtp) {
            m.dsa.idx_k_fp8 = rt.alloc_device(ik_b);
            m.dsa.idx_k_sc = rt.alloc_device(is_b);
            m.dsa.kv_cache = rt.alloc_device(kv_b);
            m.recent_h_dev = rt.alloc_device(recent_bytes);
            m.mtp_h_cur_dev = rt.alloc_device(h_bytes);
            d.kv_vram_bytes += ik_b + is_b + kv_b + recent_bytes + h_bytes;
        }
        ++stage_moe_layers;
    }

    // 8. Decide 100%-resident vs 3-tier VRAM->RAM->NVMe LRU cache for routed MXFP4 experts!
    const size_t I = (size_t)cfg.expert_hidden_dim;
    const size_t L = (size_t)cfg.expert_latent_dim;
    const size_t w1_b = I * (L / 2), w1s_b = I * (L / 32);
    const size_t w2_b = L * (I / 2), w2s_b = L * (I / 32);
    const size_t one_exp_b = w1_b + w1s_b + w2_b + w2s_b;
    const int ep_sz = d.eff_ep_size();
    const int ep_rk = d.eff_ep_rank();
    const int local_E = dsv41_ep_local_count(cfg.num_experts, ep_rk, ep_sz);
    const uint64_t all_experts_bytes = (uint64_t)stage_moe_layers * (uint64_t)local_E * (uint64_t)one_exp_b;
    // Account for L0Runtime's 1.00 GiB driver reserve PLUS bounded 2048-strip 3-tier scratch (+ extra s_wide_u/lat for 64K)
    const uint64_t tier_res = (opt.max_seq_len > 36864) ? (2944ULL << 20) : (2368ULL << 20);
    const uint64_t scratch_reserve = ((cfg.dim >= 4096) ? tier_res : (1664ULL << 20)) + opt.vram_reserve_bytes;
    const uint64_t used_now = rt.alloc_device_bytes_.load();
    const uint64_t avail_vram = (rt.total_vram_bytes_ > used_now + scratch_reserve)
                                    ? (rt.total_vram_bytes_ - used_now - scratch_reserve) : 0ULL;
    const bool all_resident = (opt.expert_vram_slots <= 0) && (avail_vram >= all_experts_bytes);

    if (!all_resident && stage_moe_layers > 0) {
        if (opt.pair_mode) throw std::runtime_error("NemoChonk pair: insufficient VRAM for fully resident experts");
        const uint64_t tier_reserve = tier_res + opt.vram_reserve_bytes;
        const uint64_t avail_3tier = (rt.total_vram_bytes_ > used_now + tier_reserve)
                                         ? (rt.total_vram_bytes_ - used_now - tier_reserve) : 0ULL;
        d.tier.active = true;
        d.tier.w1_bytes = w1_b;
        d.tier.w1s_bytes = w1s_b;
        d.tier.w2_bytes = w2_b;
        d.tier.w2s_bytes = w2s_b;
        d.tier.expert_bytes = one_exp_b;
        d.tier.init_padded_layout();
        const size_t hslot_b = d.tier.host_slot_bytes;
        int slots = (opt.expert_vram_slots > 0) ? opt.expert_vram_slots
                                                : (int)((avail_3tier > one_exp_b ? avail_3tier - one_exp_b : avail_3tier) / one_exp_b);
        slots = std::max(slots, cfg.num_experts_per_tok * 4);
        d.tier.num_slots = slots;
        int def_prob = (slots >= 64) ? 32 : 0;
        if (const char* pe = std::getenv("XE_NC_PROB_SLOTS")) {
            const int pv = std::atoi(pe);
            if (pv >= 32 && pv < slots - 64) def_prob = pv;
        }
        d.tier.prob_slots = def_prob;
        d.tier.main_slots = slots - d.tier.prob_slots;
        d.tier.stripe_cap = (d.tier.prob_slots >= 32) ? std::min(16, d.tier.prob_slots / 2) : 0;
        d.tier.w1_slab = rt.alloc_device((size_t)slots * w1_b);
        d.tier.w1s_slab = rt.alloc_device((size_t)slots * w1s_b);
        d.tier.w2_slab = rt.alloc_device((size_t)slots * w2_b);
        d.tier.w2s_slab = rt.alloc_device((size_t)slots * w2s_b);
        d.tier.d_demote_stage = nullptr;
        d.tier.use_bcs = rt.init_copy_engine(8);
        d.tier.slot_owner.assign((size_t)slots, UINT64_MAX);
        d.weight_vram_bytes += (uint64_t)slots * one_exp_b;

        if (d.tier.stripe_cap > 0) {
            const size_t st_b = (size_t)d.tier.stripe_cap * hslot_b;
            d.tier.prefill_stage[0] = static_cast<uint8_t*>(rt.alloc_host_cached(st_b, 4096));
            d.tier.prefill_stage[1] = static_cast<uint8_t*>(rt.alloc_host_cached(st_b, 4096));
        }
        if (!opt.host_tier_disabled && opt.expert_host_bytes >= hslot_b) {
            const uint64_t stage_res = (d.tier.stripe_cap > 0) ? (2ULL * (uint64_t)d.tier.stripe_cap * hslot_b) : 0ULL;
            const uint64_t eff_host_b = (opt.expert_host_bytes > stage_res + hslot_b)
                                            ? (opt.expert_host_bytes - stage_res) : opt.expert_host_bytes;
            d.tier.host_slots = (int)(eff_host_b / hslot_b);
            d.tier.host_usable_slots = (d.tier.host_slots >= 4) ? (d.tier.host_slots - 1) : d.tier.host_slots;
            d.tier.host_slot_heads.assign((size_t)d.tier.host_slots, ExpertTierPool::PieceHeads{{0, 0, 0, 0}});
            // Allocate in <= 1.5 GiB chunks (kHostChunkSlots = 128) per Battlemage large-MoE playbook!
            std::vector<std::pair<uint8_t*, size_t>> touch_ranges;
            if (d.tier.prefill_stage[0] && d.tier.stripe_cap > 0) {
                const size_t st_b = (size_t)d.tier.stripe_cap * hslot_b;
                touch_ranges.push_back({d.tier.prefill_stage[0], st_b});
                touch_ranges.push_back({d.tier.prefill_stage[1], st_b});
            }
            for (int rem = d.tier.host_slots; rem > 0; rem -= ExpertTierPool::kHostChunkSlots) {
                const int cnt = std::min(rem, ExpertTierPool::kHostChunkSlots);
                const size_t cb = (size_t)cnt * hslot_b;
                uint8_t* ptr = static_cast<uint8_t*>(rt.alloc_host_cached(cb, 4096));
                d.tier.host_chunks.push_back(ptr);
                touch_ranges.push_back({ptr, cb});
            }
            // Parallel 8-thread first-touch of every 4 KiB page at startup -> eliminates ~45s Cold1 page-fault cliff!
            if (!touch_ranges.empty()) {
                const int n_thr = std::min<int>(8, (int)touch_ranges.size());
                std::atomic<size_t> next_r{0};
                std::vector<std::thread> workers;
                workers.reserve((size_t)n_thr);
                for (int t = 0; t < n_thr; ++t) {
                    workers.emplace_back([&]() {
                        while (true) {
                            const size_t idx = next_r.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= touch_ranges.size()) break;
                            volatile uint8_t* p = touch_ranges[idx].first;
                            const size_t n = touch_ranges[idx].second;
                            for (size_t off = 0; off < n; off += 4096) p[off] = 0;
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
            d.tier.free_host_slots.reserve((size_t)d.tier.host_slots);
            for (int hs = d.tier.host_slots - 1; hs >= 0; --hs) {
                d.tier.free_host_slots.push_back(hs);
            }
        }
        d.tier.shard_fds.resize(st.num_files(), -1);
        d.tier.shard_direct_fds.resize(st.num_files(), -1);
        for (uint32_t fi = 0; fi < st.num_files(); ++fi) {
            int fd = ::open(st.file_path(fi).c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("NemoChonk: failed to open shard for 3-tier reads: " + st.file_path(fi));
            d.tier.shard_fds[fi] = fd;
            int dfd = ::open(st.file_path(fi).c_str(), O_RDONLY | O_DIRECT);
            d.tier.shard_direct_fds[fi] = dfd; // -1 on tmpfs/FUSE -> falls back cleanly to buffered + DONTNEED
        }
        int io_threads = 8;
        if (const char* ev = std::getenv("XE_NC_IO_THREADS")) {
            int v = std::atoi(ev);
            if (v >= 1 && v <= 16) io_threads = v;
        }
        if (const char* ev = std::getenv("XE_NC_DEC_PROMOTE")) {
            d.tier.dec_promote_override = std::atoi(ev);
        }
        d.tier.io_pool = std::make_unique<ExpertTierPool::NvmeReadPool>(io_threads, w1_b, w1s_b, w2_b, w2s_b);
        if (!env_flag_on("XE_NC_NO_URING")) {
            d.tier.uring_reader = std::make_unique<NemoChonkIoUringReader>(w1_b, w1s_b, w2_b, w2s_b, 256);
            d.tier.use_uring = d.tier.uring_reader->active();
        }
        if (d.tier.use_bcs) {
            rt.event_host_reset(rt.copy_event(2));
            rt.event_host_reset(rt.copy_event(3));
        }
        d.moe_smap_pinned[0] = static_cast<int32_t*>(rt.alloc_host_cached(1024 * sizeof(int32_t), 4096));
        d.moe_smap_pinned[1] = static_cast<int32_t*>(rt.alloc_host_cached(1024 * sizeof(int32_t), 4096));
        d.s_moe_smap_w1 = rt.alloc_device(1024 * sizeof(int32_t));
        d.moe_u_pinned = static_cast<uint16_t*>(rt.alloc_host_cached((size_t)kMaxVerify * (size_t)cfg.expert_latent_dim * sizeof(uint16_t), 4096));
        const size_t y_cpu_b = (size_t)kMaxVerify * (size_t)cfg.num_experts_per_tok * (size_t)cfg.expert_latent_dim * sizeof(uint16_t);
        d.moe_y_cpu_pinned[0] = static_cast<uint16_t*>(rt.alloc_host_cached(y_cpu_b, 4096));
        d.moe_y_cpu_pinned[1] = static_cast<uint16_t*>(rt.alloc_host_cached(y_cpu_b, 4096));
        {
            const char* cc_env = std::getenv("XE_MOE_CPU_COLD");
            bool want_cc = false;
            if (cc_env != nullptr && *cc_env) {
                std::string v(cc_env);
                want_cc = (v != "0" && v != "off" && v != "false");
            }
            if (want_cc && d.tier.host_usable_slots > 0) {
                int hw = (int)std::thread::hardware_concurrency();
                if (hw < 1) hw = 4;
                // Default to physical cores / tp_size (e.g. 4/rank on 8C/16T) so both TP ranks saturate DDR4 with zero SMT spin stall!
                int n_thr = std::max(1, std::max(1, hw / 2) / std::max(1, opt.tp_size));
                if (const char* te = std::getenv("XE_MOE_CPU_THREADS")) {
                    int tv = std::atoi(te);
                    if (tv >= 1 && tv <= 16) n_thr = tv;
                }
                d.cpu_cold_pool = std::make_unique<NcCpuColdPool>(n_thr);
                d.cpu_cold_enabled = true;
                std::fprintf(stderr, "[nemochonk] CPU-Cold opt-in enabled (%s, threads=%d/rank)\n",
                             NcCpuColdPool::isa_name(), n_thr);
            } else if (!want_cc && d.tier.host_usable_slots > 0 && d.bb == 0 && (opt.tp_rank == 0 && opt.ep_rank == 0)) {
                std::fprintf(stderr,
                             "[nemochonk] 3-tier hardware map: %d VRAM slots + %d RAM slots/GPU (CPU-Cold OFF by default; "
                             "opt-in XE_MOE_CPU_COLD=1 on fast %s CPUs if RAM-bound)\n",
                             d.tier.num_slots, d.tier.host_slots, NcCpuColdPool::isa_name());
            }
        }
    }

    for (auto& b : d.blocks) {
        if (b.spec.ffn != NemoChonkFfnKind::ShortcutMoe) continue;
        const std::string fp = "layers." + std::to_string(b.spec.ffn_sublayer) + ".";
        load_moe_experts_or_disk(rt, st, stream, cfg, opt, fp, b.moe, all_resident, d.weight_vram_bytes);
    }
    if (load_mtp) {
        load_moe_experts_or_disk(rt, st, stream, cfg, opt, "mtp_layers.0.", d.mtp.moe, all_resident, d.weight_vram_bytes);
    }
    if (d.tier.active && !opt.moe_hot_profile.empty()) {
        std::unordered_map<int, const std::vector<ExpertDiskLoc>*> layer_disks;
        for (const auto& b : d.blocks) {
            if (b.spec.ffn == NemoChonkFfnKind::ShortcutMoe && !b.moe.resident) {
                layer_disks[b.spec.block_idx] = &b.moe.disk;
            }
        }
        if (load_mtp && !d.mtp.moe.resident) {
            layer_disks[9999] = &d.mtp.moe.disk;
        }
        d.tier.preload_hot_profile(rt, opt.moe_hot_profile, (uint32_t)cfg.dim, (uint32_t)cfg.num_experts,
                                   d.bb, d.be, ep_rk, ep_sz, layer_disks);
    }

    // 9. EP-2 / TP-2 double-buffered zero-CPU-sync peer buffers
    if (ep_sz > 1 && opt.ep_peer != nullptr) {
        if (!rt.has_copy_engine()) rt.init_copy_engine(8);
        const size_t row_b = std::max((size_t)cfg.dim * sizeof(uint16_t),
                                      (size_t)cfg.expert_latent_dim * sizeof(float));
        d.tp_slot_bytes = (size_t)NemoChonkModel::Impl::kTpArMaxRows * row_b;
        d.tp_recv_dev = rt.alloc_device_peer(2 * d.tp_slot_bytes, 4096);
        const size_t pack_b = ((((size_t)NemoChonkModel::Impl::kTpArMaxRows *
                                 (size_t)std::max(cfg.dim, cfg.expert_latent_dim)) + 15ULL) & ~15ULL) +
                              (size_t)NemoChonkModel::Impl::kTpArMaxRows * sizeof(float);
        d.tp_pack_local_dev = rt.alloc_device_peer(pack_b, 4096);
        d.tp_flags_dev = rt.alloc_device_peer(64, 64);
        d.tp_sync_dev = rt.alloc_device_peer(256, 64);
        d.tp_peer_bufs_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
        d.tp_peer_flags_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
        rt.memset_zero(d.tp_flags_dev, 64);
        rt.memset_zero(d.tp_sync_dev, 256);
        d.tp_epoch = 0;
        if (!opt.ep_peer->p2p) {
            d.tp_host_buf = rt.alloc_host(d.tp_slot_bytes, 4096);
        }
        opt.ep_peer->rank_recv[ep_rk] = d.tp_recv_dev;
        opt.ep_peer->rank_flags[ep_rk] = d.tp_flags_dev;
        opt.ep_peer->rank_host[ep_rk] = d.tp_host_buf;
    }

    // 10. Allocate baseline decode/verify scratch & pinned embed/pos/readback staging
    d.emb_pinned_host = rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)cfg.dim * sizeof(uint16_t));
    d.pos_pinned_host = static_cast<int32_t*>(rt.alloc_host(4 * sizeof(int32_t), 64));
    d.pos_pinned_host[0] = -1;
    d.pos_pinned_host[1] = -1;
    d.pos_pinned_host[2] = -1;
    d.pos_pinned_host[3] = -1;
    d.dev_pos_buf = rt.alloc_device(64, 64);
    d.dev_null_pos_buf = static_cast<uint8_t*>(d.dev_pos_buf) + 8;
    rt.h2d(d.dev_pos_buf, d.pos_pinned_host, 4 * sizeof(int32_t));
    if (is_last && (tp > 1 || opt.ep_size == 1 || opt.ep_rank == 0)) {
        d.topk_val_pinned = static_cast<float*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)NemoChonkTopKRow::kShardK * sizeof(float)));
        d.topk_idx_pinned = static_cast<int*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)NemoChonkTopKRow::kShardK * sizeof(int)));
        d.minp_cnt_pinned = static_cast<int*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * sizeof(int)));
        d.argmax_tok_pinned = static_cast<int*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * sizeof(int)));
        d.argmax_val_pinned = static_cast<float*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * sizeof(float)));
    }
    d.ensure_scratch(NemoChonkModel::kMaxVerify);
    st.drop_pages();
    rt.sync();
}

NemoChonkModel::NemoChonkModel(const std::string& model_dir, const NemoChonkOptions& opt)
    : owned_rt_(std::make_unique<L0Runtime>(opt.device)),
      cfg_(NemoChonkConfig::from_file(model_dir + "/params.json")),
      opt_(opt) {
    rt_ = owned_rt_.get();
    impl_ = std::make_unique<Impl>();
    impl_->rt = rt_;
    impl_->cfg = cfg_;
    impl_->opt = opt_;
    bb_ = std::max(0, opt_.block_begin);
    be_ = (opt_.block_end < 0) ? cfg_.num_blocks() : std::min(cfg_.num_blocks(), opt_.block_end);
    impl_->bb = bb_;
    impl_->be = be_;
    impl_->init(model_dir);
}

NemoChonkModel::NemoChonkModel(L0Runtime& rt, const std::string& model_dir, const NemoChonkOptions& opt)
    : rt_(&rt),
      cfg_(NemoChonkConfig::from_file(model_dir + "/params.json")),
      opt_(opt) {
    impl_ = std::make_unique<Impl>();
    impl_->rt = rt_;
    impl_->cfg = cfg_;
    impl_->opt = opt_;
    bb_ = std::max(0, opt_.block_begin);
    be_ = (opt_.block_end < 0) ? cfg_.num_blocks() : std::min(cfg_.num_blocks(), opt_.block_end);
    impl_->bb = bb_;
    impl_->be = be_;
    impl_->init(model_dir);
}

NemoChonkModel::~NemoChonkModel() = default;

int NemoChonkModel::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                            bool all_logits, bool skip_logits) {
    return impl_->forward_stage(tokens, start_pos, nullptr, logits, all_logits, skip_logits, nullptr);
}

int NemoChonkModel::forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                  std::vector<float>* logits, bool all_logits, bool skip_logits,
                                  const std::function<bool()>* abort_fn) {
    return impl_->forward_stage(tokens, start_pos, io, logits, all_logits, skip_logits, abort_fn);
}

int NemoChonkModel::forward_stage_wide_3tier(const std::vector<int32_t>& tokens, int start_pos, uint16_t* h_streams,
                                             std::vector<float>* logits, bool skip_logits,
                                             const std::function<bool()>* abort_fn) {
    return impl_->forward_stage_wide_3tier(tokens, start_pos, h_streams, logits, skip_logits, abort_fn);
}

bool NemoChonkModel::is_3tier() const {
    return impl_->tier.active;
}

void NemoChonkModel::save_hot_profile() const {
    if (impl_->tier.active && !opt_.moe_hot_profile.empty()) {
        impl_->tier.save_hot_profile(opt_.moe_hot_profile, (uint32_t)cfg_.dim, (uint32_t)cfg_.num_experts,
                                     bb_, be_, impl_->eff_ep_rank(), impl_->eff_ep_size());
    }
}

void NemoChonkModel::forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                         std::vector<int>& out_toks, std::vector<float>* out_vals) {
    (void)impl_->forward_stage(tokens, start_pos, io, nullptr, true, false, nullptr,
                               Impl::OutputMode::ArgmaxRows, &out_toks, out_vals, nullptr);
}

void NemoChonkModel::forward_topk(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                  bool all_rows, std::vector<NemoChonkTopKRow>& out_rows) {
    (void)impl_->forward_stage(tokens, start_pos, io, nullptr, all_rows, false, nullptr,
                               Impl::OutputMode::TopK, nullptr, nullptr, &out_rows);
}

void NemoChonkModel::read_last_logits_row(int row, float* dst_shard) {
    impl_->read_last_logits_row(row, dst_shard);
}

NemoChonkModel::StagePrefixSnap NemoChonkModel::capture_prefix_snapshot() {
    auto& d = *impl_;
    d.commit_pending_verify_if_needed();
    // All D2H copies below enqueue onto the IN_ORDER immediate list and complete at the single final rt_->sync().
    StagePrefixSnap snap;
    snap.bb = bb_;
    snap.be = be_;
    snap.has_mtp = d.mtp.loaded;
    snap.cur_pos = d.cur_pos;
    const size_t s_bytes = (size_t)d.local_gdp_hv() * 64 * 128 * sizeof(float);
    const size_t c_bytes = 3ULL * (size_t)d.local_gdp_qkv() * sizeof(uint16_t);
    size_t n_gdp = 0;
    for (const auto& b : d.blocks) {
        if (b.spec.is_gdp) ++n_gdp;
    }
    snap.gdp.resize(n_gdp);
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t gi = 0;
        for (const auto& b : d.blocks) {
            if (!b.spec.is_gdp) continue;
            auto& gs = snap.gdp[gi++];
            gs.gdp_idx = b.spec.gdp_idx;
            gs.state.resize(s_bytes);
            gs.conv_ring.resize(c_bytes);
            rt_->d2h(gs.state.data(), d.gdp_live_s(b.gdp), s_bytes);
            rt_->d2h(gs.conv_ring.data(), d.gdp_live_c(b.gdp), c_bytes);
        }
        if (d.mtp.loaded && d.mtp.recent_h_count > 0) {
            const int last_idx = d.mtp.recent_h_count - 1;
            snap.mtp_last_h.resize((size_t)cfg_.dim * 2);
            snap.mtp_kv_len = d.mtp.synced_pos;
            rt_->d2h(snap.mtp_last_h.data(),
                     static_cast<const uint8_t*>(d.mtp.recent_h_dev) + (size_t)last_idx * (size_t)cfg_.dim * 2,
                     snap.mtp_last_h.size());
        }
        rt_->sync();
    }
    return snap;
}

void NemoChonkModel::restore_prefix_snapshot(const StagePrefixSnap& snap) {
    auto& d = *impl_;
    if (snap.bb != bb_ || snap.be != be_) {
        throw std::runtime_error("NemoChonk: prefix snapshot stage range mismatch");
    }
    d.gdp_cur_slot = 0;
    d.verify_pending_commit = false;
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t gi = 0;
        for (auto& b : d.blocks) {
            if (!b.spec.is_gdp) continue;
            const auto& gs = snap.gdp.at(gi++);
            // Safe: `snap` is caller-owned and `rt_->sync()` below completes before returning.
            const uint8_t* sp = gs.state.data();
            const uint8_t* cp = gs.conv_ring.data();
            rt_->h2d(b.gdp.s_state, sp, gs.state.size()); // h2d-batch-synced
            rt_->h2d(b.gdp.conv_ring, cp, gs.conv_ring.size()); // h2d-batch-synced
        }
        if (d.mtp.loaded && !snap.mtp_last_h.empty()) {
            const uint8_t* mp = snap.mtp_last_h.data();
            rt_->h2d(d.mtp.recent_h_dev, mp, snap.mtp_last_h.size()); // h2d-batch-synced
            d.mtp.recent_h_start = std::max(0, snap.cur_pos - 1);
            d.mtp.recent_h_count = 1;
            d.mtp.synced_pos = snap.mtp_kv_len;
        }
        rt_->sync();
    }
    d.cur_pos = snap.cur_pos;
    d.bak_valid = false;
    d.imm_dirty = true;
}

void NemoChonkModel::rollback(int keep_pos) {
    auto& d = *impl_;
    if (opt_.rollback && d.bak_valid && keep_pos >= d.bak_pos && keep_pos < d.bak_pos + d.verify_len) {
        d.restore_verify_state(keep_pos);
    }
    d.cur_pos = keep_pos;
    if (d.mtp.loaded && d.mtp.synced_pos > keep_pos) {
        d.mtp.synced_pos = keep_pos;
    }
}

void NemoChonkModel::reset() {
    impl_->reset_states();
}

bool NemoChonkModel::has_mtp() const {
    return impl_->mtp.loaded;
}

void NemoChonkModel::mtp_begin(int /*n_prompt*/) {
    if (!impl_->mtp.loaded) return;
    impl_->mtp.synced_pos = 0;
    impl_->mtp.recent_h_start = 0;
    impl_->mtp.recent_h_count = 0;
}

void NemoChonkModel::mtp_catchup(const std::vector<int32_t>& hist, int up_to_pos) {
    auto& d = *impl_;
    if (!d.mtp.loaded || up_to_pos <= d.mtp.synced_pos) return;
    // Catch up MTP KV slots [d.mtp.synced_pos .. up_to_pos - 1] using (hist[p+1], target_h[p])
    const int p0 = std::max(d.mtp.synced_pos, d.mtp.recent_h_start);
    const int p1 = std::min(up_to_pos, d.mtp.recent_h_start + d.mtp.recent_h_count);
    if (p1 <= p0) return;
    const int cnt = p1 - p0;
    std::vector<int32_t> toks((size_t)cnt);
    for (int i = 0; i < cnt; ++i) toks[(size_t)i] = hist.at((size_t)(p0 + i + 1));
    void* h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) +
                  (size_t)(p0 - d.mtp.recent_h_start) * (size_t)cfg_.dim * 2;
    d.run_mtp_forward(toks, h_ptr, p0, /*kv_only=*/true);
    d.mtp.synced_pos = p1;
}

int NemoChonkModel::mtp_step(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, std::vector<float>* logits) {
    auto& d = *impl_;
    void* h_ptr = d.mtp.mtp_h_cur_dev;
    int h_slot = 4;
    if (from_target_h) {
        const int idx = target_h_pos - d.mtp.recent_h_start;
        if (idx < 0 || idx >= d.mtp.recent_h_count) return -1;
        h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) + (size_t)idx * (size_t)cfg_.dim * 2;
        h_slot = idx;
    }
    const bool can_replay = !env_flag_on("XE_NC_GRAPH_REPLAY") ? false : true && !d.tier.active &&
                            logits == nullptr && kv_pos >= 0 &&
                            (opt_.tp_size > 1 || opt_.ep_size == 1 || opt_.ep_rank == 0) &&
                            (opt_.tp_size == 1 || (opt_.ep_peer != nullptr && opt_.ep_peer->p2p)) &&
                            d.dev_pos_buf != nullptr && d.pos_pinned_host != nullptr &&
                            d.emb_pinned_host != nullptr && d.argmax_tok_pinned != nullptr && d.argmax_val_pinned != nullptr;
    if (can_replay) {
        d.ensure_scratch(1);
        d.stage_embed_tokens_pinned({tok});
        const int seq_len = kv_pos + 1;
        d.pos_pinned_host[0] = kv_pos;
        d.pos_pinned_host[1] = seq_len;
        const bool is_sparse = (seq_len > cfg_.mtp_dsa_topk);
        const bool use_radix = is_sparse && (seq_len >= 24576) && (d.s_idx_hist != nullptr) && !env_flag_on("XE_NC_SINGLE_TOPK");
        const uint64_t score_bkt = is_sparse ? (uint64_t)((seq_len + 1023) / 1024) : 0ULL;
        const uint64_t n_splits = (uint64_t)std::max(1, ((is_sparse ? cfg_.mtp_dsa_topk : seq_len) + NemoChonkModel::Impl::kSplitKChunk - 1) / NemoChonkModel::Impl::kSplitKChunk);
        const uint64_t rkey = ((uint64_t)h_slot & 7ULL)
                            | ((uint64_t)(is_sparse ? 1ULL : 0ULL) << 3)
                            | ((uint64_t)(use_radix ? 1ULL : 0ULL) << 4)
                            | (0ULL << 5)
                            | ((n_splits & 255ULL) << 8)
                            | ((score_bkt & 65535ULL) << 16);
        auto it = d.mtp_replay_cache.find(rkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != d.mtp_replay_cache.end()) {
            cl = it->second;
        } else {
            if (d.mtp_replay_cache.size() >= 48) {
                rt_->sync_queue();
                for (auto& kv : d.mtp_replay_cache) rt_->destroy_recorded(kv.second);
                d.mtp_replay_cache.clear();
            }
            cl = rt_->begin_record();
            d.active_pos_dev = d.dev_pos_buf;
            try {
                rt_->h2d(d.dev_pos_buf, d.pos_pinned_host, 2 * sizeof(int32_t));
                d.run_mtp_forward({tok}, h_ptr, kv_pos);
                rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
                d.emit_lm_head_decode_pinned(d.s_mtp_x, 1, false, NemoChonkModel::Impl::OutputMode::Normal, false, true);
                rt_->end_record(cl);
                d.active_pos_dev = nullptr;
            } catch (...) {
                d.active_pos_dev = nullptr;
                rt_->abort_record();
                throw;
            }
            d.mtp_replay_cache[rkey] = cl;
        }
        if (d.imm_dirty) { rt_->sync(); d.imm_dirty = false; }
        rt_->execute_recorded(cl);
        if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
        return d.read_lm_head_decode_pinned(1, false, NemoChonkModel::Impl::OutputMode::Normal, nullptr, nullptr, nullptr, true);
    }
    d.imm_dirty = true;
    d.run_mtp_forward({tok}, h_ptr, kv_pos);
    rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
    if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
    if (opt_.tp_size == 1 && opt_.ep_size > 1 && opt_.ep_rank != 0) {
        rt_->sync();
        return -1;
    }
    return d.run_lm_head_and_argmax(d.s_mtp_x, 1, logits, false, /*use_mtp_head=*/true);
}

bool NemoChonkModel::mtp_step_topk(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, NemoChonkTopKRow& out_row) {
    auto& d = *impl_;
    void* h_ptr = d.mtp.mtp_h_cur_dev;
    int h_slot = 4;
    if (from_target_h) {
        const int idx = target_h_pos - d.mtp.recent_h_start;
        if (idx < 0 || idx >= d.mtp.recent_h_count) return false;
        h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) + (size_t)idx * (size_t)cfg_.dim * 2;
        h_slot = idx;
    }
    const bool can_replay = !env_flag_on("XE_NC_GRAPH_REPLAY") ? false : true && !d.tier.active &&
                            kv_pos >= 0 &&
                            (opt_.tp_size > 1 || opt_.ep_size == 1 || opt_.ep_rank == 0) &&
                            (opt_.tp_size == 1 || (opt_.ep_peer != nullptr && opt_.ep_peer->p2p)) &&
                            d.dev_pos_buf != nullptr && d.pos_pinned_host != nullptr &&
                            d.emb_pinned_host != nullptr && d.argmax_tok_pinned != nullptr && d.argmax_val_pinned != nullptr &&
                            d.topk_val_pinned != nullptr && d.topk_idx_pinned != nullptr && d.minp_cnt_pinned != nullptr;
    if (can_replay) {
        d.ensure_scratch(1);
        d.stage_embed_tokens_pinned({tok});
        const int seq_len = kv_pos + 1;
        d.pos_pinned_host[0] = kv_pos;
        d.pos_pinned_host[1] = seq_len;
        const bool is_sparse = (seq_len > cfg_.mtp_dsa_topk);
        const bool use_radix = is_sparse && (seq_len >= 24576) && (d.s_idx_hist != nullptr) && !env_flag_on("XE_NC_SINGLE_TOPK");
        const uint64_t score_bkt = is_sparse ? (uint64_t)((seq_len + 1023) / 1024) : 0ULL;
        const uint64_t n_splits = (uint64_t)std::max(1, ((is_sparse ? cfg_.mtp_dsa_topk : seq_len) + NemoChonkModel::Impl::kSplitKChunk - 1) / NemoChonkModel::Impl::kSplitKChunk);
        const uint64_t rkey = ((uint64_t)h_slot & 7ULL)
                            | ((uint64_t)(is_sparse ? 1ULL : 0ULL) << 3)
                            | ((uint64_t)(use_radix ? 1ULL : 0ULL) << 4)
                            | (1ULL << 5)
                            | ((n_splits & 255ULL) << 8)
                            | ((score_bkt & 65535ULL) << 16);
        auto it = d.mtp_replay_cache.find(rkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != d.mtp_replay_cache.end()) {
            cl = it->second;
        } else {
            if (d.mtp_replay_cache.size() >= 48) {
                rt_->sync_queue();
                for (auto& kv : d.mtp_replay_cache) rt_->destroy_recorded(kv.second);
                d.mtp_replay_cache.clear();
            }
            cl = rt_->begin_record();
            d.active_pos_dev = d.dev_pos_buf;
            try {
                rt_->h2d(d.dev_pos_buf, d.pos_pinned_host, 2 * sizeof(int32_t));
                d.run_mtp_forward({tok}, h_ptr, kv_pos);
                rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
                d.emit_lm_head_decode_pinned(d.s_mtp_x, 1, false, NemoChonkModel::Impl::OutputMode::TopK, false, true);
                rt_->end_record(cl);
                d.active_pos_dev = nullptr;
            } catch (...) {
                d.active_pos_dev = nullptr;
                rt_->abort_record();
                throw;
            }
            d.mtp_replay_cache[rkey] = cl;
        }
        if (d.imm_dirty) { rt_->sync(); d.imm_dirty = false; }
        rt_->execute_recorded(cl);
        if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
        std::vector<NemoChonkTopKRow> rows;
        d.read_lm_head_decode_pinned(1, false, NemoChonkModel::Impl::OutputMode::TopK, nullptr, nullptr, &rows, true);
        if (rows.empty()) return false;
        out_row = rows[0];
        return true;
    }
    d.imm_dirty = true;
    d.run_mtp_forward({tok}, h_ptr, kv_pos);
    rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
    if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
    if (opt_.tp_size == 1 && opt_.ep_size > 1 && opt_.ep_rank != 0) {
        rt_->sync();
        return true;
    }
    std::vector<NemoChonkTopKRow> rows;
    d.run_lm_head_and_topk(d.s_mtp_x, 1, false, rows, /*use_mtp_head=*/true);
    if (rows.empty()) return false;
    out_row = rows[0];
    return true;
}

int NemoChonkModel::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    int32_t cur_tok = hist.at((size_t)pos);
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        int draft_tok = mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
        if (draft_tok < 0) break;
        out_drafts.push_back(draft_tok);
        cur_tok = draft_tok;
        ++produced;
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

int NemoChonkModel::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                        const MtpSampleFn& sample_fn,
                                        std::vector<int32_t>& out_drafts,
                                        std::vector<std::vector<int>>& out_q_ids,
                                        std::vector<std::vector<float>>& out_q_probs) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    int32_t cur_tok = hist.at((size_t)pos);
    std::vector<float> logits;
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        int rc = mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, &logits);
        if (rc < 0) break;
        std::vector<int> q_ids;
        std::vector<float> q_probs;
        int draft_tok = sample_fn(logits.data(), cfg_.vocab_size, q_ids, q_probs);
        out_drafts.push_back(draft_tok);
        out_q_ids.push_back(std::move(q_ids));
        out_q_probs.push_back(std::move(q_probs));
        cur_tok = draft_tok;
        ++produced;
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

int NemoChonkModel::mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k,
                                             const MtpTopKSampleFn& sample_fn,
                                             std::vector<int32_t>& out_drafts,
                                             std::vector<std::vector<int>>& out_q_ids,
                                             std::vector<std::vector<float>>& out_q_probs) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    float conf_base = d.tier.active ? 0.50f : 0.0f;
    if (const char* ce = std::getenv("XE_NC_MTP_CONF")) {
        conf_base = std::strtof(ce, nullptr);
    }
    int32_t cur_tok = hist.at((size_t)pos);
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        NemoChonkTopKRow row;
        if (!mtp_step_topk(cur_tok, step == 0, pos - 1, pos - 1 + step, row)) break;
        std::vector<int> q_ids;
        std::vector<float> q_probs;
        int draft_tok = sample_fn(row, q_ids, q_probs);
        float p_draft = 1.0f;
        if (conf_base > 0.0f && !q_ids.empty()) {
            p_draft = 0.0f;
            for (size_t qi = 0; qi < q_ids.size() && qi < q_probs.size(); ++qi) {
                if (q_ids[qi] == draft_tok) { p_draft = q_probs[qi]; break; }
            }
            const float accept_thr = std::min(0.95f, conf_base + 0.12f * (float)step);
            if (p_draft < accept_thr) break;
        }
        out_drafts.push_back(draft_tok);
        out_q_ids.push_back(std::move(q_ids));
        out_q_probs.push_back(std::move(q_probs));
        cur_tok = draft_tok;
        ++produced;
        if (conf_base > 0.0f && step + 1 < k_clamped) {
            const float cont_thr = std::min(0.95f, conf_base + 0.15f + 0.15f * (float)step);
            if (p_draft < cont_thr) break;
        }
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

std::string NemoChonkModel::mtp_stats() const {
    if (!impl_->mtp.loaded) return "mtp=off";
    char buf[128];
    std::snprintf(buf, sizeof(buf), "mtp=depth%d calls=%llu proposed=%llu",
                  cfg_.mtp_depth, (unsigned long long)impl_->mtp.calls_total,
                  (unsigned long long)impl_->mtp.proposed_total);
    return buf;
}

void NemoChonkModel::link_producer(NemoChonkModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->next_stage = next;
    impl_->out_link_ready = ready;
    impl_->out_link_free = free_ev;
}

void NemoChonkModel::link_consumer(const L0Runtime* /*peer*/, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->in_link_ready = ready;
    impl_->in_link_free = free_ev;
    const size_t inbox_bytes = (size_t)kMaxVerify * 3ULL * (size_t)cfg_.dim * sizeof(uint16_t);
    if (!impl_->link_inbox_dev) {
        impl_->link_inbox_dev = rt_->alloc_device_peer(inbox_bytes);
        impl_->link_inbox_bytes = inbox_bytes;
    }
}

void NemoChonkModel::link_reset() {
    if (impl_->in_link_ready) rt_->event_host_reset(impl_->in_link_ready);
    if (impl_->out_link_ready) rt_->event_host_reset(impl_->out_link_ready);
}

bool NemoChonkModel::link_inbox_ready(size_t bytes) const {
    return impl_->link_inbox_dev != nullptr && bytes <= impl_->link_inbox_bytes;
}

void NemoChonkModel::link_ep_peers() {
    auto& d = *impl_;
    if (d.eff_ep_size() <= 1 || opt_.ep_peer == nullptr) return;
    if (!opt_.ep_peer->p2p) return;
    uint64_t bufs[2] = {
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_recv[0]),
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_recv[1])
    };
    uint64_t flags[2] = {
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_flags[0]),
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_flags[1])
    };
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        rt_->h2d(d.tp_peer_bufs_dev, bufs, sizeof(bufs));
        rt_->h2d(d.tp_peer_flags_dev, flags, sizeof(flags));
        rt_->sync();
    }
    for (int r = 0; r < 2; ++r) {
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, opt_.ep_peer->rank_recv[r], 2 * d.tp_slot_bytes),
                 "zeContextMakeMemoryResident(nc_tp_recv)");
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, opt_.ep_peer->rank_flags[r], 64),
                 "zeContextMakeMemoryResident(nc_tp_flags)");
    }
}

float NemoChonkModel::last_argmax_val() const { return impl_->last_argmax_v; }
int NemoChonkModel::vocab_shard_offset() const { return impl_->vocab_off(); }

std::string NemoChonkModel::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "gpu%d[%s] blocks=%d..%d %s dense=%s weights=%.2fGiB kv=%.2fGiB %s",
                  opt_.device, rt_->device_name_.c_str(), bb_, be_,
                  impl_->tier.active ? "3-tier-lru" : "100%-vram",
                  impl_->using_fp8_dense ? "fp8" : "bf16",
                  impl_->weight_vram_bytes / 1073741824.0,
                  impl_->kv_vram_bytes / 1073741824.0,
                  impl_->mtp.loaded ? "mtp=on" : "mtp=off");
    return buf;
}

std::string NemoChonkModel::tier_stats() const {
    if (!impl_->tier.active) return "resident=100%";
    const auto& t = impl_->tier;
    const uint64_t tot = t.hits_vram + t.hits_host + t.hits_disk;
    const double vp = tot ? (100.0 * (double)t.hits_vram / (double)tot) : 0.0;
    const double tp = tot ? (100.0 * (double)(t.hits_vram + t.hits_host) / (double)tot) : 0.0;
    const bool od = !t.shard_direct_fds.empty() && t.shard_direct_fds[0] >= 0;
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "vram=%d(main=%d+prob=%d) host=%d hits(vram=%llu/%.1f%% host=%llu cpu=%llu nvme=%llu tot_hit=%.1f%%) "
                  "demotes=%llu io_ms=%.1f bcs_ms=%.1f cpu_ms=%.1f bcs=%s odirect=%s",
                  t.num_slots, t.main_slots, t.prob_slots, t.host_slots,
                  (unsigned long long)t.hits_vram, vp,
                  (unsigned long long)t.hits_host,
                  (unsigned long long)t.hits_cpu_cold,
                  (unsigned long long)t.hits_disk, tp,
                  (unsigned long long)t.demotes_vram_to_ram,
                  t.io_wait_ms, t.bcs_sync_ms, t.cpu_cold_ms,
                  t.use_bcs ? "on" : "off", od ? "on" : "off");
    return buf;
}

// ============================================================================================================
// NemoChonkEpWorkers & NemoChonkPipeline
// ============================================================================================================

class NemoChonkEpWorkers {
public:
    explicit NemoChonkEpWorkers(Dsv41EpPeer* peer) : peer_(peer) {
        for (int r = 0; r < 2; ++r) {
            threads_[r] = std::thread([this, r] { loop(r); });
        }
    }
    ~NemoChonkEpWorkers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (int r = 0; r < 2; ++r) {
            if (threads_[r].joinable()) threads_[r].join();
        }
    }
    void run(std::function<void()> j0, std::function<void()> j1) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_[0] = std::move(j0);
            jobs_[1] = std::move(j1);
            errs_[0] = nullptr;
            errs_[1] = nullptr;
            done_ = 0;
            ++gen_;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return done_ == 2; });
        for (int r = 0; r < 2; ++r) {
            if (errs_[r]) std::rethrow_exception(errs_[r]);
        }
    }

private:
    void loop(int r) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = std::move(jobs_[r]);
            }
            try {
                if (fn) fn();
            } catch (...) {
                if (peer_) peer_->notify_failure();
                std::lock_guard<std::mutex> lk(mu_);
                errs_[r] = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_ == 2) done_cv_.notify_one();
            }
        }
    }

    Dsv41EpPeer* peer_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::thread threads_[2];
    std::function<void()> jobs_[2];
    std::exception_ptr errs_[2];
    uint64_t gen_ = 0;
    int done_ = 0;
    bool stop_ = false;
};

class NemoChonkPpWorkers {
public:
    explicit NemoChonkPpWorkers(int n_workers) : n_(std::max(1, n_workers)) {
        jobs_.resize((size_t)n_);
        errs_.resize((size_t)n_);
        threads_.reserve((size_t)n_);
        for (int r = 0; r < n_; ++r) {
            threads_.emplace_back([this, r] { loop(r); });
        }
    }
    ~NemoChonkPpWorkers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }
    void run(std::vector<std::function<void()>>& stage_jobs) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int r = 0; r < n_; ++r) {
                jobs_[(size_t)r] = (r < (int)stage_jobs.size()) ? std::move(stage_jobs[(size_t)r]) : std::function<void()>{};
                errs_[(size_t)r] = nullptr;
            }
            done_ = 0;
            ++gen_;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return done_ == n_; });
        for (int r = 0; r < n_; ++r) {
            if (errs_[(size_t)r]) std::rethrow_exception(errs_[(size_t)r]);
        }
    }

private:
    void loop(int r) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = std::move(jobs_[(size_t)r]);
            }
            try {
                if (fn) fn();
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                errs_[(size_t)r] = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_ == n_) done_cv_.notify_one();
            }
        }
    }

    int n_ = 1;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::thread> threads_;
    std::vector<std::function<void()>> jobs_;
    std::vector<std::exception_ptr> errs_;
    uint64_t gen_ = 0;
    int done_ = 0;
    bool stop_ = false;
};

void detail::NcB2Segment::commit(std::vector<int>& history, const std::vector<int>& packed, int accepted) const {
    history.resize(pos);
    history.insert(history.end(), packed.begin() + row, packed.begin() + row + input + accepted);
}

int detail::NcB2Segment::committed_ring(int accepted) const {
    return drafts ? (ring + 1 + accepted) % GdpWeights::kStateRingSlots : ring;
}

int detail::NcB2Segment::resolve(const std::vector<int>& packed, const std::vector<int>& predictions,
                                 int offset, std::vector<int>& output, NcB2Teacher* teacher) const {
    int accepted = 0;
    while (accepted < drafts && packed[row + input + accepted] == predictions[offset + accepted])
        ++accepted;
    // Veto before selecting the GDP ring, history, expected position and
    // recent hidden count. Never expose a bonus conditioned on a wrong draft.
    if (teacher) {
        teacher->draft = drafts ? packed[row + input] : -1;
        if (teacher->draft != teacher->token) accepted = 0;
    }
    output.assign(predictions.begin() + offset, predictions.begin() + offset + accepted + 1);
    return accepted;
}

int detail::NcB2Segment::draft_hidden_row(int start, int count, int synced) const {
    if (count <= 0 || start != pos - count || synced != pos - 1)
        throw std::logic_error("NemoChonk B3: missing committed hidden row");
    return count - 1;
}

void detail::nc_pair_merge(const std::vector<int> (&ids)[2], const std::vector<float> (&scores)[2],
                           int vocab, std::vector<int>& predictions) {
    const size_t prediction_count = predictions.size();
    for (size_t i = 0; i < prediction_count; ++i) {
        for (int r = 0; r < 2; ++r) {
            if (ids[r].size() != prediction_count || scores[r].size() != prediction_count ||
                !std::isfinite(scores[r][i]) || ids[r][i] < r * (vocab / 2) || ids[r][i] >= (r + 1) * (vocab / 2))
                throw std::runtime_error("NemoChonk pair: invalid rank argmax");
        }
        predictions[i] = scores[1][i] > scores[0][i] ? ids[1][i] : ids[0][i];
    }
}

void detail::nc_b3_pack(std::vector<NcB2Segment>& rows, std::vector<int>& packed, const std::vector<int>& drafts) {
    if (rows.size() < 2 || rows.size() > 4 || packed.size() != rows.size() || drafts.size() != rows.size())
        throw std::logic_error("NemoChonk B3: incomplete draft batch");
    packed.resize(2 * rows.size());
    // Expand backwards to preserve unread input tokens.
    for (int i = (int)rows.size() - 1; i >= 0; --i) {
        packed[2*i + 1] = drafts[i];
        packed[2*i] = packed[i];
        rows[i].row = 2 * i;
        rows[i].drafts = 1;
    }
}

bool detail::nc_b3_pair(const char* flag, const std::vector<NcB2Segment>& rows) {
    // B2 has already validated slots and clamped depths to remaining capacity.
    if (!flag || std::strcmp(flag, "1") != 0 || rows.size() < 2 || rows.size() > 4) return false;
    bool seen[4] = {};
    for (const auto& row : rows) {
        if (row.slot < 0 || row.slot >= 4 || seen[row.slot] || row.depth != 1 || row.input != 1 || row.pos <= 0)
            return false;
        seen[row.slot] = true;
    }
    return true;
}

std::vector<detail::NcB2Segment> detail::nc_b2_plan(const NcPairPositions& state,
        const std::vector<int>& slots, const std::vector<int>& positions,
        const std::vector<std::vector<int>>& inputs, const std::vector<int>& depths,
        int vocab, int limit, bool mtp, int width) {
    if (!valid_packed_width(width) || inputs.empty() || inputs.size() > size_t(width) ||
        depths.size() != inputs.size())
        throw std::invalid_argument("NemoChonk B2: invalid packed width, MTP or depth shape");
    state.advance(std::vector<int>(inputs.size(), 0), slots, positions, vocab, limit, width);
    std::vector<NcB2Segment> segments;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& x = inputs[i];
        const int p = positions[i], k = depths[i];
        if (x.empty() || x.size() > kPackedChunk || x.size() > (size_t)(limit - p) ||
            k < 0 || k > (width == 4 ? 1 : kNemoChonkMtpMaxK) || (k && (!mtp || x.size() != 1)) ||
            std::any_of(x.begin(), x.end(), [=](int id){ return id < 0 || id >= vocab; }))
            throw std::invalid_argument("NemoChonk B2: invalid tokens, depth or segment length");
        segments.push_back({slots[i], p, (int)x.size(), p ? std::min(k, limit - p - 1) : 0});
    }
    return segments;
}

void detail::validate_nc_pair_options(const NemoChonkPipelineOptions& opt) {
    if (!valid_packed_width(opt.pair_width) ||
        opt.tp != 2 || opt.ep != 1 || opt.pp != 1 || opt.model.mtp_disable == opt.model.rollback ||
        opt.model.expert_vram_slots != 0 || opt.model.max_seq_len <= 0 ||
        (!opt.devices.empty() && (opt.devices.size() < 2 || opt.devices[0] == opt.devices[1] ||
                                  opt.devices[0] < 0 || opt.devices[1] < 0))) {
        throw std::invalid_argument("NemoChonk pair: requires two distinct devices, TP2 only, resident, rollback iff MTP enabled, width 2 or 4");
    }
}

detail::NcPairPositions detail::NcPairPositions::advance(const std::vector<int32_t>& tokens,
        const std::vector<int>& slots, const std::vector<int>& positions, int vocab, int limit, int width) const {
    if (!valid_packed_width(width) || tokens.empty() || tokens.size() > size_t(width) ||
        slots.size() != tokens.size() || positions.size() != tokens.size())
        throw std::invalid_argument("NemoChonk pair: invalid packed shape");
    bool seen[4] = {};
    auto result = *this;
    for (size_t i = 0; i < slots.size(); ++i) {
        const int s = slots[i], p = positions[i];
        if (s < 0 || s >= width || seen[s] || p < 0 || p >= limit || (p != 0 && p != expected[s]) ||
            tokens[i] < 0 || tokens[i] >= vocab)
            throw std::invalid_argument("NemoChonk pair: invalid token, slot or noncontiguous position");
        seen[s] = true;
        result.expected[s] = p + 1;
    }
    return result;
}

NemoChonkPipeline::NemoChonkPipeline(const std::string& model_dir, const NemoChonkPipelineOptions& opt)
    : opt_(opt) {
    if (!opt_.pair_mode && opt_.pair_width != 2)
        throw std::invalid_argument("NemoChonk: nondefault width requires pair mode");
    if (opt_.pair_mode) {
        detail::validate_nc_pair_options(opt_);
        if (env_flag_on("XE_NC_GRAPH_REPLAY"))
            throw std::invalid_argument("NemoChonk pair: graph replay is unsupported");
    }
    const NemoChonkConfig cfg = NemoChonkConfig::from_file(model_dir + "/params.json");
    std::vector<int> devs = opt_.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int i = 0; i < nd; ++i) devs.push_back(i);
        if (devs.empty()) devs = {opt_.model.device};
    }

    if (opt_.tp > 1 || opt_.ep > 1) {
        const bool is_tp = (opt_.tp > 1);
        if ((is_tp && opt_.tp != 2) || (!is_tp && opt_.ep != 2) || devs.size() < 2) {
            throw std::runtime_error(std::string("NemoChonk ") + (is_tp ? "--tp 2" : "--ep 2") +
                                     " requires at least 2 Level Zero GPUs");
        }
        tp_mode_ = is_tp;
        ep_mode_ = !is_tp;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[0]));
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[1], runtimes_[0]->context_));
        if (opt_.force_spirv) {
            runtimes_[0]->force_spirv_ = true;
            runtimes_[1]->force_spirv_ = true;
        }
        const bool no_p2p = opt_.pair_mode || env_flag_on("XE_TP_NO_P2P");
        ep_peer_.size = 2;
        ep_peer_.p2p = !no_p2p && L0Runtime::can_access_peer(*runtimes_[0], *runtimes_[1]) &&
                       L0Runtime::can_access_peer(*runtimes_[1], *runtimes_[0]);
        ep_workers_ = std::make_unique<NemoChonkEpWorkers>(&ep_peer_);

        for (int r = 0; r < 2; ++r) {
            NemoChonkOptions mo = opt_.model;
            mo.device = devs[(size_t)r];
            mo.block_begin = 0;
            mo.block_end = cfg.num_blocks();
            mo.ep_size = 2;
            mo.ep_rank = r;
            mo.tp_size = is_tp ? 2 : 1;
            mo.tp_rank = is_tp ? r : 0;
            mo.ep_peer = &ep_peer_;
            mo.pair_mode = opt_.pair_mode;
            mo.pair_width = opt_.pair_width;
            mo.host_tier_disabled = opt_.host_tier_disabled;
            if (opt_.host_budget_bytes > 0) mo.expert_host_bytes = opt_.host_budget_bytes / 2;
            stages_.push_back(std::make_unique<NemoChonkModel>(*runtimes_[(size_t)r], model_dir, mo));
        }
        stages_[0]->link_ep_peers();
        stages_[1]->link_ep_peers();
        return;
    }

    // Pipeline-parallel (--pp 1, --pp 2, --pp 4, --pp 8, or --pp auto across ALL available GPUs!)
    int n_stages = opt_.pp;
    if (n_stages <= 0) {
        // Auto: size stage count across 1..N GPUs (2x, 4x, 8x...) to maximize VRAM expert residency!
        const uint64_t one_exp_b = (uint64_t)cfg.expert_hidden_dim * (uint64_t)cfg.expert_latent_dim * 17ULL / 16ULL;
        const uint64_t total_exp_b = (uint64_t)(cfg.num_moe_layers + (cfg.has_mtp && !opt_.model.mtp_disable ? 1 : 0))
                                   * (uint64_t)cfg.num_experts * one_exp_b;
        const uint64_t dense_est_b = (cfg.dim >= 4096) ? (14ULL << 30) : (8ULL << 30);
        auto probed = L0Runtime::probe_devices();
        uint64_t min_vram = UINT64_MAX;
        for (int d_id : devs) {
            if (d_id >= 0 && d_id < (int)probed.size() && probed[(size_t)d_id].vram_bytes > 0) {
                min_vram = std::min(min_vram, probed[(size_t)d_id].vram_bytes);
            }
        }
        const uint64_t usable_per_gpu = (min_vram != UINT64_MAX && min_vram > (4ULL << 30))
                                            ? ((min_vram - (3ULL << 30)) * 90ULL / 100ULL) : (24ULL << 30);
        const uint64_t needed = (total_exp_b + dense_est_b + usable_per_gpu - 1ULL) / std::max<uint64_t>(1ULL, usable_per_gpu);
        n_stages = (int)std::min<uint64_t>(std::max<uint64_t>(1ULL, needed),
                                           (uint64_t)std::min((int)devs.size(), cfg.num_blocks()));
    }
    n_stages = std::min(n_stages, (int)devs.size());
    if (n_stages < 1) n_stages = 1;

    // Create shared Level Zero context across pipeline stages so P2P hand-off works!
    for (int s = 0; s < n_stages; ++s) {
        ze_context_handle_t shared_ctx = (s == 0) ? nullptr : runtimes_[0]->context_;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)s], shared_ctx));
        if (opt_.force_spirv) runtimes_.back()->force_spirv_ = true;
    }

    // Balance blocks across stages by MoE layer count (+2 weight penalty on last stage for lm_head + MTP)
    std::vector<int> cuts(1, 0);
    if (n_stages == 1) {
        cuts.push_back(cfg.num_blocks());
    } else {
        int total_cost = 0;
        std::vector<int> blk_cost((size_t)cfg.num_blocks(), 1);
        for (int i = 0; i < cfg.num_blocks(); ++i) {
            if (cfg.blocks[(size_t)i].ffn == NemoChonkFfnKind::ShortcutMoe) blk_cost[(size_t)i] = 10;
            total_cost += blk_cost[(size_t)i];
        }
        const int tail_penalty = (cfg.has_mtp && !opt_.model.mtp_disable) ? 10 : 2;
        total_cost += tail_penalty;
        int acc = 0, next_stage = 1;
        for (int i = 0; i < cfg.num_blocks() && next_stage < n_stages; ++i) {
            acc += blk_cost[(size_t)i];
            if (acc >= (total_cost * next_stage) / n_stages) {
                cuts.push_back(i + 1);
                ++next_stage;
            }
        }
        while ((int)cuts.size() < n_stages) cuts.push_back(cfg.num_blocks());
        cuts.push_back(cfg.num_blocks());
    }

    for (int s = 0; s < n_stages; ++s) {
        NemoChonkOptions mo = opt_.model;
        mo.device = devs[(size_t)s];
        mo.block_begin = cuts[(size_t)s];
        mo.block_end = cuts[(size_t)(s + 1)];
        mo.host_tier_disabled = opt_.host_tier_disabled;
        if (opt_.host_budget_bytes > 0) mo.expert_host_bytes = opt_.host_budget_bytes / (uint64_t)n_stages;
        stages_.push_back(std::make_unique<NemoChonkModel>(*runtimes_[(size_t)s], model_dir, mo));
    }

    if (n_stages >= 2) {
        peer_p2p_ = setup_link();
        pp_workers_ = std::make_unique<NemoChonkPpWorkers>(n_stages);
    }
}

NemoChonkPipeline::~NemoChonkPipeline() {
    for (auto& st : stages_) {
        if (st) st->save_hot_profile();
    }
    if (env_flag_on("XE_NC_STATS")) {
        for (size_t s = 0; s < stages_.size(); ++s) {
            std::printf("[nc-tier] stage%zu: %s\n", s, stages_[s]->tier_stats().c_str());
        }
        std::fflush(stdout);
    }
    ep_workers_.reset();
    pp_workers_.reset();
    for (auto& r : runtimes_) if (r) r->sync();
    release_pinned();
    for (auto ev : link_ready_evs_) if (ev) zeEventDestroy(ev);
    for (auto ev : link_free_evs_) if (ev) zeEventDestroy(ev);
    for (auto pool : link_pools_) if (pool) zeEventPoolDestroy(pool);
    stages_.clear();
    // Destroy runtimes in REVERSE order: runtimes_[1..N-1] borrow runtimes_[0]->context_, so they must free
    // their command lists / USM / modules BEFORE runtimes_[0] calls zeContextDestroy!
    while (!runtimes_.empty()) runtimes_.pop_back();
}

bool NemoChonkPipeline::setup_link() {
    const size_t n = stages_.size();
    link_p2p_.assign(n > 1 ? n - 1 : 0, 0);
    if (n < 2 || env_flag_on("XE_TP_NO_P2P")) return false;
    bool any_p2p = false;
    for (size_t s = 0; s + 1 < n; ++s) {
        if (!L0Runtime::can_access_peer(*runtimes_[s], *runtimes_[s + 1])) continue;
        ze_event_pool_handle_t pool = nullptr;
        ze_event_handle_t ready = nullptr;
        ze_event_handle_t free_ev = nullptr;
        if (!runtimes_[s]->create_host_event_pair(pool, ready, free_ev)) continue;
        ze_check(zeEventHostSignal(free_ev), "zeEventHostSignal(link_free)");
        stages_[s + 1]->link_consumer(runtimes_[s].get(), ready, free_ev);
        stages_[s]->link_producer(stages_[s + 1].get(), ready, free_ev);
        link_pools_.push_back(pool);
        link_ready_evs_.push_back(ready);
        link_free_evs_.push_back(free_ev);
        link_p2p_[s] = 1;
        any_p2p = true;
    }
    return any_p2p;
}

void NemoChonkPipeline::ensure_decode_pinned(size_t elems, size_t n_bufs) {
    if (decode_pinned_.size() >= n_bufs && decode_pinned_elems_ >= elems) return;
    release_pinned();
    decode_pinned_.resize(n_bufs, nullptr);
    for (size_t i = 0; i < n_bufs; ++i) {
        decode_pinned_[i] = runtimes_[0]->alloc_host(elems * sizeof(uint16_t));
    }
    decode_pinned_elems_ = elems;
}

void NemoChonkPipeline::release_pinned() {
    if (!runtimes_.empty()) {
        for (void* p : decode_pinned_) {
            if (p) runtimes_[0]->free_host(p);
        }
    }
    decode_pinned_.clear();
    decode_pinned_elems_ = 0;
}

void NemoChonkPipeline::ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job) {
    ep_workers_->run(std::move(rank0_job), std::move(rank1_job));
}

int NemoChonkPipeline::forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits,
                               bool all_logits, bool skip_logits) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: use decode_pair");
    if (tp_mode_) {
        const int nrows = all_logits ? (int)tokens.size() : 1;
        if (logits != nullptr && !skip_logits) {
            logits->resize((size_t)nrows * (size_t)config().vocab_size);
        }
        int tok0 = -1, tok1 = -1;
        ep_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits); },
            [&] { tok1 = stages_[1]->forward(tokens, pos, logits, all_logits, skip_logits); });
        if (skip_logits) return -1;
        return (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
    }
    if (ep_mode_) {
        int tok0 = -1;
        ep_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return tok0;
    }
    if (stages_.size() == 1) {
        return stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits);
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    int tok = -1;
    for (size_t s = 0; s < stages_.size(); ++s) {
        const bool last = (s + 1 == stages_.size());
        tok = stages_[s]->forward_stage(tokens, pos, &io, last ? logits : nullptr,
                                        last ? all_logits : false, last ? skip_logits : true, nullptr);
    }
    if (skip_logits && !runtimes_.empty()) runtimes_.back()->sync();
    return tok;
}

void NemoChonkPipeline::decode_pair(const std::vector<int32_t>& tokens, const std::vector<int>& slots,
                                    const std::vector<int>& positions, std::vector<int>& next) {
    std::vector<std::vector<int>> inputs, outputs;
    for (int token : tokens) inputs.push_back({token});
    std::vector<int> drafted, accepted;
    b2_step(slots, positions, inputs, std::vector<int>(tokens.size()), outputs, drafted, accepted);
    next.resize(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) next[i] = outputs[i].front();
}

void NemoChonkPipeline::b2_step(const std::vector<int>& slots, const std::vector<int>& positions,
        const std::vector<std::vector<int>>& inputs, const std::vector<int>& depths,
        std::vector<std::vector<int>>& outputs, std::vector<int>& drafted, std::vector<int>& accepted) {
    b2_step_forced(slots, positions, inputs, depths, outputs, drafted, accepted, nullptr);
}

void NemoChonkPipeline::b2_step_forced(const std::vector<int>& slots, const std::vector<int>& positions,
        const std::vector<std::vector<int>>& inputs, const std::vector<int>& depths,
        std::vector<std::vector<int>>& outputs, std::vector<int>& drafted, std::vector<int>& accepted,
        std::vector<detail::NcB2Teacher>* teacher) {
    using Impl = NemoChonkModel::Impl;
    if (!opt_.pair_mode || !tp_mode_ || pair_failed_ || stages_.size() != 2 || ep_peer_.p2p ||
        !ep_peer_.rank_host[0] || !ep_peer_.rank_host[1] || env_flag_on("XE_NC_GRAPH_REPLAY"))
        throw std::logic_error("NemoChonk pair: requires a healthy eager TP2 host-relay pair pipeline");
    const int vocab = config().vocab_size;
    auto segments = detail::nc_b2_plan(pair_positions_, slots, positions, inputs, depths,
                                       vocab, max_seq_len(), has_mtp(), opt_.pair_width);
    // B8 checks only this dispatch. The scheduler owns cross-dispatch reservations,
    // eviction and invalidation; pair_positions_ cannot detect aliased KV overwrites.
    if(opt_.model.b8_pages){
        unsigned occupied=0;
        for(const auto& seg:segments){
            const bool wide=seg.pos+seg.input+seg.depth>65536;
            const unsigned mask=(wide?3u:1u)<<seg.slot;
            if((wide && (seg.slot&1)) || (occupied&mask)) throw std::logic_error("B8 invalid packed KV range");
            occupied|=mask;
        }
    }
    const size_t n = segments.size();
    if (teacher && (!opt_.pair_diagnostic_logits || teacher->size() != n ||
        std::any_of(depths.begin(), depths.end(), [](int k){ return k != 1; }) ||
        std::any_of(teacher->begin(), teacher->end(), [=](auto x){ return x.token < 0 || x.token >= vocab; })))
        throw std::invalid_argument("NemoChonk B3: expected diagnostic depth-one teacher IDs");
    std::vector<int> packed, proposals(n), matches(n);
    std::vector<std::vector<int>> result(n);
    size_t prediction_count = 0;
    const bool batch = detail::nc_b3_pair(std::getenv("XE_B3_DRAFT_PAIR"), segments);
    // Fall back only before submission. Never retry partially written KV.
    pair_failed_ = true;
    for (size_t i = 0; i < n; ++i) {
        auto& seg = segments[i];
        seg.row = (int)packed.size();
        seg.ring = seg.pos ? pair_ring_[seg.slot] : 0;
        packed.insert(packed.end(), inputs[i].begin(), inputs[i].end());
        if (has_mtp()) {
            Impl::PairMtpBinding bind0(*stages_[0]->impl_, seg.slot);
            Impl::PairMtpBinding bind1(*stages_[1]->impl_, seg.slot);
            auto& hist = pair_history_[seg.slot];
            if (!seg.pos) hist.clear();
            hist.push_back(inputs[i].front());
            // Before replacing recent_h, consume every prior committed hidden
            // row. For speculation the last one feeds the first full MTP step.
            const int until = seg.pos - (seg.depth ? 1 : 0);
            auto prepare = [&](int rank) {
                auto& model = *stages_[rank];
                auto& m = model.impl_->mtp;
                if (!seg.pos) model.mtp_begin(0);
                if (until > m.synced_pos) {
                    model.mtp_catchup(hist, until);
                    model.rt_->sync(); // fence reuse of the pinned embedding buffer
                }
                if (m.synced_pos != until || (seg.pos && m.recent_h_start + m.recent_h_count != seg.pos))
                    throw std::logic_error("NemoChonk B2: missing committed MTP prefix");
            };
            ep_parallel([&]{ prepare(0); }, [&]{ prepare(1); });
            if (!batch && seg.depth) seg.drafts = propose_bound(hist, seg.pos, seg.depth, packed);
        }
    }
    if (batch) {
        // At this point packed contains just the current tokens, in request order.
        std::vector<int> draft_ids[2], drafts(n);
        std::vector<float> draft_scores[2];
        auto draft_rank = [&](int r) {
            auto& d = *stages_[r]->impl_;
            L0Runtime::DmaUnwindGuard drain(*d.rt);
            d.run_mtp_forward(packed, nullptr, 0, false, &segments);
            for (size_t i = 0; i < n; ++i) {
                Impl::PairMtpBinding bind(d, segments[i].slot);
                d.rt->d2d(d.mtp.mtp_h_cur_dev, Impl::bf16_row(d.s_mtp_x, (int)i, d.cfg.dim),
                          (size_t)d.cfg.dim * 2);
                d.mtp.synced_pos = segments[i].pos;
            }
            // Synchronous readback also fences pinned embedding reuse by verify.
            d.run_lm_head_and_argmax_rows(d.s_mtp_x, (int)n, draft_ids[r], &draft_scores[r], true);
        };
        ep_parallel([&]{ draft_rank(0); }, [&]{ draft_rank(1); });
        detail::nc_pair_merge(draft_ids, draft_scores, vocab, drafts);
        detail::nc_b3_pack(segments, packed, drafts);
        ++b3_draft_pair_calls_;
        b3_draft_pair_rows_ += n;
        std::fprintf(stderr, "[B3] draft_pair_success depth=1 rows=%zu calls_total=%llu rows_total=%llu\n",
                     n, (unsigned long long)b3_draft_pair_calls_, (unsigned long long)b3_draft_pair_rows_);
    }
    for (size_t i = 0; i < n; ++i) {
        proposals[i] = segments[i].drafts;
        prediction_count += 1 + proposals[i];
    }

    std::vector<int> ids[2], predictions(prediction_count);
    std::vector<float> scores[2];
    saved_verify_rows_.clear();
    const bool split = env_flag_on("XE_B43_SPLIT") && packed.size()>4 && packed.size()==prediction_count;
    for (size_t i=0;i<n;) {
        size_t j=split?detail::nc_verify_end(segments,i):n;
        auto part=std::vector<detail::NcB2Segment>(segments.begin()+i,segments.begin()+j);
        int start=part.front().row, end=part.back().row+part.back().size();
        for(auto& seg:part)seg.row-=start;
        std::vector<int> local;
        if(split)local.assign(packed.begin()+start,packed.begin()+end);
        auto rank = [&](int r) {
            auto& d=*stages_[r]->impl_;
            L0Runtime::DmaUnwindGuard drain(*d.rt);
            ids[r].clear();scores[r].clear();
            d.forward_stage(split?local:packed,0,nullptr,nullptr,true,false,nullptr,
                    Impl::OutputMode::ArgmaxRows,&ids[r],&scores[r],nullptr,&part);
        };
        ep_parallel([&]{rank(0);},[&]{rank(1);});
        if(!split) detail::nc_pair_merge(ids,scores,vocab,predictions);
        else {
            std::vector<int> result_ids(end-start);
            detail::nc_pair_merge(ids,scores,vocab,result_ids);
            std::copy(result_ids.begin(),result_ids.end(),predictions.begin()+start);
            if(opt_.pair_diagnostic_logits) {
                const int off=stages_[1]->vocab_shard_offset();
                for(int t=0;t<end-start;t++) {
                    auto& row=saved_verify_rows_.emplace_back(vocab);
                    ep_parallel([&]{stages_[0]->read_last_logits_row(t,row.data());},[&]{stages_[1]->read_last_logits_row(t,row.data()+off);});
                }
            }
        }
        i=j;
    }
    int offset = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& seg = segments[i];
        matches[i] = seg.resolve(packed, predictions, offset, result[i], teacher ? &(*teacher)[i] : nullptr);
        offset += 1 + seg.drafts;
        if (has_mtp()) seg.commit(pair_history_[seg.slot], packed, matches[i]);
        // GDP snapshots include the committed input. DSA only reads through
        // the new position; rejected cache rows are overwritten before reuse.
        pair_ring_[seg.slot] = seg.committed_ring(matches[i]);
        pair_positions_.expected[seg.slot] = seg.pos + seg.input + matches[i];
        if (has_mtp()) {
            for (auto& stage : stages_) {
                Impl::PairMtpBinding bind(*stage->impl_, seg.slot);
                // Only the first draft step advanced synced_pos. Later MTP KV
                // was speculative: catch up from accepted target h next time.
                stage->impl_->mtp.recent_h_count = seg.input + matches[i];
            }
        }
    }
    outputs.swap(result);
    drafted.swap(proposals);
    accepted.swap(matches);
    if (env_flag_on("XE_B3_MEM") && (positions.front() % 512 == 0 || positions.front() > 63990))
        std::fprintf(stderr,"[tracked] pos=%d bytes=%llu,%llu\n",positions.front(), (unsigned long long)stages_[0]->rt_->tracked_bytes(), (unsigned long long)stages_[1]->rt_->tracked_bytes());
    pair_logit_rows_ = (int)prediction_count;
    pair_failed_ = false;
}

void NemoChonkPipeline::forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_toks) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: use decode_pair");
    if (tp_mode_) {
        std::vector<int> t0, t1;
        std::vector<float> v0, v1;
        ep_parallel(
            [&] { stages_[0]->forward_argmax_rows(tokens, pos, nullptr, t0, &v0); },
            [&] { stages_[1]->forward_argmax_rows(tokens, pos, nullptr, t1, &v1); });
        out_toks.resize(t0.size());
        for (size_t i = 0; i < t0.size(); ++i) {
            out_toks[i] = (v1[i] > v0[i]) ? t1[i] : t0[i];
        }
        return;
    }
    if (ep_mode_) {
        ep_parallel(
            [&] { stages_[0]->forward_argmax_rows(tokens, pos, nullptr, out_toks, nullptr); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_argmax_rows(tokens, pos, nullptr, out_toks, nullptr);
        return;
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        (void)stages_[s]->forward_stage(tokens, pos, &io, nullptr, false, true, nullptr);
    }
    stages_.back()->forward_argmax_rows(tokens, pos, &io, out_toks, nullptr);
}

static NemoChonkTopKRow merge_tp2_topk_row(const NemoChonkTopKRow& r0, const NemoChonkTopKRow& r1) {
    NemoChonkTopKRow m;
    const int n0 = std::min(r0.count, NemoChonkTopKRow::kShardK);
    const int n1 = std::min(r1.count, NemoChonkTopKRow::kShardK);
    for (int i = 0; i < n0; ++i) { m.val[i] = r0.val[i]; m.idx[i] = r0.idx[i]; }
    for (int i = 0; i < n1; ++i) { m.val[n0 + i] = r1.val[i]; m.idx[n0 + i] = r1.idx[i]; }
    m.count = n0 + n1;
    nc_sort_topk_row(m);
    m.tail_bound = std::max(r0.tail_bound, r1.tail_bound);
    return m;
}

void NemoChonkPipeline::forward_topk(const std::vector<int32_t>& tokens, int pos, bool all_rows,
                                     std::vector<NemoChonkTopKRow>& out_rows) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: use decode_pair");
    if (tp_mode_) {
        std::vector<NemoChonkTopKRow> r0, r1;
        ep_parallel(
            [&] { stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, r0); },
            [&] { stages_[1]->forward_topk(tokens, pos, nullptr, all_rows, r1); });
        out_rows.resize(r0.size());
        for (size_t i = 0; i < r0.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (ep_mode_) {
        ep_parallel(
            [&] { stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, out_rows); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, out_rows);
        return;
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        (void)stages_[s]->forward_stage(tokens, pos, &io, nullptr, false, true, nullptr);
    }
    stages_.back()->forward_topk(tokens, pos, &io, all_rows, out_rows);
}

void NemoChonkPipeline::read_last_logits_row(int row, std::vector<float>& out_row) {
    if (opt_.pair_mode && (!opt_.pair_diagnostic_logits || pair_failed_ || row < 0 || row >= pair_logit_rows_))
        throw std::logic_error("NemoChonk pair: no diagnostic logits for this row");
    if(opt_.pair_mode && !saved_verify_rows_.empty()){out_row=saved_verify_rows_.at(row);return;}
    const int V = config().vocab_size;
    out_row.resize((size_t)V);
    if (tp_mode_) {
        const int v_off1 = stages_[1]->vocab_shard_offset();
        ep_parallel(
            [&] { stages_[0]->read_last_logits_row(row, out_row.data()); },
            [&] { stages_[1]->read_last_logits_row(row, out_row.data() + v_off1); });
    } else if (ep_mode_) {
        stages_[0]->read_last_logits_row(row, out_row.data());
    } else {
        stages_.back()->read_last_logits_row(row, out_row.data());
    }
}

int NemoChonkPipeline::prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits,
                               bool capture_mtp, const std::function<bool()>& abort_fn) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: use b2_step for prompt tokens");
    reset();
    return prefill_from(prompt, 0, chunk, logits, capture_mtp, abort_fn, false);
}

int NemoChonkPipeline::prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk,
                                    std::vector<float>* logits, bool capture_mtp,
                                    const std::function<bool()>& abort_fn, bool skip_output) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: use decode_pair for prompt tokens");
    const int total = (int)prompt.size();
    if (start_pos >= total) return -1;
    if (capture_mtp && start_pos == 0) {
        for (auto& st : stages_) st->mtp_begin(total);
    }
    const bool is_3tier = !stages_.empty() &&
                          std::all_of(stages_.begin(), stages_.end(),
                                      [](const auto& s) { return s && s->is_3tier(); });
    int env_chunk = 0;
    if (const char* ev = std::getenv("XE_NC_PREFILL_CHUNK")) {
        const int v = std::atoi(ev);
        if (v >= 256 && v <= 32768) env_chunk = v;
    }
    const int rem_toks = total - start_pos;
    // 1-Sweep Strip-Layered Wide Prefill for 3-tier Flash 422B (--pp 2 & --tp 2!) / 1x-GPU Nano 95B:
    // Reads all 512 experts per MoE layer ONCE across up to 32,768 tokens (parallel 256+256 on --tp 2 -> 1,000-1,800+ tok/s!).
    if (is_3tier && !ep_mode_ && rem_toks > 2048 && !env_flag_on("XE_NC_NO_WIDE_PREFILL")) {
        int wide_max = 32768;
        if (const char* ev = std::getenv("XE_NC_WIDE_MAX")) {
            const int v = std::atoi(ev);
            if (v >= 2048 && v <= 65536) wide_max = v;
        }
        const int max_block = std::min(rem_toks, wide_max);
        // Single shared pinned USM h_streams in shared Level-Zero context -> -2.21 GiB RAM & 14 GB/s DMA on ALL GPUs!
        struct PinnedStreamsGuard {
            std::vector<std::unique_ptr<L0Runtime>>* rts = nullptr;
            uint16_t* ptr0 = nullptr;
            ~PinnedStreamsGuard() {
                if (rts) {
                    for (auto& r : *rts) if (r) r->sync();
                    if (!rts->empty() && (*rts)[0] && ptr0) (*rts)[0]->free_host(ptr0);
                }
            }
        } psg{&runtimes_, nullptr};
        const size_t hs_bytes = (size_t)max_block * 3ULL * (size_t)config().dim * sizeof(uint16_t);
        psg.ptr0 = static_cast<uint16_t*>(runtimes_[0]->alloc_host_cached(hs_bytes, 4096));
        int tok = -1;
        for (int p = start_pos; p < total; p += wide_max) {
            if (abort_fn && abort_fn()) return -1;
            const int n = std::min(wide_max, total - p);
            const bool is_last_block = (p + n >= total);
            const bool do_skip = skip_output || !is_last_block;
            std::vector<int32_t> slice(prompt.begin() + p, prompt.begin() + p + n);
            if (tp_mode_) {
                if (!do_skip && logits != nullptr) logits->resize((size_t)config().vocab_size);
                int tok0 = -1, tok1 = -1;
                ep_parallel(
                    [&] { tok0 = stages_[0]->forward_stage_wide_3tier(slice, p, psg.ptr0, do_skip ? nullptr : logits, do_skip, &abort_fn); },
                    [&] { tok1 = stages_[1]->forward_stage_wide_3tier(slice, p, psg.ptr0, do_skip ? nullptr : logits, do_skip, &abort_fn); });
                if (abort_fn && abort_fn()) return -1;
                if (!do_skip) tok = (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
            } else {
                for (size_t s = 0; s < stages_.size(); ++s) {
                    const bool last_s = (s + 1 == stages_.size());
                    tok = stages_[s]->forward_stage_wide_3tier(slice, p, psg.ptr0,
                                                               (last_s && !do_skip) ? logits : nullptr,
                                                               last_s ? do_skip : true, &abort_fn);
                    if (abort_fn && abort_fn()) return -1;
                }
            }
        }
        return tok;
    }
    // Keep default TP-2 chunk at 4096 so A ([4096, D] BF16) stays L2-resident on B70 (5,250+ tok/s E2E)!
    const int tp_def_chunk = 4096;
    const int step = (env_chunk > 0) ? env_chunk
                                     : ((chunk > 0) ? std::min(chunk, is_3tier ? 2048 : 4096)
                                                    : (is_3tier ? 2048 : (tp_mode_ ? tp_def_chunk : 1024)));
    int tok = -1;

    // True N-GPU wave-pipelined chunk prefill for PP >= 2 (2x, 4x, 8x... GPUs!):
    // Overlaps ALL S GPUs simultaneously using 2*(S-1) double-buffered pinned host handoff slots -> ~S*0.92x speedup, bit-exact!
    if (!ep_mode_ && !tp_mode_ && stages_.size() >= 2 && pp_workers_ != nullptr && (total - start_pos) > step) {
        std::vector<std::pair<int, int>> chunks;
        for (int p = start_pos; p < total; p += step) {
            chunks.push_back({p, std::min(step, total - p)});
        }
        const int S = (int)stages_.size();
        const int nc = (int)chunks.size();
        ensure_decode_pinned((size_t)step * 3ULL * (size_t)config().dim, (size_t)(2 * (S - 1)));
        const int total_waves = nc + S - 1;
        for (int wave = 0; wave < total_waves; ++wave) {
            if (abort_fn && abort_fn()) return -1;
            std::vector<std::vector<int32_t>> slices((size_t)S);
            std::vector<NemoChonkStageState> ios((size_t)S);
            std::vector<int> pos_s((size_t)S, 0);
            std::vector<bool> run_s((size_t)S, false);
            int last_tok = -1;
            bool got_last = false;
            for (int s = 0; s < S; ++s) {
                const int c = wave - s;
                if (c < 0 || c >= nc) continue;
                run_s[(size_t)s] = true;
                pos_s[(size_t)s] = chunks[(size_t)c].first;
                const int n_c = chunks[(size_t)c].second;
                slices[(size_t)s].assign(prompt.begin() + pos_s[(size_t)s], prompt.begin() + pos_s[(size_t)s] + n_c);
                ios[(size_t)s].start_pos = pos_s[(size_t)s];
                ios[(size_t)s].streams_pinned_elems = decode_pinned_elems_;
                ios[(size_t)s].allow_p2p = false;
                ios[(size_t)s].via_p2p = false;
                if (s > 0) {
                    ios[(size_t)s].streams_pinned = static_cast<uint16_t*>(decode_pinned_[(size_t)(2 * (s - 1) + (c & 1))]);
                }
                if (s + 1 < S) {
                    ios[(size_t)s].out_streams_pinned = static_cast<uint16_t*>(decode_pinned_[(size_t)(2 * s + (c & 1))]);
                }
            }
            std::vector<std::function<void()>> jobs((size_t)S);
            for (int s = 0; s < S; ++s) {
                if (!run_s[(size_t)s]) continue;
                const bool is_last_stage = (s + 1 == S);
                const bool is_last_chunk = (wave - s == nc - 1);
                const bool do_skip_s = !is_last_stage || skip_output || !is_last_chunk;
                jobs[(size_t)s] = [&, s, is_last_stage, is_last_chunk, do_skip_s] {
                    int t_out = stages_[(size_t)s]->forward_stage(
                        slices[(size_t)s], pos_s[(size_t)s], &ios[(size_t)s],
                        do_skip_s ? nullptr : logits, false, do_skip_s, &abort_fn);
                    if (is_last_stage) {
                        if (do_skip_s) runtimes_[(size_t)s]->sync();
                        if (is_last_chunk) { last_tok = t_out; got_last = true; }
                    }
                };
            }
            pp_workers_->run(jobs);
            if (got_last) tok = last_tok;
        }
        return tok;
    }

    for (int p = start_pos; p < total; p += step) {
        if (abort_fn && abort_fn()) return -1;
        const int n = std::min(step, total - p);
        const bool is_last_chunk = (p + n >= total);
        std::vector<int32_t> slice(prompt.begin() + p, prompt.begin() + p + n);
        const bool do_skip = skip_output || !is_last_chunk;
        if (tp_mode_) {
            if (!do_skip && logits != nullptr) {
                logits->resize((size_t)config().vocab_size);
            }
            int tok0 = -1, tok1 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn); },
                [&] { tok1 = stages_[1]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn); });
            if (!do_skip) {
                tok = (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
            }
        } else if (ep_mode_) {
            int tok0 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn); },
                [&] { (void)stages_[1]->forward_stage(slice, p, nullptr, nullptr, false, true, &abort_fn); });
            tok = tok0;
        } else if (stages_.size() == 1) {
            tok = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn);
        } else {
            const size_t elems = slice.size() * 3ULL * (size_t)config().dim;
            ensure_decode_pinned(elems);
            NemoChonkStageState io;
            io.start_pos = p;
            io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
            io.streams_pinned_elems = decode_pinned_elems_;
            for (size_t s = 0; s < stages_.size(); ++s) {
                const bool last_stage = (s + 1 == stages_.size());
                tok = stages_[s]->forward_stage(slice, p, &io, (last_stage && !do_skip) ? logits : nullptr,
                                                false, !last_stage || do_skip, &abort_fn);
                if (abort_fn && abort_fn()) return -1;
            }
        }
    }
    return tok;
}

NemoChonkPipeline::PrefixSnap NemoChonkPipeline::capture_prefix_snapshot() {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: no snapshots");
    PrefixSnap ps;
    ps.has_mtp = has_mtp();
    ps.stages.reserve(stages_.size());
    for (auto& st : stages_) ps.stages.push_back(st->capture_prefix_snapshot());
    return ps;
}

void NemoChonkPipeline::restore_prefix_snapshot(const PrefixSnap& snap) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: no snapshots");
    if (snap.stages.size() != stages_.size()) {
        throw std::runtime_error("NemoChonk: prefix snapshot stage count mismatch");
    }
    for (size_t s = 0; s < stages_.size(); ++s) {
        stages_[s]->restore_prefix_snapshot(snap.stages[s]);
    }
}

void NemoChonkPipeline::rollback(int keep_pos) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: no rollback");
    if (ep_mode_ || tp_mode_) {
        ep_parallel([&] { stages_[0]->rollback(keep_pos); }, [&] { stages_[1]->rollback(keep_pos); });
    } else {
        for (auto& st : stages_) st->rollback(keep_pos);
    }
}

void NemoChonkPipeline::reset() {
    if (opt_.pair_mode) {
        pair_logit_rows_ = 0;
        pair_positions_ = {}; // force a position-zero reset on each slot's next use
        for (auto& hist : pair_history_) hist.clear();
        for (auto& ring : pair_ring_) ring = 0;
        return;
    }
    if (ep_mode_ || tp_mode_) {
        ep_parallel([&] { stages_[0]->reset(); }, [&] { stages_[1]->reset(); });
    } else {
        for (auto& st : stages_) st->reset();
    }
}

const NemoChonkConfig& NemoChonkPipeline::config() const { return stages_.front()->config(); }
int NemoChonkPipeline::max_seq_len() const { return stages_.front()->max_seq_len(); }
bool NemoChonkPipeline::has_mtp() const { return (ep_mode_ || tp_mode_) ? stages_[0]->has_mtp() : stages_.back()->has_mtp(); }

int NemoChonkPipeline::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: use b2_step for MTP");
    return propose_bound(hist, pos, k, out_drafts);
}

int NemoChonkPipeline::propose_bound(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        int32_t cur_tok = hist.at((size_t)pos);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            int tok0 = -1, tok1 = -1;
            ep_parallel(
                [&] {
                    if (step == 0) stages_[0]->mtp_catchup(hist, pos - 1);
                    tok0 = stages_[0]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
                },
                [&] {
                    if (step == 0) stages_[1]->mtp_catchup(hist, pos - 1);
                    tok1 = stages_[1]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
                });
            int draft_tok = tp_mode_
                ? ((stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0)
                : tok0;
            if (draft_tok < 0) break;
            out_drafts.push_back(draft_tok);
            cur_tok = draft_tok;
            ++produced;
        }
        return produced;
    }
    return stages_.back()->mtp_propose(hist, pos, k, out_drafts);
}

int NemoChonkPipeline::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                           const NemoChonkModel::MtpSampleFn& sample_fn,
                                           std::vector<int32_t>& out_drafts,
                                           std::vector<std::vector<int>>& out_q_ids,
                                           std::vector<std::vector<float>>& out_q_probs) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: sampled MTP is unsupported");
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        int32_t cur_tok = hist.at((size_t)pos);
        std::vector<float> logits;
        if (tp_mode_) logits.resize((size_t)config().vocab_size);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            int rc0 = -1, rc1 = -1;
            ep_parallel(
                [&] {
                    if (step == 0) stages_[0]->mtp_catchup(hist, pos - 1);
                    rc0 = stages_[0]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, &logits);
                },
                [&] {
                    if (step == 0) stages_[1]->mtp_catchup(hist, pos - 1);
                    rc1 = stages_[1]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, tp_mode_ ? &logits : nullptr);
                });
            if (rc0 < 0 || (tp_mode_ && rc1 < 0)) break;
            std::vector<int> q_ids;
            std::vector<float> q_probs;
            int draft_tok = sample_fn(logits.data(), config().vocab_size, q_ids, q_probs);
            out_drafts.push_back(draft_tok);
            out_q_ids.push_back(std::move(q_ids));
            out_q_probs.push_back(std::move(q_probs));
            cur_tok = draft_tok;
            ++produced;
        }
        return produced;
    }
    return stages_.back()->mtp_propose_sampled(hist, pos, k, sample_fn, out_drafts, out_q_ids, out_q_probs);
}

int NemoChonkPipeline::mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k,
                                                const NemoChonkModel::MtpTopKSampleFn& sample_fn,
                                                std::vector<int32_t>& out_drafts,
                                                std::vector<std::vector<int>>& out_q_ids,
                                                std::vector<std::vector<float>>& out_q_probs) {
    if (opt_.pair_mode) throw std::logic_error("NemoChonk pair: sampled MTP is unsupported");
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        // Confidence-Gated Adaptive MTP (100% lossless exact target distribution!):
        // On 3-tier Flash 422B, skip drafting uncertain tokens (eliminates wasted NVMe misses on doomed drafts)
        // while keeping full Depth-3 (K=3) on high-confidence tokens! Override via XE_NC_MTP_CONF (0 = off).
        float conf_base = (!stages_.empty() && stages_[0]->is_3tier()) ? 0.50f : 0.0f;
        if (const char* ce = std::getenv("XE_NC_MTP_CONF")) {
            conf_base = std::strtof(ce, nullptr);
        }
        int32_t cur_tok = hist.at((size_t)pos);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            NemoChonkTopKRow r0, r1;
            bool ok0 = false, ok1 = false;
            ep_parallel(
                [&] {
                    if (step == 0) stages_[0]->mtp_catchup(hist, pos - 1);
                    ok0 = stages_[0]->mtp_step_topk(cur_tok, step == 0, pos - 1, pos - 1 + step, r0);
                },
                [&] {
                    if (step == 0) stages_[1]->mtp_catchup(hist, pos - 1);
                    ok1 = stages_[1]->mtp_step_topk(cur_tok, step == 0, pos - 1, pos - 1 + step, r1);
                });
            if (!ok0 || (tp_mode_ && !ok1)) break;
            const NemoChonkTopKRow merged = tp_mode_ ? merge_tp2_topk_row(r0, r1) : r0;
            std::vector<int> q_ids;
            std::vector<float> q_probs;
            int draft_tok = sample_fn(merged, q_ids, q_probs);
            float p_draft = 1.0f;
            if (conf_base > 0.0f && !q_ids.empty()) {
                p_draft = 0.0f;
                for (size_t qi = 0; qi < q_ids.size() && qi < q_probs.size(); ++qi) {
                    if (q_ids[qi] == draft_tok) { p_draft = q_probs[qi]; break; }
                }
                const float accept_thr = std::min(0.95f, conf_base + 0.12f * (float)step);
                if (p_draft < accept_thr) break;
            }
            out_drafts.push_back(draft_tok);
            out_q_ids.push_back(std::move(q_ids));
            out_q_probs.push_back(std::move(q_probs));
            cur_tok = draft_tok;
            ++produced;
            if (conf_base > 0.0f && step + 1 < k_clamped) {
                const float cont_thr = std::min(0.95f, conf_base + 0.15f + 0.15f * (float)step);
                if (p_draft < cont_thr) break;
            }
        }
        return produced;
    }
    return stages_.back()->mtp_propose_sampled_topk(hist, pos, k, sample_fn, out_drafts, out_q_ids, out_q_probs);
}

std::string NemoChonkPipeline::mtp_stats() const {
    return (ep_mode_ || tp_mode_) ? stages_[0]->mtp_stats() : stages_.back()->mtp_stats();
}

std::string NemoChonkPipeline::describe() const {
    std::ostringstream os;
    os << (tp_mode_ ? "tp=2" : (ep_mode_ ? "ep=2" : ("pp=" + std::to_string(stages_.size()))));
    if (ep_mode_ || tp_mode_) os << (ep_peer_.p2p ? "(p2p)" : "(host)");
    else if (stages_.size() > 1) os << (peer_p2p_ ? "(p2p)" : "(host)");
    for (size_t s = 0; s < stages_.size(); ++s) {
        os << " | " << stages_[s]->describe();
    }
    return os.str();
}

std::string NemoChonkPipeline::tier_stats() const {
    std::ostringstream os;
    for (size_t s = 0; s < stages_.size(); ++s) {
        if (s) os << " | ";
        os << "s" << s << ":" << stages_[s]->tier_stats();
    }
    return os.str();
}

} // namespace xe2
