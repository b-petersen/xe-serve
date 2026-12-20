// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "env_flag.hpp"
#include "kernel_spill_gate.hpp"
#include "host_profile.hpp"
#include "ts_mbu.hpp"
#include <level_zero/ze_api.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace xe2 {

inline void ze_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Level Zero error 0x%x in %s", (unsigned)r, what);
        throw std::runtime_error(buf);
    }
}


// GPU LRU routed-expert cache (--moe-cache-slots <N|auto|off>, XE_MOE_CACHE_SLOTS). Opt-in: off keeps every
// routed expert resident. enabled with slots == 0 means auto-size from free VRAM.
struct MoeCacheOptions {
    bool enabled = false;
    bool global = true;           // --moe-cache-policy global (default) | per-layer (Qwen4)
    bool rrip = false;            // --moe-cache-policy rrip (RRIP-FP M=5 over the global pool; Qwen4)
    int  slots = 0;               // slots per layer-equivalent N; 0 = size from free VRAM
    uint64_t reserve_bytes = 0;   // VRAM auto-sizing leaves free for allocations made after the engine
    double host_gb = -1.0;        // --moe-host-gb: pinned host RAM for routed experts, in GiB; < 0 = auto
    double host_share = 1.0;      // fraction of --moe-host-gb that host_gb is (--pp splits it by routed bytes)
    bool kv_lend = false;         // --moe-kv-lend: borrow unmapped unified-KV pages for extra expert slots (Qwen4)
    std::string hot_profile;      // --moe-hot-profile <path>: persistent hot-expert ranking (XEH1); empty = off
};

class L0Runtime {
public:
    using ZexImportExtPtrFn  = ze_result_t (*)(ze_driver_handle_t, void*, size_t);
    using ZexReleaseExtPtrFn = ze_result_t (*)(ze_driver_handle_t, void*);

    ze_driver_handle_t driver_ = nullptr;
    ze_device_handle_t device_ = nullptr;
    ze_context_handle_t context_ = nullptr;
    bool owns_context_ = true;
    uint32_t compute_ord_ = 0;
    ze_command_queue_handle_t queue_ = nullptr;
    ze_command_list_handle_t cmdlist_ = nullptr;
    ze_command_list_handle_t active_cl_ = nullptr;
    std::vector<ze_command_list_handle_t> recorded_cls_;
    std::string device_name_;
    uint32_t device_id_ = 0;
    uint32_t ip_version_ = 0;
    std::string arch_tag_; // "bmg_g21" (B50/B60/B580), "bmg_g31" (B65/B70), or "" (SPIR-V JIT)
    bool force_spirv_ = false;
    // Optional owner-provided result, initially false. Must outlive this runtime.
    bool* teardown_confirmed_ = nullptr;
    bool dma_fault_poisoned_ = false;
    bool try_drain_for_teardown() noexcept;

    // Host memory passed to h2d() or d2h() must outlive the copies. A scope that owns such memory holds
    // one of these: an exception leaving the scope drains the immediate list first. A list that cannot be
    // drained is marked poisoned, so teardown never frees memory the device may still touch.
    class DmaUnwindGuard {
    public:
        explicit DmaUnwindGuard(L0Runtime& rt) noexcept : rt_(rt), uncaught_(std::uncaught_exceptions()) {}
        DmaUnwindGuard(const DmaUnwindGuard&) = delete;
        DmaUnwindGuard& operator=(const DmaUnwindGuard&) = delete;
        ~DmaUnwindGuard() {
            if (std::uncaught_exceptions() <= uncaught_) return;
            try {
                rt_.sync();
            } catch (...) {
                rt_.dma_fault_poisoned_ = true;
            }
        }

    private:
        L0Runtime& rt_;
        const int uncaught_;
    };
    mutable bool spirv_notified_ = false;
    uint64_t total_vram_bytes_ = 0;
    bool vram_capped_ = false;
    uint64_t max_alloc_bytes_ = 0;
    std::atomic<uint64_t> alloc_device_bytes_{0};

    // Compression policy for device buffers that a peer GPU writes (TP all-reduce / all-gather targets).
    // Compute-runtime 26.35+ on kernel 7.2.7+ may compress Xe2 device memory; residency made with
    // zeContextMakeMemoryResident never decompresses, so peer stores can read back wrong.
    // XE_UNCOMPRESSED=peer (default) hints UNCOMPRESSED on peer-written buffers, all = every device
    // buffer, none = driver default.
    enum class UncompressedPolicy { Peer, All, None };
    UncompressedPolicy uncompressed_policy_ = UncompressedPolicy::Peer;
    bool has_compression_hints_ext_ = false;

    ze_command_list_handle_t copy_cl_   = nullptr; // immediate list on the copy-only queue group (BCS0)
    ze_command_list_handle_t copy_cl2_  = nullptr; // optional second immediate list on BCS1 (full-duplex link copy)
    ze_command_queue_handle_t copy_queue_ = nullptr; // regular queue on the copy-only queue group (BCS replay)
    uint32_t                 copy_ord_  = UINT32_MAX;
    bool                     bcs_replay_submitted_ = false;
    std::vector<ze_command_list_handle_t> recorded_bcs_cls_;
    ze_event_pool_handle_t   copy_pool_ = nullptr;
    std::vector<ze_event_handle_t> copy_events_;   // host-visible events shared by the compute (CCS) and copy (BCS) lists
    bool                     copy_probed_ = false;
    bool                     copy_pool_all_devices_ = false;

    std::vector<ze_module_handle_t> modules_;
    std::unordered_map<std::string, ze_kernel_handle_t> kernels_;
    std::unordered_map<ze_kernel_handle_t, std::string> kernel_names_;
    struct KernelMemoryProps {
        uint32_t spill_mem_size = 0;
        uint32_t private_mem_size = 0;
        uint32_t max_subgroup_size = 0;
    };
    std::unordered_map<ze_kernel_handle_t, KernelMemoryProps> kernel_mem_props_;
    size_t spilling_kernel_count_ = 0;
    bool allow_kernel_spills_ = false;
    std::unordered_map<void*, size_t> device_allocs_;
    std::unordered_map<void*, size_t> host_allocs_;
    ZexImportExtPtrFn  zex_import_ext_ptr_  = nullptr;
    ZexReleaseExtPtrFn zex_release_ext_ptr_ = nullptr;
    bool               zex_import_probed_   = false;
    std::vector<std::pair<void*, size_t>> imported_host_allocs_;

    // Hardware-MMU Unified Paged KV pool (Level-Zero virtual memory, 2 MiB chunks, strict 1-to-1 ownership).
    // Each VirtualRange owns a fixed GPU virtual address [va_base, va_base + reserved_bytes) so recorded
    // replay command lists never need re-recording when physical pages are mapped or reclaimed on idle slots.
    struct VmemRange {
        void* va_base = nullptr;
        size_t reserved_bytes = 0;
        size_t mapped_chunks = 0;
        std::vector<int> chunk_ids; // -1 when unmapped or fixed, else index into vmem_phys_
        std::vector<size_t> map_lengths; // exact driver mapping length, recorded at its last chunk
        size_t fixed_chunks = 0;    // elastic range: pages [0, fixed_chunks) map private memory outside the pool
        bool elastic = false;
        std::vector<ze_physical_mem_handle_t> fixed_phys;
    };
    bool vmem_ready_ = false;
    size_t vmem_chunk_bytes_ = 0;
    size_t vmem_max_chunks_ = 0;
    struct VmemChunk {
        ze_physical_mem_handle_t handle = nullptr;
        size_t offset = 0; // byte offset inside the backing physical-memory object
    };
    std::vector<VmemChunk> vmem_phys_; // one entry per logical chunk; only offset == 0 owns destroy
    size_t vmem_slab_chunks_ = 1;
    struct VmemLease { int lease_slot = -1; void* dev_ptr = nullptr; size_t bytes = 0; };
    using VmemReclaim = std::function<size_t(size_t)>;
    std::vector<int> vmem_free_chunks_;
    std::vector<VmemRange> vmem_ranges_;
    mutable std::mutex vmem_mu_;
    const char* last_vmem_op_ = nullptr;
    ze_result_t last_vmem_result_ = ZE_RESULT_SUCCESS;

private:
    void* vmem_cache_arena_ = nullptr;
    std::vector<uint8_t> vmem_lease_active_; // arena slot is physical id, 0 = free, 1 = leased
    size_t vmem_leased_ = 0;
    std::mutex vmem_grow_mu_; // serializes growth; unregistering a callback waits for an outstanding callback
    VmemReclaim vmem_reclaim_;
    bool vmem_reclaiming_ = false;

    // Unmaps the range's pages above `keep_chunks`, top down in exact driver-mapping runs.
    ze_result_t vmem_trim_unlocked(VmemRange& r, size_t keep_chunks);
    // Maps the next contiguous physical run at r.mapped_chunks, bounded by want. False leaves ownership unchanged.
    bool vmem_map_next_unlocked(VmemRange& r, size_t want);
    ze_result_t vmem_result(const char* op, ze_result_t result) noexcept;
    size_t vmem_available_chunks_unlocked() const {
        if (!vmem_ready_) return 0;
        size_t unalloc = (vmem_phys_.size() < vmem_max_chunks_) ? (vmem_max_chunks_ - vmem_phys_.size()) : 0;
        return unalloc + vmem_free_chunks_.size();
    }
    size_t vmem_used_chunks_unlocked() const {
        return vmem_phys_.size() >= vmem_free_chunks_.size() ? (vmem_phys_.size() - vmem_free_chunks_.size()) : 0;
    }

public:
    uint64_t tracked_bytes() const { return alloc_device_bytes_.load(); }
    bool vmem_ready() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_ready_;
    }
    bool vmem_init(size_t pool_bytes);
    int vmem_reserve(size_t bytes, void** out_va);
    // The reclaim callback is serialized by the non-recursive grow mutex: it may release leases but must
    // never invoke another VMEM growth operation or register/unregister a callback re-entrantly.
    void vmem_set_reclaim_callback(VmemReclaim cb);
    std::optional<VmemLease> vmem_lease_chunk(size_t min_free_reserve_chunks = 0);
    bool vmem_release_leased_chunk(int lease_slot);
    size_t vmem_leased_chunks() const { std::lock_guard lk(vmem_mu_); return vmem_leased_; }
    bool vmem_cache_available() const {
        std::lock_guard lk(vmem_mu_);
        return vmem_ready_ && vmem_cache_arena_ != nullptr;
    }
    // mapped chunks are pages owned by ranges or cache leases right now; available chunks additionally
    // count leased pages when a reclaim callback can return them to an ordinary KV growth request.
    size_t vmem_available_chunks() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_available_chunks_unlocked() + (vmem_reclaim_ ? vmem_leased_ : 0);
    }
    size_t vmem_used_chunks() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_used_chunks_unlocked();
    }
    size_t vmem_mapped_chunks() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_used_chunks_unlocked();
    }
    size_t vmem_range_mapped_chunks(int range_id) const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        if (!vmem_ready_ || range_id < 0 || static_cast<size_t>(range_id) >= vmem_ranges_.size()) return 0;
        return vmem_ranges_[static_cast<size_t>(range_id)].mapped_chunks;
    }
    size_t vmem_physical_chunks() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_phys_.size();
    }
    uint64_t vmem_physical_bytes() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return (uint64_t)vmem_phys_.size() * (uint64_t)vmem_chunk_bytes_;
    }
    size_t vmem_max_chunks() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_max_chunks_;
    }
    size_t vmem_set_max_chunks(size_t max_chunks) {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        vmem_max_chunks_ = std::max(max_chunks, vmem_phys_.size());
        return vmem_max_chunks_;
    }
    size_t vmem_chunk_bytes() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        return vmem_chunk_bytes_;
    }
    // Formatted driver refusal from the latest failed physical-page create/map, or empty when the last
    // ensure request stopped for capacity rather than a driver error.
    std::string vmem_last_failure() const {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        if (last_vmem_op_ == nullptr) return {};
        char hex[32];
        std::snprintf(hex, sizeof(hex), "0x%08x", static_cast<unsigned>(last_vmem_result_));
        return " (L0 driver refused " + std::string(last_vmem_op_) + ": " + hex + ")";
    }
    // Grow request: range `range_id` must have its first `byte_end` bytes mapped.
    struct VmemGrow {
        int range_id;
        size_t byte_end;
    };
    // All-or-nothing: either every range reaches its byte_end, or none changes and the call returns false
    // (pool short, or the driver refused a page). A caller must never see a half-grown slot.
    bool vmem_ensure_mapped_all(std::span<const VmemGrow> grows);
    bool vmem_ensure_mapped(int range_id, size_t byte_end) {
        const VmemGrow g{range_id, byte_end};
        return vmem_ensure_mapped_all({&g, 1});
    }
    // Unmaps every page of the range. When the driver refuses an unmap this throws, and the book-keeping
    // still matches the device: pages already returned stay returned, the rest stay owned by the range.
    size_t vmem_unmap_all(int range_id);
    // Elastic range (--moe-kv-lend): reserves `reserved_bytes` of virtual address space and maps its first
    // ceil(fixed_bytes / chunk) pages with private physical memory outside the pool (counted in alloc_device_bytes_
    // like any fixed allocation). Pages above them map from the pool with vmem_ensure_mapped_all and return to it with
    // vmem_trim; the fixed pages stay mapped until teardown.
    int vmem_reserve_elastic(size_t reserved_bytes, size_t fixed_bytes, void** out_va);
    // Unmaps the range's pages above `keep_chunks`, never its fixed pages. Throws when the driver refuses an unmap
    // (book-keeping as in vmem_unmap_all). Returns the pages returned to the pool.
    size_t vmem_trim(int range_id, size_t keep_chunks);

    // Zero-skew GPU kernel timestamp profiler (enabled via XE_SERVE_TS_PROFILE=1)
    bool ts_enabled_ = false;
    bool ts_recording_ = false;
    double ts_ns_per_tick_ = 0.0;
    uint64_t ts_mask_ = UINT64_MAX;
    ze_event_pool_handle_t ts_pool_ = nullptr;
    std::vector<ze_event_handle_t> ts_events_;
    std::vector<std::string> ts_launch_names_;
    size_t ts_cursor_ = 0;
    double ts_mbu_gbps_ = 0;
    std::vector<TsMbuRange> ts_mbu_;
    bool ts_mbu_active() const { return ts_recording_ && ts_mbu_gbps_ > 0; }
    bool ts_mbu_decode(int rows) const { return rows == 1 && ts_mbu_gbps_ > 0 && ts_enabled_; }
    void ts_last_bf16(int rows, int layer, const char* name, int n, int k) {
        if (rows == 1 && ts_mbu_active() && ts_cursor_ != 0)
            ts_mbu_.push_back({ts_cursor_ - 1, ts_cursor_, ts_projection_name(layer, name), size_t(n) * k * 2});
    }

    // Keep label construction and weight accounting out of ordinary command recording.
    template<class Payload, class Launch>
    void ts_project(int rows, int layer, const char* name, Payload payload, Launch launch) {
        if (rows != 1 || !ts_mbu_active()) [[likely]] {
            launch();
            return;
        }
        const size_t begin = ts_cursor_;
        launch();
        if (begin == ts_cursor_) return;
        const size_t bytes = payload();
        if (bytes) ts_mbu_.push_back({begin, ts_cursor_, ts_projection_name(layer, name), bytes});
    }

    void ts_init(size_t max_events = 4096);
    void ts_begin();
    void ts_dump(const char* tag, double wall_ms);

    struct GpuDeviceInfo {
        std::string name;
        uint64_t vram_bytes = 0;
        uint32_t device_id = 0;
        std::string arch_tag;
    };

    static void list_devices();
    static std::vector<GpuDeviceInfo> probe_devices();
    static bool can_access_peer(const L0Runtime& a, const L0Runtime& b);
    explicit L0Runtime(int device_idx = 0, ze_context_handle_t shared_ctx = nullptr);
    ~L0Runtime();

    L0Runtime(const L0Runtime&) = delete;
    L0Runtime& operator=(const L0Runtime&) = delete;

    ze_module_handle_t load_zebin(const std::string& path);
    ze_module_handle_t load_spirv(const std::string& path, const std::string& build_flags);
    ze_module_handle_t load_module(const std::string& kernel_dir, const std::string& stem,
                                   const std::string& jit_build_flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    void check_vram_budget(size_t extra_bytes, const char* what) const;
    ze_kernel_handle_t get_kernel(ze_module_handle_t mod, const std::string& name);
    ze_kernel_handle_t try_get_kernel(ze_module_handle_t mod, const std::string& name);

    void* alloc_device(size_t bytes, size_t align = 64);
    void* alloc_device_peer(size_t bytes, size_t align = 64); // peer-written: UNCOMPRESSED unless XE_UNCOMPRESSED=none
    void* alloc_host(size_t bytes, size_t align = 64);
    void* alloc_host_cached(size_t bytes, size_t align = 64);
    void* alloc_host_wc(size_t bytes, size_t align = 64);
    void free_host(void* ptr);
    void free_device(void* ptr, size_t bytes);   // returns a device allocation (and its bytes in alloc_device_bytes_) made by alloc_device*
    void* alloc_imported_host(size_t bytes);
    void  free_imported_host(void* ptr, size_t bytes = 0);

    // Dedicated copy engine (BCS, a copy-only queue group): an immediate list that runs host->device
    // copies beside the compute list (CCS). init_copy_engine() returns false when the device has no copy-only
    // group; callers then fall back to h2d() on the compute list, which orders itself.
    // The caller owns the event protocol; both lists are in order, so one event covers every earlier command:
    //   h2d_bcs(dst, src, n, ev)   queues a copy on the BCS list; `ev` (or null) is signalled when that copy finishes
    //   bcs_wait(ev)               the BCS list stalls until `ev` is signalled (typically by ccs_barrier_signal)
    //   ccs_wait(ev)               the CCS list stalls until `ev` is signalled (typically by an h2d_bcs copy)
    //   ccs_barrier_signal(ev)     `ev` is signalled once every earlier CCS command has finished
    //   event_host_reset(ev)       only while no queued command still refers to `ev` (both lists idle or drained past it)
    // Waiting on an event before its signal is queued is legal. Events 0..n_events-1 are copy_event(i).
    bool init_copy_engine(uint32_t n_events, bool all_devices = false);
    bool has_copy_engine() const { return copy_cl_ != nullptr; }
    bool has_dual_copy_engine() const { return copy_cl_ != nullptr && copy_cl2_ != nullptr; }
    bool has_bcs_replay() const { return copy_queue_ != nullptr && copy_ord_ != UINT32_MAX; }
    ze_command_list_handle_t begin_record_bcs();
    void append_bcs_copy(ze_command_list_handle_t cl, void* dst, const void* src, size_t bytes,
                         ze_event_handle_t signal, uint32_t wait_count = 0, ze_event_handle_t* waits = nullptr);
    void end_record_bcs(ze_command_list_handle_t cl);
    void submit_recorded_bcs(ze_command_list_handle_t cl);
    void destroy_recorded_bcs(ze_command_list_handle_t cl);
    ze_event_handle_t copy_event(uint32_t i) const { return copy_events_.at(i); }
    void event_host_reset(ze_event_handle_t ev);
    void event_host_sync(ze_event_handle_t ev);   // blocks the host until `ev` is signalled (it must already be queued to signal)
    void copy_bcs(void* dst, const void* src, size_t bytes, ze_event_handle_t signal,
                  uint32_t wait_count = 0, ze_event_handle_t* waits = nullptr);
    void h2d_bcs(void* dst_dev, const void* src_host, size_t bytes, ze_event_handle_t signal_or_null);
    void d2h_bcs(void* dst_host, const void* src_dev, size_t bytes, ze_event_handle_t signal_or_null);
    // Secondary full-duplex copy queue (BCS1 when exposed by hardware, else transparent fallback to BCS0).
    // Always pass explicit event dependencies when ordering against BCS0/CCS work.
    void h2d_bcs2(void* dst_dev, const void* src_host, size_t bytes, ze_event_handle_t signal_or_null,
                  uint32_t wait_count = 0, ze_event_handle_t* waits = nullptr);
    void d2h_bcs2(void* dst_host, const void* src_dev, size_t bytes, ze_event_handle_t signal_or_null,
                  uint32_t wait_count = 0, ze_event_handle_t* waits = nullptr);
    void bcs2_wait(ze_event_handle_t ev);
    bool create_host_event_pair(ze_event_pool_handle_t& pool, ze_event_handle_t& ev0, ze_event_handle_t& ev1);
    void bcs_wait(ze_event_handle_t ev);
    void ccs_wait(ze_event_handle_t ev);
    void ccs_barrier_signal(ze_event_handle_t ev);
    void sync_bcs();
    // One more in-order immediate list on the copy-only queue group, for a thread of its own (null: no copy engine). The caller destroys it.
    ze_command_list_handle_t make_copy_list();

    void h2d(void* dst_dev, const void* src_host, size_t bytes);
    void d2h(void* dst_host, const void* src_dev, size_t bytes);
    void d2d(void* dst_dev, const void* src_dev, size_t bytes);
    // 2D device-to-device copy (works on both immediate and recorded command lists).
    void d2d_2d(void* dst_dev, size_t dst_pitch_bytes, size_t dst_col_bytes,
                const void* src_dev, size_t src_pitch_bytes,
                size_t width_bytes, size_t height_rows);
    void memset_zero(void* dst_dev, size_t bytes);
    void barrier();
    void sync();
    ze_command_list_handle_t begin_record();
    void end_record(ze_command_list_handle_t cl);
    void execute_recorded(ze_command_list_handle_t cl);
    void submit_recorded(ze_command_list_handle_t cl);
    void sync_queue();
    void destroy_recorded(ze_command_list_handle_t cl);

    // Replay-queue bookkeeping. submit_seq_ counts submit_recorded() calls and synced_seq_ is the count the
    // last sync_queue() covered. A caller that leaves its last submission in flight on purpose (XE_ASYNC_COMMIT)
    // marks it deferred and keeps the returned number; before it rewrites a pinned host buffer that submission
    // reads, it calls wait_submission() with that number. While deferred work is pending, every append to the
    // immediate list first drains the replay queue: the two queues are not ordered against each other.
    uint64_t submit_seq_ = 0;
    uint64_t synced_seq_ = 0;
    uint64_t deferred_seq_ = 0;
    uint64_t records_ = 0; // begin_record*() calls: a step that recorded a graph is not a clean timing sample
    // XE_L0_SPIN_SYNC=0 disables it (default on): sync()/sync_queue()/event_host_sync()/sync_bcs() poll with a zero
    // timeout (bounded pause spin, then yield) before they block.
    bool spin_sync_ = true;
    bool arg_cache_enabled_ = !env_flag_on("XE_L0_NO_ARG_CACHE");
    uint64_t arg_cache_hits_ = 0;
    uint64_t arg_cache_misses_ = 0;
    std::optional<HostScope> record_phase_; // XE_SERVE_HOST_PROFILE "record", open from begin_record* to the end
    // Drops a recording that failed: later appends go to the immediate list again.
    void abort_record() noexcept { active_cl_ = cmdlist_; record_phase_.reset(); }
    uint64_t defer_last_submission() { deferred_seq_ = submit_seq_; return submit_seq_; }
    void wait_submission(uint64_t seq) { if (seq > synced_seq_) sync_queue(); }
    void drain_deferred() { wait_submission(deferred_seq_); }

    struct KernelDispatchCache {
        std::array<uint32_t, 3> group_size{0, 0, 0};
        static constexpr uint32_t kMaxCachedArgs = 32;
        std::array<uint64_t, kMaxCachedArgs> arg_val{};
        std::array<uint8_t, kMaxCachedArgs> arg_size{}; // 0 = unset/uncacheable, 1..8 = cached byte width
    };

    template <typename T>
    void set_one_arg(ze_kernel_handle_t k, KernelDispatchCache& cache, uint32_t idx, const T& v) {
        if constexpr (std::is_pointer_v<T>) {
            const void* p = static_cast<const void*>(v);
            uint64_t bits = 0;
            static_assert(sizeof(p) <= sizeof(bits));
            std::memcpy(&bits, &p, sizeof(p));
            if (arg_cache_enabled_ && idx < KernelDispatchCache::kMaxCachedArgs &&
                cache.arg_size[idx] == sizeof(void*) && cache.arg_val[idx] == bits) {
                ++arg_cache_hits_;
                return;
            }
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(void*), &p), "zeKernelSetArgumentValue(ptr)");
            if (idx < KernelDispatchCache::kMaxCachedArgs) {
                cache.arg_val[idx] = bits;
                cache.arg_size[idx] = static_cast<uint8_t>(sizeof(void*));
            }
            ++arg_cache_misses_;
        } else if constexpr (sizeof(T) <= sizeof(uint64_t) && std::is_trivially_copyable_v<T>) {
            uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(T));
            if (arg_cache_enabled_ && idx < KernelDispatchCache::kMaxCachedArgs &&
                cache.arg_size[idx] == sizeof(T) && cache.arg_val[idx] == bits) {
                ++arg_cache_hits_;
                return;
            }
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(T), &v), "zeKernelSetArgumentValue(scalar)");
            if (idx < KernelDispatchCache::kMaxCachedArgs) {
                cache.arg_val[idx] = bits;
                cache.arg_size[idx] = static_cast<uint8_t>(sizeof(T));
            }
            ++arg_cache_misses_;
        } else {
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(T), &v), "zeKernelSetArgumentValue(scalar)");
            if (idx < KernelDispatchCache::kMaxCachedArgs) cache.arg_size[idx] = 0;
            ++arg_cache_misses_;
        }
    }

    template <typename... Args>
    void launch(ze_kernel_handle_t k,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t lx, uint32_t ly, uint32_t lz,
                const Args&... args) {
        drain_before_imm_append();
        // Skip redundant zeKernelSetGroupSize and unchanged zeKernelSetArgumentValue calls across ~1,200+ launches/step.
        auto& cache = kernel_dispatch_cache_[k];
        if (cache.group_size[0] != lx || cache.group_size[1] != ly || cache.group_size[2] != lz) {
            auto it = kernel_names_.find(k);
            const std::string what = std::string("zeKernelSetGroupSize ") +
                (it != kernel_names_.end() ? it->second : "?") + " local " + std::to_string(lx) + "," +
                std::to_string(ly) + "," + std::to_string(lz);
            ze_check(zeKernelSetGroupSize(k, lx, ly, lz), what.c_str());
            cache.group_size = {lx, ly, lz};
        }
        uint32_t idx = 0;
        (set_one_arg(k, cache, idx++, args), ...);
        ze_group_count_t gc{gx, gy, gz};
        ze_event_handle_t sig_ev = nullptr;
        if (ts_recording_ && ts_cursor_ < ts_events_.size()) {
            sig_ev = ts_events_[ts_cursor_++];
            auto it = kernel_names_.find(k);
            ts_launch_names_.push_back(it != kernel_names_.end() ? it->second : "unknown");
        }
        validate_kernel_dispatch(k);
        ze_check(zeCommandListAppendLaunchKernel(active_cl_, k, &gc, sig_ev, 0, nullptr),
                 "zeCommandListAppendLaunchKernel");
    }

private:
    std::unordered_map<ze_kernel_handle_t, KernelDispatchCache> kernel_dispatch_cache_;
    void register_kernel_props(ze_kernel_handle_t k, const std::string& name, bool optional_kernel);
    void validate_kernel_dispatch(ze_kernel_handle_t k) const;
    void* alloc_device_impl(size_t bytes, size_t align, bool uncompressed);
    void* alloc_host_impl(size_t bytes, size_t align, uint32_t flags);
    template <class Wait> ze_result_t host_wait(Wait&& wait); // wait(timeout_ns) -> ze_result_t
    void drain_before_imm_append() {
        if (deferred_seq_ > synced_seq_ && active_cl_ == cmdlist_) sync_queue();
    }
};

} // namespace xe2
