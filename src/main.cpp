// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "addons.hpp"
#include "agent_launcher.hpp"
#include "dense_batch_scheduler.hpp"
#include "nemo_pair_scheduler.hpp"
#include "nemo_b2_scheduler.hpp"
#include "nemo_b7_limits.hpp"
#include "drafter.hpp"
#include "eos_ids.hpp"
#include "gemma4_dflash.hpp"
#include "gemma4_mtp.hpp"
#include "gemma4_model.hpp"
#include "gpu_sampler_filter.hpp"
#include "hardware_doctor.hpp"
#include "host_pin_budget.hpp"
#include "host_util.hpp"
#include "http_server.hpp"
#include "http_worker_pool.hpp"
#include "spec_adaptive_backoff.hpp"
#include "model_residency.hpp"
#include "structured_speculative.hpp"
#include "thinking_budget.hpp"
#include "proto_common.hpp"
#include "update_check.hpp"
#include "version.hpp"
#include "vram_reserve.hpp"
#include "inkling2_dspark.hpp"
#include "inkling2_model.hpp"
#include "json_mini.hpp"
#include "llama_model.hpp"
#include "mem_summary.hpp"
#include "quickstart_advisor.hpp"
#include "launcher_catalog.hpp"
#include "launcher_server.hpp"
#include "launcher_ui_asset.hpp"
#include "nemotron_h_cli.hpp"
#include "nemotron_h_dflash.hpp"
#include "nemotron_h_model.hpp"
#include "nemotron_h_prefix_cache.hpp"
#include "qwen3_hybrid_model.hpp"
#include "qwen3_dflash2.hpp"
#include "qwen4_model.hpp"
#include "qwen4_vision.hpp"
#include "webp_dynload.hpp"
#include "../third_party/stb_image.h"
#include "qwen4_adaptive_k.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_pd_adapter.hpp"
#include "qwen4_solospec.hpp"
#include "qwen4_vram_radix_cache.hpp"
#include "tool_loop_guard.hpp"
#include "propose_finish_pool.hpp"
#include "qwen4_suffix_cascade.hpp"
#include "sampler.hpp"
#include "checkpoint_inspect.hpp"
#include "device_topology.hpp"
#include "deepseek_v41_model.hpp"
#include "glm5_next_engine.hpp"
#include "nemochonk_model.hpp"
#include "muse_glimmer_model.hpp"
#include "muse_glimmer_vision.hpp"
#include "glm5_spec.hpp"
#include "lineage_prefix_cache.hpp"
#include "cli_config.hpp"
#include "env_num.hpp"
#include "cli_repl.hpp"
#include "qwen4_moe_kv_lend.hpp"
#include "qwen4_nvme_prefix_cache.hpp"
#include "qwen4_prefill_checkpoint.hpp"
#include "qwen4_interleave_policy.hpp"
#include "qwen4_layer_slice.hpp"
#include "qwen4_swarm_scheduler.hpp"
#include "qwen4_tp_int8.hpp"
#include "qwen4_tp_ratio.hpp"
#include "qwen4_verify_rows.hpp"
#include "qwen4_spec_commit.hpp"
#include "qwen4_live_slot_mtp.hpp"
#include "queue_wait_stats.hpp"
#include "repetition_guard.hpp"
#include <cmath>
#include <optional>
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <memory>
#include <mutex>
#include <limits>
#include <thread>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            size_t idx = 0;
            int v = std::stoi(item, &idx);
            if (idx != item.size()) throw std::runtime_error("Invalid token id in CSV: " + item);
            out.push_back(v);
        }
    }
    return out;
}

// Comma-separated integers for topology flags (--devices, --pp-split). Every token must be a complete integer:
// `0x`, `1y` and `1.9` are rejected instead of being read as 0, 1 and 1.
static std::vector<int> parse_csv_ints_named(const std::string& csv, const char* what) {
    std::vector<int> out;
    size_t p = 0;
    while (p < csv.size()) {
        const size_t c = csv.find(',', p);
        const std::string tok = (c == std::string::npos) ? csv.substr(p) : csv.substr(p, c - p);
        size_t idx = 0;
        int v = 0;
        try { v = std::stoi(tok, &idx); } catch (...) { idx = 0; }
        if (idx == 0 || idx != tok.size()) {
            throw std::runtime_error(std::string(what) + " expects comma-separated integers (got '" + csv + "')");
        }
        out.push_back(v);
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

static std::string resolve_kernel_dir(const std::string& requested, bool explicit_flag) {
    if (explicit_flag) {
        if (!fs::is_directory(requested)) {
            throw std::runtime_error("Explicit --kernels directory does not exist: " + requested);
        }
        return requested;
    }
    if (fs::is_directory("kernels")) return "kernels";
    char exe_buf[4096];
    ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        exe_buf[len] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        fs::path c1 = exe_dir / "kernels";
        if (fs::is_directory(c1)) return c1.string();
        fs::path c2 = exe_dir.parent_path() / "kernels";
        if (fs::is_directory(c2)) return c2.string();
    }
    throw std::runtime_error("Cannot find kernels/ directory (pass --kernels <dir>)");
}

static std::string default_model_name(const std::string& model_dir) {
    fs::path p(model_dir);
    std::string name = p.filename().string();
    if (name.empty()) name = p.parent_path().filename().string();
    return name.empty() ? "local-model" : name;
}

static std::string detect_model_type(const std::string& model_dir, int& n_ctx_train) {
    if (model_dir.size() >= 5) {
        std::string ext = model_dir.substr(model_dir.size() - 5);
        for (char& ch : ext) ch = (char)std::tolower((unsigned char)ch);
        if (ext == ".gguf") {
        throw std::runtime_error(
            "GGUF files are not supported by xe-serve (fail-closed DNR-014). "
            "xe-serve runs native XeBit (XeBit4 / XeBit3.6m / XeBit3) checkpoints for Qwen3.5/3.8, Gemma-4-26B-A4B, and Llama/Nanbeige, "
            "plus native NVFP4/MXFP8 Inkling-2-Mini. For GGUF models, use llama.cpp (SYCL/Vulkan).");
        }
    }
    if (!fs::is_directory(model_dir)) {
        throw std::runtime_error("Model path is not a directory: " + model_dir +
                                 " (pass a HuggingFace-style XeBit, EXL3, NemoChonk, or Inkling-2 checkpoint directory)");
    }
    if (xe2::NemoChonkConfig::is_nemochonk_dir(model_dir)) {
        return "nemochonk";
    }
    std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) {
        throw std::runtime_error("Cannot open " + cfg_path +
                                 " (xe-serve expects a native XeBit or Inkling-2 checkpoint directory; GGUF/AWQ/EXL2/raw BF16 are not supported)");
    }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt);
    if (!j.has("model_type") || j.at("model_type").type != JsonVal::String) {
        throw std::runtime_error("Missing string model_type in " + cfg_path);
    }
    const JsonVal& text = j.has("text_config") ? j.at("text_config") : j;
    if (text.has("max_position_embeddings")) {
        const auto& n = text.at("max_position_embeddings");
        if (n.type == JsonVal::Number && n.num > 0 && n.num <= std::numeric_limits<int>::max() &&
            std::floor(n.num) == n.num) n_ctx_train = static_cast<int>(n.num);
    }
    return canonical_model_family(j.at("model_type").as_str());
}

static xe2::Gemma4Config read_gemma4_config(const std::string& model_dir) {
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("Cannot open " + cfg_path);
    const JsonVal root = JsonParser::parse(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    return xe2::parse_gemma4_text_config(root.has("text_config") ? root.at("text_config") : root);
}

// Physical VRAM one Qwen4 serving slot maps at full max_seq under unified paged KV (byte model: q4_kv_slot_bytes).
static uint64_t qwen4_paged_kv_slot_bytes(const std::string& model_dir, int max_seq, xe2::Q4KvLayout kv_layout, bool with_mtp) {
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("Cannot open " + cfg_path);
    const JsonVal root = JsonParser::parse(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
    std::vector<bool> is_linear;
    for (const auto& lt : tc.at("layer_types").arr) is_linear.push_back(lt.as_str() == "linear_attention");
    const xe2::Q4KvGeometry geom = xe2::q4_kv_geometry(
        is_linear, (uint32_t)tc.at("num_key_value_heads").as_int(), (uint32_t)tc.at("head_dim").as_int(),
        tc.has("indexer_head_dim") ? (uint32_t)tc.at("indexer_head_dim").as_int() : 128u,
        tc.has("indexer_compress_ratio") ? (uint32_t)tc.at("indexer_compress_ratio").as_int() : 4u, with_mtp);
    return xe2::q4_kv_slot_bytes(geom, kv_layout, (uint64_t)max_seq).total();
}

static xe2::SamplingParams load_model_card_sampling(const std::string& model_dir) {
    xe2::SamplingParams sp;
    std::string path = model_dir + "/generation_config.json";
    std::ifstream ifs(path);
    if (!ifs) {
        if (xe2::NemoChonkConfig::is_nemochonk_dir(model_dir)) {
            sp.temperature = 1.0f;
            sp.top_p = 1.0f;
            sp.top_k = 0;
            sp.min_p = 0.005f;
            return sp;
        }
        std::fprintf(stderr, "[sampling] Notice: no generation_config.json found; defaulting to greedy unless --temp is set.\n");
        return sp;
    }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt); // Fail-closed on malformed JSON
    bool do_sample = j.has("do_sample") ? j.at("do_sample").as_bool() : false; // HF default
    if (do_sample) {
        sp.temperature = j.has("temperature") ? (float)j.at("temperature").as_double() : 1.0f;
        sp.top_p = j.has("top_p") ? (float)j.at("top_p").as_double() : 1.0f;
        sp.top_k = j.has("top_k") ? (int)j.at("top_k").as_int() : 0;
    } else {
        sp.temperature = 0.0f;
    }
    return sp;
}

struct SessionIO {
    TokenCallback on_token = nullptr;
    GenerateStats* stats = nullptr;
    bool quiet = false;
    bool print_tokens = true;
    // Polled between prefill chunks: true = client gone / server stopping. Without it a dropped
    // client's whole prefill would still run before the first token callback could notice.
    std::function<bool()> abort_probe = nullptr;
    xe2::StructuredOutput* structured = nullptr;
    // This session's copy of the request's budget; null = no budget. Shared so a copied SessionIO counts once.
    std::shared_ptr<xe2::ThinkingBudget> thinking_budget;
    std::function<void()> on_generated_token;

    bool should_abort() const { return abort_probe && abort_probe(); }
    // Drafted tokens skip the budget, so serial-only sessions draft only once the budget is settled.
    bool budget_blocks_drafts() const { return thinking_budget && !thinking_budget->settled(); }
};

static SessionIO make_server_io(const GenerateRequest& req, TokenCallback cb, GenerateStats& stats) {
    SessionIO io;
    io.on_token = std::move(cb);
    io.stats = &stats;
    io.quiet = true;
    io.print_tokens = false;
    io.abort_probe = req.abort_probe;
    io.structured = req.structured.get();
    io.on_generated_token = req.on_generated_token;
    if (req.thinking_budget.enabled()) io.thinking_budget = std::make_shared<xe2::ThinkingBudget>(req.thinking_budget);
    return io;
}

// One serial step under the thinking budget: once it is spent, the block's close token replaces the step's token
// and nothing is sampled; otherwise pick() selects the token and the budget counts it.
template <class PickFn>
static int budgeted_token(const SessionIO& io, PickFn&& pick) {
    if (!io.thinking_budget) return pick();
    bool forced = false;
    const int tok = io.thinking_budget->step(pick, forced);
    if (forced && io.structured) io.structured->accept(tok);
    return tok;
}

// Sessions without budget handling in their speculative verify must never receive a budget.
static void require_no_thinking_budget(const SessionIO& io, const char* session) {
    if (io.thinking_budget)
        throw std::logic_error(std::string(session) + " does not apply a thinking budget; budgeted requests must take the serial session");
}

static void emit_token_if_cb(const SessionIO& io, int tid, bool& hit_eos, bool is_eos_tok, bool stop_on_eos,
                            const xe2::TokenLogprobInfo* logprobs = nullptr) {
    if (io.on_generated_token) io.on_generated_token();
    if (stop_on_eos && is_eos_tok) {
        hit_eos = true;
        return;
    }
    if (io.on_token) {
        if (!io.on_token(tid, logprobs)) hit_eos = true;
    }
}

static void fill_stats(const SessionIO& io, int n_prompt, int n_gen,
                       double prefill_ms, double dec_ms, bool hit_eos,
                       int drafted, int accepted, int cached_tokens = 0,
                       int spec_rounds = 0) {
    if (!io.stats) return;
    io.stats->prompt_tokens = n_prompt;
    io.stats->cached_tokens = cached_tokens;
    io.stats->prefill_tokens = n_prompt - cached_tokens;
    io.stats->completion_tokens = n_gen;
    io.stats->prefill_ms = prefill_ms;
    io.stats->decode_ms = dec_ms;
    io.stats->finish_reason = hit_eos ? "stop" : "length";
    io.stats->spec_drafted = drafted;
    io.stats->spec_accepted = accepted;
    io.stats->spec_rounds = spec_rounds;
}

// Top of every prefill loop: a client that left (or a server that is stopping) must not keep the
// engine for the rest of a dead prefill. Returns true when the session should end here.
static bool prefill_aborted(const SessionIO& io, int pos, int n_prompt,
                            std::chrono::steady_clock::time_point t_pre0, int cached_tokens = 0) {
    if (!io.should_abort()) return false;
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();
    fill_stats(io, n_prompt, 0, prefill_ms, 0.0, true, 0, 0, cached_tokens);
    if (io.stats) io.stats->prefill_tokens = pos - cached_tokens;
    if (!io.quiet) std::printf("[prefill] aborted after %d/%d tokens (client gone)\n", pos, n_prompt);
    return true;
}

// Zero-copy Tier-1 live-slot prefix state for single-slot engines (Gemma-4 & Qwen3 Hybrid).
// Strict extension invariant: only reused when `tokens` is a strict prefix of the incoming prompt
// (tokens.size() < prompt.size() and equal on [0..tokens.size())), so both full-attention KV and
// sliding-window / GDN recurrent state are 100% bit-exact at position `tokens.size()`.
struct SimpleLivePrefixState {
    std::vector<int> tokens;
    bool has_dflash = false;
    bool has_mtp = false;
    // Exclusive end of the furthest KV write, including rejected proposals and pre-rewind writes.
    int kv_written = 0;

    void note_kv_write(int end) { kv_written = std::max(kv_written, end); }

    int match_strict(const std::vector<int>& prompt, bool need_dflash, int& miss_pos, std::string& miss_reason,
                     bool need_mtp = false) const {
        if (tokens.empty()) {
            miss_pos = 0;
            miss_reason = "empty";
            return 0;
        }
        if (has_dflash != need_dflash) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_dflash";
            return 0;
        }
        if (has_mtp != need_mtp) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_mtp";
            return 0;
        }
        const size_t n_live = tokens.size();
        const size_t lim = std::min(n_live, prompt.size());
        size_t common = 0;
        while (common < lim && tokens[common] == prompt[common]) ++common;
        if (common == n_live && n_live < prompt.size()) {
            miss_pos = -1;
            miss_reason.clear();
            return (int)n_live;
        }
        miss_pos = (int)common;
        miss_reason = "token_mismatch";
        return 0;
    }

    // Rewind-capable match for pure-KV engines (Gemma-4): safe whenever every sliding-window ring slot
    // in [common - window .. common - 1] is still intact (either live_len <= ring_cap_min or live_len - common <= max_rewind).
    int match_rewind(const std::vector<int>& prompt, bool need_dflash, int max_rewind, int ring_cap_min,
                     int& miss_pos, std::string& miss_reason) const {
        if (tokens.empty()) {
            miss_pos = 0;
            miss_reason = "empty";
            return 0;
        }
        if (has_dflash != need_dflash) {
            miss_pos = 0;
            miss_reason = "mode_mismatch_dflash";
            return 0;
        }
        const int n_live = (int)tokens.size();
        const int lim = std::min(n_live, std::max(0, (int)prompt.size() - 1));
        int common = 0;
        while (common < lim && tokens[(size_t)common] == prompt[(size_t)common]) ++common;
        const int written = std::max(n_live, kv_written);
        if (common > 0 && (written <= ring_cap_min || (written - common) <= max_rewind)) {
            miss_pos = -1;
            miss_reason.clear();
            return common;
        }
        miss_pos = common;
        miss_reason = "token_mismatch";
        return 0;
    }

    void clear() {
        tokens.clear();
        has_dflash = false;
        has_mtp = false;
        kv_written = 0;
    }
};

template <class Engine>
static std::unique_ptr<xe2::GpuLogitFilterDevice<xe2::L0Runtime, ze_module_handle_t>>
make_engine_gpu_logit_filter(Engine& engine, int vocab_size, bool want_filter) {
    using DevT = xe2::GpuLogitFilterDevice<xe2::L0Runtime, ze_module_handle_t>;
    if (!want_filter || xe2::env_flag_on("XE_NO_GPU_LOGIT_FILTER")) return nullptr;
    ze_module_handle_t m128 = nullptr;
    if constexpr (requires { engine.mod_ops_128_; }) m128 = engine.mod_ops_128_;
    else if constexpr (requires { engine.mod_xe2_128_; }) m128 = engine.mod_xe2_128_;
    if constexpr (requires { engine.l0_; engine.mod_ops_; engine.d_logits_; }) {
        return std::make_unique<DevT>(engine.l0_, engine.mod_ops_, m128, vocab_size);
    } else if constexpr (requires { engine.l0_; engine.mod_xe2_; engine.d_logits_; }) {
        return std::make_unique<DevT>(engine.l0_, engine.mod_xe2_, m128, vocab_size);
    } else {
        return nullptr;
    }
}

static int run_gemma4_session(xe2::Gemma4Engine& engine,
                              const std::vector<int>& prompt,
                              int prefill_chunk,
                              int max_tokens,
                              int suffix_k,
                              bool stop_on_eos,
                              const std::set<int>& eos_ids,
                              const xe2::SamplingParams& sp,
                              const std::string& dump_logits_path,
                              const SessionIO& io = {},
                              SimpleLivePrefixState* live = nullptr) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (!xe2::structured_spec_allowed(io.structured) || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        const int eng_ring = xe2::gemma4_sliding_ring_cap(engine.cfg_.sliding_window, engine.max_batch_);
        const int eng_slack = std::max(0, eng_ring - engine.cfg_.sliding_window);
        cached_tokens = live->match_rewind(prompt, /*need_dflash=*/false, eng_slack, eng_ring, miss_pos, miss_reason);
        if (cached_tokens > 0) {
            live->tokens.resize((size_t)cached_tokens);
        } else {
            live->clear();
            live->has_dflash = false;
        }
    }
    // Tier-2 host prefix cache (default ON without drafters, XE_GEMMA4_PREFIX_CACHE=0 to disable):
    // restore a cached prefix longer than Tier-1 holds.
    if (engine.t2_cache_) {
        const xe2::Gemma4T2Hit hit = engine.t2_restore(prompt, cached_tokens);
        if (hit.len > cached_tokens) {
            cached_tokens = hit.len;
            if (live) {
                live->clear();
                live->tokens.assign(prompt.begin(), prompt.begin() + hit.len);
                live->note_kv_write(hit.kv_written); // ring slots outside the restored rows bound later rewinds
            }
        }
    }
    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                              need_logits ? logits_host.data() : nullptr,
                              false);
        if (live) {
            live->note_kv_write(pos + chunk);
            live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        }
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                 : prefill_out_toks[chunk - 1];
            });
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("prefill");
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    // Snapshot before decode overwrites ring slots (adds the D2H of the uncached rows to time-to-first-token).
    if (engine.t2_cache_) engine.t2_capture(prompt);

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    const bool want_gpu_filter = do_sample && !sp.reports_logprobs() &&
                                 (sp.has_penalties() || sp.suppressed_token_id >= 0 || io.structured != nullptr);
    xe2::GpuLogitFilterPlan gpu_filter_plan(sp, vocab_size, prompt);
    gpu_filter_plan.push_generated(first_tok);
    auto gpu_filter_dev = make_engine_gpu_logit_filter(
        engine, vocab_size, xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter));
    std::optional<xe2::SuffixDrafter> drafter;
    if (suffix_k > 0) {
        drafter.emplace(2, 5);
        drafter->ingest(prompt.data(), prompt.size());
        drafter->ingest(&first_tok, 1);
    }

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0 && drafter && !io.budget_blocks_drafts()) tree = drafter->propose(k_limit);
        int k = tree.num_draft;
        // Structured output keeps the bits of serial decode: every verify row stays in the anchor's split-KV bucket.
        while (io.structured && k > 0 && xe2::Gemma4Engine::decode_bucket(pos + k) != xe2::Gemma4Engine::decode_bucket(pos)) --k;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, false,
                                 /*m_invariant=*/io.structured != nullptr);
            int n_acc = 0;
            int bonus = 0;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1 + k);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    tree.tokens.data() + 1, k, sp, *io.structured, eos_ids);
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            xe2::clamp_spec_accepted_tokens(tree.tokens.data() + 1, n_acc, bonus,
                                            (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                gpu_filter_plan.push_generated(t);
                if (drafter) drafter->ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                gpu_filter_plan.push_generated(bonus);
                if (drafter) drafter->ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            if (live) {
                live->note_kv_write(pos + 1 + k);
                live->tokens.push_back(cur_tok);
                for (int i = 0; i < n_acc; ++i) live->tokens.push_back(tree.tokens[1 + i]);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            const bool gpu_filtered = !gpu_tk && gpu_filter_dev &&
                                      gpu_filter_dev->available() && gpu_filter_plan.fits() &&
                                      xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk && !gpu_filtered) ? logits_host.data() : nullptr, false);
            if (live) {
                live->note_kv_write(pos + 1);
                live->tokens.push_back(cur_tok);
            }
            next_tok = budgeted_token(io, [&] {
                if (gpu_tk) {
                    float tk_v[64];
                    int   tk_i[64];
                    engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                    int picked = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
                    gpu_filter_plan.push_generated(picked);
                    return picked;
                }
                if (gpu_filtered) {
                    int picked = next_tok, dummy_fb = 0;
                    if (xe2::try_sample_gpu_filtered_row(engine, gpu_filter_dev.get(), gpu_filter_plan,
                                                         vocab_size, sp, sampler, io.structured, eos_ids,
                                                         logits_host, dummy_fb, picked)) {
                        return picked;
                    }
                    if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
                    engine.read_all_logits(logits_host.data(), 1);
                }
                if (do_sample) {
                    int picked = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    gpu_filter_plan.push_generated(picked);
                    return picked;
                }
                return next_tok;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            if (drafter) drafter->ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("decode");
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Block verification for Gemma-4 DFlash and E4B MTP. Each step drafts K tokens after the anchor and verifies
// [anchor, drafts] in one target forward (M = K + 1). The verify forward runs m_invariant (M=1 kernels per row) and
// never straddles a split-KV bucket, so each verify row equals serial decode bit for bit.
//   greedy                 : accept the longest prefix equal to the target argmax, then the target argmax (bonus).
//   DFlash sampled top-k  : exact rejection over the draft and target top-k laws.
//   sampled, other filters : greedy drafts (point-mass q), exact target sample per position (accept iff equal).
//   structured output      : greedy drafts, grammar-masked target selection (structured_speculative.hpp).
// Logprob requests run the serial session.
template<class Drafter>
static int run_gemma4_spec_session(xe2::Gemma4Engine& engine,
                                     Drafter& drafter,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int draft_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const SessionIO& io = {},
                                     SimpleLivePrefixState* live = nullptr) {
    require_no_thinking_budget(io, "Gemma-4 DFlash / MTP verify");
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    constexpr bool dflash = std::is_same_v<Drafter, xe2::Gemma4DFlashDrafter>;
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool q_topk = sp.uses_gpu_topk() && !io.structured;
    const int q_top_k = q_topk ? sp.top_k : 0;
    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits_host;
    if (do_sample && !q_topk) logits_host.resize((size_t)(draft_k + 1) * vocab_size);
    else if (do_sample) logits_host.resize((size_t)vocab_size);

    auto t_pre0 = std::chrono::steady_clock::now();
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        const int eng_ring = xe2::gemma4_sliding_ring_cap(engine.cfg_.sliding_window, engine.max_batch_);
        const int eng_slack = std::max(0, eng_ring - engine.cfg_.sliding_window);
        int ring = eng_ring;
        int slack = eng_slack;
        if constexpr (dflash) {
            const int df_ring = std::min(engine.max_seq_, drafter.cfg().sliding_window + 256);
            ring = std::min(ring, df_ring);
            slack = std::min(slack, std::max(0, df_ring - drafter.cfg().sliding_window));
        }
        cached_tokens = live->match_rewind(prompt, dflash, slack, ring, miss_pos, miss_reason);
        if (cached_tokens > 0) {
            live->tokens.resize((size_t)cached_tokens);
        } else {
            live->clear();
            live->has_dflash = dflash;
        }
    }
    int pos = cached_tokens;
    int first_tok = 0;
    const int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        const int chunk = std::min(prefill_chunk, n_prompt - pos);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr, is_last,
                             (is_last && do_sample) ? logits_host.data() : nullptr, false);
        if constexpr (dflash) drafter.ingest_context(pos, chunk, 0);
        else if (is_last) drafter.set_target_hidden_row(chunk > engine.max_decode_batch_ ? 0 : chunk - 1);
        if (live) {
            live->note_kv_write(pos + chunk);
            live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        }
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    xe2::host_profile_report("prefill");
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    !do_sample ? "greedy: exact argmax verify"
                                : (dflash && q_topk ? "sampled: rejection over top-k laws" : "sampled: greedy drafts, exact target sample"));
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int cur_tok = first_tok;
    int steps = 0, total_drafted = 0, total_accepted = 0;
    int spec_rounds = 0;
    double draft_ms = 0.0, verify_ms = 0.0, ingest_ms = 0.0;
    std::vector<int> drafts(8), v_toks(8), v_pos(8), next_toks(8);
    std::vector<std::vector<int>> q_ids;
    std::vector<std::vector<float>> q_probs;
    float tk_v[8 * 64];
    int tk_i[8 * 64];
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    const auto t_dec0 = now();
    const int k_max = std::min(draft_k, drafter.max_draft());
    xe2::SpecAdaptiveBackoff spec_backoff;
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int remaining = max_tokens - (int)gen.size();
        int k_cap = std::min(k_max, remaining - 1);
        k_cap = std::min(k_cap, engine.max_seq_ - pos - 2);
        // Every verify row must share the split-KV bucket of serial decode at its own position (bit-exact rows).
        while (k_cap > 0 && xe2::Gemma4Engine::decode_bucket(pos + k_cap) != xe2::Gemma4Engine::decode_bucket(pos)) --k_cap;
        const bool bo_blocked = (k_cap > 0 && spec_backoff.blocked());
        const int k = bo_blocked ? 0 : spec_backoff.choose_k(k_cap);
        if (bo_blocked) spec_backoff.tick();
        int n_acc = 0;
        int bonus = 0;
        if (k <= 0) {
            auto tv = now();
            engine.forward_batch(&cur_tok, &pos, 1, &next_toks[0], true, (do_sample && !q_topk) ? logits_host.data() : nullptr, false);
            if (q_topk) {
                engine.read_topk_logits(1, q_top_k, tk_v, tk_i);
                bonus = sampler.sample_from_topk(tk_v, tk_i, q_top_k, sp);
            } else if (do_sample) {
                bonus = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            } else {
                bonus = next_toks[0];
            }
            verify_ms += ms_since(tv);
        } else {
            auto td = now();
            if constexpr (dflash) drafter.propose(cur_tok, pos, k, drafts.data(), &sp, &sampler, q_top_k, &q_ids, &q_probs);
            else drafter.propose(cur_tok, pos, k, drafts.data());
            draft_ms += ms_since(td);
            auto tv = now();
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = drafts[i];
                v_pos[1 + i] = pos + 1 + i;
            }
            // Default m_invariant=true guarantees bit-exact greedy parity (ndiff=0) vs serial M=1 decode.
            // Opt-in XE_G4DF_BATCH_VERIFY=1 enables faster batched W4A8 verify (non-bit-exact).
            static const bool g4df_batch_verify = (std::getenv("XE_G4DF_BATCH_VERIFY") != nullptr &&
                                                   std::string(std::getenv("XE_G4DF_BATCH_VERIFY")) == "1");
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, false,
                                 /*m_invariant=*/!dflash || !g4df_batch_verify);
            if (dflash && g4df_batch_verify && io.stats) io.stats->inexact_reason = "g4df_batch_verify";
            bool rejected = false;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1 + k);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    drafts.data(), k, sp, *io.structured, eos_ids);
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                while (n_acc < k && next_toks[n_acc] == drafts[n_acc]) ++n_acc;
                bonus = next_toks[n_acc];
            } else if (q_topk) {
                engine.read_topk_logits(1 + k, q_top_k, tk_v, tk_i);
                for (int i = 0; i < k && !rejected; ++i) {
                    int repl = 0;
                    const float* values = tk_v + (size_t)i * q_top_k;
                    const int* ids = tk_i + (size_t)i * q_top_k;
                    bool accepted;
                    if constexpr (dflash) {
                        accepted = sampler.verify_draft_token_dist_topk(values, ids, q_top_k, drafts[i],
                                                                       q_ids[i].data(), q_probs[i].data(),
                                                                       (int)q_ids[i].size(), sp, repl);
                    } else {
                        accepted = sampler.verify_draft_token_topk(values, ids, q_top_k, drafts[i], sp, repl);
                    }
                    if (accepted) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                    }
                }
                if (!rejected) bonus = sampler.sample_from_topk(tk_v + (size_t)k * q_top_k, tk_i + (size_t)k * q_top_k, q_top_k, sp);
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                for (int i = 0; i < k && !rejected; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token(logits_host.data() + (size_t)i * vocab_size, vocab_size, drafts[i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                    }
                }
                if (!rejected) bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
            verify_ms += ms_since(tv);
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            const int raw_acc = n_acc;
            xe2::clamp_spec_accepted_tokens(drafts.data(), n_acc, bonus,
                                            (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            spec_backoff.on_round(k, raw_acc);
            total_accepted += n_acc;
        }
        steps += 1;
        // Commit: anchor (already emitted) + accepted drafts, then the bonus token becomes the next anchor.
        auto ti = now();
        if constexpr (dflash) drafter.ingest_context(pos, 1 + n_acc, 0);
        else drafter.set_target_hidden_row(n_acc);
        ingest_ms += ms_since(ti);
        if (live) {
            live->note_kv_write(pos + 1 + std::max(k, 0));
            live->tokens.push_back(cur_tok);
            for (int i = 0; i < n_acc; ++i) live->tokens.push_back(drafts[i]);
        }
        for (int i = 0; i < n_acc && !hit_eos && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(drafts[i]);
            emit_token_if_cb(io, drafts[i], hit_eos, is_eos(drafts[i]), stop_on_eos);
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    xe2::host_profile_report("decode");
    const double dec_ms = ms_since(t_dec0);
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s", gen_after_first, steps, dec_ms, tok_s);
        std::printf(" [%s-g4-K%d: drafted=%d accepted=%d accept_rate=%.1f%% tau=%.2f tok/step | draft=%.2fms verify=%.2fms ingest=%.2fms per step]\n",
                    dflash ? "dflash" : "mtp", k_max, total_drafted, total_accepted, total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                    (double)gen_after_first / std::max(1, steps),
                    draft_ms / std::max(1, steps), verify_ms / std::max(1, steps), ingest_ms / std::max(1, steps));
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Serial greedy/sampled session for the dense Llama engine and the NemotronH engine (same forward_batch contract).
// The sessions pick the GPU top-p path with `if constexpr (requires ...)`: keep these engines on it.
static_assert(requires(xe2::NemotronHEngine& e, xe2::GpuTop64Mass& g) { e.read_top64_and_mass(1.0f, g); });
static_assert(requires(xe2::Qwen4Engine& e, xe2::GpuTop64Mass& g) { e.read_top64_and_mass(1.0f, g); });

template <class SerialEngine>
static int run_llama_session(SerialEngine& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int suffix_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {},
                             SimpleLivePrefixState* live = nullptr,
                             xe2::NemotronHCache* nh_cache = nullptr,
                             int system_prefix_tokens = 0) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    PrefixCacheResult pc_res = live ? PrefixCacheResult::Miss : PrefixCacheResult::Disabled;
    if (live) {
        cached_tokens = live->match_rewind(prompt, /*need_dflash=*/false, engine.max_seq_, engine.max_seq_,
                                           miss_pos, miss_reason);
        if (cached_tokens > 0) pc_res = PrefixCacheResult::Live;
        live->tokens.assign(prompt.begin(), prompt.begin() + cached_tokens);
        live->has_dflash = false;
        live->has_mtp = false;
    }

    constexpr bool is_nemotron_h = std::is_same_v<SerialEngine, xe2::NemotronHEngine>;
    struct NhRollback {
        xe2::NemotronHCache* p = nullptr;
        ~NhRollback() { if (p) p->invalidate_all(); }
    } nh_rollback;
    bool nh_pc = false;
    if constexpr (is_nemotron_h) {
        nh_pc = nh_cache && nh_cache->enabled();
        nh_rollback.p = nh_pc ? nh_cache : nullptr;
        if (nh_pc) {
            pc_res = PrefixCacheResult::Miss;
            xe2::NemotronHSnapshot snap;
            auto m = nh_cache->match_and_prepare(prompt, false, &snap);
            cached_tokens = m.matched_len;
            miss_pos = m.miss_pos;
            miss_reason = m.miss_reason;
            if (m.kind == xe2::NemotronHCache::MatchKind::Live) {
                if (engine.next_pos() != cached_tokens) throw std::logic_error("NemotronH prefix cache: live recurrent position mismatch");
                pc_res = PrefixCacheResult::Live;
            } else if (m.kind == xe2::NemotronHCache::MatchKind::Snapshot) {
                if (!snap) throw std::logic_error("NemotronH prefix cache: missing snapshot");
                xe2::NemotronHPrefixAccess::restore_prefix_snapshot(engine, cached_tokens, snap);
                if (engine.next_pos() != cached_tokens) throw std::logic_error("NemotronH prefix cache: restore position mismatch");
                pc_res = PrefixCacheResult::Snapshot;
            }
        }
    }

    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        if constexpr (is_nemotron_h) {
            if (nh_pc && system_prefix_tokens > pos && system_prefix_tokens < pos + chunk && system_prefix_tokens < n_prompt)
                chunk = system_prefix_tokens - pos;
        }
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr);
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                 : prefill_out_toks[chunk - 1];
            });
        }
        pos += chunk;
        if constexpr (is_nemotron_h) {
            if (nh_pc && (pos == system_prefix_tokens || pos == n_prompt) &&
                xe2::NemotronHPrefixAccess::bytes(engine) <= nh_cache->max_bytes()) {
                auto snap = xe2::NemotronHPrefixAccess::capture_prefix_snapshot(engine, pos);
                nh_cache->record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + pos), false,
                                            xe2::NemotronHPrefixAccess::bytes(engine), std::move(snap));
            }
        }
        if (live) {
            live->tokens.insert(live->tokens.end(), prompt.begin() + (pos - chunk), prompt.begin() + pos);
            live->note_kv_write(pos);
        }
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    const bool want_gpu_filter = do_sample && !sp.reports_logprobs() &&
                                 (sp.has_penalties() || sp.suppressed_token_id >= 0 || io.structured != nullptr);
    xe2::GpuLogitFilterPlan gpu_filter_plan(sp, vocab_size, prompt);
    gpu_filter_plan.push_generated(first_tok);
    auto gpu_filter_dev = make_engine_gpu_logit_filter(
        engine, vocab_size, xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter));
    std::optional<xe2::SuffixDrafter> drafter;
    if (suffix_k > 0) {
        drafter.emplace(2, 5);
        drafter->ingest(prompt.data(), prompt.size());
        drafter->ingest(&first_tok, 1);
    }

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int nucleus_fallbacks = 0;  // GPU top-64 steps whose top-p nucleus needed the full logits
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0 && drafter && !io.budget_blocks_drafts()) tree = drafter->propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            xe2::clamp_spec_accepted_tokens(tree.tokens.data() + 1, n_acc, bonus,
                                            (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                gpu_filter_plan.push_generated(t);
                if (drafter) drafter->ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                gpu_filter_plan.push_generated(bonus);
                if (drafter) drafter->ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            if (live) {
                live->tokens.push_back(cur_tok);
                for (int i = 0; i < n_acc; ++i) live->tokens.push_back(tree.tokens[1 + i]);
                live->note_kv_write(pos + k - n_acc);
            }
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            bool gpu_nucleus = false;  // top-p from the GPU top-64 + softmax mass (engines that provide it)
            if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
                gpu_nucleus = !io.structured && xe2::Sampler::nucleus_from_topk_ok(sp);
            }
            const bool gpu_filtered = !gpu_tk && !gpu_nucleus && gpu_filter_dev &&
                                      gpu_filter_dev->available() && gpu_filter_plan.fits() &&
                                      xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk && !gpu_nucleus && !gpu_filtered) ? logits_host.data() : nullptr);
            next_tok = budgeted_token(io, [&] {
                int picked = next_tok;
                if (gpu_tk) {
                    float tk_v[64];
                    int   tk_i[64];
                    engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                    picked = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
                    gpu_filter_plan.push_generated(picked);
                    return picked;
                }
                if (gpu_nucleus) {
                    if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
                        xe2::GpuTop64Mass g;
                        engine.read_top64_and_mass(sp.temperature, g);
                        if (!sampler.sample_nucleus_from_topk(g, vocab_size, sp, picked)) {
                            engine.read_all_logits(logits_host.data(), 1);
                            picked = sampler.sample_one(logits_host.data(), vocab_size, sp);
                            nucleus_fallbacks += 1;
                        }
                        gpu_filter_plan.push_generated(picked);
                        return picked;
                    }
                }
                if (gpu_filtered) {
                    if (xe2::try_sample_gpu_filtered_row(engine, gpu_filter_dev.get(), gpu_filter_plan,
                                                         vocab_size, sp, sampler, io.structured, eos_ids,
                                                         logits_host, nucleus_fallbacks, picked)) {
                        return picked;
                    }
                    if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
                    engine.read_all_logits(logits_host.data(), 1);
                }
                if (do_sample) {
                    picked = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    gpu_filter_plan.push_generated(picked);
                    return picked;
                }
                return picked;
            });
            decode_steps += 1;
            if (live) {
                live->tokens.push_back(cur_tok);
                live->note_kv_write(pos + 1);
            }
            pos += 1;
            gen.push_back(next_tok);
            if (drafter) drafter->ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    if constexpr (is_nemotron_h) {
        if (nh_pc) {
            if (engine.next_pos() != pos) throw std::logic_error("NemotronH prefix cache: completed position mismatch");
            std::vector<int> consumed(prompt.begin(), prompt.end());
            if (!gen.empty()) consumed.insert(consumed.end(), gen.begin(), gen.end() - 1); // final token is not yet an input row
            if ((int)consumed.size() != pos) throw std::logic_error("NemotronH prefix cache: consumed history mismatch");
            nh_cache->set_live(std::move(consumed), false);
            nh_rollback.p = nullptr;
        }
    }

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats) {
        io.stats->prefix_result = pc_res;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (nucleus_fallbacks > 0) std::printf(" [top-p beyond the GPU top-64: %d steps]", nucleus_fallbacks);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// NemotronH + DFlash block drafter (src/nemotron_h_dflash.hpp). One round: greedy drafts, one target verify of the
// anchor + K drafts (NemotronHEngine::verify_rows), then the Mamba state advances over the committed rows only
// (commit_verify) and those rows enter the drafter's context. Each emitted token is the target's own choice at its
// row, made by the call serial decode makes there (argmax, GPU top-k, top-p from the GPU top-64, or the full row),
// and the draft is accepted only when it equals that choice: greedy output equals serial greedy, and sampled output
// equals serial sampled output for the same seed (one sampler draw per emitted token in both).
static int run_nemotron_h_dflash_session(xe2::NemotronHEngine& engine,
                                         xe2::NemotronHDFlashDrafter& drafter,
                                         const std::vector<int>& prompt,
                                         int prefill_chunk,
                                         int max_tokens,
                                         int draft_k,
                                         bool stop_on_eos,
                                         const std::set<int>& eos_ids,
                                         const xe2::SamplingParams& sp,
                                         const SessionIO& io = {}) {
    require_no_thinking_budget(io, "NemotronH DFlash verify");
    if (io.structured || sp.reports_logprobs()) throw std::logic_error("nemotron_h dflash: structured output and logprobs run serial");
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection();
    const bool gpu_tk = sp.uses_gpu_topk();
    const bool gpu_nucleus = !gpu_tk && xe2::Sampler::nucleus_from_topk_ok(sp);
    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits_host(do_sample ? (size_t)vocab_size : 0);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    // Prompt: chunks of prefill_chunk <= kMaxChunk rows (the tap buffer holds one chunk), each ingested into the context.
    const auto t_pre0 = now();
    const int n_prompt = (int)prompt.size();
    int pos = 0;
    int first_tok = 0;
    std::vector<int> positions_buf(xe2::NemotronHEngine::kMaxChunk), prefill_out(xe2::NemotronHEngine::kMaxChunk);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        const int chunk = std::min(prefill_chunk, n_prompt - pos);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[(size_t)i] = pos + i;
        engine.forward_batch(&prompt[(size_t)pos], positions_buf.data(), chunk, is_last ? prefill_out.data() : nullptr, is_last,
                             (is_last && do_sample) ? logits_host.data() : nullptr);
        drafter.ingest_context(pos, chunk, 0);
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, nullptr, eos_ids)
                                  : prefill_out[(size_t)chunk - 1];
        }
        pos += chunk;
    }
    const double prefill_ms = ms_since(t_pre0);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n", sp.temperature, sp.top_p, sp.top_k,
                    (unsigned long long)sp.seed, do_sample ? "sampled: greedy drafts, the target samples each row" : "greedy: exact argmax verify");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n", n_prompt, prefill_ms,
                    n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    std::vector<int> gen{first_tok};
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);
    // The target's token at verify row r, chosen exactly as serial decode chooses it at that position.
    // Batched top-k / top-64 readbacks collapse up to (1 + k) sequential l0_.sync() waits into one sync per round.
    int nucleus_fallbacks = 0;
    const int k_max = std::min(draft_k, drafter.max_draft());
    std::vector<float> batch_tk_v((size_t)(k_max + 1) * 64u);
    std::vector<int> batch_tk_i((size_t)(k_max + 1) * 64u);
    std::vector<xe2::GpuTop64Mass> batch_nuc((size_t)(k_max + 1));
    bool batch_ready = false;
    auto target_choice = [&](int r, const int* greedy_rows) -> int {
        if (!do_sample) return greedy_rows[r];
        if (gpu_tk) {
            if (batch_ready) {
                return sampler.sample_from_topk(batch_tk_v.data() + (size_t)r * (size_t)sp.top_k,
                                                batch_tk_i.data() + (size_t)r * (size_t)sp.top_k, sp.top_k, sp);
            }
            float v[64];
            int ids[64];
            engine.read_verify_topk(r, sp.top_k, v, ids);
            return sampler.sample_from_topk(v, ids, sp.top_k, sp);
        }
        if (gpu_nucleus) {
            int tok = 0;
            const xe2::GpuTop64Mass& g = batch_ready ? batch_nuc[(size_t)r] : (engine.read_verify_top64_and_mass(r, sp.temperature, batch_nuc[0]), batch_nuc[0]);
            if (sampler.sample_nucleus_from_topk(g, vocab_size, sp, tok)) return tok;
            nucleus_fallbacks += 1;
            engine.read_verify_logits(r, logits_host.data());
            return sampler.sample_one(logits_host.data(), vocab_size, sp);
        }
        engine.read_verify_logits(r, logits_host.data());
        return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, nullptr, eos_ids);
    };

    int cur_tok = first_tok;
    int rounds = 0, total_drafted = 0, total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    std::vector<int> drafts((size_t)k_max + 1), v_toks((size_t)k_max + 1), next_toks((size_t)k_max + 1);
    std::vector<int> accept_hist((size_t)k_max + 1, 0);
    const auto t_dec0 = now();
    xe2::SpecAdaptiveBackoff spec_backoff;
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int k_cap = xe2::nemotron_h_dflash_round_k(k_max, max_tokens, (int)gen.size(), engine.max_seq_, pos);
        const bool bo_blocked = (k_cap > 0 && spec_backoff.blocked());
        const int k = bo_blocked ? 0 : spec_backoff.choose_k(k_cap);
        if (bo_blocked) spec_backoff.tick();
        if (k > 0) {
            const auto td = now();
            drafter.propose(cur_tok, pos, k, drafts.data());
            draft_ms += ms_since(td);
        }
        const auto tv = now();
        v_toks[0] = cur_tok;
        for (int i = 0; i < k; ++i) v_toks[(size_t)i + 1] = drafts[(size_t)i];
        engine.verify_rows(v_toks.data(), pos, 1 + k, next_toks.data());
        batch_ready = false;
        if (do_sample && gpu_tk) {
            engine.read_verify_topk_batch(1 + k, sp.top_k, batch_tk_v.data(), batch_tk_i.data());
            batch_ready = true;
        } else if (do_sample && gpu_nucleus) {
            engine.read_verify_top64_and_mass_batch(1 + k, sp.temperature, batch_nuc.data());
            batch_ready = true;
        }
        int n_acc = 0;
        int bonus = target_choice(0, next_toks.data());
        while (n_acc < k && bonus == drafts[(size_t)n_acc]) {
            if ((stop_on_eos && is_eos(bonus)) || ((int)gen.size() + n_acc + 1 >= max_tokens)) break;
            ++n_acc;
            bonus = target_choice(n_acc, next_toks.data());
        }
        const bool matched_stop_draft = (n_acc < k && bonus == drafts[(size_t)n_acc]);
        xe2::clamp_spec_accepted_tokens(drafts.data(), n_acc, bonus,
                                        (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
        verify_ms += ms_since(tv);
        const auto tc = now();
        engine.commit_verify(1 + n_acc);
        drafter.ingest_context(pos, 1 + n_acc, 0);
        commit_ms += ms_since(tc);
        rounds += 1;
        if (k > 0) {
            spec_backoff.on_round(k, n_acc + (matched_stop_draft ? 1 : 0));
            total_drafted += k;
            total_accepted += n_acc;
            accept_hist[(size_t)n_acc] += 1;
        }
        for (int i = 0; i < n_acc && !hit_eos && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(drafts[(size_t)i]);
            emit_token_if_cb(io, drafts[(size_t)i], hit_eos, is_eos(drafts[(size_t)i]), stop_on_eos);
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    const double dec_ms = ms_since(t_dec0);
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s", gen_after_first, rounds, dec_ms, tok_s);
        std::printf(" [dflash-nh-K%d: drafted=%d accepted=%d accept_rate=%.1f%% tau=%.2f tok/round | draft=%.2fms "
                    "verify=%.2fms commit=%.2fms per round]",
                    k_max, total_drafted, total_accepted, total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                    (double)gen_after_first / std::max(1, rounds), draft_ms / std::max(1, rounds),
                    verify_ms / std::max(1, rounds), commit_ms / std::max(1, rounds));
        if (nucleus_fallbacks > 0) std::printf(" [top-p beyond the GPU top-64: %d rows]", nucleus_fallbacks);
        std::printf("\n[dflash-nh] accepted drafts per round:");
        for (size_t a = 0; a < accept_hist.size(); ++a) std::printf(" %zu:%d", a, accept_hist[a]);
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_qwen3_hybrid_session(xe2::Qwen3HybridEngine& engine,
                                    const std::vector<int>& prompt,
                                    int prefill_chunk,
                                    int max_tokens,
                                    int suffix_k,
                                    bool stop_on_eos,
                                    const std::set<int>& eos_ids,
                                    const xe2::SamplingParams& sp,
                                    const std::string& dump_logits_path,
                                    const SessionIO& io = {},
                                    SimpleLivePrefixState* live = nullptr,
                                    int mtp_k = 0) {
    // MTP verify does not apply the thinking budget: a budgeted request decodes serially.
    const bool use_mtp = (mtp_k > 0 && engine.cfg_.has_mtp && !io.thinking_budget &&
                          xe2::structured_spec_allowed(io.structured) && !sp.reports_logprobs());
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        cached_tokens = live->match_strict(prompt, /*need_dflash=*/false, miss_pos, miss_reason, use_mtp);
        if (cached_tokens == 0) {
            engine.reset_state();
            live->clear();
            live->has_dflash = false;
            live->has_mtp = use_mtp;
        }
    } else {
        engine.reset_state();
    }
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (!xe2::structured_spec_allowed(io.structured) || sp.reports_logprobs()) suffix_k = 0;
    if (use_mtp && (sp.needs_cpu_selection() || io.structured)) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    const bool use_gpu_topk = use_mtp && sp.uses_gpu_topk() && !io.structured;
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max({1, suffix_k + 1, mtp_k + 1}) * vocab_size);
    }
    std::vector<float> tk_vals(8ULL * 64);
    std::vector<int>   tk_idxs(8ULL * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    std::vector<int> mtp_tok_buf(use_mtp ? (size_t)std::max(prefill_chunk, 16) : 0);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr,
                             false);
        if (live) live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                if (!do_sample) return prefill_out_toks[chunk - 1];
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, sp.top_k, tk_vals.data(), tk_idxs.data());
                    return sampler.sample_from_topk(tk_vals.data(), tk_idxs.data(), sp.top_k, sp);
                }
                return xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            });
            if (use_mtp) {
                for (int i = 0; i < chunk - 1; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
                mtp_tok_buf[chunk - 1] = first_tok;
                engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                                   /*from_target_h=*/true, nullptr, /*compute_lm_head=*/false, false);
            }
        } else if (use_mtp) {
            for (int i = 0; i < chunk; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
            engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                               /*from_target_h=*/true, nullptr, /*compute_lm_head=*/false, false);
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    const bool want_gpu_filter = do_sample && !sp.reports_logprobs() &&
                                 (sp.has_penalties() || sp.suppressed_token_id >= 0 || io.structured != nullptr);
    xe2::GpuLogitFilterPlan gpu_filter_plan(sp, vocab_size, prompt);
    gpu_filter_plan.push_generated(first_tok);
    auto gpu_filter_dev = make_engine_gpu_logit_filter(
        engine, vocab_size, xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter));
    std::optional<xe2::SuffixDrafter> drafter;
    if (suffix_k > 0) {
        drafter.emplace(2, 5);
        drafter->ingest(prompt.data(), prompt.size());
        if (!use_mtp) drafter->ingest(&first_tok, 1);
    }
    size_t indexed_gen = use_mtp ? 0 : 1;

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int mtp_reached[8] = {0}, mtp_acc_d[8] = {0};
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool have_prefill_mtp_h = use_mtp;
    std::vector<int> last_accepted_toks, last_accepted_pos;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        if (use_mtp && suffix_k > 0 && indexed_gen < gen.size()) {
            drafter->ingest(gen.data() + indexed_gen, gen.size() - indexed_gen);
            indexed_gen = gen.size();
        }
        int remaining = max_tokens - (int)gen.size();
        if (use_mtp) {
            int k_want = std::min(mtp_k, std::min(remaining - 1, engine.max_seq_ - pos - 2));
            if (k_want > 0) {
                if (have_prefill_mtp_h) {
                    have_prefill_mtp_h = false;
                    int next_tok = 0;
                    engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                         (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, false);
                    if (do_sample) {
                        if (use_gpu_topk) {
                            engine.read_topk_logits(1, sp.top_k, tk_vals.data(), tk_idxs.data());
                            next_tok = sampler.sample_from_topk(tk_vals.data(), tk_idxs.data(), sp.top_k, sp);
                        } else {
                            next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                        }
                    }
                    if (live) live->tokens.push_back(cur_tok);
                    last_accepted_toks = {next_tok};
                    last_accepted_pos  = {pos};
                    decode_steps += 1;
                    pos += 1;
                    gen.push_back(next_tok);
                    gpu_filter_plan.push_generated(next_tok);
                    cur_tok = next_tok;
                    emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
                    continue;
                }

                auto td0 = std::chrono::steady_clock::now();
                std::vector<int> draft_toks(k_want);
                std::vector<std::vector<int>> q_ids(k_want);
                std::vector<std::vector<float>> q_probs(k_want);
                const bool sample_draft = do_sample && !sp.has_penalties() && !io.structured;
                int d0_greedy = 0;
                engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                                   (int)last_accepted_toks.size(), /*from_target_h=*/true,
                                   &d0_greedy, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                if (!sample_draft) {
                    draft_toks[0] = d0_greedy;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, tk_vals.data(), tk_idxs.data());
                    draft_toks[0] = sampler.sample_topk_with_probs(tk_vals.data(), tk_idxs.data(), 64, sp,
                                                                   q_ids[0], q_probs[0]);
                } else {
                    engine.read_all_logits(logits_host.data(), 1);
                    draft_toks[0] = sampler.sample_with_probs(logits_host.data(), vocab_size, sp,
                                                              q_ids[0], q_probs[0]);
                }

                xe2::SuffixMatch suffix;
                if (use_mtp && suffix_k > 0 && !do_sample && !io.structured && !io.thinking_budget && k_want > 1) {
                    suffix = drafter->mtp_tail(draft_toks[0], k_want, suffix_k);
                }

                for (int d = 1; d < k_want; ++d) {
                    int dp = pos + d - 1;
                    int dt = draft_toks[d - 1];
                    int dg = 0;
                    engine.mtp_forward(&dt, &dp, 1, /*from_target_h=*/false,
                                       &dg, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                    if (!sample_draft) {
                        draft_toks[d] = dg;
                    } else if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, tk_vals.data(), tk_idxs.data());
                        draft_toks[d] = sampler.sample_topk_with_probs(tk_vals.data(), tk_idxs.data(), 64, sp,
                                                                       q_ids[d], q_probs[d]);
                    } else {
                        engine.read_all_logits(logits_host.data(), 1);
                        draft_toks[d] = sampler.sample_with_probs(logits_host.data(), vocab_size, sp,
                                                                  q_ids[d], q_probs[d]);
                    }
                    if (d <= suffix.num_draft) draft_toks[d] = suffix.tokens[(size_t)d - 1];
                }
                auto td1 = std::chrono::steady_clock::now();
                draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

                auto tv0 = std::chrono::steady_clock::now();
                int M_ver = 1 + k_want;
                std::vector<int> v_toks(M_ver), v_pos(M_ver), next_toks(M_ver);
                v_toks[0] = cur_tok;
                v_pos[0] = pos;
                for (int d = 0; d < k_want; ++d) {
                    v_toks[1 + d] = draft_toks[d];
                    v_pos[1 + d] = pos + 1 + d;
                }
                engine.forward_batch(v_toks.data(), v_pos.data(), M_ver, next_toks.data(), true,
                                     (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, true);

                int n_acc = 0;
                int bonus = 0;
                if (io.structured) {
                    engine.read_all_logits(logits_host.data(), M_ver);
                    const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                        draft_toks.data(), k_want, sp, *io.structured, eos_ids);
                    n_acc = verdict.accepted;
                    bonus = verdict.bonus;
                } else if (!do_sample) {
                    for (int d = 0; d < k_want; ++d) {
                        if (next_toks[d] == draft_toks[d]) ++n_acc;
                        else break;
                    }
                    bonus = next_toks[n_acc];
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(M_ver, 64, tk_vals.data(), tk_idxs.data());
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        const float* rv = tk_vals.data() + (size_t)d * 64;
                        const int*   ri = tk_idxs.data() + (size_t)d * 64;
                        int repl = 0;
                        bool ok = sample_draft
                            ? sampler.verify_draft_token_dist_topk(rv, ri, 64, draft_toks[d],
                                                                   q_ids[d].data(), q_probs[d].data(),
                                                                   (int)q_ids[d].size(), sp, repl)
                            : sampler.verify_draft_token_topk(rv, ri, 64, draft_toks[d], sp, repl);
                        if (ok) {
                            ++n_acc;
                        } else {
                            bonus = repl;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        bonus = sampler.sample_from_topk(tk_vals.data() + (size_t)k_want * 64,
                                                         tk_idxs.data() + (size_t)k_want * 64, 64, sp);
                    }
                } else {
                    engine.read_all_logits(logits_host.data(), M_ver);
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        const float* row = logits_host.data() + (size_t)d * vocab_size;
                        int repl = 0;
                        bool ok = sample_draft
                            ? sampler.verify_draft_token_dist(row, vocab_size, draft_toks[d],
                                                              q_ids[d].data(), q_probs[d].data(),
                                                              (int)q_ids[d].size(), sp, repl)
                            : sampler.verify_draft_token(row, vocab_size, draft_toks[d], sp, repl);
                        if (ok) {
                            ++n_acc;
                        } else {
                            bonus = repl;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        bonus = sampler.sample_one(logits_host.data() + (size_t)k_want * vocab_size, vocab_size, sp);
                    }
                }
                auto tv1 = std::chrono::steady_clock::now();
                verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

                const int n_commit = xe2::clamp_spec_accepted_tokens(
                    draft_toks.data(), n_acc, bonus, (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
                auto tc0 = std::chrono::steady_clock::now();
                engine.commit_gdn_state(pos, n_commit, /*defer=*/true);
                if (live) {
                    for (int cc = 0; cc < n_commit; ++cc) live->tokens.push_back(v_toks[cc]);
                }
                auto tc1 = std::chrono::steady_clock::now();
                commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

                decode_steps += 1;
                total_drafted += k_want;
                if (k_want > 0) spec_rounds += 1;
                total_accepted += n_acc;
                for (int d = 0; d < k_want && d < 8; ++d) {
                    if (d <= n_acc) mtp_reached[d] += 1;
                    if (d < n_acc)  mtp_acc_d[d] += 1;
                }
                last_accepted_toks.clear();
                last_accepted_pos.clear();
                for (int d = 0; d < n_acc; ++d) {
                    last_accepted_toks.push_back(draft_toks[d]);
                    last_accepted_pos.push_back(pos + d);
                }
                last_accepted_toks.push_back(bonus);
                last_accepted_pos.push_back(pos + n_acc);

                for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
                    gen.push_back(draft_toks[d]);
                    gpu_filter_plan.push_generated(draft_toks[d]);
                    emit_token_if_cb(io, draft_toks[d], hit_eos, is_eos(draft_toks[d]), stop_on_eos);
                    if (hit_eos) break;
                }
                if (!hit_eos && (int)gen.size() < max_tokens) {
                    gen.push_back(bonus);
                    gpu_filter_plan.push_generated(bonus);
                    emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
                }
                pos += 1 + n_acc;
                cur_tok = bonus;
                continue;
            } else if (live) {
                live->has_mtp = false;
            }
        }
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        k_limit = std::min(k_limit, engine.max_decode_batch_ - 1);
        xe2::DraftTree tree;
        if (k_limit > 0 && drafter && !io.budget_blocks_drafts()) tree = drafter->propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true);
            int n_acc = 0;
            int bonus = 0;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1 + k);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    tree.tokens.data() + 1, k, sp, *io.structured, eos_ids);
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[xe2::kQ3MaxVerifyRows * 64];
                int   tk_i[xe2::kQ3MaxVerifyRows * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            const int n_commit = xe2::clamp_spec_accepted_tokens(
                tree.tokens.data() + 1, n_acc, bonus, (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            engine.commit_gdn_state(pos, n_commit);
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                gpu_filter_plan.push_generated(t);
                if (drafter) drafter->ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                gpu_filter_plan.push_generated(bonus);
                if (drafter) drafter->ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            if (live) {
                live->tokens.push_back(cur_tok);
                for (int i = 0; i < n_acc; ++i) live->tokens.push_back(tree.tokens[1 + i]);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            const bool gpu_filtered = !gpu_tk && gpu_filter_dev &&
                                      gpu_filter_dev->available() && gpu_filter_plan.fits() &&
                                      xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk && !gpu_filtered) ? logits_host.data() : nullptr, false);
            if (live) live->tokens.push_back(cur_tok);
            next_tok = budgeted_token(io, [&] {
                if (gpu_tk) {
                    float tk_v[64];
                    int   tk_i[64];
                    engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                    int picked = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
                    gpu_filter_plan.push_generated(picked);
                    return picked;
                }
                if (gpu_filtered) {
                    int picked = next_tok, dummy_fb = 0;
                    if (xe2::try_sample_gpu_filtered_row(engine, gpu_filter_dev.get(), gpu_filter_plan,
                                                         vocab_size, sp, sampler, io.structured, eos_ids,
                                                         logits_host, dummy_fb, picked)) {
                        return picked;
                    }
                    if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
                    engine.read_all_logits(logits_host.data(), 1);
                }
                if (do_sample) {
                    int picked = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    gpu_filter_plan.push_generated(picked);
                    return picked;
                }
                return next_tok;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            if (drafter) drafter->ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    if (use_mtp) engine.drain_deferred();
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            if (use_mtp) {
                std::printf(" [mtp-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit=%.2fms | by_d:",
                            mtp_k, total_drafted, total_accepted,
                            100.0 * total_accepted / total_drafted,
                            (double)gen_after_first / std::max(1, decode_steps),
                            draft_ms / std::max(1, decode_steps),
                            verify_ms / std::max(1, decode_steps),
                            commit_ms / std::max(1, decode_steps));
                for (int d = 0; d < mtp_k && d < 8; ++d) {
                    std::printf(" d%d=%d/%d(%.0f%%)", d, mtp_acc_d[d], mtp_reached[d],
                                mtp_reached[d] > 0 ? 100.0 * mtp_acc_d[d] / mtp_reached[d] : 0.0);
                }
                std::printf("]");
            } else {
                std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                            total_drafted, total_accepted,
                            100.0 * total_accepted / total_drafted,
                            (double)gen_after_first / std::max(1, decode_steps));
            }
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}


static uint64_t graph_records(const xe2::Qwen3HybridEngine& e) {
    uint64_t n = e.l0_.records_;
    for (const auto* p : e.peers_) n += p->l0_.records_;
    return n;
}

static int run_qwen3_dflash2_session(xe2::Qwen3HybridEngine& engine,
                                     xe2::Qwen3DFlash2Drafter& dflash2,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int draft_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {},
                                     SimpleLivePrefixState* live = nullptr) {
    require_no_thinking_budget(io, "Qwen3.5 DFlash-2 verify");
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    if (live) {
        cached_tokens = live->match_strict(prompt, /*need_dflash=*/true, miss_pos, miss_reason);
        if (cached_tokens == 0) {
            engine.reset_state();
            dflash2.reset_state();
            live->clear();
            live->has_dflash = true;
        }
    } else {
        engine.reset_state();
        dflash2.reset_state();
    }
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    const xe2::SamplingParams draft_sp = xe2::structured_draft_sampling(sp, io.structured);
    const int top_k_df = dflash2.cfg_.selector_top_k;
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + draft_k) * vocab_size);
    }
    std::vector<float> tk_val((size_t)xe2::kQ3MaxVerifyRows * 64);
    std::vector<int>   tk_idx((size_t)xe2::kQ3MaxVerifyRows * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    int ingest_start = std::max(0, n_prompt - dflash2.cfg_.sliding_window);
    const bool defer_df = dflash2.defer_ctx();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));

    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) {
            if (live) live->clear();
            return 0;
        }
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        std::vector<int> out_toks(chunk, 0);
        bool need_full_logits = is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? out_toks.data() : nullptr, is_last,
                             need_full_logits ? logits_host.data() : nullptr,
                             false);
        if (cached_tokens > 0 || pos + chunk > ingest_start) {
            dflash2.ingest_context(pos, chunk, is_last && defer_df);
        }
        if (live) live->tokens.insert(live->tokens.end(), prompt.begin() + pos, prompt.begin() + pos + chunk);
        if (is_last) {
            if (!do_sample) {
                first_tok = out_toks[chunk - 1];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                first_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
            } else {
                first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            }
        }
        pos += chunk;
    }
    dflash2.observe_tokens(prompt.data(), n_prompt);
    dflash2.observe_tokens(&first_tok, 1);
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    // Indexed by draft depth and by k: a block_size 9..16 drafter drafts up to 15 per round.
    int reached[xe2::kQ3MaxVerifyRows] = {0}, acc_d[xe2::kQ3MaxVerifyRows] = {0}, k_hist[xe2::kQ3MaxVerifyRows] = {0};
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    const int k_max = std::min({draft_k, dflash2.max_draft(), engine.max_decode_batch_ - 1});
    const bool adaptive = dflash2.adaptive_k();
    const bool async_cmt = dflash2.async_commit();
    xe2::Qwen4AdaptiveK policy;
    xe2::Qwen4VerifyCost& cost = *dflash2.verify_cost();

    int draft_toks[xe2::kQ3MaxVerifyRows];
    int verify_toks[xe2::kQ3MaxVerifyRows];
    int verify_pos[xe2::kQ3MaxVerifyRows];
    int next_toks[xe2::kQ3MaxVerifyRows];
    float conf[xe2::kQ3MaxVerifyRows];
    std::vector<int>   q_ids((size_t)xe2::kQ3MaxVerifyRows * top_k_df);
    std::vector<float> q_probs((size_t)xe2::kQ3MaxVerifyRows * top_k_df);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_cap = std::min(k_max, std::min(dflash2.max_draft(), remaining - 1));
        k_cap = std::min(k_cap, engine.max_decode_batch_ - 1);
        if (pos + 1 + k_cap >= engine.max_seq_) {
            k_cap = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k_cap <= 0) {
            dflash2.ingest_wait();
            engine.drain_deferred();
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) {
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                    next_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
                } else {
                    next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                }
            }
            dflash2.ingest_context(pos, 1, false);
            dflash2.observe_tokens(&next_tok, 1);
            decode_steps += 1;
            if (live) {
                live->tokens.push_back(cur_tok);
                live->has_dflash = true;
            }
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        const uint64_t rec0 = adaptive ? graph_records(engine) : 0;
        auto td0 = std::chrono::steady_clock::now();
        dflash2.propose(cur_tok, pos, k_cap, draft_sp, sampler, draft_toks,
                        do_sample ? q_ids.data() : nullptr,
                        do_sample ? q_probs.data() : nullptr,
                        adaptive ? conf : nullptr);
        auto td1 = std::chrono::steady_clock::now();
        const double ms_d = std::chrono::duration<double, std::milli>(td1 - td0).count();
        draft_ms += ms_d;

        const int k = adaptive ? policy.choose(conf, k_cap, cost) : k_cap;
        const int m_ver = 1 + k;

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, m_ver, next_toks, true,
                             (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, true);

        int n_acc = 0;
        int bonus = 0;
        if (io.structured) {
            engine.read_all_logits(logits_host.data(), m_ver);
            const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                draft_toks, k, sp, *io.structured, eos_ids);
            n_acc = verdict.accepted;
            bonus = verdict.bonus;
        } else if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            bool rejected = false;
            if (use_gpu_topk) {
                engine.read_topk_logits(m_ver, sp.top_k, tk_val.data(), tk_idx.data());
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(
                            tk_val.data() + i * sp.top_k, tk_idx.data() + i * sp.top_k, sp.top_k,
                            draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(
                        tk_val.data() + k * sp.top_k, tk_idx.data() + k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), m_ver);
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist(
                            row, vocab_size, draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        auto tv_done = std::chrono::steady_clock::now();
        const double ms_v = std::chrono::duration<double, std::milli>(tv_done - tv0).count();
        verify_ms += ms_v;

        const int raw_acc = n_acc;
        const int n_commit = xe2::clamp_spec_accepted_tokens(
            draft_toks, n_acc, bonus, (int)gen.size(), max_tokens, stop_on_eos, eos_ids);

        decode_steps += 1;
        total_drafted += k;
        if (k > 0) spec_rounds += 1;
        total_accepted += n_acc;
        k_hist[k] += 1;
        for (int d = 0; d < k && d < xe2::kQ3MaxVerifyRows; ++d) {
            if (d <= n_acc) reached[d] += 1;
            if (d < n_acc)  acc_d[d] += 1;
        }

        auto tc0 = std::chrono::steady_clock::now();
        dflash2.observe_tokens(&bonus, 1);
        engine.commit_gdn_state(pos, n_commit, async_cmt);
        dflash2.ingest_context(pos, n_commit, async_cmt);
        auto tc1 = std::chrono::steady_clock::now();
        const double ms_c = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        commit_ms += ms_c;

        if (adaptive) {
            policy.observe(k, raw_acc);
            if (graph_records(engine) == rec0) cost.observe(m_ver, ms_v, ms_d + ms_c);
        }

        if (live) {
            live->tokens.push_back(cur_tok);
            for (int i = 0; i < n_acc; ++i) live->tokens.push_back(draft_toks[i]);
        }

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += n_commit;
        cur_tok = bonus;
    }
    dflash2.ingest_wait();
    engine.drain_deferred();

    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (io.stats && live) {
        io.stats->prefix_result = (cached_tokens > 0) ? PrefixCacheResult::Live : PrefixCacheResult::Miss;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash2-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms commit=%.2fms | by_d:",
                        k_max, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < k_max && d < xe2::kQ3MaxVerifyRows; ++d) {
                std::printf(" d%d=%d/%d(%.0f%%)", d, acc_d[d], reached[d],
                            reached[d] > 0 ? 100.0 * acc_d[d] / reached[d] : 0.0);
            }
            std::printf("]");
        }
        std::printf("\n");
        if (adaptive && total_drafted > 0) {
            int k_steps = 0;
            for (int kk = 1; kk <= k_max; ++kk) k_steps += k_hist[kk];
            std::printf("[dflash-adaptive-k] avg_k=%.2f k_hist:", (double)total_drafted / std::max(1, k_steps));
            for (int kk = 1; kk <= k_max; ++kk) std::printf(" k%d=%d", kk, k_hist[kk]);
            std::printf(" | ema_acc:");
            for (int d = 0; d < k_max; ++d) std::printf(" d%d=%.2f", d, policy.ema_acc(d));
            std::printf(" | ver_ms:");
            for (int m = 2; m <= k_max + 1; ++m) std::printf(" m%d=%.2f(%d)", m, cost.ver_ms(m), cost.samples(m));
            std::printf(" fixed=%.2f\n", cost.fixed_ms());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_session(xe2::Inkling2Engine& engine,
                                const std::vector<int>& prompt,
                                int prefill_chunk,
                                int max_tokens,
                                int suffix_k,
                                bool stop_on_eos,
                                const std::set<int>& eos_ids,
                                const xe2::SamplingParams& sp,
                                const std::string& dump_logits_path,
                                const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, false);
        if (is_last) {
            first_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids) : out_tok;
            });
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    std::optional<xe2::SuffixDrafter> drafter;
    if (suffix_k > 0) {
        drafter.emplace(2, 5);
        drafter->ingest(prompt.data(), prompt.size());
        drafter->ingest(&first_tok, 1);
    }

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0 && drafter && !io.budget_blocks_drafts()) tree = drafter->propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true, false);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            xe2::clamp_spec_accepted_tokens(tree.tokens.data() + 1, n_acc, bonus,
                                            (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            decode_steps += 1;
            total_drafted += k;
            if (k > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                if (drafter) drafter->ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                if (drafter) drafter->ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            next_tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids) : next_tok;
            });
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            if (drafter) drafter->ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_dspark_session(xe2::Inkling2Engine& engine,
                                       xe2::Inkling2DSparkDrafter& dspark,
                                       const std::vector<int>& prompt,
                                       int prefill_chunk,
                                       int max_tokens,
                                       int dspark_k,
                                       bool stop_on_eos,
                                       const std::set<int>& eos_ids,
                                       const xe2::SamplingParams& sp,
                                       const std::string& dump_logits_path,
                                       const SessionIO& io = {}) {
    require_no_thinking_budget(io, "Inkling-2 DSpark verify");
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    const bool do_sample = sp.needs_cpu_selection();
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + dspark_k) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, true);
        dspark.ingest_taps(chunk, pos);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp) : out_tok;
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, ingest_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int draft_toks[8];
    int verify_toks[8];
    int verify_pos[8];
    int next_toks[8];

    auto t_dec0 = std::chrono::steady_clock::now();
    xe2::SpecAdaptiveBackoff spec_backoff;
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_cap = std::min(dspark_k, std::min(7, remaining - 1));
        if (pos + 1 + k_cap >= engine.max_seq_) {
            k_cap = std::max(0, engine.max_seq_ - pos - 2);
        }
        const bool bo_blocked = (k_cap > 0 && spec_backoff.blocked());
        const int k = bo_blocked ? 0 : spec_backoff.choose_k(k_cap);
        if (bo_blocked) spec_backoff.tick();

        if (k <= 0) {
            const bool need_taps = (remaining > 1 && pos + 1 < engine.max_seq_);
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, need_taps);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            decode_steps += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            if (need_taps && !hit_eos && (int)gen.size() < max_tokens) {
                auto ti0 = std::chrono::steady_clock::now();
                dspark.ingest_taps(1, pos);
                auto ti1 = std::chrono::steady_clock::now();
                ingest_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
            }
            pos += 1;
            continue;
        }

        std::vector<int>   q_ids[8];
        std::vector<float> q_probs[8];
        auto td0 = std::chrono::steady_clock::now();
        if (!do_sample) {
            dspark.propose(cur_tok, pos, k, draft_toks);
        } else {
            dspark.propose_sampled(cur_tok, pos, k, sp, sampler, draft_toks, q_ids, q_probs);
        }
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, 1 + k, next_toks, true, nullptr, true, true);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            engine.read_all_logits(logits_host.data(), 1 + k);
            bool rejected = false;
            for (int i = 0; i < k; ++i) {
                const float* row = logits_host.data() + (size_t)i * vocab_size;
                int repl = 0;
                if (sampler.verify_draft_token_dist(row, vocab_size, draft_toks[i],
                                                    q_ids[i].data(), q_probs[i].data(), (int)q_ids[i].size(),
                                                    sp, repl)) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        const int raw_acc = n_acc;
        xe2::clamp_spec_accepted_tokens(draft_toks, n_acc, bonus,
                                        (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
        spec_backoff.on_round(k, raw_acc);
        decode_steps += 1;
        total_drafted += k;
        if (k > 0) spec_rounds += 1;
        total_accepted += n_acc;

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }

        if (!hit_eos && (int)gen.size() < max_tokens) {
            auto ti0 = std::chrono::steady_clock::now();
            dspark.ingest_taps(1 + n_acc, pos);
            auto ti1 = std::chrono::steady_clock::now();
            ingest_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, 0, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dspark-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms ingest=%.2fms]",
                        dspark_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        ingest_ms / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}



// How often a waiting HTTP thread re-checks whether its client is still there (see submit()).
static constexpr std::chrono::milliseconds kAbortProbeInterval{250};

// =========================================================================

// Prepare image identity and rotary coordinates before cache lookup, then encode only the suffix.
class Qwen4PromptVision {
    xe2::Qwen4VisionEncoder* encoder_ = nullptr;
    const std::vector<RequestImage>* images_ = nullptr;
    std::vector<xe2::Qwen4ImageCache::Embeddings> embeds_;

public:
    xe2::Qwen4VisionContext context;
    std::vector<xe2::Qwen4ImageKey> keys;

    Qwen4PromptVision() = default;

    Qwen4PromptVision(xe2::Qwen4VisionEncoder* encoder, const std::vector<int32_t>& prompt,
                      const std::vector<RequestImage>& images) : encoder_(encoder), images_(&images) {
        if (images.empty()) return;
        if (!encoder_) {
            throw std::runtime_error("Multimodal request received but Qwen4 vision encoder is not loaded");
        }
        const int32_t img_tok = encoder_->cfg_.image_token_id;
        std::vector<std::pair<int, int>> grids;
        grids.reserve(images.size());
        for (const auto& image : images) {
            int gh = 0, gw = 0, count = 0;
            std::string err;
            if (!encoder_->probe_image_tokens(image.bytes.data(), image.bytes.size(), gh, gw, count, err)) {
                throw std::runtime_error("Vision probe failed: " + err);
            }
            grids.emplace_back(gh, gw);
            keys.push_back({xe2::sha256_bytes(image.bytes), 0, count, gh, gw});
        }
        xe2::Qwen4MRoPEPlan plan;
        std::string err;
        if (!xe2::vision::compute_mrope_positions(prompt, grids, plan, err,
                                                 img_tok, encoder_->cfg_.spatial_merge_size)) {
            throw std::runtime_error("M-RoPE alignment failed: " + err);
        }
        size_t image_index = 0;
        for (size_t pos = 0; pos < prompt.size();) {
            if (prompt[pos] != img_tok) {
                ++pos;
                continue;
            }
            auto& key = keys.at(image_index++);
            key.prompt_pos = static_cast<int>(pos);
            context.spans.push_back({key.prompt_pos, key.num_tokens, nullptr});
            pos += key.num_tokens;
        }
        context.pos_t = std::move(plan.pos_t);
        context.pos_h = std::move(plan.pos_h);
        context.pos_w = std::move(plan.pos_w);
        context.mrope_delta = plan.mrope_delta;
    }

    void encode_suffix(int cached_tokens) {
        embeds_.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto& key = keys[i];
            if (key.prompt_pos + key.num_tokens <= cached_tokens) continue;
            const auto& image = (*images_)[i];
            std::string err;
            auto& embeds = embeds_[i];
            embeds = encoder_->prompt_embeddings(
                key.digest, image.bytes.data(), image.bytes.size(),
                key.grid_h, key.grid_w, key.num_tokens, err);
            if (!embeds) {
                throw std::runtime_error("Vision encode failed for image " + std::to_string(i) + ": " + err);
            }
            context.spans[i].embeds_bf16 = embeds->data();
        }
    }
};

template <typename EngineT>
static void put_qwen4_midprompt_snapshot(xe2::Q4PrefixCache& cache, EngineT& engine, xe2::Tier2CheckpointPlan& plan,
                                         const std::vector<int>& prompt, int len, int chunk_cap, bool with_mtp,
                                         std::span<const xe2::Qwen4ImageKey> images) {
    const int take = plan.checkpoint_len(len, chunk_cap);
    if (take <= 0 || !xe2::q4_image_prefix_boundary(images, take, with_mtp) ||
        engine.prefix_snapshot_bytes(take, with_mtp) > cache.max_bytes())
        return;
    try {
        std::vector<int32_t> prefix(prompt.begin(), prompt.begin() + take);
        const auto prefix_images = xe2::q4_prefix_images(images, take);
        std::vector<xe2::Qwen4ImageKey> imgs(prefix_images.begin(), prefix_images.end());
        engine.enqueue_async_prefix_entry(cache, std::move(prefix), with_mtp, plan.split_len_for(take),
                                          std::move(imgs), prompt[take]);
    } catch (...) {}
}

static int run_verify_vision_ref(int device_idx, bool force_spirv,
                                 const std::string& kernel_dir,
                                 const std::string& vision_path,
                                 const std::string& model_dir,
                                 const std::string& png_path,
                                 const std::string& ref_path,
                                 xe2::VisionWeightResidency residency) {
    if (residency == xe2::VisionWeightResidency::Auto) residency = xe2::VisionWeightResidency::Device;
    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;
    xe2::Qwen4VisionEncoder enc(l0, kernel_dir, vision_path, model_dir, residency);

    std::ifstream ifs(png_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open test image: " + png_path);
    std::vector<uint8_t> img_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    std::ifstream rfs(ref_path, std::ios::binary);
    if (!rfs) throw std::runtime_error("Cannot open reference fixture: " + ref_path);
    int32_t hdr[5] = {};
    rfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int ref_gh = hdr[0], ref_gw = hdr[1], ref_np = hdr[2], ref_nm = hdr[3], ref_od = hdr[4];
    std::vector<float> ref_pv((size_t)ref_np * 1536u);
    std::vector<float> ref_pe((size_t)ref_np * 1152u);
    std::vector<float> ref_b0((size_t)ref_np * 1152u);
    std::vector<float> ref_mg((size_t)ref_nm * (size_t)ref_od);
    rfs.read(reinterpret_cast<char*>(ref_pv.data()), (std::streamsize)(ref_pv.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_pe.data()), (std::streamsize)(ref_pe.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_b0.data()), (std::streamsize)(ref_b0.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_mg.data()), (std::streamsize)(ref_mg.size() * sizeof(float)));

    int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0, gh = 0, gw = 0;
    std::vector<uint8_t> rgb, resized;
    std::string err;
    if (!xe2::vision::decode_image_rgb(img_bytes.data(), img_bytes.size(), src_w, src_h, rgb, err))
        throw std::runtime_error(err);
    if (!xe2::vision::smart_resize(src_h, src_w, enc.cfg_.patch_size * enc.cfg_.spatial_merge_size,
                                   enc.cfg_.min_pixels, enc.cfg_.max_pixels, dst_h, dst_w, err))
        throw std::runtime_error(err);
    xe2::vision::resize_rgb_bicubic(rgb.data(), src_w, src_h, dst_w, dst_h, resized);
    std::vector<uint16_t> patches_bf16;
    std::vector<float> patches_f32;
    xe2::vision::build_vision_patches_bf16(resized.data(), dst_h, dst_w, enc.cfg_, gh, gw, patches_bf16, &patches_f32);
    if (gh != ref_gh || gw != ref_gw) {
        throw std::runtime_error("Grid mismatch vs fixture");
    }

    auto calc_cos = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double x = a[i], y = b[i];
            dot += x * y; na += x * x; nb += y * y;
            double d = std::fabs(x - y);
            if (d > max_abs) max_abs = d;
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    double pv_max = 0.0;
    double pv_cos = calc_cos(patches_f32, ref_pv, pv_max);

    std::vector<uint16_t> out_bf16;
    std::vector<float> dbg_pe, dbg_b0;
    auto t0 = std::chrono::steady_clock::now();
    enc.encode_patches(patches_bf16.data(), gh, gw, out_bf16, &dbg_pe, &dbg_b0);
    auto t1 = std::chrono::steady_clock::now();
    auto t2 = std::chrono::steady_clock::now();
    enc.encode_patches(patches_bf16.data(), gh, gw, out_bf16);
    auto t3 = std::chrono::steady_clock::now();
    double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double first_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> out_f32(out_bf16.size());
    for (size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = xe2::vision::bf16_to_f32_host(out_bf16[i]);

    double pe_max = 0.0, b0_max = 0.0, mg_max = 0.0;
    double pe_cos = calc_cos(dbg_pe, ref_pe, pe_max);
    double b0_cos = calc_cos(dbg_b0, ref_b0, b0_max);
    double mg_cos = calc_cos(out_f32, ref_mg, mg_max);

    std::printf("[V1 vision-verify] grid=%dx%d (%d patches -> %d tokens) first=%.2f ms warm=%.2f ms\n",
                gh, gw, ref_np, ref_nm, first_ms, warm_ms);
    std::printf("  patchify : cos=%.8f max_abs=%.6f\n", pv_cos, pv_max);
    std::printf("  pos_embed: cos=%.8f max_abs=%.6f\n", pe_cos, pe_max);
    std::printf("  block0   : cos=%.8f max_abs=%.6f\n", b0_cos, b0_max);
    std::printf("  merged   : cos=%.8f max_abs=%.6f (gate >= 0.9999)\n", mg_cos, mg_max);
    return (mg_cos >= 0.9999) ? 0 : 1;
}

// Startup line for a loaded vision encoder. Under vram it is the historical report of the resident weight VRAM;
// under ram the weights sit in host RAM and the auto-sizers reserved room for one encode's transient instead.
static void print_vision_enabled(const xe2::Qwen4VisionEncoder& enc, double weights_vram_mib, uint64_t reserve_bytes) {
    if (enc.residency() == xe2::VisionWeightResidency::HostRam) {
        std::printf("[vision] enabled (residency=ram: %.1f MiB of weights in host RAM, %.1f MiB of weight VRAM, %.1f MiB reserved for one encode)\n",
                    (double)enc.host_weight_bytes() / 1048576.0, weights_vram_mib, (double)reserve_bytes / 1048576.0);
        return;
    }
    std::printf("[vision] enabled (%.1f MiB weights + ~0.15 GiB scratch = ~1.0 GiB VRAM)\n", weights_vram_mib);
}

// Continuous Batching Scheduler for Qwen4-35B-A3B (--max-concurrent C)
// Single GPU thread owns EngineT (Qwen4Engine or Qwen4TPGroup); HTTP threads
// enqueue requests and stream SSE tokens concurrently with zero cross-slot bleed!
// =========================================================================
template <typename EngineT>
class Qwen4BatchScheduler {
public:
    // Engines that can run batched DFlash-2 rounds (Qwen4TPGroup: opt-in, XE_EXPERIMENTAL_TP2_SWARM=1).
    static constexpr bool kBatchedDflash =
        std::is_same_v<EngineT, xe2::Qwen4Engine> || std::is_same_v<EngineT, xe2::Qwen4TPGroup>;

    struct Job {
        GenerateRequest req;
        Qwen4PromptVision vision;
        TokenCallback on_token;
        std::promise<GenerateStats> done;
        int slot_id = -1;
        int prefill_pos = 0;
        int cached_tokens = 0;
        PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
        int cache_miss_pos = -1;
        std::string cache_miss_reason;
        int cur_pos = 0;
        int cur_tok = 0;
        int completion_tokens = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        int spec_batched_steps = 0;
        int spec_rounds = 0;
        xe2::Qwen4DFlash2Drafter* dflash = nullptr;
        xe2::Qwen4AdaptiveK dflash_policy;
        bool prefilling = true;
        bool finished = false;
        bool mtp_ready = false;
        bool mtp_primed = false;
        std::vector<int> mtp_last_toks;
        std::vector<int> mtp_last_pos;
        std::string finish_reason = "stop";
        std::chrono::steady_clock::time_point t_enqueued;
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_dec0;
        // Queue observability only (src/queue_wait_stats.hpp); never read by admission.
        uint64_t seq = 0;
        uint64_t enq_epoch = 0; // Qwen4BatchScheduler::stop_epoch_ when the job was queued
        xe2::QueueWaitReason wait_reason = xe2::QueueWaitReason::NotBlocked;
        // The lookup result was applied to the slot, so prefix_result and cached_tokens mean something
        // (find_best may have run before this).
        bool lookup_done = false;
        std::shared_ptr<xe2::Q4PrefixUpload> upload; // set while a worker writes the cached prefix into the slot
        xe2::LogOnce log_once; // one --log-requests line per request, whatever terminal paths it crosses
        double prefill_ms = 0.0;
        xe2::RepetitionGuard rep_guard; // built from req.sampling.repetition_guard_window
        std::string guard_stop;         // "repetition" / "timeout" once an engine-side guard stopped the stream
        xe2::Sampler sampler;
        // P1-9: Decoupled per-job token queue so slow HTTP SSE sockets NEVER block the GPU worker thread!
        std::mutex q_mu;
        std::condition_variable q_cv;
        struct ReportedToken {
            int id = -1;
            std::optional<xe2::TokenLogprobInfo> logprobs;
        };
        std::deque<ReportedToken> tok_queue;
        bool stream_closed = false;
        bool streamed_token = false;
        std::atomic<bool> cancelled{false};
        std::exception_ptr err;
        GenerateStats final_stats;
        bool has_stats = false;
        // Sampling needs the whole vocabulary: the GPU top-64 path is exact only for 0 < top_k <= 64.
        bool full_vocab = false;
        xe2::ThinkingBudget thinking_budget;
        xe2::SpecAdaptiveBackoff mtp_backoff;
        // Chunk split + mid-prompt checkpoints of this job's prefill (Tier-2 prefix cache).
        xe2::Tier2CheckpointPlan tier2;
        xe2::Q4DFlashIngestTracker df_ingest;
        int kv_reserved = 0;
        std::shared_ptr<xe2::Q4PrefixEntry> parked_state;

        void record_generated_token() {
            ++completion_tokens;
            if (req.on_generated_token) req.on_generated_token();
        }

        bool enqueue_token(int tid) {
            if (cancelled.load(std::memory_order_relaxed)) return false;
            std::lock_guard<std::mutex> lk(q_mu);
            if (cancelled.load(std::memory_order_relaxed)) return false;
            if (!guard_stop.empty()) return false;
            // RFC #167 loop guards. Both only cut degenerate streams and free the slot:
            // - a n-gram block (2..8 tokens) repeated 8 times in a row -> "repetition"
            // - the wall-clock budget from admission to the last token -> "timeout"
            if (req.sampling.repetition_guard && rep_guard.observe(tid)) {
                guard_stop = "repetition";
                return false;
            }
            if (req.sampling.max_generation_seconds > 0.0f) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (s > (double)req.sampling.max_generation_seconds) {
                    guard_stop = "timeout";
                    return false;
                }
            }
            auto& item = tok_queue.emplace_back();
            streamed_token = true;
            item.id = tid;
            if (const auto* report = sampler.logprobs(req.sampling)) item.logprobs = *report;
            q_cv.notify_one();
            return true;
        }
        void finish_with_stats(const GenerateStats& st) {
            std::lock_guard<std::mutex> lk(q_mu);
            final_stats = st;
            has_stats = true;
            stream_closed = true;
            q_cv.notify_one();
        }
        void finish_with_error(std::exception_ptr ep) {
            std::lock_guard<std::mutex> lk(q_mu);
            err = ep;
            stream_closed = true;
            q_cv.notify_one();
        }

        Job(const GenerateRequest& r, TokenCallback cb)
            : req(r), on_token(std::move(cb)),
              rep_guard(r.sampling.repetition_guard_window), sampler(r.sampling, r.prompt_ids) {
            // top_k 0 (disabled) or > 64 must not be silently truncated to the top 64 candidates.
            full_vocab = (r.structured != nullptr) || (r.sampling.needs_cpu_selection() && !r.sampling.uses_gpu_topk());
            thinking_budget = r.thinking_budget;
        }
    };

    EngineT& engine_;
    int max_slots_;
    int prefill_chunk_;
    int prefill_layer_slice_ = 0;
    int mtp_k_;
    int mtp_batch_k_;
    bool adaptive_mtp_k_ = false;
    xe2::Qwen4InterleavePolicy interleave_;
    xe2::PrefillSliceState active_slice_;
    std::shared_ptr<Job> sliced_job_;
    int sliced_eff_chunk_ = 0;
    bool sliced_is_last_ = false;
    std::set<int> eos_ids_;
    xe2::Q4PrefixCache* prefix_cache_ = nullptr;
    xe2::Qwen4VisionEncoder* vision_encoder_ = nullptr;
    std::function<xe2::Qwen4VisionEncoder*()> lazy_vision_;
    std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafters_;
    int dflash_k_;
    xe2::SwarmRoundState swarm_state_;
    std::vector<xe2::Q4LiveSlotState> slot_live_;
    uint64_t slot_tick_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::vector<std::shared_ptr<Job>> parked_;
    const xe2::KvAdmitMode kv_mode_ = xe2::kv_admit_mode(std::getenv("XE_KV_ADMIT_STRICT"));
    std::atomic<uint64_t> kv_pool_exhausted_{0};
    std::shared_ptr<xe2::QueueWaitStats> queue_stats_ = std::make_shared<xe2::QueueWaitStats>();
    std::atomic<uint64_t> job_seq_{0};
    // Admission stops (an admission pass ending with requests still queued), counted under mu_. A job queued before the
    // latest stop was held back by it, so its wait reason is that stop's reason; no per-job pass is needed.
    uint64_t stop_epoch_ = 0;
    xe2::QueueWaitReason last_stop_reason_ = xe2::QueueWaitReason::NotBlocked;
    // Called with mu_ held.
    xe2::QueueWaitReason held_reason(const Job& j) const {
        return stop_epoch_ > j.enq_epoch ? last_stop_reason_ : xe2::QueueWaitReason::NotBlocked;
    }
    std::atomic<bool> log_requests_{false};

    // rows x vocab logits of the current speculative round. Grows only: a fresh vector per round would zero-fill
    // 8..30 MiB before the readback overwrites it.
    std::vector<float> round_logits_;

    float* read_round_logits(int rows) {
        const size_t n = (size_t)rows * (size_t)engine_.cfg_.vocab_size;
        if (round_logits_.size() < n) round_logits_.resize(n);
        engine_.read_all_logits(round_logits_.data(), rows);
        return round_logits_.data();
    }

    std::atomic<bool> stop_{false};
    std::thread worker_;

    Qwen4BatchScheduler(EngineT& engine, int max_slots, int prefill_chunk, int mtp_k,
                        const std::set<int>& eos_ids, xe2::Q4PrefixCache* prefix_cache = nullptr,
                        xe2::Qwen4VisionEncoder* vision_encoder = nullptr, int decode_steps_per_prefill = 1,
                        std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafters = {}, int dflash_k = 0,
                        int prefill_layer_slice = 0,
                        std::shared_ptr<xe2::QueueWaitStats> stats = {},
                        std::function<xe2::Qwen4VisionEncoder*()> lazy_vision = {})
        : engine_(engine), max_slots_(std::min(max_slots, 32)),
          prefill_chunk_(prefill_chunk), prefill_layer_slice_(prefill_layer_slice), mtp_k_(mtp_k),
          mtp_batch_k_(xe2::q4_mtp_batch_k(std::getenv("XE_MTP_BATCH_K"), mtp_k)),
          interleave_{std::max(1, decode_steps_per_prefill)}, eos_ids_(eos_ids),
          prefix_cache_(prefix_cache), vision_encoder_(vision_encoder), lazy_vision_(std::move(lazy_vision)),
          drafters_(drafters), dflash_k_(dflash_k), slot_live_((size_t)std::min(max_slots, 32)) {
        if (prefill_layer_slice_ < 0 || prefill_layer_slice_ > xe2::kQ4MaxLayerSlice) {
            throw std::runtime_error("Fail-closed: --prefill-layer-slice must be in 0.." +
                                     std::to_string(xe2::kQ4MaxLayerSlice));
        }
        if (prefill_layer_slice_ > 0 && prefill_layer_slice_ > engine_.cfg_.num_layers) {
            throw std::runtime_error("Fail-closed: --prefill-layer-slice (" + std::to_string(prefill_layer_slice_) +
                                     ") exceeds model num_layers (" + std::to_string(engine_.cfg_.num_layers) + ")");
        }
        if (drafters_[0] && (max_slots_ > xe2::kSwarmMaxSlots || engine_.max_decode_batch_ < max_slots_)) {
            throw std::runtime_error("Fail-closed: batched --dflash needs " + std::to_string(max_slots_) +
                                     " slot(s) <= " + std::to_string(xe2::kSwarmMaxSlots) + " and <= the decode batch (" +
                                     std::to_string(engine_.max_decode_batch_) + ")");
        }
        if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
            adaptive_mtp_k_ = mtp_batch_k_ == 3 && xe2::env_flag_on("XE_MTP_ADAPTIVE_K");
        }
        if (stats) queue_stats_ = std::move(stats);
        engine_.init_slot_pool(max_slots_);
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~Qwen4BatchScheduler() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    uint64_t kv_pool_exhausted() const { return kv_pool_exhausted_.load(std::memory_order_relaxed); }
    std::shared_ptr<const xe2::QueueWaitStats> queue_wait_stats() const { return queue_stats_; }
    // --log-requests: one stderr line per request leaving the scheduler (see xe2::format_request_log).
    void set_request_log(bool on) { log_requests_.store(on, std::memory_order_relaxed); }

    GenerateStats submit(const GenerateRequest& req, TokenCallback cb) {
        int kv_capacity = 0;
        if (engine_.kv_unified()) {
            kv_capacity = engine_.kv_pool_capacity_tokens();
            if (kv_capacity > 0 && req.prompt_ids.size() >= (size_t)kv_capacity) {
                const std::string msg = kv_pool_prompt_rejection_message(req, kv_capacity);
                std::fprintf(stderr, "[KV-POOL] admission rejected: prompt=%zu tokens, largest request the pool holds=%d tokens\n",
                             req.prompt_ids.size(), kv_capacity);
                throw std::runtime_error(msg);
            }
        }
        auto job = std::make_shared<Job>(req, std::move(cb));
        // Generation stops where the pool would run out for this request alone (finish_reason "length"),
        // so an admitted request never fails on a page it was promised. The HTTP layer clamps the same way.
        if (kv_capacity > 0) {
            const int room = kv_capacity - (int)req.prompt_ids.size();
            if (job->req.max_tokens > room) job->req.max_tokens = room;
        }
        job->t_enqueued = std::chrono::steady_clock::now();
        job->seq = job_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            job->enq_epoch = stop_epoch_;
            pending_.push_back(job);
            queue_stats_->set_pending(pending_.size());
        }
        cv_.notify_one();
        auto cancel_and_wait = [&]() -> GenerateStats {
            job->cancelled.store(true, std::memory_order_relaxed);
            // Wait for GPU thread to release slot cleanly before returning!
            std::unique_lock<std::mutex> lk(job->q_mu);
            job->q_cv.wait(lk, [&]() { return job->stream_closed; });
            if (job->err) std::rethrow_exception(job->err);
            return job->final_stats;
        };
        // Drain token queue on the HTTP thread so slow network writes never stall the GPU thread (P1-9)!
        while (true) {
            typename Job::ReportedToken token;
            bool got_tok = false;
            {
                std::unique_lock<std::mutex> lk(job->q_mu);
                // While the job is queued or prefilling no token ever arrives, so this periodic wake is
                // the only place a client that dropped before its first token can be noticed.
                bool ready = job->q_cv.wait_for(lk, kAbortProbeInterval,
                                                [&]() { return !job->tok_queue.empty() || job->stream_closed; });
                if (!ready && job->tok_queue.empty() && !job->stream_closed) {
                    std::function<bool()> probe = req.abort_probe;
                    lk.unlock();
                    bool gone = false;
                    try {
                        gone = probe && probe();
                    } catch (...) {
                        gone = true;
                    }
                    if (gone) return cancel_and_wait();
                    continue;
                }
                if (!job->tok_queue.empty()) {
                    token = std::move(job->tok_queue.front());
                    job->tok_queue.pop_front();
                    got_tok = true;
                } else if (job->stream_closed) {
                    if (job->err) std::rethrow_exception(job->err);
                    return job->final_stats;
                }
            }
            if (got_tok && job->on_token) {
                bool keep = false;
                try {
                    keep = job->on_token(token.id, token.logprobs ? &*token.logprobs : nullptr);
                } catch (...) {
                    job->cancelled.store(true, std::memory_order_relaxed);
                    throw;
                }
                if (!keep) return cancel_and_wait();
            }
        }
    }

private:
    int kv_pool_job_headroom_tokens(const Job& j, int max_seq) const {
        return xe2::kv_admit_target(kv_mode_, (int)j.req.prompt_ids.size(), j.req.max_tokens, max_seq,
                                    j.cur_pos, j.kv_reserved);
    }

    static std::string kv_pool_prompt_rejection_message(const GenerateRequest& req, int capacity) {
        return "Unified KV pool cannot admit this request: the prompt is " + std::to_string(req.prompt_ids.size()) +
               " tokens and the largest request the pool can hold is " + std::to_string(capacity) +
               " tokens (prompt + generation); reduce the prompt/context, use --kv-quant int8 or int4, "
               "reduce --max-concurrent, or increase --kv-pool-mb";
    }

    // Every job's currently reserved horizon claim on the pool (see src/kv_pool_admission.hpp).
    std::vector<xe2::KvSlotTarget> kv_active_targets(const std::vector<std::shared_ptr<Job>>& active) const {
        std::vector<xe2::KvSlotTarget> out;
        out.reserve(active.size());
        for (const auto& aj : active) out.push_back({aj->slot_id, aj->kv_reserved, false});
        return out;
    }

    static std::optional<xe2::Q4KvPoolExhausted> kv_pool_exhausted_of(std::exception_ptr ep) {
        try {
            if (ep) std::rethrow_exception(ep);
        } catch (const xe2::Q4KvPoolExhausted& e) {
            return e;
        } catch (...) {
        }
        return std::nullopt;
    }

    bool handle_kv_pool_exhaustion(std::vector<std::shared_ptr<Job>>& active, std::vector<int>& free_slots,
                                   std::exception_ptr ep) {
        const auto ex = kv_pool_exhausted_of(ep);
        if (!ex) return false;
        kv_pool_exhausted_.fetch_add(1, std::memory_order_relaxed);
        const int offending_slot = ex->slot_id;
        if (active.empty()) {
            std::fprintf(stderr, "[KV-POOL] exhaustion with no active request: %s\n", ex->what());
            return false;
        }

        // Fail the request that needed the pages and keep the rest. Failing any other one lets new arrivals
        // replace it, and the request that cannot grow then never advances and never gets an error.
        size_t remove_idx = 0;
        while (remove_idx < active.size() && active[remove_idx]->slot_id != offending_slot) ++remove_idx;
        if (remove_idx == active.size()) return false;
        auto victim = active[remove_idx];
        std::fprintf(stderr,
            "[KV-POOL] exhaustion slot=%d needed=%d tokens (+%llu chunks) free=%llu/%llu chunks active=%zu; failing slot=%d progress=%d+%d streamed=%s\n",
            offending_slot, ex->needed_tokens, (unsigned long long)ex->needed_chunks, (unsigned long long)ex->free_chunks,
            (unsigned long long)ex->max_chunks, active.size(),
            victim->slot_id, victim->prefill_pos, victim->completion_tokens, victim->streamed_token ? "yes" : "no");
        try {
            finish_job(victim, free_slots, ep);
        } catch (...) {
            return false;
        }
        active.erase(active.begin() + (ptrdiff_t)remove_idx);
        return true;
    }

    // --log-requests: one line for every request that leaves the scheduler, whatever the way out.
    // `finish` is "none" when no final stats exist. Observation only.
    // Formats the line (empty when the flag is off or the job already logged). Callers holding mu_ queue the result in
    // deferred_log and print it after unlocking, so no stderr write happens under the lock.
    std::string job_end_line(Job& j, const char* outcome, const char* finish) const {
        if (!log_requests_.load(std::memory_order_relaxed) || !j.log_once.take()) return {};
        const auto now = std::chrono::steady_clock::now();
        const bool admitted = j.t_start.time_since_epoch().count() != 0;
        xe2::RequestLogFields lf;
        lf.id = j.seq;
        lf.prompt_tokens = (int)j.req.prompt_ids.size();
        lf.cached_tokens = j.cached_tokens;
        lf.recomputed_tokens = std::max(0, j.prefill_pos - j.cached_tokens);
        // No lookup result was applied to a slot: cancelled or refused while queued, vision probe failed before the slot,
        // or setup failed before or while applying it.
        if (!j.lookup_done) lf.tier = "none";
        else switch (j.prefix_result) {
            case PrefixCacheResult::Disabled: lf.tier = "off"; break;
            case PrefixCacheResult::Live: lf.tier = "live"; break;
            case PrefixCacheResult::Snapshot: lf.tier = "snapshot"; break;
            case PrefixCacheResult::Miss: lf.tier = "miss"; break;
        }
        lf.miss_reason = j.cache_miss_reason;
        lf.max_tokens = j.req.max_tokens;
        lf.max_tokens_defaulted = j.req.max_tokens_defaulted;
        lf.queue_ms = std::chrono::duration<double, std::milli>((admitted ? j.t_start : now) - j.t_enqueued).count();
        lf.wait_reason = j.wait_reason;
        lf.outcome = outcome;
        lf.finish = finish;
        return xe2::format_request_log(lf);
    }
    void log_job_end(Job& j, const char* outcome, const char* finish) const {
        const std::string line = job_end_line(j, outcome, finish);
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    }

    void finish_job(std::shared_ptr<Job>& j, std::vector<int>& free_slots, std::exception_ptr error = {}) {
        if (sliced_job_ && sliced_job_->slot_id == j->slot_id) {
            active_slice_.abort();
            sliced_job_.reset();
            engine_.abort_prefill_layer_slice();
        }
        engine_.drain_deferred();
        engine_.flush_async_prefix_entry();
        if (error) {
            log_job_end(*j, "error", "none");
            slot_live_[(size_t)j->slot_id].invalidate();
            free_slots.push_back(j->slot_id);
            j->finish_with_error(error);
            return;
        }
        auto now = std::chrono::steady_clock::now();
        if (j->slot_id >= 0 && j->slot_id < (int)slot_live_.size()) {
            slot_live_[(size_t)j->slot_id].last_used_tick = ++slot_tick_;
            if (j->prefilling) {
                slot_live_[(size_t)j->slot_id].invalidate();
            } else if (j->mtp_ready && !j->mtp_last_toks.empty() && slot_live_[(size_t)j->slot_id].valid) {
                try {
                    engine_.select_slot(j->slot_id);
                    engine_.copy_slot_mtp_h(j->slot_id, (int)j->mtp_last_toks.size());
                    engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                        (int)j->mtp_last_toks.size(), true, nullptr, false, false);
                    auto& live = slot_live_[(size_t)j->slot_id];
                    live.mtp_next_token = j->mtp_last_pos.back() + 1 == (int)live.tokens.size()
                                              ? j->mtp_last_toks.back() : -1;
                } catch (...) {
                    slot_live_[(size_t)j->slot_id].has_mtp = false;
                }
            }
        }
        GenerateStats st;
        st.prompt_tokens = (int)j->req.prompt_ids.size();
        st.cached_tokens = j->cached_tokens;
        st.prefill_tokens = j->prefill_pos - j->cached_tokens;
        st.prefix_result = j->prefix_result;
        st.cache_miss_pos = j->cache_miss_pos;
        st.cache_miss_reason = j->cache_miss_reason;
        st.completion_tokens = j->completion_tokens;
        st.prefill_ms = j->prefilling
                        ? std::chrono::duration<double, std::milli>(now - j->t_start).count()
                        : j->prefill_ms;
        st.decode_ms = (j->completion_tokens > 1)
                       ? std::chrono::duration<double, std::milli>(now - j->t_dec0).count()
                       : 0.0;
        st.spec_drafted = j->spec_drafted;
        st.spec_accepted = j->spec_accepted;
        st.spec_batched_steps = j->spec_batched_steps;
        st.spec_rounds = j->spec_rounds;
        st.finish_reason = j->finish_reason;
        log_job_end(*j, j->cancelled.load(std::memory_order_relaxed) ? "cancelled" : "ok", j->finish_reason.c_str());
        free_slots.push_back(j->slot_id);
        j->finish_with_stats(st);
        xe2::host_profile_report("scheduler window");
    }

    void save_dflash_snapshot(Job& job, int len) {
        auto& df = *job.dflash;
        if (len <= 0 || !xe2::q4_image_prefix_boundary(job.vision.keys, len, false) ||
            engine_.prefix_snapshot_bytes(len, false) + df.kv_snapshot_bytes(len) > prefix_cache_->max_bytes()) return;
        try {
            auto entry = engine_.capture_prefix_prefix(job.req.prompt_ids, len, false);
            const auto images = xe2::q4_prefix_images(job.vision.keys, len);
            entry->images.assign(images.begin(), images.end());
            entry->split_len = job.tier2.split_len_for(len);
            entry->has_dflash = true;
            df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, len);
            prefix_cache_->put(std::move(entry));
        } catch (...) {
            // Snapshotting is opportunistic; the live request can still finish.
        }
    }

    bool run_dflash_round(std::vector<std::shared_ptr<Job>>& active, const std::vector<size_t>& indices,
                          std::vector<int>& free_slots) requires kBatchedDflash {
        const int slots = (int)indices.size();
        if (slots < 1 || slots > xe2::kSwarmMaxSlots) return false;
        const int drafting_slots = (int)std::count_if(indices.begin(), indices.end(),
                                                      [&](size_t i) { return active[i]->dflash != nullptr; });
        if (!drafting_slots) return false;

        const uint64_t rec0 = engine_.graph_records();
        const auto t_round0 = std::chrono::steady_clock::now();

        constexpr int max_rows = xe2::kMaxMultiSlotVerifyM;
        constexpr int max_draft_k = xe2::kSwarmMaxDraftK;
        constexpr int max_lanes = xe2::kSwarmMaxSlots;
        struct Draft {
            int row = 0;
            int k = 0;
            int k_prop = 0;
            int selector_k = 0;
            std::array<int, max_draft_k * 64> ids;
            std::array<float, max_draft_k * 64> probs;
        };
        std::array<Draft, max_lanes> drafts;
        std::array<int, max_rows> slot_ids{}, tokens{}, positions{}, next{};
        std::array<int, max_rows * 64> topk_ids{};
        std::array<float, max_rows * 64> topk_vals{};

        // Row budget: anchor per slot + k_i drafts, sum(1 + k_i) <= min(max_decode_batch_, 32).
        std::array<int8_t, max_lanes> k_want;
        k_want.fill(-1);
        for (int i = 0; i < slots; ++i) {
            const auto& j = *active[indices[i]];
            if (!j.dflash) continue;
            const int k = j.thinking_budget.must_force_close() ? 0
                        : std::min({engine_.cfg_.qsa_index().cap_verify_draft(j.cur_pos, dflash_k_),
                                    j.dflash->max_draft(), max_draft_k,
                                    j.req.max_tokens - j.completion_tokens - 1, engine_.max_seq_ - j.cur_pos - 2});
            k_want[i] = (int8_t)std::max(0, k);
        }
        xe2::SwarmCaps swarm_caps{};
        static const bool force_swarm_m32 = [] {
            const char* e = std::getenv("XE_DFLASH_SWARM_M32");
            return e != nullptr && std::string(e) == "1";
        }();
        if (engine_.is_exl3() && slots >= 2 && !force_swarm_m32) {
            // Keep EXL3 multi-slot speculative verify within one exact grouped M <= 16 pass (avoids 2x slice reads);
            // at C > 8 (budget 16 leaves < 1 draft/slot), fall back cleanly to pointer-table plain multi-slot.
            if (slots > 8) return false;
            swarm_caps.max_verify_rows = 16;
        }
        const auto plan = xe2::plan_swarm_round(swarm_caps, engine_.max_decode_batch_,
                                                (uint16_t)((1u << slots) - 1u), k_want, swarm_state_);
        if (plan.rows == 0) return false;
        int rows = 0;
        bool need_topk = false, need_full_vocab = false;

        // Phase 1: pack active drafting slots into <= 16-row batched propose chunks (XE_DFLASH_BATCH_PROPOSE=1)
        // so shared drafter weights + lm_head are read once per chunk instead of C times; fall back to serial
        // propose_submit when C == 1, ineligible, or XE_DFLASH_BATCH_PROPOSE=0.
        bool any_propose_ran = false;
        bool any_async_propose = false;
        std::array<int, max_lanes> prop_k{};
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            auto& draft = drafts[i];
            if (auto* df = j.dflash) {
                const int k = plan.k_plan[i];
                if (k > 0) {
                    draft.k_prop = k;
                    draft.selector_k = df->cfg().selector_top_k;
                    prop_k[i] = k;
                }
            }
        }
        const auto batch_chunks = xe2::q4_dflash_plan_batch_chunks(prop_k.data(), slots, xe2::kQ4DraftMaxRows);
        auto* batch_leader = drafters_[0];
        for (size_t ci = 0; ci < batch_chunks.size(); ++ci) {
            const auto& ch = batch_chunks[ci];
            std::array<xe2::Q4DFlash2BatchSlot, xe2::kQ4DraftMaxRows> bslots{};
            for (int s = 0; s < ch.n_slots; ++s) {
                const int idx = ch.src_idx[(size_t)s];
                auto& j = *active[indices[(size_t)idx]];
                bslots[(size_t)s] = xe2::Q4DFlash2BatchSlot{j.dflash, j.cur_tok, j.cur_pos, ch.k[(size_t)s], nullptr};
            }
            bool chunk_async = false;
            if (batch_leader != nullptr && batch_leader->can_batch_propose(bslots.data(), ch.n_slots)) {
                any_propose_ran = true;
                chunk_async = batch_leader->propose_batch_slots(bslots.data(), ch.n_slots);
            } else {
                for (int s = 0; s < ch.n_slots; ++s) {
                    any_propose_ran = true;
                    if (bslots[(size_t)s].drafter->propose_submit(bslots[(size_t)s].anchor_tok,
                                                                  bslots[(size_t)s].anchor_pos,
                                                                  bslots[(size_t)s].k)) {
                        chunk_async = true;
                    }
                }
            }
            if (chunk_async) any_async_propose = true;
            if (ci + 1 < batch_chunks.size() && any_async_propose) {
                // Multiple chunks (>16 rows, e.g. C=9..16 Swarm) reuse batch_leader's staging buffer.
                engine_.sync_replay_queue();
                any_async_propose = false;
            }
        }
        if (any_async_propose) {
            // Completing all submitted propose graphs also completes any deferred commit/ingest ahead of them.
            engine_.sync_replay_queue();
        } else if (!any_propose_ran) {
            // No propose ran on the replay queue: drain any deferred commit/ingest before target verify.
            engine_.drain_deferred();
        }

        // Phase 2: finish host selector sampling (parallel across slots when C >= 2) and pack the unified verify batch.
        const auto t_fin0 = std::chrono::steady_clock::now();
        static const bool par_finish_enabled = [] {
            const char* e = std::getenv("XE_DFLASH_PAR_FINISH");
            return !(e != nullptr && std::string(e) == "0");
        }();

        std::array<int, max_lanes> par_slots{};
        int n_par = 0;
        bool all_can_par = par_finish_enabled && slots >= 2;
        if (all_can_par) {
            for (int i = 0; i < slots; ++i) {
                if (drafts[i].k_prop <= 0) continue;
                auto* df = active[indices[i]]->dflash;
                if (!df->can_parallel_finish()) { all_can_par = false; break; }
                par_slots[(size_t)n_par++] = i;
            }
        }
        if (all_can_par && n_par >= 2) {
            std::array<std::array<int, max_draft_k>, max_lanes> draft_toks{};
            std::array<std::array<float, max_draft_k>, max_lanes> confs{};
            static xe2::ProposeFinishPool fin_pool;
            fin_pool.run(n_par, [&](int pi) {
                const int i = par_slots[(size_t)pi];
                auto& j = *active[indices[i]];
                auto& draft = drafts[i];
                auto* df = j.dflash;
                df->propose_finish(draft.k_prop, xe2::structured_draft_sampling(j.req.sampling, j.req.structured.get()),
                                   j.sampler, draft_toks[(size_t)i].data(),
                                   draft.ids.data(), draft.probs.data(),
                                   df->adaptive_k() ? confs[(size_t)i].data() : nullptr,
                                   /*record_finish=*/false);
            });
            for (int i = 0; i < slots; ++i) {
                auto& j = *active[indices[i]];
                auto& draft = drafts[i];
                draft.row = rows;
                tokens[rows] = j.cur_tok;
                if (draft.k_prop > 0) {
                    auto* df = j.dflash;
                    df->note_propose_finish(draft.k_prop, xe2::structured_draft_sampling(j.req.sampling, j.req.structured.get()));
                    draft.k = df->adaptive_k() ? j.dflash_policy.choose(confs[(size_t)i].data(), draft.k_prop, df->verify_cost())
                                               : draft.k_prop;
                    std::memcpy(tokens.data() + rows + 1, draft_toks[(size_t)i].data(), (size_t)draft.k * sizeof(int));
                }
                for (int d = 0; d <= draft.k; ++d) {
                    slot_ids[rows + d] = j.slot_id;
                    positions[rows + d] = j.cur_pos + d;
                }
                rows += 1 + draft.k;
                need_topk |= j.req.sampling.needs_cpu_selection() && !j.full_vocab;
                need_full_vocab |= j.full_vocab;
            }
        } else {
            for (int i = 0; i < slots; ++i) {
                auto& j = *active[indices[i]];
                auto& draft = drafts[i];
                draft.row = rows;
                tokens[rows] = j.cur_tok;
                if (draft.k_prop > 0) {
                    auto* df = j.dflash;
                    std::array<float, max_draft_k> confidence{};
                    df->propose_finish(draft.k_prop, xe2::structured_draft_sampling(j.req.sampling, j.req.structured.get()),
                                       j.sampler, tokens.data() + rows + 1,
                                       draft.ids.data(), draft.probs.data(), df->adaptive_k() ? confidence.data() : nullptr);
                    draft.k = df->adaptive_k() ? j.dflash_policy.choose(confidence.data(), draft.k_prop, df->verify_cost())
                                               : draft.k_prop;
                }
                for (int d = 0; d <= draft.k; ++d) {
                    slot_ids[rows + d] = j.slot_id;
                    positions[rows + d] = j.cur_pos + d;
                }
                rows += 1 + draft.k;
                need_topk |= j.req.sampling.needs_cpu_selection() && !j.full_vocab;
                need_full_vocab |= j.full_vocab;
            }
        }

        const auto t_ver0 = std::chrono::steady_clock::now();
        if (slots == 1) {
            engine_.select_slot(slot_ids[0]);
            engine_.forward_batch(tokens.data(), positions.data(), rows, next.data(), true, nullptr, true, need_topk);
        } else {
            engine_.forward_slots_batch(slot_ids.data(), tokens.data(), positions.data(), rows, next.data(), need_topk, true);
        }
        const auto t_ver1 = std::chrono::steady_clock::now();
        if (need_topk) engine_.read_topk_logits(rows, 64, topk_vals.data(), topk_ids.data());
        const int vocab = engine_.cfg_.vocab_size;
        float* logits = need_full_vocab ? read_round_logits(rows) : nullptr;

        int active_drafting = 0;
        for (int i = 0; i < slots; ++i) active_drafting += (drafts[i].k > 0) ? 1 : 0;
        const bool shared_verify = (slots >= 2 && active_drafting >= 2);
        std::array<bool, max_lanes> finished{};
        std::array<std::exception_ptr, max_lanes> errors{};
        std::array<xe2::Qwen4Engine::CommitSlot, max_lanes> pending_commits{};
        int n_pending_commits = 0;
        bool commit_defer = true;
        std::array<xe2::Q4DFlash2IngestSlot, max_lanes> pending_ingests{};
        int n_pending_ingests = 0;
        bool ingest_defer = true;
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            const auto& draft = drafts[i];
            const auto& sp = j.req.sampling;
            int accepted = 0;
            int bonus = 0;
            try {
                const xe2::HostScope accept_phase(xe2::HostPhase::Accept);
                if (j.req.structured) {
                    const auto verdict = xe2::verify_structured_draft_tokens(j.sampler, logits + (size_t)draft.row * vocab, vocab,
                        tokens.data() + draft.row + 1, draft.k, sp, *j.req.structured, eos_ids_, &j.thinking_budget);
                    accepted = verdict.accepted;
                    bonus = verdict.bonus;
                } else {
                    const int sample_rows = j.thinking_budget.sampleable_rows(tokens.data() + draft.row + 1, draft.k);
                    for (; accepted < draft.k && accepted < sample_rows; ++accepted) {
                        const int row = draft.row + accepted;
                        const int candidate = tokens[row + 1];
                        const size_t q = (size_t)accepted * draft.selector_k;
                        bool match = false;
                        if (!sp.needs_cpu_selection()) {
                            bonus = next[row];
                            match = bonus == candidate;
                        } else if (j.full_vocab) {
                            match = j.sampler.verify_draft_token_dist(logits + (size_t)row * vocab,
                                vocab, candidate, draft.ids.data() + q, draft.probs.data() + q, draft.selector_k, sp, bonus);
                        } else {
                            match = j.sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)row * 64,
                                topk_ids.data() + (size_t)row * 64, 64, candidate, draft.ids.data() + q,
                                draft.probs.data() + q, draft.selector_k, sp, bonus);
                        }
                        if (!match) break;
                    }
                    if (accepted == draft.k && accepted < sample_rows) {
                        const int row = draft.row + accepted;
                        if (!sp.needs_cpu_selection()) {
                            bonus = next[row];
                        } else if (j.full_vocab) {
                            bonus = j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp);
                        } else {
                            bonus = j.sampler.sample_from_topk(topk_vals.data() + (size_t)row * 64,
                                                              topk_ids.data() + (size_t)row * 64, 64, sp);
                        }
                    }
                }
            } catch (...) {
                finished[i] = true;
                errors[i] = std::current_exception();
                continue;
            }

            const int raw_accepted = accepted;
            {
                // XE_DFLASH_COMMIT_TO_STOP=0 restores the old behaviour (commit the whole accepted span).
                static const bool commit_to_stop = [] {
                    const char* e = std::getenv("XE_DFLASH_COMMIT_TO_STOP");
                    return !(e && std::string(e) == "0");
                }();
                if (commit_to_stop) {
                    xe2::clamp_spec_accepted_tokens(tokens.data() + draft.row + 1, accepted, bonus,
                                                    j.completion_tokens, j.req.max_tokens, j.req.stop_on_eos, eos_ids_);
                }
            }
            if (!j.req.structured) j.thinking_budget.apply_verify(tokens.data() + draft.row + 1, accepted, bonus);
            auto& live = slot_live_[j.slot_id];
            const int n_commit = 1 + accepted;
            const bool defer = j.dflash && j.dflash->async_commit();
            pending_commits[(size_t)n_pending_commits++] = xe2::Qwen4Engine::CommitSlot{
                j.slot_id, tokens.data() + draft.row, j.cur_pos, n_commit, draft.row};
            commit_defer = commit_defer && defer;
            if (j.dflash) {
                pending_ingests[(size_t)n_pending_ingests++] = xe2::Q4DFlash2IngestSlot{
                    j.dflash, j.cur_pos, n_commit, draft.row, j.slot_id};
                ingest_defer = ingest_defer && defer;
                j.dflash->commit_xedraft_history(j.cur_pos, tokens.data() + draft.row, n_commit);
                j.dflash_policy.observe(draft.k, raw_accepted);
            }
            if (live.valid) live.tokens.insert(live.tokens.end(), tokens.data() + draft.row,
                                               tokens.data() + draft.row + n_commit);
            j.cur_pos += n_commit;
            j.cur_tok = bonus;
            j.spec_drafted += draft.k;
            j.spec_accepted += accepted;
            j.spec_batched_steps += shared_verify;
            if (draft.k > 0) j.spec_rounds += 1;
            for (int d = 0; d <= accepted; ++d) {
                const int token = d < accepted ? tokens[draft.row + d + 1] : bonus;
                j.record_generated_token();
                const bool eos = j.req.stop_on_eos && eos_ids_.count(token) > 0;
                const bool keep = !eos && j.enqueue_token(token);
                const bool length = j.completion_tokens >= j.req.max_tokens ||
                                    (d == accepted && j.cur_pos >= engine_.max_seq_);
                if (eos || !keep || length) {
                    // A client may stop in the middle of a verified span. Never reuse its undelivered suffix.
                    // Committed (fed) tokens are the emitted ones before index n_commit - 1; reuse is safe when
                    // nothing past the final emitted token was fed.
                    if (n_commit > d + 1 || (!keep && !eos)) live.invalidate();
                    j.finish_reason = !j.guard_stop.empty() ? j.guard_stop : (!eos && length ? "length" : "stop");
                    finished[i] = true;
                    break;
                }
            }
        }
        if (n_pending_commits > 0) {
            if (n_pending_commits >= 2) {
                engine_.commit_verify_batch(pending_commits.data(), n_pending_commits, commit_defer);
            } else {
                const auto& cm = pending_commits[0];
                engine_.select_slot(cm.slot_id);
                engine_.commit_verify(cm.tok_ids, cm.pos0, cm.n_commit, commit_defer, cm.verify_row);
            }
        }
        if (n_pending_ingests > 0) {
            if (n_pending_ingests >= 2 && batch_leader != nullptr &&
                batch_leader->can_batch_ingest(pending_ingests.data(), n_pending_ingests)) {
                batch_leader->ingest_context_batch(pending_ingests.data(), n_pending_ingests, ingest_defer);
            } else {
                for (int k = 0; k < n_pending_ingests; ++k) {
                    const auto& ig = pending_ingests[(size_t)k];
                    engine_.select_slot(ig.target_slot);
                    ig.drafter->ingest_context(ig.pos0, ig.n, ig.r0, ingest_defer);
                }
            }
        }
        const auto t_round1 = std::chrono::steady_clock::now();
        static const bool dflash_prof = [] {
            const char* e = std::getenv("XE_DFLASH_PROF");
            return e != nullptr && std::string(e) == "1";
        }();
        if (dflash_prof) {
            const double pre_ms = std::chrono::duration<double, std::milli>(t_ver0 - t_round0).count();
            const double fin_ms = std::chrono::duration<double, std::milli>(t_ver0 - t_fin0).count();
            const double ver_ms = std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
            const double post_ms = std::chrono::duration<double, std::milli>(t_round1 - t_ver1).count();
            std::fprintf(stderr,
                         "[dflash-prof] C=%d M=%d rec=%llu pre_ms=%.2f fin_ms=%.2f ver_ms=%.2f post_ms=%.2f tot_ms=%.2f\n",
                         slots, rows, (unsigned long long)(engine_.graph_records() - rec0),
                         pre_ms, fin_ms, ver_ms, post_ms, pre_ms + ver_ms + post_ms);
        }
        if (slots == 1 && drafts[0].k > 0 && active[indices[0]]->dflash && !finished[0]) {
            const double verify_ms = std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
            const double fixed_ms = std::chrono::duration<double, std::milli>((t_ver0 - t_round0) + (t_round1 - t_ver1)).count();
            // A step that recorded a command list is not a timing sample.
            if (engine_.graph_records() == rec0) active[indices[0]]->dflash->verify_cost().observe(rows, verify_ms, fixed_ms);
        }
        // Deferred commits/ingests stay pipelined on the replay queue into the next round's propose_submit();
        // finish_job / admission / prefill / non-DFlash fallback drain explicitly when leaving DFlash rounds.
        for (int i = slots - 1; i >= 0; --i) {
            if (!finished[i]) continue;
            finish_job(active[indices[i]], free_slots, errors[i]);
            active.erase(active.begin() + indices[i]);
        }
        return true;
    }

    // Batched multi-slot native MTP (C = 1..8, TP=1 & TP=2): drafts K per MTP-ready slot within the
    // kQ4ExactVerifyRows = 16 exact verify rows (e.g. C=3 K=3 -> 12 rows, C=4 K=3 -> 16, C=8 K=3 -> K=1, 16),
    // verifies all slots in ONE forward_slots_batch(..., verify=true) call, and commits accepted spans.
    bool run_mtp_round(std::vector<std::shared_ptr<Job>>& active, const std::vector<size_t>& indices,
                       std::vector<int>& free_slots) {
        if constexpr (std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
            (void)active; (void)indices; (void)free_slots;
            return false;
        } else {
        if (mtp_k_ <= 0 || !engine_.cfg_.has_mtp) return false;
        const int slots = (int)indices.size();
        const int max_mtp_slots = xe2::q4_max_mtp_slots(engine_.max_decode_batch_);
        if (slots < 1 || slots > max_mtp_slots) return false;
        int mtp_slots = 0, primed_slots = 0;
        for (size_t idx : indices) {
            if (active[idx]->mtp_ready) {
                ++mtp_slots;
                if (active[idx]->mtp_primed) ++primed_slots;
            }
        }
        if (mtp_slots == 0) return false;

        constexpr int max_rows = 32;
        constexpr int max_draft_k = 7;
        struct Draft {
            int row = 0;
            int k = 0;
            bool sample_draft = false;
            std::array<std::vector<int>, max_draft_k> q_ids;
            std::array<std::vector<float>, max_draft_k> q_probs;
        };
        std::vector<Draft> drafts((size_t)slots);
        std::array<int, max_rows> slot_ids{}, tokens{}, positions{}, next{};
        std::array<int, max_rows * 64> topk_ids{};
        std::array<float, max_rows * 64> topk_vals{};
        const int vocab = engine_.cfg_.vocab_size;
        std::vector<float> draft_full_logits;
        const int cap = std::min(slots > 1 ? mtp_batch_k_ : mtp_k_,
                                 xe2::q4_spec_draft_cap(engine_.max_decode_batch_, slots, primed_slots));
        const auto draft_limit = [&](const Job& j) {
            if (j.thinking_budget.must_force_close() || j.req.sampling.reports_logprobs()) return 0;
            const int remaining = j.req.max_tokens - j.completion_tokens;
            return std::min({cap, engine_.cfg_.qsa_index().cap_verify_draft(j.cur_pos, mtp_k_),
                             max_draft_k, remaining - 1, engine_.max_seq_ - j.cur_pos - 2});
        };
        int round_k = mtp_k_;
        if (adaptive_mtp_k_ && slots == 2 && primed_slots == 2) {
            // Inspect both original spans before either job advances.
            const int sparse = engine_.cfg_.qsa_index().first_sparse_pos();
            int dense_drafters = 0;
            for (size_t idx : indices) {
                const auto& j = *active[idx];
                if (xe2::q4_mtp_dense_draft(j.cur_pos, draft_limit(j), sparse)) ++dense_drafters;
            }
            round_k = xe2::q4_mtp_round_k(mtp_batch_k_, slots, dense_drafters, adaptive_mtp_k_);
        }
        int rows = 0;
        bool need_topk = false, need_full_vocab = false;
        int max_k = 0;
        bool any_full_vocab_sample = false;
        std::array<int, xe2::kQ4ExactVerifyRows> d0_n_rows{};
        std::array<uint8_t, xe2::kQ4ExactVerifyRows> d0_want_lmh{};

        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            auto& draft = drafts[(size_t)i];
            draft.row = rows;
            tokens[rows] = j.cur_tok;
            const bool do_sample = j.req.sampling.needs_cpu_selection();
            if (j.mtp_ready && j.mtp_primed) {
                const int k_cap = std::min(draft_limit(j), round_k);
                int k_want = k_cap;
                if (k_cap > 0) {
                    if (j.mtp_backoff.blocked()) {
                        j.mtp_backoff.tick();
                        k_want = 0;
                    } else {
                        k_want = j.mtp_backoff.choose_k(k_cap);
                    }
                }
                d0_n_rows[(size_t)i] = (int)j.mtp_last_toks.size();
                if (k_want > 0) {
                    draft.k = k_want;
                    draft.sample_draft = do_sample && !j.req.sampling.has_penalties() && !j.req.structured;
                    d0_want_lmh[(size_t)i] = 1u;
                    max_k = std::max(max_k, k_want);
                    if (draft.sample_draft && j.full_vocab) any_full_vocab_sample = true;
                }
            }
            for (int d = 0; d <= draft.k; ++d) {
                slot_ids[rows + d] = j.slot_id;
                positions[rows + d] = j.cur_pos + d;
            }
            rows += 1 + draft.k;
            need_topk |= (do_sample || j.req.structured != nullptr) && !j.full_vocab;
            need_full_vocab |= j.full_vocab;
        }

        const bool full_vocab_stride_mismatch = any_full_vocab_sample && (engine_.mtp_batch_host_stride() != vocab);
        const bool use_batch_mtp = xe2::q4_mtp_batch_eligible(
            primed_slots, engine_.kv_asym(), full_vocab_stride_mismatch, engine_.mtp_batch_draft_enabled());

        if (use_batch_mtp) {
            const int mtp_row_cap = std::min(engine_.max_decode_batch_, xe2::kQ4ExactVerifyRows);
            auto run_mtp_chunk = [&](const xe2::Q4MtpBatchChunk& ch, int depth, bool from_target_h) {
                std::array<xe2::Qwen4Engine::MtpSlotRequest, xe2::kQ4ExactVerifyRows> reqs{};
                std::array<int, xe2::kQ4ExactVerifyRows> step_tok{};
                std::array<int, xe2::kQ4ExactVerifyRows> step_pos{};
                std::array<int, xe2::kQ4ExactVerifyRows> out_toks{};
                bool chunk_need_topk = false, chunk_need_full = false;
                for (int s = 0; s < ch.n_slots; ++s) {
                    const int idx = ch.src_idx[(size_t)s];
                    auto& j = *active[indices[(size_t)idx]];
                    const auto& draft = drafts[(size_t)idx];
                    auto& rq = reqs[(size_t)s];
                    rq.slot_id = j.slot_id;
                    rq.state_lane = ch.state_lane[(size_t)s];
                    rq.compute_lm_head = (ch.want_lmh[(size_t)s] != 0);
                    if (from_target_h) {
                        rq.tok_ids = j.mtp_last_toks.data();
                        rq.positions = j.mtp_last_pos.data();
                        rq.n_rows = (int)j.mtp_last_toks.size();
                    } else {
                        step_tok[(size_t)s] = tokens[draft.row + depth];
                        step_pos[(size_t)s] = j.cur_pos + depth - 1;
                        rq.tok_ids = &step_tok[(size_t)s];
                        rq.positions = &step_pos[(size_t)s];
                        rq.n_rows = 1;
                    }
                    if (rq.compute_lm_head && draft.sample_draft) {
                        if (j.full_vocab) chunk_need_full = true;
                        else chunk_need_topk = true;
                    }
                }
                engine_.mtp_forward_slots(reqs.data(), ch.n_slots, from_target_h,
                                          ch.lmh_slots > 0 ? out_toks.data() : nullptr, chunk_need_topk);
                if (ch.lmh_slots <= 0) return;
                if (chunk_need_topk) engine_.read_topk_logits(ch.lmh_slots, 64, topk_vals.data(), topk_ids.data());
                int draft_vocab = vocab;
                if (chunk_need_full) {
                    const size_t need_floats = (size_t)ch.lmh_slots * (size_t)vocab;
                    if (draft_full_logits.size() < need_floats) draft_full_logits.resize(need_floats);
                    draft_vocab = engine_.read_mtp_logits(draft_full_logits.data(), ch.lmh_slots);
                    static const bool batch_stats = xe2::env_flag_on("XE_Q4_BATCH_STATS");
                    if (batch_stats)
                        std::fprintf(stderr, "[q4-batch] MTP draft readback rows=%d cols=%d\n", ch.lmh_slots, draft_vocab);
                }
                for (int s = 0; s < ch.n_slots; ++s) {
                    if (!ch.want_lmh[(size_t)s]) continue;
                    const int lmh_r = ch.lmh_row[(size_t)s];
                    const int idx = ch.src_idx[(size_t)s];
                    auto& j = *active[indices[(size_t)idx]];
                    auto& draft = drafts[(size_t)idx];
                    if (!draft.sample_draft) {
                        tokens[draft.row + 1 + depth] = out_toks[(size_t)lmh_r];
                    } else if (j.full_vocab) {
                        tokens[draft.row + 1 + depth] = j.sampler.sample_one(
                            draft_full_logits.data() + (size_t)lmh_r * (size_t)vocab, draft_vocab, j.req.sampling);
                    } else {
                        tokens[draft.row + 1 + depth] = j.sampler.sample_topk_with_probs(
                            topk_vals.data() + (size_t)lmh_r * 64, topk_ids.data() + (size_t)lmh_r * 64, 64,
                            j.req.sampling, draft.q_ids[(size_t)depth], draft.q_probs[(size_t)depth]);
                    }
                }
            };

            const auto d0_chunks = xe2::q4_mtp_plan_depth_chunks(d0_n_rows.data(), d0_want_lmh.data(), slots, mtp_row_cap);
            for (const auto& ch : d0_chunks) run_mtp_chunk(ch, 0, /*from_target_h=*/true);
            for (int d = 1; d < max_k; ++d) {
                std::array<int, xe2::kQ4ExactVerifyRows> dn_rows{};
                std::array<uint8_t, xe2::kQ4ExactVerifyRows> dn_want{};
                for (int i = 0; i < slots; ++i) {
                    if (drafts[(size_t)i].k > d) {
                        dn_rows[(size_t)i] = 1;
                        dn_want[(size_t)i] = 1u;
                    }
                }
                const auto dn_chunks = xe2::q4_mtp_plan_depth_chunks(dn_rows.data(), dn_want.data(), slots, mtp_row_cap);
                for (const auto& ch : dn_chunks) run_mtp_chunk(ch, d, /*from_target_h=*/false);
            }
        } else {
            for (int i = 0; i < slots; ++i) {
                auto& j = *active[indices[i]];
                auto& draft = drafts[(size_t)i];
                if (!j.mtp_ready || !j.mtp_primed) continue;
                engine_.select_slot(j.slot_id);
                engine_.copy_slot_mtp_h(j.slot_id, (int)j.mtp_last_toks.size());
                if (draft.k > 0) {
                    int d0_g = 0;
                    engine_.mtp_forward(j.mtp_last_toks.data(), j.mtp_last_pos.data(),
                                        (int)j.mtp_last_toks.size(), true, &d0_g, true, draft.sample_draft && !j.full_vocab);
                    if (!draft.sample_draft) {
                        tokens[draft.row + 1] = d0_g;
                    } else if (j.full_vocab) {
                        if ((int)draft_full_logits.size() < vocab) draft_full_logits.resize((size_t)vocab);
                        const int draft_vocab = engine_.read_mtp_logits(draft_full_logits.data());
                        tokens[draft.row + 1] = j.sampler.sample_one(draft_full_logits.data(), draft_vocab, j.req.sampling);
                    } else {
                        engine_.read_topk_logits(1, 64, topk_vals.data(), topk_ids.data());
                        tokens[draft.row + 1] = j.sampler.sample_topk_with_probs(topk_vals.data(), topk_ids.data(), 64,
                                                                                 j.req.sampling, draft.q_ids[0], draft.q_probs[0]);
                    }
                    for (int d = 1; d < draft.k; ++d) {
                        int dp = j.cur_pos + d - 1, dt = tokens[draft.row + d], dg = 0;
                        engine_.mtp_forward(&dt, &dp, 1, false, &dg, true, draft.sample_draft && !j.full_vocab);
                        if (!draft.sample_draft) {
                            tokens[draft.row + 1 + d] = dg;
                        } else if (j.full_vocab) {
                            const int draft_vocab = engine_.read_mtp_logits(draft_full_logits.data());
                            tokens[draft.row + 1 + d] = j.sampler.sample_one(draft_full_logits.data(), draft_vocab, j.req.sampling);
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_ids.data());
                            tokens[draft.row + 1 + d] = j.sampler.sample_topk_with_probs(topk_vals.data(), topk_ids.data(), 64,
                                                                                         j.req.sampling, draft.q_ids[d], draft.q_probs[d]);
                        }
                    }
                } else {
                    // Keep MTP KV state synchronized even on a k=0 step.
                    engine_.mtp_forward(j.mtp_last_toks.data(), j.mtp_last_pos.data(),
                                        (int)j.mtp_last_toks.size(), true, nullptr, false, false);
                }
            }
        }

        if (slots == 1) {
            engine_.select_slot(slot_ids[0]);
            engine_.forward_batch(tokens.data(), positions.data(), rows, next.data(), true, nullptr, true, need_topk);
        } else {
            engine_.forward_slots_batch(slot_ids.data(), tokens.data(), positions.data(), rows, next.data(), need_topk, true);
        }
        if (need_topk) engine_.read_topk_logits(rows, 64, topk_vals.data(), topk_ids.data());
        float* logits = need_full_vocab ? read_round_logits(rows) : nullptr;

        const bool shared_verify = (slots > 1);
        std::vector<bool> finished((size_t)slots, false);
        std::vector<std::exception_ptr> errors((size_t)slots);
        for (int i = 0; i < slots; ++i) {
            auto& j = *active[indices[i]];
            const auto& draft = drafts[(size_t)i];
            const auto& sp = j.req.sampling;
            const bool do_sample = sp.needs_cpu_selection();
            int accepted = 0;
            int bonus = 0;
            try {
                const xe2::HostScope accept_phase(xe2::HostPhase::Accept);
                if (j.req.structured) {
                    const auto verdict = xe2::verify_structured_draft_tokens(j.sampler, logits + (size_t)draft.row * vocab, vocab,
                        tokens.data() + draft.row + 1, draft.k, sp, *j.req.structured, eos_ids_, &j.thinking_budget);
                    accepted = verdict.accepted;
                    bonus = verdict.bonus;
                } else {
                    const int sample_rows = j.thinking_budget.sampleable_rows(tokens.data() + draft.row + 1, draft.k);
                    for (; accepted < draft.k && accepted < sample_rows; ++accepted) {
                        const int row = draft.row + accepted;
                        const int candidate = tokens[row + 1];
                        bool match = false;
                        if (!do_sample) {
                            bonus = next[row];
                            match = (bonus == candidate);
                        } else if (!draft.sample_draft) {
                            int target = j.full_vocab
                                ? j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp)
                                : j.sampler.sample_from_topk(topk_vals.data() + (size_t)row * 64,
                                                             topk_ids.data() + (size_t)row * 64, 64, sp);
                            bonus = target;
                            match = (target == candidate);
                        } else if (j.full_vocab) {
                            int target = j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp);
                            bonus = target;
                            match = (target == candidate);
                        } else {
                            match = j.sampler.verify_draft_token_dist_topk(
                                topk_vals.data() + (size_t)row * 64, topk_ids.data() + (size_t)row * 64, 64,
                                candidate, draft.q_ids[accepted].data(), draft.q_probs[accepted].data(),
                                (int)draft.q_ids[accepted].size(), sp, bonus);
                        }
                        if (!match) break;
                    }
                    if (accepted == draft.k && accepted < sample_rows) {
                        const int row = draft.row + accepted;
                        if (!do_sample) {
                            bonus = next[row];
                        } else if (j.full_vocab) {
                            bonus = j.sampler.sample_one(logits + (size_t)row * vocab, vocab, sp);
                        } else {
                            bonus = j.sampler.sample_from_topk(topk_vals.data() + (size_t)row * 64,
                                                              topk_ids.data() + (size_t)row * 64, 64, sp);
                        }
                    }
                }
            } catch (...) {
                finished[i] = true;
                errors[i] = std::current_exception();
                continue;
            }

            const int raw_acc = accepted;
            xe2::clamp_spec_accepted_tokens(tokens.data() + draft.row + 1, accepted, bonus,
                                            j.completion_tokens, j.req.max_tokens, j.req.stop_on_eos, eos_ids_);
            if (!j.req.structured) j.thinking_budget.apply_verify(tokens.data() + draft.row + 1, accepted, bonus);
            if (draft.k > 0) j.mtp_backoff.on_round(draft.k, raw_acc);
            auto& live = slot_live_[j.slot_id];
            const int n_commit = xe2::q4_spec_commit_count(
                tokens.data() + draft.row + 1, accepted, j.completion_tokens, j.req.max_tokens,
                [&](int t) { return j.req.stop_on_eos && eos_ids_.count(t) > 0; });
            engine_.select_slot(j.slot_id);
            // Queue every slot's commit and wait once, at the drain before the next GPU step (or in finish_job).
            engine_.commit_verify(tokens.data() + draft.row, j.cur_pos, n_commit, /*defer=*/true, draft.row);
            if (live.valid) live.tokens.insert(live.tokens.end(), tokens.data() + draft.row,
                                               tokens.data() + draft.row + n_commit);
            xe2::q4_mtp_fill_accepted_tail(tokens.data() + draft.row + 1, accepted, bonus,
                                           j.cur_pos, n_commit, j.mtp_last_toks, j.mtp_last_pos);
            if (j.mtp_ready) j.mtp_primed = true;

            j.cur_pos += n_commit;
            j.cur_tok = bonus;
            j.spec_drafted += draft.k;
            j.spec_accepted += accepted;
            j.spec_batched_steps += shared_verify ? 1 : 0;
            if (draft.k > 0) j.spec_rounds += 1;
            for (int d = 0; d <= accepted; ++d) {
                const int token = d < accepted ? tokens[draft.row + d + 1] : bonus;
                j.record_generated_token();
                const bool eos = j.req.stop_on_eos && eos_ids_.count(token) > 0;
                const bool keep = !eos && j.enqueue_token(token);
                const bool length = j.completion_tokens >= j.req.max_tokens ||
                                    (d == accepted && j.cur_pos >= engine_.max_seq_);
                if (eos || !keep || length) {
                    if (xe2::q4_spec_live_slot_invalidate(n_commit, d, eos, !keep && !eos)) live.invalidate();
                    j.finish_reason = !j.guard_stop.empty() ? j.guard_stop : (!eos && length ? "length" : "stop");
                    finished[i] = true;
                    break;
                }
            }
        }
        for (int i = slots - 1; i >= 0; --i) {
            if (!finished[i]) continue;
            finish_job(active[indices[i]], free_slots, errors[i]);
            active.erase(active.begin() + indices[i]);
        }
        return true;
        }
    }

    void run_loop() {
        std::vector<int> free_slots;
        bool restore_mtp_after_batch = false;
        for (int s = max_slots_ - 1; s >= 0; --s) free_slots.push_back(s);
        std::vector<std::shared_ptr<Job>> active;
        // Admitted jobs whose cached prefix is still being written into their slot. They hold the slot and its KV pages and are in no batch;
        // each moves to active when its upload is done.
        std::vector<std::shared_ptr<Job>> uploads;
        uploads.reserve(max_slots_);
        std::exception_ptr upload_fault;
        // No proof the device stopped: keep the slot out of free_slots, including during batch recovery.
        // Its pages still count against the pool, so stop admissions until restart.
        auto quarantine_upload = [&](const std::shared_ptr<Job>& job) {
            if (!upload_fault) {
                std::fprintf(stderr, "[prefix] upload DMA drain failed on slot %d; admissions stopped, restart required\n", job->slot_id);
                upload_fault = std::make_exception_ptr(std::runtime_error("prefix upload DMA drain failed; restart required"));
            }
            job->upload.reset();
            queue_stats_->start_end(std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_start).count());
            job->finish_with_error(upload_fault);
        };
        parked_.reserve((size_t)max_slots_);
        // Hardware-MMU unified KV eviction hook: evict LRU idle slot's mapped pages before rejecting growth.
        struct EvictGuard {
            EngineT& eng;
            ~EvictGuard() { eng.set_kv_evict_callback({}); }
        } evict_guard{engine_};
        if (engine_.kv_unified()) {
            engine_.set_kv_evict_callback([&]() -> bool {
                int victim = -1;
                uint64_t best_tick = UINT64_MAX;
                for (int sid : free_slots) {
                    if (engine_.slot_mapped_kv_tokens(sid) <= 0) continue;
                    uint64_t tk = slot_live_[(size_t)sid].valid ? slot_live_[(size_t)sid].last_used_tick : 0;
                    if (tk < best_tick) { best_tick = tk; victim = sid; }
                }
                if (victim < 0) return false;
                size_t freed = engine_.reclaim_slot_kv(victim);
                slot_live_[(size_t)victim].invalidate();
                return freed > 0;
            });
        }
        std::vector<float> topk_vals(64 * (size_t)std::max(engine_.max_decode_batch_, 8));
        std::vector<int>   topk_idxs(64 * (size_t)std::max(engine_.max_decode_batch_, 8));
        std::vector<int>   pos_buf(std::max(prefill_chunk_, 16));
        std::vector<int>   slot_ids, tok_ids, cur_positions, next_toks;
        // Requests sampled with top_k 0 (disabled) or > 64 read full-vocab logits instead: the GPU
        // top-64 path would silently truncate them to 64 candidates (the serial path already branches).
        const int vocab_size = engine_.cfg_.vocab_size;
        std::vector<float> full_logits;
        size_t prefill_cursor = 0; // round-robin start among the prefilling jobs
        auto ensure_full_rows = [&](int rows) {
            if ((int)(full_logits.size() / (size_t)vocab_size) < rows) full_logits.assign((size_t)rows * (size_t)vocab_size, 0.0f);
        };
        // The last step of an admission: the slot holds the job's cached prefix.
        // Setup is over: leave `starting` before on_start counts the request as running (and so that a throwing
        // on_start cannot leave `starting` incremented).
        auto start_job = [&](const std::shared_ptr<Job>& job, bool mtp_ready, bool pc_on) {
            queue_stats_->start_end(std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_start).count());
            if (job->req.on_start) job->req.on_start();
            job->mtp_ready = mtp_ready;
            job->tier2 = xe2::Tier2CheckpointPlan::make(
                pc_on ? prefix_cache_ : nullptr, (int)job->req.prompt_ids.size(), job->cached_tokens,
                job->req.system_prefix_tokens,
                [this, &job, pc_on](int len) {
                    if (!pc_on || len <= 0) return false;
                    const size_t draft_bytes = job->dflash ? job->dflash->kv_snapshot_bytes(len) : 0;
                    return engine_.prefix_snapshot_bytes(len, job->mtp_ready) + draft_bytes <= prefix_cache_->max_bytes();
                });
            active.push_back(job);
        };

        // Snapshot a decoder to host memory and reclaim its device KV while keeping its slot id owned by
        // the job. Capture failures are reported to that victim only; they are never silently dropped.
        auto park_decoder = [&](std::shared_ptr<Job>& j) {
            j->mtp_ready = false;
            j->dflash = nullptr;
            j->mtp_last_toks.clear();
            j->mtp_last_pos.clear();
            try {
                engine_.drain_deferred();
                engine_.flush_async_prefix_entry();
                engine_.select_slot(j->slot_id);
                const auto& hist = [&]() -> const std::vector<int32_t>& {
                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) return engine_.token_history_;
                    else return engine_.ranks_[0]->token_history_;
                }();
                if (hist.size() < (size_t)j->cur_pos) throw std::logic_error("KV parking: incomplete committed history");
                const uint64_t snapshot_bytes = (uint64_t)engine_.prefix_snapshot_bytes(j->cur_pos, false);
                const uint64_t avail = xe2::mem_available_bytes();
                constexpr uint64_t floor_bytes = 4ULL << 30;
                if (avail < snapshot_bytes || avail - snapshot_bytes < floor_bytes) {
                    throw std::runtime_error("KV parking: insufficient host memory for decoder snapshot (need " +
                                             std::to_string(snapshot_bytes) + " bytes plus 4 GiB headroom, available " +
                                             std::to_string(avail) + " bytes)");
                }
                j->parked_state = engine_.capture_prefix_entry(
                    std::vector<int32_t>(hist.begin(), hist.begin() + j->cur_pos), false);
                slot_live_[(size_t)j->slot_id].invalidate();
                engine_.reclaim_slot_kv(j->slot_id);
            } catch (...) {
                slot_live_[(size_t)j->slot_id].invalidate();
                try {
                    finish_job(j, free_slots, std::current_exception());
                } catch (...) {
                    j->finish_with_error(std::current_exception());
                }
                return false;
            }
            return true;
        };

        auto restore_parked_decoder = [&](std::shared_ptr<Job>& j) {
            engine_.drain_deferred();
            engine_.flush_async_prefix_entry();
            engine_.select_slot(j->slot_id);
            engine_.restore_prefix_entry(*j->parked_state);
            if (j->vision.context.active()) engine_.set_vision_context(j->vision.context);
            j->parked_state.reset();
            j->kv_reserved = xe2::kv_admit_target(kv_mode_, (int)j->req.prompt_ids.size(), j->req.max_tokens,
                                                  engine_.max_seq_, j->cur_pos, 0);
        };

        while (true) {
            queue_stats_->set_free_slots(free_slots.size());
            std::vector<std::string> deferred_log; // --log-requests lines produced while mu_ is held
            {
                std::unique_lock<std::mutex> lk(mu_);
                for (size_t ui = 0; ui < uploads.size();) {
                    auto job = uploads[ui];
                    const int state = job->upload->state.load(std::memory_order_acquire);
                    if (state == xe2::Q4PrefixUpload::Busy) { ++ui; continue; }
                    uploads.erase(uploads.begin() + (ptrdiff_t)ui);
                    if (state == xe2::Q4PrefixUpload::Undrained) { quarantine_upload(job); continue; }
                    try {
                        if (state == xe2::Q4PrefixUpload::Failed) std::rethrow_exception(job->upload->error);
                        engine_.drain_deferred();
                        engine_.select_slot(job->slot_id);
                        xe2::q4_remember_restored_prefix(*prefix_cache_, engine_, *job->upload->entry);
                        job->upload.reset();
                        engine_.set_vision_context(job->vision.context);
                    } catch (...) {
                        job->upload.reset();
                        queue_stats_->start_end(std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_start).count());
                        if (auto l = job_end_line(*job, "error", "none"); !l.empty()) deferred_log.push_back(std::move(l));
                        finish_job(job, free_slots, std::current_exception());
                        continue;
                    }
                    start_job(job, /*mtp_ready=*/false, /*pc_on=*/true);
                }
                if (active.empty() && uploads.empty() && parked_.empty()) {
                    const xe2::HostScope idle_phase(xe2::HostPhase::Idle);
                    cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
                    if (stop_ && pending_.empty()) break;
                }
                if (upload_fault) {
                    for (auto& job : pending_) job->finish_with_error(upload_fault);
                    pending_.clear();
                    queue_stats_->set_pending(0);
                    if (active.empty() && uploads.empty() && parked_.empty()) continue;
                }
                if (stop_ && active.empty() && uploads.empty() && pending_.empty() && parked_.empty()) break;
                // Queued jobs whose client left while waiting must not take a slot.
                for (auto it = pending_.begin(); it != pending_.end();) {
                    if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                        (*it)->finish_reason = "stop";
                        (*it)->wait_reason = held_reason(**it);
                        if (auto l = job_end_line(**it, "cancelled", "none"); !l.empty()) deferred_log.push_back(std::move(l));
                        (*it)->finish_with_stats(GenerateStats{});
                        it = pending_.erase(it);
                    } else {
                        ++it;
                    }
                }
                bool kv_admit_wait = false; // admission stopped on KvAdmit::Wait (observability only)
                while (!pending_.empty() && !free_slots.empty() && parked_.empty()) {
                    // Priority admission: admit short prompts (<= 4096 tok) ahead of long queued prompts
                    // unless the oldest queued request has waited > 2.0 s (anti-starvation).
                    size_t pick_idx = 0;
                    if (pending_.size() > 1) {
                        const auto now_adm = std::chrono::steady_clock::now();
                        const double head_wait_ms = std::chrono::duration<double, std::milli>(now_adm - pending_[0]->t_enqueued).count();
                        if (head_wait_ms < 2000.0 && pending_[0]->req.prompt_ids.size() > 4096) {
                            for (size_t pi = 1; pi < pending_.size(); ++pi) {
                                if (pending_[pi]->req.prompt_ids.size() <= 4096) { pick_idx = pi; break; }
                            }
                        }
                    }
                    // Unified KV admission, chunk-exact (src/kv_pool_admission.hpp): the job is admitted only
                    // when its rolling horizon fits next to every running job's reserved horizon, so
                    // no admitted job can meet an exhausted pool. Idle slots' pages count as free (they are
                    // evicted on demand). A job that fits only after others finish waits here, in order.
                    std::vector<xe2::KvSlotTarget> kv_active;
                    int kv_need_tokens = 0;
                    if (engine_.kv_unified()) {
                        kv_active = kv_active_targets(active);
                        for (const auto& t : kv_active_targets(uploads)) kv_active.push_back(t);
                        kv_need_tokens = kv_pool_job_headroom_tokens(*pending_[pick_idx], engine_.max_seq_);
                        // A reset slot is the least any slot can cost this job.
                        const xe2::KvAdmitVerdict v =
                            engine_.kv_pool_admit(kv_active, {free_slots.back(), kv_need_tokens, /*fresh=*/true});
                        if (v.kind == xe2::KvAdmit::Never) {
                            auto job = pending_[pick_idx];
                            pending_.erase(pending_.begin() + (ptrdiff_t)pick_idx);
                            queue_stats_->set_pending(pending_.size());
                            const std::string msg = xe2::kv_admit_message(v, kv_need_tokens, engine_.kv_pool_capacity_tokens(),
                                                                          engine_.kv_pool_chunk_bytes()) +
                                                    "; reduce the prompt or max_tokens, use --kv-quant int8 or int4, "
                                                    "reduce --max-concurrent, or increase --kv-pool-mb";
                            std::fprintf(stderr, "[KV-POOL] admission rejected: %s\n", msg.c_str());
                            job->wait_reason = held_reason(*job);
                            if (auto l = job_end_line(*job, "rejected", "none"); !l.empty()) deferred_log.push_back(std::move(l));
                            job->finish_with_error(std::make_exception_ptr(std::runtime_error(msg)));
                            continue;
                        }
                        if (v.kind == xe2::KvAdmit::Wait) {
                            kv_admit_wait = true;
                            break;
                        }
                    }
                    auto job = pending_[pick_idx];
                    pending_.erase(pending_.begin() + (ptrdiff_t)pick_idx);
                    queue_stats_->set_pending(pending_.size()); // admission can run long (restores): keep the gauge current
                    const bool spec_ok = xe2::structured_spec_allowed(job->req.structured.get());
                    const bool want_mtp = (!drafters_[0] && spec_ok && !job->req.sampling.reports_logprobs() &&
                                           mtp_k_ > 0 && engine_.cfg_.has_mtp);
                    const auto& sampling = job->req.sampling;
                    // Every non-logprobs request (including explicit top_k=0 or top_k>64) stays on DFlash-2:
                    // uses_gpu_topk() uses the fast GPU top-64 path; full_vocab uses exact full-vocab Leviathan
                    // rejection sampling (verify_draft_token_dist) with zero distribution distortion.
                    const bool want_dflash = drafters_[0] && spec_ok && !sampling.reports_logprobs();
                    if (want_dflash && !job->req.structured && sampling.temperature > 0.0f &&
                        !sampling.has_penalties() && !sampling.uses_gpu_topk()) {
                        std::fprintf(stderr,
                            "[dflash] note: sampled HTTP request has top_k=%d (outside GPU top-64 fast path); "
                            "verifying via exact full-vocab Leviathan rejection sampling (pass top_k in 1..64 for fast GPU top-k)\n",
                            sampling.top_k);
                    }
                    const bool pc_on = prefix_cache_ && prefix_cache_->enabled();
                    try {
                        if (!vision_encoder_ && !job->req.images.empty() && lazy_vision_) vision_encoder_ = lazy_vision_();
                        job->vision = Qwen4PromptVision(vision_encoder_, job->req.prompt_ids, job->req.images);
                    } catch (...) {
                        job->wait_reason = held_reason(*job);
                        if (auto l = job_end_line(*job, "error", "none"); !l.empty()) deferred_log.push_back(std::move(l));
                        job->finish_with_error(std::current_exception());
                        continue;
                    }

                    // Live (Tier-1) slot. Once more jobs are active than one MTP round can cover, a slot whose MTP
                    // state went stale in plain batched decode is still an exact prefix: reuse it and start the job
                    // without MTP (src/qwen4_live_slot_mtp.hpp).
                    xe2::Q4LiveChoice live_choice;
                    if (pc_on) {
                        live_choice = xe2::q4_choose_live_slot(
                            free_slots, slot_live_, job->req.prompt_ids, want_mtp, want_dflash, job->vision.keys,
                            engine_.gdn_state_dtype(),
                            xe2::q4_live_match_may_skip_mtp((int)(active.size() + uploads.size()), engine_.max_decode_batch_));
                    }
                    const int best_live_idx = live_choice.index;
                    const int best_live_len = live_choice.len;

                    std::shared_ptr<const xe2::Q4PrefixEntry> snap;
                    int snap_len = 0;
                    if (pc_on) {
                        snap = prefix_cache_->find_best(job->req.prompt_ids, want_mtp, want_dflash,
                                                        xe2::q4_request_split(job->req.prompt_ids, job->req.system_prefix_tokens),
                                                        job->vision.keys, engine_.gdn_state_dtype());
                        if (snap) snap_len = (int)snap->tokens.size();
                    }

                    int chosen_fi = (int)free_slots.size() - 1;
                    bool use_live = (best_live_idx >= 0 && best_live_len >= snap_len && best_live_len > 0);
                    // A live slot keeps the pages of its longest past request. When those do not fit next to
                    // the running jobs, reset the slot instead (the reset slot was checked above).
                    if (use_live && engine_.kv_unified() &&
                        engine_.kv_pool_admit(kv_active, {free_slots[(size_t)best_live_idx], kv_need_tokens, /*fresh=*/false}).kind !=
                            xe2::KvAdmit::Fits) {
                        use_live = false;
                    }
                    if (use_live) {
                        chosen_fi = best_live_idx;
                    } else if (active.empty() && uploads.empty() && !pc_on) {
                        auto it0 = std::find(free_slots.begin(), free_slots.end(), 0);
                        if (it0 != free_slots.end()) chosen_fi = (int)(it0 - free_slots.begin());
                    } else if (pc_on) {
                        uint64_t best_tick = UINT64_MAX;
                        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
                            int sid = free_slots[fi];
                            uint64_t tk = slot_live_[(size_t)sid].valid ? slot_live_[(size_t)sid].last_used_tick : 0;
                            if (tk < best_tick) { best_tick = tk; chosen_fi = (int)fi; }
                        }
                    }
                    std::swap(free_slots[(size_t)chosen_fi], free_slots.back());
                    job->slot_id = free_slots.back();
                    free_slots.pop_back();
                    queue_stats_->set_free_slots(free_slots.size());
                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
                        if (!engine_.test_prefill_paths_.empty()) engine_.test_prefill_paths_[job->slot_id] = {};
                    }
                    if (want_dflash) job->dflash = (job->slot_id >= 0 && job->slot_id < (int)drafters_.size()) ? drafters_[job->slot_id] : nullptr;
                    job->t_start = std::chrono::steady_clock::now();
                    job->wait_reason = held_reason(*job);
                    queue_stats_->record_admitted(job->wait_reason,
                                                  std::chrono::duration<double>(job->t_start - job->t_enqueued).count());
                    queue_stats_->start_begin();
                    try {
                        engine_.drain_deferred();
                        if (use_live) {
                            engine_.select_slot(job->slot_id);
                            job->prefill_pos = best_live_len;
                            job->cached_tokens = best_live_len;
                            job->prefix_result = PrefixCacheResult::Live;
                            prefix_cache_->hits_live += 1;
                            prefix_cache_->saved_tokens += (uint64_t)best_live_len;
                        } else if (snap && snap_len > 0) {
                            engine_.select_slot(job->slot_id);
                            // Drop the slot's old pages: admission counted this job from a reset slot.
                            if (engine_.kv_unified()) engine_.reclaim_slot_kv(job->slot_id);
                            // Text without a draft: restore from GDDR6 radix blocks, or upload on a background worker.
                            xe2::q4_restore_cached_prefix(
                                *prefix_cache_, engine_, snap,
                                (!want_mtp && !want_dflash && job->req.images.empty()) ? &job->upload : nullptr);
                            job->prefill_pos = snap_len;
                            job->cached_tokens = snap_len;
                            job->prefix_result = PrefixCacheResult::Snapshot;
                            prefix_cache_->hits_snap += 1;
                            prefix_cache_->saved_tokens += (uint64_t)snap_len;
                            if (job->upload) {
                                // Text only. Defer context setup until the worker releases the slot.
                                job->lookup_done = true;
                                if (engine_.kv_unified()) job->kv_reserved = kv_need_tokens;
                                slot_live_[(size_t)job->slot_id].invalidate();
                                uploads.push_back(job);
                                continue;
                            }
                        } else {
                            engine_.reset_slot(job->slot_id);
                            job->prefill_pos = 0;
                            job->cached_tokens = 0;
                            if (pc_on) {
                                job->prefix_result = PrefixCacheResult::Miss;
                                prefix_cache_->misses += 1;
                                prefix_cache_->diagnose_miss(
                                    job->req.prompt_ids, want_mtp, want_dflash,
                                    xe2::q4_request_split(job->req.prompt_ids, job->req.system_prefix_tokens),
                                    job->vision.keys, job->cache_miss_pos, job->cache_miss_reason, engine_.gdn_state_dtype());
                                if (want_mtp) {
                                    auto inspect = [&](int sid) {
                                        slot_live_[(size_t)sid].diagnose_mtp_miss(
                                            job->req.prompt_ids, job->vision.keys, engine_.gdn_state_dtype(),
                                            job->cache_miss_pos, job->cache_miss_reason);
                                    };
                                    inspect(job->slot_id);
                                    for (int sid : free_slots) inspect(sid);
                                }
                            }
                        }
                        job->lookup_done = true;
                        if (auto* df = job->dflash) {
                            if (!use_live) {
                                if (snap && snap_len > 0) df->restore_kv_snapshot(snap->df_k_cache, snap->df_v_cache);
                                else df->reset_state();
                            }
                            df->reset_history_to(job->req.prompt_ids.data(), (int)job->req.prompt_ids.size());
                            job->df_ingest = xe2::Q4DFlashIngestTracker::from_cached(
                                job->cached_tokens, df->cfg().sliding_window);
                            const int observed = use_live ? job->cached_tokens : 0;
                            df->observe_tokens(job->req.prompt_ids.data() + observed,
                                               (int)job->req.prompt_ids.size() - observed);
                        }
                        slot_live_[(size_t)job->slot_id].invalidate();
                        job->vision.encode_suffix(job->cached_tokens);
                        engine_.set_vision_context(job->vision.context);
                    } catch (...) {
                        const std::exception_ptr ep = std::current_exception();
                        if (const auto ex = kv_pool_exhausted_of(ep)) {
                            kv_pool_exhausted_.fetch_add(1, std::memory_order_relaxed);
                            std::fprintf(stderr, "[KV-POOL] exhaustion at admission: %s\n", ex->what());
                        }
                        queue_stats_->start_end(std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_start).count());
                        // finish_job would print this line itself, under mu_; format it now (log-once makes its own call a no-op)
                        if (auto l = job_end_line(*job, "error", "none"); !l.empty()) deferred_log.push_back(std::move(l));
                        finish_job(job, free_slots, ep);
                        continue;
                    }
                    if (engine_.kv_unified()) job->kv_reserved = kv_need_tokens;
                    start_job(job, xe2::q4_job_mtp_ready(want_mtp, use_live, live_choice.mtp_in_sync), pc_on);
                }
                // Whatever is still queued was held back this iteration: remember why (see stop_epoch_) and count it.
                if (!pending_.empty()) {
                    last_stop_reason_ = xe2::classify_admission_stop(!free_slots.empty(), kv_admit_wait);
                    ++stop_epoch_;
                    queue_stats_->note_blocked_iteration(last_stop_reason_);
                }
                queue_stats_->set_gauges(pending_.size(), free_slots.size());
            }
            for (const auto& l : deferred_log)
                if (!l.empty()) std::fprintf(stderr, "%s\n", l.c_str());
            if (active.empty() && !uploads.empty()) { // nothing to step until an upload lands
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            try {

            // 0. Parked decoder lifecycle and rolling KV watermark growth. This must run before any
            // prefill/decode work: pressure parks one decoder and the next iteration re-evaluates instead
            // of running jobs against an impossible reservation set.
            for (size_t pi = 0; pi < parked_.size();) {
                auto j = parked_[pi];
                if (!stop_ && !j->cancelled.load(std::memory_order_relaxed)) {
                    ++pi;
                    continue;
                }
                j->finish_reason = "stop";
                j->parked_state.reset();
                slot_live_[(size_t)j->slot_id].invalidate();
                try {
                    finish_job(j, free_slots);
                } catch (...) {
                    j->finish_with_error(std::current_exception());
                }
                parked_.erase(parked_.begin() + (ptrdiff_t)pi);
            }
            if (active.empty() && uploads.empty() && !parked_.empty()) {
                auto j = parked_.front();
                parked_.erase(parked_.begin());
                try {
                    restore_parked_decoder(j);
                    active.push_back(j);
                } catch (...) {
                    j->parked_state.reset();
                    slot_live_[(size_t)j->slot_id].invalidate();
                    finish_job(j, free_slots, std::current_exception());
                    continue;
                }
            }
            if (engine_.kv_unified() && !active.empty()) {
                auto growth_target = [&](const Job& j) {
                    return kv_pool_job_headroom_tokens(j, engine_.max_seq_);
                };
                const auto upload_targets = kv_active_targets(uploads);
                auto growth_admit = [&](const std::vector<xe2::KvSlotTarget>& others, const xe2::KvSlotTarget& incoming) {
                    if (upload_targets.empty()) return engine_.kv_pool_admit(others, incoming);
                    std::vector<xe2::KvSlotTarget> all = others;
                    all.insert(all.end(), upload_targets.begin(), upload_targets.end());
                    return engine_.kv_pool_admit(all, incoming);
                };
                const size_t victim = xe2::kv_growth_victim(active, growth_target, growth_admit);
                if (victim != active.size() && active.size() == 1 && uploads.empty())
                    throw std::runtime_error("Unified KV pool: single-slot growth exceeds usable capacity");
                if (victim != active.size()) {
                    auto j = active[victim];
                    if (park_decoder(j)) parked_.push_back(j);
                    active.erase(active.begin() + (ptrdiff_t)victim);
                    continue;
                }
            }

            // 1. Progress one prefill chunk, taken in turn.
            //    by the prefilling jobs. Advancing only the lowest-index one let a long prompt starve
            //    every later request's prefill until it had completely finished.
            //    While slots are decoding, --decode-steps-per-prefill N lets N decode steps run between two
            //    prefill chunks (src/qwen4_interleave_policy.hpp); N = 1 keeps one chunk per decode step.
            if (active.size() > 1) restore_mtp_after_batch = true;
            bool has_decoding = false, has_prefilling = false;
            for (auto& j : active) (j->prefilling ? has_prefilling : has_decoding) = true;
            std::vector<int> mtp_tok_buf(std::max(prefill_chunk_, 16));
            const bool run_prefill = interleave_.prefill_now(has_prefilling, has_decoding);
            if (run_prefill) interleave_.on_prefill(has_decoding);

            // Priority prefill preemption: if a short prompt (<= 4096 remaining tokens) shares the
            // GPU with a long prefill (> 16384 remaining), advance the short prompt first for < 1 s SLA.
            size_t priority_prefill_idx = active.size();
            if (run_prefill && active.size() > 1) {
                bool has_long_pre = false;
                size_t best_short = active.size();
                int best_rem = 4097;
                for (size_t idx = 0; idx < active.size(); ++idx) {
                    if (!active[idx]->prefilling) continue;
                    const int rem = (int)active[idx]->req.prompt_ids.size() - active[idx]->prefill_pos;
                    if (rem > 16384) has_long_pre = true;
                    if (rem > 0 && rem <= 4096 && rem < best_rem) { best_rem = rem; best_short = idx; }
                }
                if (has_long_pre && best_short < active.size()) priority_prefill_idx = best_short;
            }

            // One pass from the cursor: the first prefilling job found takes this chunk (or resumes its
            // paused layer slice when --prefill-layer-slice > 0, yielding between slices so decoding slots
            // never stall behind a full 40-layer chunk).
            for (size_t scan = 0; run_prefill && scan < active.size(); ++scan) {
                size_t i = active.size();
                if (active_slice_.in_flight()) {
                    for (size_t k = 0; k < active.size(); ++k) {
                        if (active[k] == sliced_job_) { i = k; break; }
                    }
                    if (i == active.size()) {
                        active_slice_.abort();
                        sliced_job_.reset();
                        engine_.abort_prefill_layer_slice();
                        break;
                    }
                } else {
                    i = (priority_prefill_idx < active.size() && scan == 0)
                        ? priority_prefill_idx
                        : ((prefill_cursor + scan) % active.size());
                }
                auto& j = active[i];
                if (!j->prefilling) {
                    if (active_slice_.in_flight()) {
                        active_slice_.abort();
                        sliced_job_.reset();
                        engine_.abort_prefill_layer_slice();
                        break;
                    }
                    continue;
                }
                if (!active_slice_.in_flight() && priority_prefill_idx == active.size()) {
                    prefill_cursor = (i + 1) % active.size();
                }
                if (j->cancelled.load(std::memory_order_relaxed)) {
                    j->finish_reason = "stop";
                    finish_job(j, free_slots);
                    active.erase(active.begin() + i);
                    break;
                }
                engine_.drain_deferred();
                engine_.select_slot(j->slot_id);
                if (j->vision.context.active()) engine_.set_vision_context(j->vision.context);
                int n_prompt = (int)j->req.prompt_ids.size();
                const xe2::Q4PrefillCheckpoint checkpoint(
                    j->tier2.system_len == 0 ? prefix_cache_ : nullptr,
                    j->req.prompt_ids, j->cached_tokens, j->vision.keys);
                int eff_chunk = 0;
                int ch = 0;
                bool is_last = false;
                int out_tok = 0;
                if (prefill_layer_slice_ > 0) {
                    if (!active_slice_.in_flight()) {
                        // Keep DFlash prefill chunking stable across C=1 and C=2.
                        eff_chunk = has_decoding && !j->dflash ? std::min(prefill_chunk_, 512) : prefill_chunk_;
                        ch = (j->tier2.system_len > 0)
                            ? j->tier2.clamp_chunk_end(j->prefill_pos, std::min(eff_chunk, n_prompt - j->prefill_pos))
                            : checkpoint.chunk_size(j->prefill_pos, eff_chunk);
                        if (prefix_cache_ && prefix_cache_->enabled()) {
                            ch = xe2::q4_vision_chunk_tokens(
                                j->prefill_pos, ch, eff_chunk, j->vision.keys, j->mtp_ready, j->tier2,
                                [&](int len) {
                                    const size_t draft_bytes = j->dflash ? j->dflash->kv_snapshot_bytes(len) : 0;
                                    return engine_.prefix_snapshot_bytes(len, j->mtp_ready) + draft_bytes <= prefix_cache_->max_bytes();
                                });
                        }
                        is_last = (j->prefill_pos + ch == n_prompt);
                        active_slice_.begin_chunk(j->slot_id, j->prefill_pos, j->prefill_pos + ch,
                                                  engine_.cfg_.num_layers, prefill_layer_slice_, is_last,
                                                  engine_.cfg_.ple_layer_idx);
                        sliced_job_ = j;
                        sliced_eff_chunk_ = eff_chunk;
                        sliced_is_last_ = is_last;
                    } else {
                        eff_chunk = sliced_eff_chunk_;
                        ch = active_slice_.token_end - active_slice_.token_begin;
                        is_last = sliced_is_last_;
                    }
                    const xe2::LayerSlicePlan plan = active_slice_.next_slice();
                    for (int k = 0; k < ch; ++k) pos_buf[k] = plan.token_begin + k;
                    const bool want_lm = plan.is_last_slice && is_last;
                    engine_.prefill_chunk_layer_slice(&j->req.prompt_ids[plan.token_begin], pos_buf.data(), ch,
                                                      plan.layer_begin, plan.layer_end,
                                                      want_lm ? &out_tok : nullptr, want_lm, nullptr, true);
                    active_slice_.complete_slice(plan);
                    if (!plan.is_last_slice) {
                        // Yield to decoding slots after this layer slice (~3.5 ms/layer) for <= 15 ms p99 TBT.
                        break;
                    }
                    sliced_job_.reset();
                } else {
                    // Keep DFlash prefill chunking stable across C=1 and C=2. Changing QSA
                    // prefill shapes when the other slot starts decoding can change vision logits.
                    eff_chunk = has_decoding && !j->dflash ? std::min(prefill_chunk_, 512) : prefill_chunk_;
                    ch = (j->tier2.system_len > 0)
                        ? j->tier2.clamp_chunk_end(j->prefill_pos, std::min(eff_chunk, n_prompt - j->prefill_pos))
                        : checkpoint.chunk_size(j->prefill_pos, eff_chunk);
                    if (prefix_cache_ && prefix_cache_->enabled()) {
                        ch = xe2::q4_vision_chunk_tokens(
                            j->prefill_pos, ch, eff_chunk, j->vision.keys, j->mtp_ready, j->tier2,
                            [&](int len) {
                                const size_t draft_bytes = j->dflash ? j->dflash->kv_snapshot_bytes(len) : 0;
                                return engine_.prefix_snapshot_bytes(len, j->mtp_ready) + draft_bytes <= prefix_cache_->max_bytes();
                            });
                    }
                    is_last = (j->prefill_pos + ch == n_prompt);
                    for (int k = 0; k < ch; ++k) pos_buf[k] = j->prefill_pos + k;
                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
                        // Only issue a hint when this text prompt is the sole active job.
                        // The normal chunk plan remains authoritative on the next iteration.
                        if (engine_.scheduler_ple_hint_ && active.size() == 1 && !is_last &&
                            ch > engine_.max_decode_batch_ && !j->dflash && !j->vision.context.active() &&
                            j->vision.keys.empty() && engine_.moe_slots_ == 0 && !engine_.has_loop_adapter()) {
                            const int next_pos = j->prefill_pos + ch;
                            const int next_m = j->tier2.system_len > 0
                                ? j->tier2.clamp_chunk_end(next_pos, std::min(eff_chunk, n_prompt - next_pos))
                                : checkpoint.chunk_size(next_pos, eff_chunk);
                            if (next_m > engine_.max_decode_batch_)
                                engine_.set_next_prefill_hint(j->req.prompt_ids.data(), n_prompt, next_pos, next_m);
                        }
                    }
                    engine_.forward_batch(&j->req.prompt_ids[j->prefill_pos], pos_buf.data(), ch,
                                          is_last ? &out_tok : nullptr, is_last, nullptr, false);
                }
                if (auto* df = j->dflash) {
                    const int end = j->prefill_pos + ch;
                    const bool df_cache = prefix_cache_ && prefix_cache_->enabled();
                    int first = 0, last = 0;
                    if (xe2::Q4DFlashIngestTracker::chunk_span(
                            j->prefill_pos, end, j->tier2, n_prompt,
                            df->cfg().sliding_window, prefill_chunk_, df_cache, first, last)) {
                        df->ingest_context(first, last - first, first - j->prefill_pos);
                        j->df_ingest.record_ingest(first, last);
                    }
                    if (is_last || j->df_ingest.ring_complete(end, df->cfg().sliding_window))
                        checkpoint.save_dflash(end, engine_, *df);
                }
                if (is_last) {
                    auto t1 = std::chrono::steady_clock::now();
                    j->prefill_ms = std::chrono::duration<double, std::milli>(t1 - j->t_start).count();
                    j->t_dec0 = t1;
                    int first_tok = out_tok;
                    if (j->thinking_budget.must_force_close()) {
                        first_tok = j->thinking_budget.apply_step(first_tok);
                        if (j->req.structured) j->req.structured->accept(first_tok);
                    } else if (j->req.sampling.needs_cpu_selection() || j->req.structured) {
                        if (j->full_vocab) {
                            ensure_full_rows(1);
                            engine_.read_all_logits(full_logits.data(), 1);
                            try {
                                first_tok = xe2::sample_structured_target(j->sampler, full_logits.data(), vocab_size,
                                                      j->req.sampling, j->req.structured.get(), eos_ids_);
                            } catch (...) {
                                finish_job(j, free_slots, std::current_exception());
                                active.erase(active.begin() + i);
                                break;
                            }
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            first_tok = j->sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, j->req.sampling);
                        }
                    }
                    if (!j->thinking_budget.forced()) j->thinking_budget.on_token(first_tok);
                    if (j->mtp_ready) {
                        for (int k = 0; k < ch - 1; ++k) mtp_tok_buf[k] = j->req.prompt_ids[j->prefill_pos + k + 1];
                        mtp_tok_buf[ch - 1] = first_tok;
                        engine_.mtp_forward(mtp_tok_buf.data(), pos_buf.data(), ch, true, nullptr, false, false);
                    }
                    j->prefill_pos += ch;
                    j->cur_tok = first_tok;
                    j->cur_pos = n_prompt;
                    j->prefilling = false;
                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
                        if (!engine_.test_prefill_paths_.empty()) {
                            const auto& c = engine_.test_prefill_paths_[j->slot_id];
                            std::fprintf(stderr, "[prefill-test] prepared=%d reused=%d mtp_only=%d\n",
                                         c.prepared, c.reused, c.mtp_only);
                        }
                    }
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(first_tok) > 0);
                    bool keep = !eos && j->enqueue_token(first_tok);
                    if (prefix_cache_ && prefix_cache_->enabled()) {
                        auto& sl = slot_live_[(size_t)j->slot_id];
                        sl.tokens = j->req.prompt_ids;
                        sl.images = j->vision.keys;
                        sl.has_mtp = j->mtp_ready;
                        sl.mtp_next_token = j->mtp_ready ? first_tok : -1;
                        sl.has_dflash = j->dflash != nullptr;
                        sl.gdn_state_dtype = engine_.gdn_state_dtype();
                        sl.valid = true;
                        sl.last_used_tick = ++slot_tick_;
                        if (j->dflash) {
                            if (j->tier2.system_len > 0 && j->tier2.keep_end_entry(n_prompt) &&
                                prefix_cache_->should_save(n_prompt, j->cached_tokens))
                                save_dflash_snapshot(*j, n_prompt);
                        } else if (j->tier2.system_len > 0) {
                            if (prefix_cache_ && prefix_cache_->should_save(n_prompt, j->cached_tokens) && j->tier2.keep_end_entry(n_prompt) &&
                                engine_.prefix_snapshot_bytes(n_prompt, j->mtp_ready) <= prefix_cache_->max_bytes()) {
                                try {
                                    engine_.enqueue_async_prefix_entry(*prefix_cache_, j->req.prompt_ids, j->mtp_ready,
                                                                       j->tier2.split_len_for(n_prompt), j->vision.keys, first_tok);
                                } catch (...) {}
                            }
                        } else {
                            checkpoint.save(n_prompt, engine_, j->mtp_ready, first_tok);
                        }
                    }
                    const bool length = j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_;
                    if (eos || !keep || length) {
                        // Match single-slot DFlash if its first token is EOS at the limit.
                        j->finish_reason = !j->guard_stop.empty() ? j->guard_stop
                                           : (length && !(j->dflash && eos) ? "length" : "stop");
                        finish_job(j, free_slots);
                        active.erase(active.begin() + i);
                        break;
                    }
                } else {
                    if (j->mtp_ready) {
                        for (int k = 0; k < ch; ++k) mtp_tok_buf[k] = j->req.prompt_ids[j->prefill_pos + k + 1];
                        engine_.mtp_forward(mtp_tok_buf.data(), pos_buf.data(), ch, true, nullptr, false, false);
                    }
                    const int end = j->prefill_pos + ch;
                    if (prefix_cache_) {
                        if (j->dflash) {
                            const int take = j->tier2.checkpoint_len(end, eff_chunk);
                            if (take > 0 && j->df_ingest.ring_complete(take, j->dflash->cfg().sliding_window))
                                save_dflash_snapshot(*j, take);
                        } else {
                            put_qwen4_midprompt_snapshot(*prefix_cache_, engine_, j->tier2, j->req.prompt_ids,
                                                         end, eff_chunk, j->mtp_ready, j->vision.keys);
                        }
                    }
                    j->prefill_pos = end;
                    if (!j->dflash) checkpoint.save(end, engine_, j->mtp_ready);
                }
                break; // Interleave 1 prefill chunk per decode step so active users get smooth SSE latency!
            }

            // 2. Collect all decoding slots and run ONE batched multi-slot decode step (or C=1 MTP!)
            slot_ids.clear(); tok_ids.clear(); cur_positions.clear();
            std::vector<size_t> dec_indices;
            for (size_t i = 0; i < active.size(); ++i) {
                if (!active[i]->prefilling) {
                    dec_indices.push_back(i);
                    slot_ids.push_back(active[i]->slot_id);
                    tok_ids.push_back(active[i]->cur_tok);
                    cur_positions.push_back(active[i]->cur_pos);
                }
            }
            if (dec_indices.empty()) continue;
            interleave_.on_decode();

            int M = (int)dec_indices.size();
            // Agentic Turbo jump-forward (opt-in via XE_STRUCTURED_SPEC=1): batch-feed grammar-forced runs
            // (p = 1.0, not EOS, outside reasoning, no logprobs) in exact M <= 8 chunks.
            {
                bool any_forced = false;
                std::vector<std::pair<size_t, std::exception_ptr>> forced_done;
                for (size_t idx : dec_indices) {
                    auto& j = active[idx];
                    if (!xe2::agentic_turbo_enabled(j->req.structured.get())) continue;
                    const int remaining = j->req.max_tokens - j->completion_tokens;
                    if (remaining <= 0 || j->cur_pos >= engine_.max_seq_) continue;
                    ensure_full_rows(1);
                    xe2::ForcedRunStep step;
                    try {
                        step = xe2::step_forced_run(
                            j->cur_tok, j->cur_pos, remaining, engine_.max_seq_,
                            j->sampler, j->req.sampling, j->req.structured.get(), eos_ids_,
                            &j->thinking_budget, full_logits.data(), vocab_size,
                            [&](const int* f_toks, const int* f_pos, int fm, float* out_last_logits) {
                                engine_.drain_deferred();
                                engine_.select_slot(j->slot_id);
                                if constexpr (!std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
                                    if (j->mtp_ready && !j->mtp_last_toks.empty()) {
                                        engine_.copy_slot_mtp_h(j->slot_id, (int)j->mtp_last_toks.size());
                                        engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                                            (int)j->mtp_last_toks.size(), true, nullptr, false, false);
                                        j->mtp_last_toks.clear();
                                        j->mtp_last_pos.clear();
                                    }
                                }
                                if constexpr (std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
                                    engine_.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/false);
                                } else {
                                    if (fm == 1) {
                                        engine_.forward_batch(f_toks, f_pos, 1, nullptr, true, out_last_logits, /*is_verify=*/false);
                                    } else {
                                        engine_.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/true);
                                        engine_.commit_verify(f_toks, f_pos[0], fm, /*defer=*/false);
                                    }
                                    if constexpr (kBatchedDflash) {
                                        if (j->dflash) {
                                            j->dflash->ingest_context(f_pos[0], fm, 0, /*defer=*/false);
                                            j->dflash->commit_xedraft_history(f_pos[0], f_toks, fm);
                                        }
                                    }
                                }
                            },
                            engine_.cfg_.qsa_index().cap_verify_rows(j->cur_pos, std::min(xe2::kAgenticTurboMaxBatch, engine_.max_decode_batch_)));
                    } catch (...) {
                        any_forced = true;
                        forced_done.emplace_back(idx, std::current_exception());
                        continue;
                    }
                    if (!step.active()) continue;
                    any_forced = true;
                    auto& live = slot_live_[(size_t)j->slot_id];
                    if (live.valid) {
                        live.tokens.insert(live.tokens.end(), step.input_tokens.begin(), step.input_tokens.end());
                    }
                    if (j->mtp_ready) {
                        j->mtp_primed = true;
                        j->mtp_last_toks = step.emitted_tokens;
                        j->mtp_last_pos = step.input_positions;
                    }
                    j->cur_pos += step.batch_size();
                    j->cur_tok = step.next_token();
                    j->spec_drafted += step.forced_count;
                    j->spec_accepted += step.forced_count;
                    const int n_emit = (int)step.emitted_tokens.size();
                    for (int d = 0; d < n_emit; ++d) {
                        const int tok = step.emitted_tokens[(size_t)d];
                        j->record_generated_token();
                        const bool eos = j->req.stop_on_eos && eos_ids_.count(tok) > 0;
                        const bool keep = !eos && j->enqueue_token(tok);
                        const bool length = j->completion_tokens >= j->req.max_tokens ||
                                            (d + 1 == n_emit && j->cur_pos >= engine_.max_seq_);
                        if (eos || !keep || length) {
                            if (d + 1 < n_emit || (!keep && !eos)) live.invalidate();
                            j->finish_reason = !j->guard_stop.empty() ? j->guard_stop
                                               : (!eos && length ? "length" : "stop");
                            forced_done.emplace_back(idx, std::exception_ptr{});
                            break;
                        }
                    }
                }
                if (any_forced) {
                    for (int k = (int)forced_done.size() - 1; k >= 0; --k) {
                        const auto& [idx, error] = forced_done[(size_t)k];
                        finish_job(active[idx], free_slots, error);
                        active.erase(active.begin() + (ptrdiff_t)idx);
                    }
                    continue;
                }
            }
            if constexpr (kBatchedDflash) {
                if (drafters_[0] && run_dflash_round(active, dec_indices, free_slots)) continue;
            }
            engine_.drain_deferred();
            // Wave 3B: Single-user HTTP server gets FULL built-in MTP (--mtp-k) speed!
            if (M == 1 && active.size() == 1 && active[0]->mtp_ready && mtp_k_ > 0) {
                auto& j = active[0];
                engine_.select_slot(j->slot_id);
                const bool do_sample = j->req.sampling.needs_cpu_selection();
                int remaining = j->req.max_tokens - j->completion_tokens;
                const int k_cap = std::min({engine_.cfg_.qsa_index().cap_verify_draft(j->cur_pos, mtp_k_),
                                            remaining - 1, engine_.max_seq_ - j->cur_pos - 2});
                int k_want = k_cap;
                if (j->mtp_primed && k_cap > 0) {
                    if (j->mtp_backoff.blocked()) {
                        j->mtp_backoff.tick();
                        k_want = 0;
                    } else {
                        k_want = j->mtp_backoff.choose_k(k_cap);
                    }
                }
                // Batched verification saves the target rows per slot. The shared
                // scratch can still belong to the job that just finished.
                if (restore_mtp_after_batch && j->mtp_primed)
                    engine_.copy_slot_mtp_h(j->slot_id, (int)j->mtp_last_toks.size());
                restore_mtp_after_batch = false;
                if (!j->mtp_primed || k_want <= 0) {
                    // A target-only step at the QSA boundary can be followed by more drafts.
                    // Commit the preceding span before overwriting its hidden rows, even without a live prefix.
                    if (j->mtp_primed && (remaining > 1 || slot_live_[(size_t)j->slot_id].valid))
                        engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                            (int)j->mtp_last_toks.size(), true, nullptr, false, false);
                    int next_tok = 0;
                    engine_.forward_batch(&j->cur_tok, &j->cur_pos, 1, &next_tok, true, nullptr, false,
                                          /*compute_topk=*/do_sample && !j->full_vocab);
                    if (j->req.structured) {
                        ensure_full_rows(1);
                        engine_.read_all_logits(full_logits.data(), 1);
                        next_tok = xe2::verify_structured_draft_tokens(j->sampler, full_logits.data(), vocab_size, nullptr, 0,
                            j->req.sampling, *j->req.structured, eos_ids_, &j->thinking_budget).bonus;
                    } else if (do_sample && !j->thinking_budget.must_force_close()) {
                        if (j->full_vocab) {
                            ensure_full_rows(1);
                            engine_.read_all_logits(full_logits.data(), 1);
                            next_tok = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            next_tok = j->sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, j->req.sampling);
                        }
                    }
                    if (!j->req.structured) next_tok = j->thinking_budget.apply_step(next_tok);
                    if (slot_live_[(size_t)j->slot_id].valid) slot_live_[(size_t)j->slot_id].tokens.push_back(j->cur_tok);
                    j->mtp_primed = true;
                    j->mtp_last_toks = {next_tok};
                    j->mtp_last_pos  = {j->cur_pos};
                    j->cur_tok = next_tok;
                    j->cur_pos += 1;
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(next_tok) > 0);
                    bool keep = !eos && j->enqueue_token(next_tok);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                        j->finish_reason = !j->guard_stop.empty() ? j->guard_stop
                                           : ((j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop");
                        finish_job(j, free_slots);
                        active.erase(active.begin());
                    }
                    continue;
                }
                // Full MTP draft + verify + commit step!
                std::vector<int> draft_toks(k_want);
                std::vector<std::vector<int>> q_ids(k_want);
                std::vector<std::vector<float>> q_probs(k_want);
                const bool sample_draft = do_sample && !j->req.structured;
                int d0_g = 0;
                engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                    (int)j->mtp_last_toks.size(), true, &d0_g, true, sample_draft && !j->full_vocab);
                if (!sample_draft) {
                    draft_toks[0] = d0_g;
                } else if (j->full_vocab) {
                    // Draft from the shadow head's full logits and export (q_ids, q_probs) for lossless rejection sampling.
                    ensure_full_rows(1);
                    const int draft_vocab = engine_.read_mtp_logits(full_logits.data());
                    draft_toks[0] = j->sampler.sample_with_probs(full_logits.data(), draft_vocab, j->req.sampling,
                                                                 q_ids[0], q_probs[0]);
                } else {
                    engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    draft_toks[0] = j->sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64,
                                                                      j->req.sampling, q_ids[0], q_probs[0]);
                }
                for (int d = 1; d < k_want; ++d) {
                    int dp = j->cur_pos + d - 1, dt = draft_toks[d - 1], dg = 0;
                    engine_.mtp_forward(&dt, &dp, 1, false, &dg, true, sample_draft && !j->full_vocab);
                    if (!sample_draft) {
                        draft_toks[d] = dg;
                    } else if (j->full_vocab) {
                        const int draft_vocab = engine_.read_mtp_logits(full_logits.data());
                        draft_toks[d] = j->sampler.sample_with_probs(full_logits.data(), draft_vocab, j->req.sampling,
                                                                     q_ids[d], q_probs[d]);
                    } else {
                        engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        draft_toks[d] = j->sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64,
                                                                          j->req.sampling, q_ids[d], q_probs[d]);
                    }
                }
                int M_ver = 1 + k_want;
                std::vector<int> v_toks(M_ver), v_pos(M_ver), v_next(M_ver);
                v_toks[0] = j->cur_tok; v_pos[0] = j->cur_pos;
                for (int d = 0; d < k_want; ++d) { v_toks[1 + d] = draft_toks[d]; v_pos[1 + d] = j->cur_pos + 1 + d; }
                engine_.forward_batch(v_toks.data(), v_pos.data(), M_ver, v_next.data(), true, nullptr, true,
                                      /*compute_topk=*/do_sample && !j->full_vocab);
                std::optional<xe2::HostScope> accept_phase(std::in_place, xe2::HostPhase::Accept);
                int n_acc = 0, bonus = 0;
                if (j->req.structured) {
                    ensure_full_rows(M_ver);
                    engine_.read_all_logits(full_logits.data(), M_ver);
                    const auto verdict = xe2::verify_structured_draft_tokens(j->sampler, full_logits.data(), vocab_size,
                        draft_toks.data(), k_want, j->req.sampling, *j->req.structured, eos_ids_, &j->thinking_budget);
                    n_acc = verdict.accepted;
                    bonus = verdict.bonus;
                } else if (!do_sample) {
                    const int sample_rows = j->thinking_budget.sampleable_rows(draft_toks.data(), k_want);
                    for (int d = 0; d < k_want && d < sample_rows; ++d) { if (v_next[d] == draft_toks[d]) ++n_acc; else break; }
                    if (n_acc < sample_rows) bonus = v_next[n_acc];
                } else if (j->full_vocab) {
                    // Lossless Leviathan/Chen rejection sampling against full-vocab target rows (including penalties & top_k=0).
                    ensure_full_rows(M_ver);
                    engine_.read_all_logits(full_logits.data(), M_ver);
                    const int sample_rows = j->thinking_budget.sampleable_rows(draft_toks.data(), k_want);
                    bool rejected = false;
                    for (int d = 0; d < k_want && d < sample_rows; ++d) {
                        int repl = 0;
                        const bool ok = (sample_draft && !q_ids[d].empty())
                            ? j->sampler.verify_draft_token_dist(full_logits.data() + (size_t)d * vocab_size, vocab_size,
                                                                 draft_toks[d], q_ids[d].data(), q_probs[d].data(),
                                                                 (int)q_ids[d].size(), j->req.sampling, repl)
                            : j->sampler.verify_draft_token(full_logits.data() + (size_t)d * vocab_size, vocab_size,
                                                            draft_toks[d], j->req.sampling, repl);
                        if (ok) {
                            ++n_acc;
                        } else {
                            bonus = repl; rejected = true; break;
                        }
                    }
                    if (!rejected && n_acc < sample_rows) {
                        bonus = j->sampler.sample_one(full_logits.data() + (size_t)k_want * vocab_size, vocab_size, j->req.sampling);
                    }
                } else {
                    engine_.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                    const int sample_rows = j->thinking_budget.sampleable_rows(draft_toks.data(), k_want);
                    bool rejected = false;
                    for (int d = 0; d < k_want && d < sample_rows; ++d) {
                        int repl = 0;
                        if (j->sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)d * 64,
                                                                    topk_idxs.data() + (size_t)d * 64, 64,
                                                                    draft_toks[d], q_ids[d].data(), q_probs[d].data(),
                                                                    (int)q_ids[d].size(), j->req.sampling, repl)) {
                            ++n_acc;
                        } else {
                            bonus = repl; rejected = true; break;
                        }
                    }
                    if (!rejected && n_acc < sample_rows) {
                        bonus = j->sampler.sample_from_topk(topk_vals.data() + (size_t)k_want * 64,
                                                            topk_idxs.data() + (size_t)k_want * 64, 64, j->req.sampling);
                    }
                }
                const int raw_acc = n_acc;
                xe2::clamp_spec_accepted_tokens(draft_toks.data(), n_acc, bonus,
                                                j->completion_tokens, j->req.max_tokens, j->req.stop_on_eos, eos_ids_);
                if (!j->req.structured) j->thinking_budget.apply_verify(draft_toks.data(), n_acc, bonus);
                j->mtp_backoff.on_round(k_want, raw_acc);
                accept_phase.reset();
                const int n_commit = xe2::q4_spec_commit_count(
                    draft_toks.data(), n_acc, j->completion_tokens, j->req.max_tokens,
                    [&](int t) { return j->req.stop_on_eos && eos_ids_.count(t) > 0; });
                engine_.commit_verify(v_toks.data(), j->cur_pos, n_commit, /*defer=*/true);
                j->spec_drafted += k_want;
                j->spec_accepted += n_acc;
                if (k_want > 0) j->spec_rounds += 1;
                if (slot_live_[(size_t)j->slot_id].valid) {
                    auto& stoks = slot_live_[(size_t)j->slot_id].tokens;
                    for (int cc = 0; cc < n_commit; ++cc) stoks.push_back(v_toks[cc]);
                }
                xe2::q4_mtp_fill_accepted_tail(draft_toks.data(), n_acc, bonus,
                                               j->cur_pos, n_commit, j->mtp_last_toks, j->mtp_last_pos);
                bool done_job = false;
                for (int d = 0; d < n_acc; ++d) {
                    int tk = draft_toks[d];
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(tk) > 0);
                    bool keep = !eos && j->enqueue_token(tk);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens) {
                        if (xe2::q4_spec_live_slot_invalidate(n_commit, d, eos, !keep && !eos))
                            slot_live_[(size_t)j->slot_id].invalidate();
                        j->finish_reason = !j->guard_stop.empty() ? j->guard_stop
                                           : ((j->completion_tokens >= j->req.max_tokens) ? "length" : "stop");
                        done_job = true; break;
                    }
                }
                if (!done_job) {
                    j->record_generated_token();
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(bonus) > 0);
                    bool keep = !eos && j->enqueue_token(bonus);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos + n_commit >= engine_.max_seq_) {
                        if (xe2::q4_spec_live_slot_invalidate(n_commit, n_acc, eos, !keep && !eos))
                            slot_live_[(size_t)j->slot_id].invalidate();
                        j->finish_reason = !j->guard_stop.empty() ? j->guard_stop
                                           : ((j->completion_tokens >= j->req.max_tokens || j->cur_pos + n_commit >= engine_.max_seq_)
                                                  ? "length" : "stop");
                        done_job = true;
                    }
                }
                j->cur_tok = bonus;
                j->cur_pos += n_commit;
                if (done_job) {
                    finish_job(j, free_slots);
                    active.erase(active.begin());
                }
                continue;
            }

            if (!drafters_[0] && mtp_k_ > 0 && run_mtp_round(active, dec_indices, free_slots)) continue;

            // Non-MTP/DFlash batched decode fallback (e.g. C > 8 EXL3): mark slots' MTP/DFlash state stale so we never read out-of-sync KV.
            for (size_t idx : dec_indices) {
                if (active[idx]->mtp_ready) {
                    active[idx]->mtp_ready = false;
                    slot_live_[(size_t)active[idx]->slot_id].has_mtp = false;
                }
                if (active[idx]->dflash) {
                    active[idx]->dflash = nullptr;
                    slot_live_[(size_t)active[idx]->slot_id].has_dflash = false;
                }
            }

            next_toks.assign(M, 0);
            // The GPU top-64 is read only for rows that sample from it; greedy, logprobs, penalties and structured rows do not.
            constexpr bool kHasGpuNucleus = requires(EngineT& e, xe2::GpuTop64Mass& g) {
                e.read_top64_and_mass(1.0f, g);
            };
            bool need_topk = false;
            bool need_batched_full = false;
            int full_rows_needed = 0;
            for (int m = 0; m < M; ++m) {
                const auto& jm = active[dec_indices[m]];
                const bool can_think_topk = jm->req.structured && jm->req.structured->is_thinking() &&
                                            jm->req.sampling.uses_gpu_topk();
                const bool can_m1_nucleus = kHasGpuNucleus && (M == 1) && jm->full_vocab && !jm->req.structured &&
                                            xe2::Sampler::nucleus_from_topk_ok(jm->req.sampling);
                if ((jm->req.sampling.needs_cpu_selection() && !jm->full_vocab) || can_think_topk || can_m1_nucleus) {
                    need_topk = true;
                }
                if (jm->full_vocab && !can_think_topk && !can_m1_nucleus) ++full_rows_needed;
            }
            if (M == 1) {
                // Single active user fallback (serial recorded-graph M=1 step)
                engine_.select_slot(slot_ids[0]);
                engine_.forward_batch(&tok_ids[0], &cur_positions[0], 1, &next_toks[0], true, nullptr, false, need_topk);
            } else {
                // Multi-user continuous batching: ALL weights shared across M concurrent users!
                engine_.forward_slots_batch(slot_ids.data(), tok_ids.data(), cur_positions.data(), M, next_toks.data(), need_topk);
            }
            if (need_topk) engine_.read_topk_logits(M, 64, topk_vals.data(), topk_idxs.data());
            if (M > 1 && full_rows_needed > 1) {
                // One bulk D2H + sync instead of M serialized per-row syncs.
                ensure_full_rows(M);
                engine_.read_all_logits(full_logits.data(), M);
                need_batched_full = true;
            }

            std::vector<std::pair<size_t, std::exception_ptr>> to_remove;
            for (int m = 0; m < M; ++m) {
                auto& j = active[dec_indices[m]];
                if (slot_live_[(size_t)j->slot_id].valid) slot_live_[(size_t)j->slot_id].tokens.push_back(tok_ids[m]);
                int tok = next_toks[m];
                const bool tb_forced_now = j->thinking_budget.must_force_close();
                if (tb_forced_now) {
                    tok = j->thinking_budget.apply_step(tok);
                    if (j->req.structured) j->req.structured->accept(tok);
                } else if (j->req.sampling.needs_cpu_selection() || j->req.structured) {
                    const bool can_think_topk = j->req.structured && j->req.structured->is_thinking() &&
                                                j->req.sampling.uses_gpu_topk();
                    const bool can_m1_nucleus = kHasGpuNucleus && (M == 1) && j->full_vocab && !j->req.structured &&
                                                xe2::Sampler::nucleus_from_topk_ok(j->req.sampling);
                    if (can_think_topk &&
                        j->req.structured->thinking_topk_unblocked(topk_vals.data() + (size_t)m * 64,
                                                                   topk_idxs.data() + (size_t)m * 64,
                                                                   j->req.sampling.top_k, eos_ids_)) {
                        tok = j->sampler.sample_from_topk(topk_vals.data() + (size_t)m * 64,
                                                          topk_idxs.data() + (size_t)m * 64, 64, j->req.sampling);
                        if (!eos_ids_.count(tok)) j->req.structured->accept(tok);
                    } else if (can_m1_nucleus) {
                        if constexpr (kHasGpuNucleus) {
                            xe2::GpuTop64Mass g;
                            engine_.read_top64_and_mass(j->req.sampling.temperature, g);
                            if (!j->sampler.sample_nucleus_from_topk(g, vocab_size, j->req.sampling, tok)) {
                                ensure_full_rows(1);
                                engine_.read_logits_row(m, full_logits.data());
                                tok = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                            }
                        }
                    } else if (j->full_vocab) {
                        float* row_ptr = nullptr;
                        if (need_batched_full) {
                            row_ptr = full_logits.data() + (size_t)m * vocab_size;
                        } else {
                            ensure_full_rows(1);
                            engine_.read_logits_row(m, full_logits.data());
                            row_ptr = full_logits.data();
                        }
                        try {
                            tok = xe2::sample_structured_target(j->sampler, row_ptr, vocab_size,
                                                j->req.sampling, j->req.structured.get(), eos_ids_);
                        } catch (...) {
                            to_remove.emplace_back(dec_indices[m], std::current_exception());
                            continue;
                        }
                    } else {
                        tok = j->sampler.sample_from_topk(topk_vals.data() + (size_t)m * 64,
                                                          topk_idxs.data() + (size_t)m * 64, 64, j->req.sampling);
                    }
                }
                if (!tb_forced_now) j->thinking_budget.on_token(tok);
                j->cur_tok = tok;
                j->cur_pos += 1;
                j->record_generated_token();
                bool eos = (j->req.stop_on_eos && eos_ids_.count(tok) > 0);
                bool keep = !eos && j->enqueue_token(tok);
                if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                    j->finish_reason = !j->guard_stop.empty() ? j->guard_stop
                                       : ((j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop");
                    to_remove.emplace_back(dec_indices[m], std::exception_ptr{});
                }
            }
            for (int k = (int)to_remove.size() - 1; k >= 0; --k) {
                const auto& [idx, error] = to_remove[k];
                finish_job(active[idx], free_slots, error);
                active.erase(active.begin() + idx);
            }
            } catch (...) {
                // P0-3: Fail closed cleanly on active jobs without crashing the server. Unified-pool pressure
                // isolates one victim first; every other exception still fails the whole batch turn closed.
                std::exception_ptr ep = std::current_exception();
                if (handle_kv_pool_exhaustion(active, free_slots, ep)) continue;
                active_slice_.abort();
                sliced_job_.reset();
                engine_.abort_prefill_layer_slice();
                if constexpr (kBatchedDflash) {
                    try { engine_.drain_deferred(); } catch (...) {}
                    // reset_slot can unmap the captured pages before reset_state flushes the readback.
                    engine_.flush_async_prefix_entry();
                }
                for (auto& uj : uploads) { // a worker may still write these slots: wait, then fail them with the rest
                    while (uj->upload->state.load(std::memory_order_acquire) == xe2::Q4PrefixUpload::Busy) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    if (uj->upload->state.load(std::memory_order_acquire) == xe2::Q4PrefixUpload::Undrained) {
                        quarantine_upload(uj);
                        continue;
                    }
                    uj->upload.reset();
                    queue_stats_->start_end(std::chrono::duration<double>(std::chrono::steady_clock::now() - uj->t_start).count());
                    active.push_back(uj);
                }
                uploads.clear();
                for (auto& aj : active) {
                    free_slots.push_back(aj->slot_id);
                    log_job_end(*aj, "error", "none");
                    aj->finish_with_error(ep);
                }
                active.clear();
                for (int s : free_slots) {
                    if (s >= 0 && s < (int)slot_live_.size()) slot_live_[(size_t)s].invalidate();
                    try { engine_.reset_slot(s); } catch (...) {}
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Tier-2 mid-prompt checkpoints (qwen4_prefix_cache.hpp). The plan fixes the one chunk split they
// depend on and names the non-last chunk ends worth a snapshot; a capture is skipped when the budget
// can never hold it. A failed capture never fails the request: the end-of-prompt snapshot still applies.
template <typename EngineT>
static int run_qwen4_session(EngineT& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int mtp_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {},
                             xe2::Q4PrefixCache* prefix_cache = nullptr,
                             xe2::Q4LiveSlotState* live_state = nullptr,
                             Qwen4PromptVision* vision = nullptr,
                             int system_prefix_tokens = 0,
                             int prefill_layer_slice = 0,
                             int suffix_k = 0,
                             int solospec_k = 0,
                             xe2::pd::PdPrefillClient* pd_client = nullptr,
                             uint32_t pd_model_hash32 = 0) {
    if (!xe2::structured_spec_allowed(io.structured) || sp.reports_logprobs()) mtp_k = 0;
    const bool use_mtp_early = (mtp_k > 0 && engine.cfg_.has_mtp);
    const std::span<const xe2::Qwen4ImageKey> image_keys = vision ? std::span<const xe2::Qwen4ImageKey>(vision->keys)
                                                                 : std::span<const xe2::Qwen4ImageKey>{};
    const int n_prompt = (int)prompt.size();
    int cached_tokens = 0;
    const bool pc_on = (prefix_cache != nullptr && prefix_cache->enabled() && dump_logits_path.empty());
    if (pc_on) {
        int live_len = live_state ? live_state->match_strict_prefix(prompt, use_mtp_early, false, image_keys, engine.gdn_state_dtype()) : 0;
        auto snap = prefix_cache->find_best(prompt, use_mtp_early, false,
                                            xe2::q4_request_split(prompt, system_prefix_tokens), image_keys, engine.gdn_state_dtype());
        if (!live_len && !snap && io.stats) {
            prefix_cache->diagnose_miss(prompt, use_mtp_early, false,
                                        xe2::q4_request_split(prompt, system_prefix_tokens),
                                        image_keys, io.stats->cache_miss_pos, io.stats->cache_miss_reason, engine.gdn_state_dtype());
            if (live_state && use_mtp_early)
                live_state->diagnose_mtp_miss(prompt, image_keys, engine.gdn_state_dtype(),
                                              io.stats->cache_miss_pos, io.stats->cache_miss_reason);
        }
        if (live_state) live_state->invalidate();
        int snap_len = snap ? (int)snap->tokens.size() : 0;
        if (live_len >= snap_len && live_len > 0) {
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Live;
            cached_tokens = live_len;
            prefix_cache->hits_live += 1;
            prefix_cache->saved_tokens += (uint64_t)live_len;
        } else if (snap && snap_len > 0) {
            xe2::q4_restore_cached_prefix(*prefix_cache, engine, snap);
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Snapshot;
            cached_tokens = snap_len;
            prefix_cache->hits_snap += 1;
            prefix_cache->saved_tokens += (uint64_t)snap_len;
        } else {
            engine.reset_state();
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Miss;
            prefix_cache->misses += 1;
        }
    } else {
        engine.reset_state();
    }
    if (vision && vision->context.active()) {
        vision->encode_suffix(cached_tokens);
        engine.set_vision_context(vision->context);
    } else {
        engine.clear_vision_context();
    }
    // Chunk split + mid-prompt checkpoints of this prefill (bit-exact only on a chunk end: see the header).
    // Forcing a chunk boundary regroups the GDN recurrence and changes the run, so the system split is
    // only forced when a snapshot of it would actually be stored; a request whose capture cannot fit
    // the budget runs unperturbed rather than paying for a boundary nothing will reuse.
    auto snapshot_fits = [&](int len) {
        if (!pc_on || len <= 0) return false;
        if (!xe2::q4_image_prefix_boundary(image_keys, len, use_mtp_early)) return false;
        return engine.prefix_snapshot_bytes(len, use_mtp_early) <= prefix_cache->max_bytes();
    };
    xe2::Tier2CheckpointPlan plan = xe2::Tier2CheckpointPlan::make(
        pc_on ? prefix_cache : nullptr, n_prompt, cached_tokens, system_prefix_tokens, snapshot_fits);
    if (live_state) live_state->invalidate();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    // top-p with no top_k on one GPU: the decode step reads the GPU top-64 + softmax mass instead of the full row.
    bool gpu_nucleus = false;
    if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
        gpu_nucleus = !io.structured && xe2::Sampler::nucleus_from_topk_ok(sp);
    }
    const bool use_mtp = (mtp_k > 0 && engine.cfg_.has_mtp);
    xe2::Sampler sampler(sp, prompt);

    xe2::host_profile_reset();
    auto t_pre0 = std::chrono::steady_clock::now();
    const int max_spec_k = std::max({mtp_k, solospec_k, 1});
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + max_spec_k) * vocab_size);
    }
    std::vector<float> topk_vals((size_t)(1 + max_spec_k) * 64);
    std::vector<int>   topk_idxs((size_t)(1 + max_spec_k) * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    if constexpr (std::is_same_v<EngineT, xe2::Qwen4Engine>) {
        if (pd_client && pos == 0 && n_prompt >= 2 && !use_mtp && !(vision && vision->context.active()) &&
            pd_client->should_delegate(static_cast<uint32_t>(n_prompt))) {
            static std::atomic<uint64_t> pd_req_seq{1};
            xe2::pd::PdPrefillRequest preq;
            preq.request_id = pd_req_seq.fetch_add(1, std::memory_order_relaxed);
            preq.slot_epoch = 1;
            preq.model_hash32 = pd_model_hash32;
            preq.kv_dtype = xe2::q4_kv_quant_wire(engine.kv_layout_.k_quant);
            preq.gdn_state_dtype = xe2::pd::q4_pd_state_dtype(engine.gdn_state_dtype());
            preq.kv_layout = xe2::q4_kv_layout_name(engine.kv_layout_);
            preq.prompt_ids.assign(prompt.begin(), prompt.begin() + (n_prompt - 1));
            const auto pd_res = pd_client->request_prefill(preq);
            if (!pd_res.ok) {
                throw std::runtime_error("Fail-closed: P4DX prefill delegation failed (" + pd_res.error + ")");
            }
            const auto rs = xe2::pd::q4_pd_to_rank_snapshot(engine, pd_res.snapshot);
            engine.restore_rank_snapshot(rs, preq.prompt_ids);
            pos = rs.len;
            cached_tokens = rs.len;
        }
    }
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> mtp_tok_buf(std::max(prefill_chunk, 16));
    const xe2::Q4PrefillCheckpoint checkpoint((pc_on && plan.system_len == 0) ? prefix_cache : nullptr, prompt, cached_tokens, image_keys);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
        if (prefill_layer_slice == 0 && engine.can_layer_major_prefill() && !(vision && vision->context.active()) && !pc_on) {
            const int lm_n = use_mtp ? (n_prompt - pos - 1) : (n_prompt - pos);
            const bool lm_want_lm = !use_mtp;
            const bool want_full_logits = lm_want_lm && (!dump_logits_path.empty() || (do_sample && !use_gpu_topk));
            int lm_out_tok = 0;
            const int lm_done = (lm_n > 0)
                ? engine.forward_prefill_layer_major(&prompt[pos], pos, lm_n, prefill_chunk,
                                                     lm_want_lm ? &lm_out_tok : nullptr,
                                                     /*compute_lm_head=*/lm_want_lm,
                                                     want_full_logits ? logits_host.data() : nullptr,
                                                     /*compute_topk=*/lm_want_lm && use_gpu_topk,
                                                     io.abort_probe, /*feed_mtp=*/use_mtp)
                : 0;
            if (lm_done > 0) pos += lm_done;
            if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
            if (lm_done > 0) {
                if (pos < n_prompt) continue;
                if (!dump_logits_path.empty()) {
                    std::ofstream ofs(dump_logits_path, std::ios::binary);
                    ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
                }
                if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                    first_tok = io.thinking_budget->apply_step(lm_out_tok);
                    if (io.structured) io.structured->accept(first_tok);
                } else {
                    if (!do_sample) {
                        first_tok = lm_out_tok;
                    } else if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                    } else {
                        first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    }
                    if (io.thinking_budget) io.thinking_budget->on_token(first_tok);
                }
                break;
            }
        }
        int chunk = (plan.system_len > 0)
            ? plan.clamp_chunk_end(pos, std::min(prefill_chunk, n_prompt - pos))
            : checkpoint.chunk_size(pos, prefill_chunk);
        if (pc_on) chunk = xe2::q4_vision_chunk_tokens(pos, chunk, prefill_chunk, image_keys, use_mtp, plan, snapshot_fits);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        if (!is_last && prefill_layer_slice == 0) {
            const int next_pos = pos + chunk;
            int next_chunk = (plan.system_len > 0)
                ? plan.clamp_chunk_end(next_pos, std::min(prefill_chunk, n_prompt - next_pos))
                : checkpoint.chunk_size(next_pos, prefill_chunk);
            if (pc_on) next_chunk = xe2::q4_vision_chunk_tokens(next_pos, next_chunk, prefill_chunk, image_keys, use_mtp, plan, snapshot_fits);
            if (next_chunk > 16) engine.set_next_prefill_hint(prompt.data(), n_prompt, next_pos, next_chunk);
        }
        int out_tok = 0;
        bool need_full_logits = is_last && (!dump_logits_path.empty() || (do_sample && !use_gpu_topk));
        if (prefill_layer_slice > 0) {
            xe2::PrefillSliceState sl;
            sl.begin_chunk(0, pos, pos + chunk, engine.cfg_.num_layers, prefill_layer_slice, is_last,
                           engine.cfg_.ple_layer_idx);
            while (sl.in_flight()) {
                const xe2::LayerSlicePlan sp_slice = sl.next_slice();
                const bool want_lm = sp_slice.is_last_slice && is_last;
                engine.prefill_chunk_layer_slice(&prompt[pos], positions_buf.data(), chunk,
                                                 sp_slice.layer_begin, sp_slice.layer_end,
                                                 want_lm ? &out_tok : nullptr, want_lm,
                                                 (want_lm && need_full_logits) ? logits_host.data() : nullptr,
                                                 /*compute_topk=*/use_gpu_topk);
                sl.complete_slice(sp_slice);
            }
        } else {
            engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                                 is_last ? &out_tok : nullptr,
                                 /*compute_lm_head=*/is_last,
                                 need_full_logits ? logits_host.data() : nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
        }
        if (is_last) {
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
            }
            if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                first_tok = io.thinking_budget->apply_step(out_tok);
                if (io.structured) io.structured->accept(first_tok);
            } else {
                if (!do_sample) {
                    first_tok = out_tok;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                } else {
                    first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                }
                if (io.thinking_budget) io.thinking_budget->on_token(first_tok);
            }
            if (use_mtp) {
                for (int i = 0; i < chunk - 1; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
                mtp_tok_buf[chunk - 1] = first_tok;
                engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                                   /*from_target_h=*/true, nullptr,
                                   /*compute_lm_head=*/false, /*compute_topk=*/false);
            }
        } else if (use_mtp) {
            for (int i = 0; i < chunk; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
            engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                               /*from_target_h=*/true, nullptr,
                               /*compute_lm_head=*/false, /*compute_topk=*/false);
        }
        if (!is_last && pc_on) {
            put_qwen4_midprompt_snapshot(*prefix_cache, engine, plan, prompt, pos + chunk, prefill_chunk, use_mtp, image_keys);
        }
        pos += chunk;
        checkpoint.save(pos, engine, use_mtp, first_tok);
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("prefill");
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    std::vector<int> gen;
    gen.reserve(max_tokens);
    gen.push_back(first_tok);
    const bool want_gpu_filter = do_sample && !sp.reports_logprobs() &&
                                 (sp.has_penalties() || sp.suppressed_token_id >= 0 || io.structured != nullptr);
    xe2::GpuLogitFilterPlan gpu_filter_plan(sp, vocab_size, prompt);
    gpu_filter_plan.push_generated(first_tok);
    auto gpu_filter_dev = make_engine_gpu_logit_filter(
        engine, vocab_size, xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter));
    std::optional<xe2::Qwen4SoloSpecDrafter> solospec;
    if (!use_mtp && solospec_k > 0 && !io.structured && !sp.reports_logprobs() && !io.thinking_budget) {
        xe2::Q4SoloSpecConfig scfg;
        scfg.max_draft = solospec_k;
        scfg.sampled_mode = do_sample;
        solospec.emplace(scfg);
        solospec->ingest_prompt(prompt.data(), n_prompt);
    }
    std::optional<xe2::SuffixDrafter> mtp_suffix;
    if (use_mtp && suffix_k > 0 && !do_sample && !io.structured && !io.thinking_budget) {
        mtp_suffix.emplace(2, 5);
        mtp_suffix->ingest(prompt.data(), prompt.size());
    }
    size_t indexed_gen = 0;

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int mtp_reached[8] = {0}, mtp_acc_d[8] = {0};
    int nucleus_fallbacks = 0;  // GPU top-64 steps whose top-p nucleus needed the full logits
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));
    if (live_state && pc_on) {
        live_state->tokens = prompt;
        live_state->images.assign(image_keys.begin(), image_keys.end());
        live_state->has_mtp = use_mtp;
        live_state->mtp_next_token = use_mtp ? first_tok : -1;
        live_state->has_dflash = false;
        live_state->gdn_state_dtype = engine.gdn_state_dtype();
        live_state->valid = true;
    }
    if (pc_on && plan.system_len > 0 && prefix_cache->should_save(n_prompt, cached_tokens) && plan.keep_end_entry(n_prompt) &&
        engine.prefix_snapshot_bytes(n_prompt, use_mtp) <= prefix_cache->max_bytes()) {
        try {
            std::vector<xe2::Qwen4ImageKey> imgs(image_keys.begin(), image_keys.end());
            engine.enqueue_async_prefix_entry(*prefix_cache, prompt, use_mtp, plan.split_len_for(n_prompt),
                                              std::move(imgs), first_tok);
        } catch (...) {}
    }

    // Prompt ingestion may populate only the MTP caches. Prime the first draft from
    // the target before chaining any steps that read d_mtp_h_.
    bool have_prefill_mtp_h = use_mtp;
    std::vector<int> last_accepted_toks;
    std::vector<int> last_accepted_pos;
    xe2::SpecAdaptiveBackoff mtp_backoff;

    xe2::host_profile_reset();
    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        if (mtp_suffix && indexed_gen < gen.size()) {
            mtp_suffix->ingest(gen.data() + indexed_gen, gen.size() - indexed_gen);
            indexed_gen = gen.size();
        }
        int remaining = max_tokens - (int)gen.size();
        if (xe2::agentic_turbo_enabled(io.structured)) {
            const auto step = xe2::step_forced_run(
                cur_tok, pos, remaining, engine.max_seq_,
                sampler, sp, io.structured, eos_ids, io.thinking_budget.get(),
                logits_host.data(), vocab_size,
                [&](const int* f_toks, const int* f_pos, int fm, float* out_last_logits) {
                    if (use_mtp && !last_accepted_toks.empty()) {
                        engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                                           (int)last_accepted_toks.size(), /*from_target_h=*/true,
                                           nullptr, /*compute_lm_head=*/false, /*compute_topk=*/false);
                        last_accepted_toks.clear();
                        last_accepted_pos.clear();
                    }
                    if constexpr (std::is_same_v<EngineT, xe2::Qwen4PPGroup>) {
                        engine.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/false);
                    } else if (fm == 1) {
                        engine.forward_batch(f_toks, f_pos, 1, nullptr, true, out_last_logits, /*is_verify=*/false);
                    } else {
                        engine.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/true);
                        engine.commit_verify(f_toks, f_pos[0], fm, /*defer=*/use_mtp);
                    }
                },
                engine.cfg_.qsa_index().cap_verify_rows(pos, std::min(xe2::kAgenticTurboMaxBatch, engine.max_decode_batch_)));
            if (step.active()) {
                if (live_state && live_state->valid) {
                    live_state->tokens.insert(live_state->tokens.end(), step.input_tokens.begin(), step.input_tokens.end());
                }
                if (use_mtp) {
                    have_prefill_mtp_h = false;
                    last_accepted_toks = step.emitted_tokens;
                    last_accepted_pos = step.input_positions;
                }
                decode_steps += 1;
                total_drafted += step.forced_count;
                total_accepted += step.forced_count;
                pos += step.batch_size();
                cur_tok = step.next_token();
                const int n_emit = (int)step.emitted_tokens.size();
                for (int d = 0; d < n_emit && (int)gen.size() < max_tokens; ++d) {
                    const int tok = step.emitted_tokens[(size_t)d];
                    gen.push_back(tok);
                    gpu_filter_plan.push_generated(tok);
                    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
                    if (hit_eos) {
                        if (d + 1 < n_emit && live_state) live_state->invalidate();
                        break;
                    }
                }
                continue;
            }
        }
        if (solospec && !use_mtp && !io.budget_blocks_drafts()) {
            const int k_solo_cap = std::min({engine.cfg_.qsa_index().cap_verify_draft(pos, solospec_k),
                                             remaining - 1, engine.max_seq_ - pos - 2,
                                             engine.max_decode_batch_ - 1});
            const auto solo_draft = solospec->propose(cur_tok, k_solo_cap);
            if (solo_draft.count > 0) {
                const int M_ver = 1 + solo_draft.count;
                int v_toks[16]{}, v_pos[16]{}, next_toks[16]{};
                v_toks[0] = cur_tok;
                v_pos[0] = pos;
                for (int d = 0; d < solo_draft.count; ++d) {
                    v_toks[1 + d] = solo_draft.tokens[(size_t)d];
                    v_pos[1 + d] = pos + 1 + d;
                }
                engine.forward_batch(v_toks, v_pos, M_ver, next_toks, /*compute_lm_head=*/true, nullptr,
                                     /*is_verify=*/true, /*compute_topk=*/use_gpu_topk);
                xe2::Q4SoloVerifyResult vr{};
                if (!do_sample) {
                    vr = solospec->verify_and_clamp_greedy(cur_tok, solo_draft, next_toks, (int)gen.size(),
                                                           max_tokens, stop_on_eos, eos_ids);
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                    vr = solospec->verify_and_clamp_sampled(
                        cur_tok, solo_draft,
                        [&](int r) {
                            return sampler.sample_from_topk(topk_vals.data() + (size_t)r * 64,
                                                            topk_idxs.data() + (size_t)r * 64, 64, sp);
                        },
                        (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
                } else {
                    engine.read_all_logits(logits_host.data(), M_ver);
                    vr = solospec->verify_and_clamp_sampled(
                        cur_tok, solo_draft,
                        [&](int r) {
                            return sampler.sample_one(logits_host.data() + (size_t)r * vocab_size, vocab_size, sp);
                        },
                        (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
                }
                int draft_ints[xe2::kQ4SoloSpecMaxDraft]{};
                for (int d = 0; d < solo_draft.count; ++d) draft_ints[d] = solo_draft.tokens[(size_t)d];
                int n_acc = vr.accepted;
                int bonus = vr.bonus;
                if (io.thinking_budget) io.thinking_budget->apply_verify(draft_ints, n_acc, bonus);
                const int n_commit = xe2::q4_spec_commit_count(
                    draft_ints, n_acc, (int)gen.size(), max_tokens,
                    [&](int t) { return stop_on_eos && is_eos(t); });
                engine.commit_verify(v_toks, pos, n_commit, /*defer=*/false);
                if (live_state && live_state->valid) {
                    for (int cc = 0; cc < n_commit; ++cc) live_state->tokens.push_back(v_toks[cc]);
                }
                decode_steps += 1;
                total_drafted += solo_draft.count;
                spec_rounds += 1;
                total_accepted += n_acc;
                for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
                    const int tok = draft_ints[d];
                    gen.push_back(tok);
                    gpu_filter_plan.push_generated(tok);
                    const bool eos_tok = stop_on_eos && is_eos(tok);
                    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
                    if (hit_eos || (int)gen.size() >= max_tokens) {
                        if (live_state && live_state->valid &&
                            xe2::q4_spec_live_slot_invalidate(n_commit, d, eos_tok, hit_eos && !eos_tok)) {
                            live_state->invalidate();
                        }
                        break;
                    }
                }
                if (!hit_eos && (int)gen.size() < max_tokens) {
                    gen.push_back(bonus);
                    gpu_filter_plan.push_generated(bonus);
                    const bool eos_tok = stop_on_eos && is_eos(bonus);
                    emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
                    if (hit_eos && !eos_tok && live_state && live_state->valid) live_state->invalidate();
                }
                pos += n_commit;
                cur_tok = bonus;
                continue;
            }
        }
        const int k_cap = use_mtp ? std::min({engine.cfg_.qsa_index().cap_verify_draft(pos, mtp_k),
                                              remaining - 1, engine.max_seq_ - pos - 2}) : 0;
        int k_want = k_cap;
        if (k_cap > 0 && !have_prefill_mtp_h) {
            if (mtp_backoff.blocked()) {
                mtp_backoff.tick();
                k_want = 0;
            } else {
                k_want = mtp_backoff.choose_k(k_cap);
            }
        }
        if (k_want > 0) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> draft_toks(k_want);
            std::vector<std::vector<int>> q_ids(k_want);
            std::vector<std::vector<float>> q_probs(k_want);

            if (have_prefill_mtp_h) {
                // A serial target step puts the first generated token's state in row zero.
                have_prefill_mtp_h = false;
                int next_tok = 0;
                engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                     (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr,
                                     /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
                bool forced_budget = false;
                if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                    forced_budget = true;
                    next_tok = io.thinking_budget->apply_step(next_tok);
                    if (io.structured) io.structured->accept(next_tok);
                } else {
                    if (do_sample) {
                        if (use_gpu_topk) {
                            engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                        } else {
                            next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                        }
                    }
                    if (io.thinking_budget) io.thinking_budget->on_token(next_tok);
                }
                if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
                last_accepted_toks = {next_tok};
                last_accepted_pos  = {pos};
                decode_steps += 1;
                pos += 1;
                gen.push_back(next_tok);
                if (!forced_budget) gpu_filter_plan.push_generated(next_tok);
                cur_tok = next_tok;
                emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
                continue;
            }

            // Produce draft_toks[0] from target's d_h_pre_mixer_[0..n_feed-1] + last_accepted_toks
            const bool sample_draft = do_sample && !io.structured;
            int d0_greedy = 0;
            engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                               (int)last_accepted_toks.size(), /*from_target_h=*/true,
                               &d0_greedy, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
            if (!sample_draft) {
                draft_toks[0] = d0_greedy;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                draft_toks[0] = sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64, sp,
                                                               q_ids[0], q_probs[0]);
            } else {
                const int draft_vocab = engine.read_mtp_logits(logits_host.data());
                draft_toks[0] = sampler.sample_with_probs(logits_host.data(), draft_vocab, sp,
                                                          q_ids[0], q_probs[0]);
            }

            xe2::SuffixMatch suffix;
            if (mtp_suffix && k_want > 1) {
                suffix = mtp_suffix->mtp_tail(draft_toks[0], k_want, suffix_k);
            }

            // Chain draft_toks[1..k_want-1] using MTP's own d_mtp_h_
            for (int d = 1; d < k_want; ++d) {
                int dp = pos + d - 1;
                int dt = draft_toks[d - 1];
                int dg = 0;
                engine.mtp_forward(&dt, &dp, 1, /*from_target_h=*/false,
                                   &dg, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                if (!sample_draft) {
                    draft_toks[d] = dg;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    draft_toks[d] = sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64, sp,
                                                                   q_ids[d], q_probs[d]);
                } else {
                    const int draft_vocab = engine.read_mtp_logits(logits_host.data());
                    draft_toks[d] = sampler.sample_with_probs(logits_host.data(), draft_vocab, sp,
                                                              q_ids[d], q_probs[d]);
                }
                if (d <= suffix.num_draft) draft_toks[d] = suffix.tokens[(size_t)d - 1];
            }
            auto td1 = std::chrono::steady_clock::now();
            draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

            // Verify batch [cur_tok, draft_toks[0..k_want-1]] at [pos .. pos+k_want]
            auto tv0 = std::chrono::steady_clock::now();
            int M_ver = 1 + k_want;
            std::vector<int> v_toks(M_ver), v_pos(M_ver), next_toks(M_ver);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int d = 0; d < k_want; ++d) {
                v_toks[1 + d] = draft_toks[d];
                v_pos[1 + d] = pos + 1 + d;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), M_ver, next_toks.data(),
                                 /*compute_lm_head=*/true, nullptr, /*is_verify=*/true, /*compute_topk=*/use_gpu_topk);

            std::optional<xe2::HostScope> accept_phase(std::in_place, xe2::HostPhase::Accept);
            int n_acc = 0;
            int bonus = 0;
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), M_ver);
                const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                    draft_toks.data(), k_want, sp, *io.structured, eos_ids, io.thinking_budget.get());
                n_acc = verdict.accepted;
                bonus = verdict.bonus;
            } else if (!do_sample) {
                for (int d = 0; d < k_want; ++d) {
                    if (next_toks[d] == draft_toks[d]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                bool rejected = false;
                for (int d = 0; d < k_want; ++d) {
                    const float* rv = topk_vals.data() + (size_t)d * 64;
                    const int*   ri = topk_idxs.data() + (size_t)d * 64;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(rv, ri, 64, draft_toks[d],
                                                             q_ids[d].data(), q_probs[d].data(),
                                                             (int)q_ids[d].size(), sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const float* rv = topk_vals.data() + (size_t)k_want * 64;
                    const int*   ri = topk_idxs.data() + (size_t)k_want * 64;
                    bonus = sampler.sample_from_topk(rv, ri, 64, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), M_ver);
                bool rejected = false;
                for (int d = 0; d < k_want; ++d) {
                    const float* row = logits_host.data() + (size_t)d * vocab_size;
                    int repl = 0;
                    const bool ok = (sample_draft && !q_ids[d].empty())
                        ? sampler.verify_draft_token_dist(row, vocab_size, draft_toks[d],
                                                          q_ids[d].data(), q_probs[d].data(),
                                                          (int)q_ids[d].size(), sp, repl)
                        : sampler.verify_draft_token(row, vocab_size, draft_toks[d], sp, repl);
                    if (ok) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k_want * vocab_size, vocab_size, sp);
                }
            }
            accept_phase.reset();
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            // Commit accepted input tokens up to any stop token to PLE conv ring, GDN S_state & token_history_!
            auto tc0 = std::chrono::steady_clock::now();
            const int raw_acc = n_acc;
            xe2::clamp_spec_accepted_tokens(draft_toks.data(), n_acc, bonus,
                                            (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            if (io.thinking_budget && !io.structured) io.thinking_budget->apply_verify(draft_toks.data(), n_acc, bonus);
            mtp_backoff.on_round(k_want, raw_acc);
            const int n_commit = xe2::q4_spec_commit_count(
                draft_toks.data(), n_acc, (int)gen.size(), max_tokens,
                [&](int t) { return stop_on_eos && is_eos(t); });
            engine.commit_verify(v_toks.data(), pos, n_commit, /*defer=*/true);
            if (live_state && live_state->valid) {
                for (int cc = 0; cc < n_commit; ++cc) live_state->tokens.push_back(v_toks[cc]);
            }
            auto tc1 = std::chrono::steady_clock::now();
            commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

            decode_steps += 1;
            total_drafted += k_want;
            if (k_want > 0) spec_rounds += 1;
            total_accepted += n_acc;
            for (int d = 0; d < k_want && d < 8; ++d) {
                if (d <= n_acc) mtp_reached[d] += 1;
                if (d < n_acc)  mtp_acc_d[d] += 1;
            }

            xe2::q4_mtp_fill_accepted_tail(draft_toks.data(), n_acc, bonus,
                                           pos, n_commit, last_accepted_toks, last_accepted_pos);

            for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
                const int tok = draft_toks[d];
                gen.push_back(tok);
                gpu_filter_plan.push_generated(tok);
                const bool eos_tok = stop_on_eos && is_eos(tok);
                emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
                const bool hit_len = (int)gen.size() >= max_tokens;
                if (hit_eos || hit_len) {
                    if (live_state && live_state->valid &&
                        xe2::q4_spec_live_slot_invalidate(n_commit, d, eos_tok, hit_eos && !eos_tok)) {
                        live_state->invalidate();
                    }
                    break;
                }
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                gpu_filter_plan.push_generated(bonus);
                const bool eos_tok = stop_on_eos && is_eos(bonus);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
                if (hit_eos && !eos_tok && live_state && live_state->valid) {
                    live_state->invalidate();
                }
            }
            pos += n_commit;
            cur_tok = bonus;
        } else {
            // Commit pending rows before a target-only step. Drafting can resume
            // immediately after the QSA boundary, even with prefix caching off.
            if (use_mtp && !last_accepted_toks.empty() && (remaining > 1 || (live_state && live_state->valid)))
                engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                                   (int)last_accepted_toks.size(), true, nullptr, false, false);
            int next_tok = 0;
            const bool think_topk = io.structured && io.structured->is_thinking() && sp.uses_gpu_topk();
            const bool gpu_filtered = !use_gpu_topk && !gpu_nucleus && !think_topk && gpu_filter_dev &&
                                      gpu_filter_dev->available() && gpu_filter_plan.fits() &&
                                      xe2::engine_can_gpu_filter_logits(engine, sp, want_gpu_filter);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk && !gpu_nucleus && !think_topk && !gpu_filtered) ? logits_host.data() : nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/use_gpu_topk || gpu_nucleus || think_topk);
            if (io.thinking_budget && io.thinking_budget->must_force_close()) {
                next_tok = io.thinking_budget->apply_step(next_tok);
                if (io.structured) io.structured->accept(next_tok);
            } else {
                if (do_sample) {
                    if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                    } else if (think_topk) {
                        engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        if (io.structured->thinking_topk_unblocked(topk_vals.data(), topk_idxs.data(), sp.top_k, eos_ids)) {
                            next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                            if (!eos_ids.count(next_tok)) io.structured->accept(next_tok);
                        } else {
                            engine.read_all_logits(logits_host.data(), 1);
                            next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                        }
                    } else if (gpu_nucleus) {
                        if constexpr (requires(xe2::GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
                            xe2::GpuTop64Mass g;
                            engine.read_top64_and_mass(sp.temperature, g);
                            if (!sampler.sample_nucleus_from_topk(g, vocab_size, sp, next_tok)) {
                                engine.read_all_logits(logits_host.data(), 1);
                                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
                                nucleus_fallbacks += 1;
                            }
                        }
                    } else if (gpu_filtered) {
                        if (!xe2::try_sample_gpu_filtered_row(engine, gpu_filter_dev.get(), gpu_filter_plan,
                                                              vocab_size, sp, sampler, io.structured, eos_ids,
                                                              logits_host, nucleus_fallbacks, next_tok)) {
                            if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
                            engine.read_all_logits(logits_host.data(), 1);
                            next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                            gpu_filter_plan.push_generated(next_tok);
                        }
                    } else {
                        next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    }
                    if (!gpu_filtered) gpu_filter_plan.push_generated(next_tok);
                }
                if (io.thinking_budget) io.thinking_budget->on_token(next_tok);
            }
            if (solospec) solospec->record_serial_step(cur_tok);
            if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
            if (use_mtp) {
                have_prefill_mtp_h = false;
                last_accepted_toks = {next_tok};
                last_accepted_pos = {pos};
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("decode");
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    engine.flush_async_prefix_entry();
    if (use_mtp && live_state && live_state->valid && !last_accepted_toks.empty()) {
        try {
            engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                               (int)last_accepted_toks.size(), /*from_target_h=*/true,
                               nullptr, /*compute_lm_head=*/false, /*compute_topk=*/false);
            live_state->mtp_next_token = last_accepted_pos.back() + 1 == (int)live_state->tokens.size()
                                             ? last_accepted_toks.back() : -1;
        } catch (...) {
            live_state->has_mtp = false;
        }
    }
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (nucleus_fallbacks > 0) std::printf(" [top-p beyond the GPU top-64: %d steps]", nucleus_fallbacks);
        if (solospec && total_drafted > 0) {
            std::printf(" %s", solospec->summary().c_str());
        } else if (total_drafted > 0) {
            std::printf(" [mtp-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit=%.2fms | by_d:",
                        mtp_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < mtp_k && d < 8; ++d) {
                std::printf(" d%d=%d/%d(%.0f%%)", d, mtp_acc_d[d], mtp_reached[d],
                            mtp_reached[d] > 0 ? 100.0 * mtp_acc_d[d] / mtp_reached[d] : 0.0);
            }
            std::printf("]");
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Command lists recorded so far on every device the engine drives (the drafter shares rank 0's runtime).
static uint64_t graph_records(const xe2::Qwen4Engine& e) { return e.graph_records(); }
static uint64_t graph_records(const xe2::Qwen4TPGroup& g) { return g.graph_records(); }
static uint64_t graph_records(const xe2::Qwen4PPGroup& g) {
    uint64_t n = 0;
    for (const auto& l : g.l0s_) n += l->records_;
    return n;
}

// DFlash-2 block drafting for Qwen4 (RadixArk/Qwen4-35B-A3B-Dflash2). Each step: the drafter proposes K tokens
// after cur_tok, one M=1+K target pass verifies them, commit_verify keeps the accepted prefix (GDN state, conv and
// PLE rings; nothing else may run the target between verify and commit), and the committed rows' target taps
// extend the drafter context. Greedy output equals serial greedy when verify rows are M-invariant (the
// wave-5 base routing for M<=8). Sampled decoding uses Leviathan/Chen acceptance against the selector's q.
// XE_DFLASH_ADAPTIVE_K=1: the target verifies only the first k <= K drafts (Qwen4AdaptiveK, an exact stopping rule).
// XE_ASYNC_COMMIT=1: commit_verify + ingest_context are submitted without a host wait; the next propose() syncs once.
template <typename EngineT>
static int run_qwen4_dflash2_session(EngineT& engine,
                                     xe2::Qwen4DFlash2Drafter& df,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int dflash_k,
                                     int suffix_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {},
                                     xe2::Q4PrefixCache* prefix_cache = nullptr,
                                     xe2::Q4LiveSlotState* live_state = nullptr,
                                     Qwen4PromptVision* vision = nullptr,
                                     int system_prefix_tokens = 0,
                                     int prefill_layer_slice = 0,
                                     int dflash_k_full = 0) {
    const std::span<const xe2::Qwen4ImageKey> image_keys = vision ? std::span<const xe2::Qwen4ImageKey>(vision->keys)
                                                                 : std::span<const xe2::Qwen4ImageKey>{};
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    const xe2::SamplingParams draft_sp = xe2::structured_draft_sampling(sp, io.structured);
    if (!io.quiet && !io.structured && sp.temperature > 0.0f && !sp.has_penalties() && (sp.top_k < 1 || sp.top_k > 64)) {
        throw std::runtime_error("DFlash-2 sampled decoding needs top_k in 1..64 (got " + std::to_string(sp.top_k) +
                                 "): drafts are verified against the exact GPU top-64 list. Use greedy or set top_k");
    }
    const int n_prompt = (int)prompt.size();
    int cached_tokens = 0;
    const bool pc_on = (prefix_cache != nullptr && prefix_cache->enabled() && dump_logits_path.empty());
    if (pc_on) {
        int live_len = live_state ? live_state->match_strict_prefix(prompt, false, true, image_keys, engine.gdn_state_dtype()) : 0;
        auto snap = prefix_cache->find_best(prompt, false, true,
                                            xe2::q4_request_split(prompt, system_prefix_tokens), image_keys, engine.gdn_state_dtype());
        if (live_state) live_state->invalidate();
        int snap_len = snap ? (int)snap->tokens.size() : 0;
        if (live_len >= snap_len && live_len > 0) {
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Live;
            cached_tokens = live_len;
            prefix_cache->hits_live += 1;
            prefix_cache->saved_tokens += (uint64_t)live_len;
            df.observe_tokens(prompt.data() + live_len, (int)prompt.size() - live_len);
        } else if (snap && snap_len > 0) {
            engine.restore_prefix_entry(*snap);
            df.restore_kv_snapshot(snap->df_k_cache, snap->df_v_cache);
            df.observe_tokens(prompt.data(), (int)prompt.size());
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Snapshot;
            cached_tokens = snap_len;
            prefix_cache->hits_snap += 1;
            prefix_cache->saved_tokens += (uint64_t)snap_len;
        } else {
            engine.reset_state();
            df.reset_state();
            df.observe_tokens(prompt.data(), (int)prompt.size());
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Miss;
            prefix_cache->misses += 1;
        }
    } else {
        engine.reset_state();
        df.reset_state();
        df.observe_tokens(prompt.data(), (int)prompt.size()); // compact draft head: prompt ids join the ring
    }
    df.reset_history_to(prompt.data(), (int)prompt.size());
    if (vision && vision->context.active()) {
        vision->encode_suffix(cached_tokens);
        engine.set_vision_context(vision->context);
    } else {
        engine.clear_vision_context();
    }
    if (live_state) live_state->invalidate();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    xe2::Sampler sampler(sp, prompt);
    const int sel_k = df.cfg().selector_top_k;
    const int k_blk = df.max_draft();
    const bool env_suffix_off = (std::getenv("XE_DFLASH_SUFFIX") != nullptr &&
                                 std::string(std::getenv("XE_DFLASH_SUFFIX")) == "0");
    const bool env_suffix_on  = (std::getenv("XE_DFLASH_SUFFIX") != nullptr &&
                                 std::string(std::getenv("XE_DFLASH_SUFFIX")) == "1");
    // dflash_k_full > dflash_k: the C = 1 locality ceiling (plan_locality_k) may lift the per-step draft count from
    // dflash_k up to dflash_k_full while the request's experts repeat and drafts keep being accepted.
    const int dflash_k_req = std::max(dflash_k, dflash_k_full);
    const int req_k_total = (dflash_k_req > k_blk) ? std::max(dflash_k_req, suffix_k) : (dflash_k_req + suffix_k);
    const int k_max = std::clamp(std::min({req_k_total, engine.max_decode_batch_ - 1,
                                           xe2::Qwen4Engine::kMaxSingleVerifyM - 1,
                                           xe2::Qwen4AdaptiveK::kMaxK}),
                                 1, xe2::Qwen4AdaptiveK::kMaxK);
    const int k_df_max = std::clamp(dflash_k, 1, std::min(k_blk, k_max));
    const int k_df_full = std::clamp(dflash_k_req, k_df_max, std::max(k_df_max, std::min(k_blk, k_max)));
    xe2::Qwen4LocalityKCeiling k_ceiling(k_df_max, k_df_full);
    const bool use_suffix = !env_suffix_off && (suffix_k > 0 || env_suffix_on || k_max > k_blk);
    const int suffix_ext_cap = use_suffix
        ? (suffix_k > 0 ? std::min(suffix_k, k_max) : k_max)
        : 0;
    const bool use_chain = df.chain_enabled() && (k_max > k_blk);
    const bool force_chain = (std::getenv("XE_DFLASH_CHAIN_FORCE") != nullptr &&
                              std::string(std::getenv("XE_DFLASH_CHAIN_FORCE")) == "1");
    // Suffix-first steps verify a suffix match instead of a GPU draft: the 6-gram / 8-token fast path when K runs
    // past the drafter block, or the --suffix-draft cascade (K_skip = XE_DFLASH_SUFFIX_SKIP, with backoff).
    const bool no_suffix_first = std::getenv("XE_DFLASH_NO_SUFFIX_FIRST") != nullptr &&
                                 std::string(std::getenv("XE_DFLASH_NO_SUFFIX_FIRST")) == "1";
    xe2::SuffixCascade cascade(xe2::suffix_cascade_config(use_suffix ? suffix_k : 0, use_suffix && (k_max > k_blk),
                                                          no_suffix_first));

    xe2::host_profile_reset();
    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + k_max) * vocab_size);
    }
    std::vector<float> topk_vals((size_t)(1 + k_max) * 64);
    std::vector<int>   topk_idxs((size_t)(1 + k_max) * 64);

    // Chunk split + mid-prompt checkpoints of this prefill (bit-exact only on a chunk end: see the header).
    // The system split is only forced when a snapshot of it would actually be stored, so a request
    // whose capture cannot fit the budget runs unperturbed instead of regrouping its GDN rows.
    auto snapshot_fits = [&](int len) {
        if (!pc_on || len <= 0) return false;
        return engine.prefix_snapshot_bytes(len, false) + df.kv_snapshot_bytes(len) <= prefix_cache->max_bytes();
    };
    xe2::Tier2CheckpointPlan plan = xe2::Tier2CheckpointPlan::make(
        pc_on ? prefix_cache : nullptr, n_prompt, cached_tokens, system_prefix_tokens, snapshot_fits);
    xe2::Q4DFlashIngestTracker df_ingest = xe2::Q4DFlashIngestTracker::from_cached(
        cached_tokens, df.cfg().sliding_window);
    int pos = cached_tokens;
    int first_tok = 0;
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    const xe2::Q4PrefillCheckpoint checkpoint((pc_on && plan.system_len == 0) ? prefix_cache : nullptr, prompt, cached_tokens, image_keys);
    struct PendingDfCtx { bool armed = false; int pos0 = 0; int n = 0; int r0 = 0; };
    PendingDfCtx pending_df_ctx;
    const bool defer_ctx = df.defer_ctx();
    const bool defer = df.async_commit();
    auto flush_pending_df_ctx = [&](bool async_ok) {
        if (!pending_df_ctx.armed) return;
        const PendingDfCtx p = pending_df_ctx;
        pending_df_ctx.armed = false;
        df.ingest_context(p.pos0, p.n, p.r0, async_ok && defer);
    };
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
        int chunk = (plan.system_len > 0)
            ? plan.clamp_chunk_end(pos, std::min(prefill_chunk, n_prompt - pos))
            : checkpoint.chunk_size(pos, prefill_chunk);
        if (pc_on) chunk = xe2::q4_vision_chunk_tokens(pos, chunk, prefill_chunk, image_keys, false, plan, snapshot_fits);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        if (!is_last && prefill_layer_slice == 0) {
            const int next_pos = pos + chunk;
            int next_chunk = (plan.system_len > 0)
                ? plan.clamp_chunk_end(next_pos, std::min(prefill_chunk, n_prompt - next_pos))
                : checkpoint.chunk_size(next_pos, prefill_chunk);
            if (pc_on) next_chunk = xe2::q4_vision_chunk_tokens(next_pos, next_chunk, prefill_chunk, image_keys, false, plan, snapshot_fits);
            if (next_chunk > 16) engine.set_next_prefill_hint(prompt.data(), n_prompt, next_pos, next_chunk);
        }
        int out_tok = 0;
        float* df_dump_logits = (is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()))
                                ? logits_host.data() : nullptr;
        if (prefill_layer_slice > 0) {
            xe2::PrefillSliceState sl;
            sl.begin_chunk(0, pos, pos + chunk, engine.cfg_.num_layers, prefill_layer_slice, is_last,
                           engine.cfg_.ple_layer_idx);
            while (sl.in_flight()) {
                const xe2::LayerSlicePlan sp_slice = sl.next_slice();
                const bool want_lm = sp_slice.is_last_slice && is_last;
                engine.prefill_chunk_layer_slice(&prompt[pos], positions_buf.data(), chunk,
                                                 sp_slice.layer_begin, sp_slice.layer_end,
                                                 want_lm ? &out_tok : nullptr, want_lm,
                                                 want_lm ? df_dump_logits : nullptr,
                                                 /*compute_topk=*/use_gpu_topk);
                sl.complete_slice(sp_slice);
            }
        } else {
            engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                                 is_last ? &out_tok : nullptr,
                                 /*compute_lm_head=*/is_last,
                                 df_dump_logits,
                                 /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
        }
        int df_first = 0, df_last = 0;
        if (xe2::Q4DFlashIngestTracker::chunk_span(
                pos, pos + chunk, plan, n_prompt,
                df.cfg().sliding_window, prefill_chunk, pc_on, df_first, df_last)) {
            const int r0 = df_first - pos;
            const int n_ing = df_last - df_first;
            if (is_last && defer_ctx) {
                pending_df_ctx = {true, df_first, n_ing, r0};
            } else {
                df.ingest_context(df_first, n_ing, r0);
                df_ingest.record_ingest(df_first, df_last);
            }
        }
        if (is_last) {
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
            }
            if (io.structured) {
                first_tok = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size, nullptr, 0,
                    sp, *io.structured, eos_ids, io.thinking_budget.get()).bonus;
            } else if (!do_sample) {
                first_tok = out_tok;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else {
                first_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
        } else if (pc_on) {
            // Save system / ladder / tail checkpoints whenever the drafter's sliding window is complete at `take`.
            const int take = plan.checkpoint_len(pos + chunk, prefill_chunk);
            if (take > 0 &&
                df_ingest.ring_complete(take, df.cfg().sliding_window) &&
                xe2::q4_image_prefix_boundary(image_keys, take, false) &&
                engine.prefix_snapshot_bytes(take, false) + df.kv_snapshot_bytes(take) <= prefix_cache->max_bytes()) {
                try {
                    auto entry = engine.capture_prefix_prefix(prompt, take, false);
                    const auto prefix_images = xe2::q4_prefix_images(image_keys, take);
                    entry->images.assign(prefix_images.begin(), prefix_images.end());
                    entry->has_dflash = true;
                    df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
                    entry->split_len = plan.split_len_for(take);
                    prefix_cache->put(std::move(entry));
                } catch (...) {}
            }
        }
        pos += chunk;
        // A non-last end needs a complete sliding window at `pos`; the last end is saved here unless its
        // drafter context is deferred, in which case it is saved after the flush below.
        if (is_last ? !defer_ctx : df_ingest.ring_complete(pos, df.cfg().sliding_window))
            checkpoint.save_dflash(pos, engine, df);
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("prefill");
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (io.thinking_budget && !io.structured) first_tok = io.thinking_budget->apply_step(first_tok);
    std::vector<int> gen;
    gen.reserve(max_tokens);
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int spec_rounds = 0;
    int total_accepted = 0;
    int reached[16] = {0}, acc_d[16] = {0};
    int suffix_first_steps = 0, suffix_first_toks = 0;
    int suffix_ext_steps = 0, suffix_ext_toks = 0;
    int chain_b2_steps = 0, chain_b2_toks = 0;
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);
    if (pc_on && defer_ctx) {
        flush_pending_df_ctx(false);
        checkpoint.save_dflash(pos, engine, df);
    }
    if (live_state && pc_on) {
        live_state->tokens = prompt;
        live_state->images.assign(image_keys.begin(), image_keys.end());
        live_state->has_mtp = false;
        live_state->has_dflash = true;
        live_state->gdn_state_dtype = engine.gdn_state_dtype();
        live_state->valid = true;
    }
    if (pc_on && plan.system_len > 0 && prefix_cache->should_save(n_prompt, cached_tokens) && plan.keep_end_entry(n_prompt) &&
        engine.prefix_snapshot_bytes(n_prompt, false) + df.kv_snapshot_bytes(n_prompt) <= prefix_cache->max_bytes()) {
        try {
            auto entry = engine.capture_prefix_entry(prompt, false);
            entry->images.assign(image_keys.begin(), image_keys.end());
            entry->has_dflash = true;
            df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
            entry->split_len = plan.split_len_for(n_prompt);
            prefix_cache->put(std::move(entry));
        } catch (...) {}
    }

    xe2::SuffixDrafter suffix(3, 8);
    if (use_suffix) {
        const int idx_start = std::max(0, n_prompt - 32768);
        suffix.ingest(prompt.data() + idx_start, (size_t)(n_prompt - idx_start));
        suffix.ingest(&first_tok, 1);
    }

    std::vector<int> draft_toks((size_t)k_max), q_ids((size_t)k_max * sel_k);
    std::vector<float> q_probs((size_t)k_max * sel_k), conf((size_t)k_max);
    std::vector<uint8_t> draft_is_suffix((size_t)k_max, 0);
    std::vector<int> v_toks((size_t)k_max + 1), v_pos((size_t)k_max + 1), next_toks((size_t)k_max + 1);
    const bool adaptive = df.adaptive_k();
    xe2::Qwen4AdaptiveK policy;
    // XE_ADAPTIVE_K_U=1: price verify rows at the request's expert locality (VerifyFeedback::unique_experts).
    static const bool adaptive_u = xe2::adaptive_k_u_enabled();
    if (adaptive && adaptive_u) policy.enable_expert_union(engine.cfg_.num_experts, engine.cfg_.top_k);
    xe2::Qwen4VerifyCost& cost = df.verify_cost();
    int k_hist[16] = {0};

    bool prefetched_propose = false;
    bool prefetched_eager = false;
    int  prefetched_k = 0;
    xe2::SuffixMatch prefetched_suffix_first{};

    xe2::host_profile_reset();
    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int remaining = max_tokens - (int)gen.size();
        if (xe2::agentic_turbo_enabled(io.structured)) {
            const auto step = xe2::step_forced_run(
                cur_tok, pos, remaining, engine.max_seq_,
                sampler, sp, io.structured, eos_ids, io.thinking_budget.get(),
                logits_host.data(), vocab_size,
                [&](const int* f_toks, const int* f_pos, int fm, float* out_last_logits) {
                    if (prefetched_propose && !prefetched_eager) df.sync_propose();
                    prefetched_propose = false;
                    prefetched_suffix_first = {};
                    flush_pending_df_ctx(false);
                    if (fm == 1) {
                        engine.forward_batch(f_toks, f_pos, 1, nullptr, true, out_last_logits, /*is_verify=*/false);
                        df.ingest_context(f_pos[0], 1, 0, /*defer=*/false);
                        df.commit_xedraft_history(f_pos[0], f_toks, 1);
                    } else {
                        engine.forward_batch(f_toks, f_pos, fm, nullptr, true, out_last_logits, /*is_verify=*/true);
                        engine.commit_verify(f_toks, f_pos[0], fm, defer);
                        df.ingest_context(f_pos[0], fm, 0, defer);
                        df.commit_xedraft_history(f_pos[0], f_toks, fm);
                    }
                },
                engine.cfg_.qsa_index().cap_verify_rows(pos, std::min(xe2::kAgenticTurboMaxBatch, engine.max_decode_batch_)));
            if (step.active()) {
                if (use_suffix) suffix.ingest(step.emitted_tokens.data(), step.emitted_tokens.size());
                if (live_state && live_state->valid) {
                    live_state->tokens.insert(live_state->tokens.end(), step.input_tokens.begin(), step.input_tokens.end());
                }
                decode_steps += 1;
                total_drafted += step.forced_count;
                total_accepted += step.forced_count;
                pos += step.batch_size();
                cur_tok = step.next_token();
                const int n_emit = (int)step.emitted_tokens.size();
                for (int d = 0; d < n_emit && (int)gen.size() < max_tokens; ++d) {
                    const int tok = step.emitted_tokens[(size_t)d];
                    gen.push_back(tok);
                    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
                    if (hit_eos) {
                        if (d + 1 < n_emit && live_state) live_state->invalidate();
                        break;
                    }
                }
                continue;
            }
        }
        const int k_cap = std::min({engine.cfg_.qsa_index().cap_verify_draft(pos, k_max),
                                    remaining - 1, engine.max_seq_ - pos - 2});
        if (k_cap <= 0) {
            if (prefetched_propose && !prefetched_eager) df.sync_propose();
            prefetched_propose = false;
            prefetched_suffix_first = {};
            flush_pending_df_ctx(false);
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true, nullptr, /*is_verify=*/false,
                                 /*compute_topk=*/use_gpu_topk);
            if (io.structured) {
                engine.read_all_logits(logits_host.data(), 1);
                next_tok = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size, nullptr, 0,
                    sp, *io.structured, eos_ids, io.thinking_budget.get()).bonus;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else if (do_sample) {
                engine.read_all_logits(logits_host.data(), 1);
                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
            if (io.thinking_budget && !io.structured) next_tok = io.thinking_budget->apply_step(next_tok);
            df.ingest_context(pos, 1, 0);
            df.commit_xedraft_history(pos, &cur_tok, 1);
            if (use_suffix) suffix.ingest(&next_tok, 1);
            if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        flush_pending_df_ctx(true);
        const int k_df_cap = std::min(k_ceiling.cap(), k_cap);
        auto td0 = std::chrono::steady_clock::now();
        int k = 0;
        bool used_suffix_first_step = false;
        bool used_chain_step = false;
        if (prefetched_suffix_first.num_draft > 0) {
            // Zero-GPU-draft Suffix-First fast path: exact >=6-gram match directly supplies 8..15 draft tokens!
            k = std::min(prefetched_suffix_first.num_draft, k_cap);
            for (int d = 0; d < k; ++d) {
                draft_toks[(size_t)d] = prefetched_suffix_first.tokens[(size_t)d];
                draft_is_suffix[(size_t)d] = 1;
            }
            prefetched_suffix_first = {};
            used_suffix_first_step = true;
            suffix_first_steps += 1;
            suffix_first_toks  += k;
        } else {
            const bool need_conf = adaptive || use_chain || use_suffix;
            if (prefetched_propose) {
                if (!prefetched_eager) df.sync_propose();
                df.propose_finish(prefetched_k, draft_sp, sampler, draft_toks.data(), q_ids.data(), q_probs.data(),
                                  need_conf ? conf.data() : nullptr);
                prefetched_propose = false;
            } else {
                // Always the k_df_cap-draft graph; adaptive K then verifies a prefix of the drafts.
                df.propose(cur_tok, pos, k_df_cap, draft_sp, sampler, draft_toks.data(), q_ids.data(), q_probs.data(),
                           need_conf ? conf.data() : nullptr);
            }
            const int k1 = adaptive ? policy.choose(conf.data(), k_df_cap, cost) : k_df_cap;
            for (int d = 0; d < k1; ++d) draft_is_suffix[(size_t)d] = 0;
            k = k1;

            // Hybrid Extension Stage A: zero-GPU-cost Suffix Continuation after Block 1 (up to k_cap <= 15).
            if (use_suffix && k1 == k_df_cap && k < k_cap) {
                const int s_budget = std::min(suffix_ext_cap, k_cap - k);
                auto sm = suffix.match_tail(draft_toks.data(), k, s_budget, /*min_match_n=*/3);
                if (sm.num_draft > 0) {
                    const int s_take = adaptive
                        ? policy.choose_suffix_ext(conf.data(), k, sm.num_draft, sm.match_len, cost)
                        : sm.num_draft;
                    for (int j = 0; j < s_take; ++j) {
                        draft_toks[(size_t)(k + j)] = sm.tokens[(size_t)j];
                        draft_is_suffix[(size_t)(k + j)] = 1;
                    }
                    if (s_take > 0) {
                        k += s_take;
                        suffix_ext_steps += 1;
                        suffix_ext_toks  += s_take;
                    }
                }
            }

            // Hybrid Extension Stage B: adaptive 2-Block Chained DFlash-2 (K2 = 1..7 -> total K <= 14..15)
            // when Block 1 confidence predicts high continuation probability and suffix did not already extend.
            if (use_chain && k == k1 && k1 == k_blk && k < k_cap) {
                const int k2_cap = std::min(k_blk, k_cap - k1);
                const double d2_est = (decode_steps > 0)
                    ? std::clamp(draft_ms / std::max(1, decode_steps), 0.5, 4.0)
                    : 1.37;
                const int k2_want = force_chain
                    ? k2_cap
                    : (adaptive ? policy.should_chain_block2(conf.data(), k1, k2_cap, d2_est, cost) : k2_cap);
                if (k2_want > 0) {
                    auto tb2_0 = std::chrono::steady_clock::now();
                    df.propose_chained(pos, k1, draft_toks[(size_t)(k1 - 1)], k2_cap, draft_sp, sampler,
                                       draft_toks.data() + k1,
                                       q_ids.data() + (size_t)k1 * sel_k,
                                       q_probs.data() + (size_t)k1 * sel_k,
                                       conf.data() + k1);
                    auto tb2_1 = std::chrono::steady_clock::now();
                    const double b2_ms = std::chrono::duration<double, std::milli>(tb2_1 - tb2_0).count();
                    const int k2_use = (adaptive && !force_chain)
                        ? policy.choose_block2_prefix(conf.data(), k1, conf.data() + k1, k2_cap, b2_ms, cost)
                        : k2_want;
                    for (int j = 0; j < k2_use; ++j) draft_is_suffix[(size_t)(k1 + j)] = 0;
                    k = k1 + k2_use;
                    used_chain_step = true;
                    chain_b2_steps += 1;
                    chain_b2_toks  += k2_use;
                    if (use_suffix && k2_use == k2_cap && k < k_cap) {
                        const int s_budget = std::min(suffix_ext_cap, k_cap - k);
                        auto sm = suffix.match_tail(draft_toks.data(), k, s_budget, /*min_match_n=*/3);
                        if (sm.num_draft > 0) {
                            const int s_take = adaptive
                                ? policy.choose_suffix_ext(conf.data(), k, sm.num_draft, sm.match_len, cost)
                                : sm.num_draft;
                            for (int j = 0; j < s_take; ++j) {
                                draft_toks[(size_t)(k + j)] = sm.tokens[(size_t)j];
                                draft_is_suffix[(size_t)(k + j)] = 1;
                            }
                            if (s_take > 0) {
                                k += s_take;
                                suffix_ext_steps += 1;
                                suffix_ext_toks  += s_take;
                            }
                        }
                    }
                }
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        const uint64_t rec0 = adaptive ? graph_records(engine) : 0;
        constexpr float kTreeMarginTh = 0.25f;
        const int m_ver = 1 + k;
        const bool use_tree_step = engine.has_tree_verify() && !do_sample && !io.structured &&
                                   !used_suffix_first_step && !used_chain_step &&
                                   k >= 3 && k <= 7 &&
                                   (pos + m_ver - 1) < engine.cfg_.qsa_index().first_sparse_pos() &&
                                   df.tree_d0_r2_ >= 0 && df.tree_d1_cond_ >= 0 &&
                                   df.tree_d0_margin_ < kTreeMarginTh;
        const int fork_idx = use_tree_step ? (m_ver - 2) : -1;
        v_toks[0] = cur_tok;
        v_pos[0] = pos;
        if (use_tree_step) {
            for (int d = 0; d < fork_idx - 1; ++d) {
                v_toks[1 + d] = draft_toks[d];
                v_pos[1 + d] = pos + 1 + d;
            }
            v_toks[fork_idx]     = df.tree_d0_r2_;
            v_pos[fork_idx]      = pos + 1;
            v_toks[fork_idx + 1] = df.tree_d1_cond_;
            v_pos[fork_idx + 1]  = pos + 2;
        } else {
            for (int d = 0; d < k; ++d) {
                v_toks[1 + d] = draft_toks[d];
                v_pos[1 + d] = pos + 1 + d;
            }
        }
        engine.set_tree_verify(use_tree_step);
        engine.forward_batch(v_toks.data(), v_pos.data(), m_ver, next_toks.data(),
                             /*compute_lm_head=*/true, nullptr, /*is_verify=*/true, /*compute_topk=*/use_gpu_topk);
        engine.set_tree_verify(false);
        std::optional<xe2::HostScope> accept_phase(std::in_place, xe2::HostPhase::Accept);
        int n_acc = 0;
        int bonus = 0;
        if (io.structured) {
            engine.read_all_logits(logits_host.data(), m_ver);
            const auto verdict = xe2::verify_structured_draft_tokens(sampler, logits_host.data(), vocab_size,
                draft_toks.data(), k, sp, *io.structured, eos_ids, io.thinking_budget.get());
            n_acc = verdict.accepted;
            bonus = verdict.bonus;
        } else if (!do_sample) {
            if (use_tree_step) {
                const int spine_k = fork_idx - 1;
                if (next_toks[0] == draft_toks[0]) {
                    while (n_acc < spine_k && next_toks[n_acc] == draft_toks[n_acc]) ++n_acc;
                    bonus = next_toks[n_acc];
                } else if (next_toks[0] == df.tree_d0_r2_) {
                    draft_toks[0] = df.tree_d0_r2_;
                    v_toks[1] = df.tree_d0_r2_;
                    n_acc = 1;
                    bonus = next_toks[fork_idx];
                    if (next_toks[fork_idx] == df.tree_d1_cond_) {
                        draft_toks[1] = df.tree_d1_cond_;
                        v_toks[2] = df.tree_d1_cond_;
                        n_acc = 2;
                        bonus = next_toks[fork_idx + 1];
                    }
                    engine.promote_tree_fork(pos, fork_idx, n_acc);
                } else {
                    n_acc = 0;
                    bonus = next_toks[0];
                }
            } else {
                while (n_acc < k && next_toks[n_acc] == draft_toks[n_acc]) ++n_acc;
                bonus = next_toks[n_acc];
            }
        } else {
            if (use_gpu_topk) engine.read_topk_logits(m_ver, 64, topk_vals.data(), topk_idxs.data());
            else engine.read_all_logits(logits_host.data(), m_ver);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                int repl = 0;
                bool accepted = false;
                if (draft_is_suffix[(size_t)d]) {
                    accepted = use_gpu_topk
                        ? sampler.verify_draft_token_topk(topk_vals.data() + (size_t)d * 64,
                              topk_idxs.data() + (size_t)d * 64, 64, draft_toks[d], sp, repl)
                        : sampler.verify_draft_token(logits_host.data() + (size_t)d * vocab_size,
                              vocab_size, draft_toks[d], sp, repl);
                } else {
                    const auto* ids = q_ids.data() + (size_t)d * sel_k;
                    const auto* probs = q_probs.data() + (size_t)d * sel_k;
                    accepted = use_gpu_topk
                        ? sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)d * 64,
                              topk_idxs.data() + (size_t)d * 64, 64, draft_toks[d], ids, probs, sel_k, sp, repl)
                        : sampler.verify_draft_token_dist(logits_host.data() + (size_t)d * vocab_size,
                              vocab_size, draft_toks[d], ids, probs, sel_k, sp, repl);
                }
                if (accepted) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = use_gpu_topk
                    ? sampler.sample_from_topk(topk_vals.data() + (size_t)k * 64, topk_idxs.data() + (size_t)k * 64, 64, sp)
                    : sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
        }
        accept_phase.reset();
        auto tv1 = std::chrono::steady_clock::now();
        const double step_verify_ms = std::chrono::duration<double, std::milli>(tv1 - td1).count();
        verify_ms += step_verify_ms;

        xe2::VerifyFeedback feedback;
        feedback.num_draft = k;
        feedback.num_accepted = n_acc;
        feedback.verify_ms = step_verify_ms;
        feedback.accepted_nodes[0] = 0;
        for (int d = 0; d < n_acc && d + 1 < xe2::kMaxDraftNodes; ++d) feedback.accepted_nodes[(size_t)d + 1] = d + 1;
        if constexpr (requires { engine.last_unique_experts_mean(); }) {
            feedback.unique_experts = engine.last_unique_experts_mean();
        }
        suffix.on_verify_result(feedback);
        // History for the next step's choices (adaptive K, the locality ceiling, the suffix cascade), updated before
        // the next step's propose or suffix lookup is submitted below.
        double step_rho = 0.0;
        if (adaptive) {
            policy.observe(k, n_acc);
            // 0 unless XE_ADAPTIVE_K_U=1 and the step has telemetry: then cost.observe sees the sample at rho = 1.
            step_rho = policy.observe_experts(m_ver, feedback.unique_experts);
        }
        if (!used_suffix_first_step) k_ceiling.observe(k, n_acc, policy.rho(), policy.rho_samples());
        if (used_suffix_first_step) cascade.observe_bypass(k, n_acc);
        else cascade.observe_gpu_step();
        static const bool log_verify_feedback_ue = xe2::env_flag_on("XE_LOG_UNIQUE_EXPERTS");
        if (log_verify_feedback_ue) {
            std::fprintf(stderr, "[VerifyFeedback] drafted=%d accepted=%d verify_ms=%.3f unique_experts=%d\n",
                         feedback.num_draft, feedback.num_accepted, feedback.verify_ms, feedback.unique_experts);
        }

        xe2::clamp_spec_accepted_tokens(draft_toks.data(), n_acc, bonus,
                                        (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
        if (io.thinking_budget && !io.structured) io.thinking_budget->apply_verify(draft_toks.data(), n_acc, bonus);
        const int n_commit = xe2::q4_dflash_commit_to_stop_enabled()
            ? xe2::q4_spec_commit_count(draft_toks.data(), n_acc, (int)gen.size(), max_tokens,
                                        [&](int t) { return stop_on_eos && is_eos(t); })
            : (1 + n_acc);
        engine.commit_verify(v_toks.data(), pos, n_commit, defer);
        df.ingest_context(pos, n_commit, 0, defer); // taps of the committed verify rows 0..n_commit-1
        df.commit_xedraft_history(pos, v_toks.data(), n_commit);

        // Update suffix index (~1 us) and IMMEDIATELY submit the next step's propose_submit() onto the
        // replay queue BEFORE CPU token emission / SSE streaming / live_state bookkeeping so GPU
        // [commit_verify -> ingest_context -> next propose] runs with ZERO host idle gap!
        if (use_suffix) {
            if (n_acc > 0) suffix.ingest(draft_toks.data(), (size_t)n_acc);
            suffix.ingest(&bonus, 1);
        }
        bool will_stop = false;
        int next_gen_n = (int)gen.size();
        for (int d = 0; d < n_acc && next_gen_n < max_tokens; ++d) {
            ++next_gen_n;
            if (stop_on_eos && is_eos(draft_toks[d])) { will_stop = true; break; }
        }
        if (!will_stop && next_gen_n < max_tokens) {
            ++next_gen_n;
            if (stop_on_eos && is_eos(bonus)) will_stop = true;
        }
        const int next_pos = pos + n_commit;
        const int next_rem = max_tokens - next_gen_n;
        const int next_k_cap = std::min({engine.cfg_.qsa_index().cap_verify_draft(next_pos, k_max),
                                         next_rem - 1, engine.max_seq_ - next_pos - 2});
        const int next_k_df = std::min(k_ceiling.cap(), next_k_cap);
        if (!will_stop && next_gen_n < max_tokens && next_pos < engine.max_seq_ && next_k_cap > 0) {
            if (const int sb = cascade.budget(next_k_cap, suffix_ext_cap); sb > 0) {
                auto sm = suffix.match_tail(nullptr, 0, sb, cascade.config().min_match_n);
                if (cascade.take(sm)) prefetched_suffix_first = sm;
            }
            if (prefetched_suffix_first.num_draft == 0 && defer && next_k_df > 0) {
                prefetched_eager = !df.propose_submit(bonus, next_pos, next_k_df);
                prefetched_propose = true;
                prefetched_k = next_k_df;
            }
        }
        auto tc1 = std::chrono::steady_clock::now();
        commit_ms += std::chrono::duration<double, std::milli>(tc1 - tv1).count();

        if (live_state && live_state->valid) {
            for (int cc = 0; cc < n_commit; ++cc) live_state->tokens.push_back(v_toks[cc]);
        }
        if (adaptive) {
            const double ms_d = std::chrono::duration<double, std::milli>(td1 - td0).count();
            const double ms_v = std::chrono::duration<double, std::milli>(tv1 - td1).count();
            const double ms_c = std::chrono::duration<double, std::milli>(tc1 - tv1).count();
            // A step that recorded a command list is not a timing sample; skip fixed_ms update on 0-draft / 2-block steps.
            if (graph_records(engine) == rec0) {
                const double fixed_obs = (used_suffix_first_step || used_chain_step) ? -1.0 : (ms_d + ms_c);
                cost.observe(m_ver, ms_v, fixed_obs, step_rho);
            }
        }
        if (k >= 1 && k < 16) k_hist[k] += 1;

        decode_steps += 1;
        total_drafted += k;
        if (k > 0) spec_rounds += 1;
        total_accepted += n_acc;
        for (int d = 0; d < k && d < 16; ++d) {
            if (d <= n_acc) reached[d] += 1;
            if (d < n_acc)  acc_d[d] += 1;
        }
        for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
            const int tok = draft_toks[d];
            gen.push_back(tok);
            const bool eos_tok = stop_on_eos && is_eos(tok);
            emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos);
            const bool hit_len = (int)gen.size() >= max_tokens;
            if (hit_eos || hit_len) {
                if (live_state && live_state->valid &&
                    xe2::q4_spec_live_slot_invalidate(n_commit, d, eos_tok, hit_eos && !eos_tok)) {
                    live_state->invalidate();
                }
                break;
            }
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            const bool eos_tok = stop_on_eos && is_eos(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            if (hit_eos && !eos_tok && live_state && live_state->valid) {
                live_state->invalidate();
            }
        }
        pos = next_pos;
        cur_tok = bonus;
    }
    if (prefetched_propose && !prefetched_eager) df.sync_propose();
    if (defer) engine.drain_deferred(); // the last step's commit / ingest
    auto t_dec1 = std::chrono::steady_clock::now();
    xe2::host_profile_report("decode");
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens, spec_rounds);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit+ingest=%.2fms | by_d:",
                        k_max, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < k_max && d < 16; ++d) {
                if (reached[d] > 0 || d < k_df_max) {
                    std::printf(" d%d=%d/%d(%.0f%%)", d, acc_d[d], reached[d],
                                reached[d] > 0 ? 100.0 * acc_d[d] / reached[d] : 0.0);
                }
            }
            if (suffix_first_steps > 0 || suffix_ext_steps > 0 || chain_b2_steps > 0) {
                std::printf(" | ext: suf1=%d(%dt) suf_ext=%d(%dt) chain2=%d(%dt)",
                            suffix_first_steps, suffix_first_toks,
                            suffix_ext_steps, suffix_ext_toks,
                            chain_b2_steps, chain_b2_toks);
            }
            if (cascade.config().backoff) {
                std::printf(" | suffix-cascade: K_skip=%d standdowns=%d", cascade.config().min_match_n,
                            cascade.standdowns());
            }
            if (k_df_full > k_df_max) {
                std::printf(" | locality-K: %d..%d lifts=%d now=%d rho=%.2f", k_df_max, k_df_full, k_ceiling.lifts(),
                            k_ceiling.cap(), policy.rho());
            }
            std::printf("]");
        }
        std::printf("\n");
        if (adaptive && total_drafted > 0) {
            // drafted= above counts verified drafts; every step drafted k_cap.
            int k_steps = 0;
            for (int kk = 1; kk <= k_max && kk < 16; ++kk) k_steps += k_hist[kk];
            std::printf("[dflash-adaptive-k] avg_k=%.2f k_hist:", (double)total_drafted / std::max(1, k_steps));
            for (int kk = 1; kk <= k_max && kk < 16; ++kk) {
                if (k_hist[kk] > 0 || kk <= k_df_max) std::printf(" k%d=%d", kk, k_hist[kk]);
            }
            std::printf(" | ema_acc:");
            for (int d = 0; d < k_max && d < 16; ++d) {
                if (reached[d] > 0 || d < k_df_max) std::printf(" d%d=%.2f", d, policy.ema_acc(d));
            }
            std::printf(" | ver_ms:");
            // (n) = timing samples behind each entry; below 3 the entry comes from the prior or from neighbours.
            for (int m = 2; m <= k_max + 1 && m <= xe2::Qwen4VerifyCost::kMaxM; ++m) {
                if (cost.samples(m) > 0 || m <= k_df_max + 1) std::printf(" m%d=%.2f(%d)", m, cost.ver_ms(m), cost.samples(m));
            }
            std::printf(" fixed=%.2f\n", cost.fixed_ms());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

template <typename EngineT>
static int run_qwen4_any(EngineT& engine, xe2::Qwen4DFlash2Drafter* dflash, int dflash_k, int suffix_k,
                         const std::vector<int>& prompt, int prefill_chunk, int max_tokens, int mtp_k,
                         bool stop_on_eos, const std::set<int>& eos_ids, const xe2::SamplingParams& sp,
                         const std::string& dump_logits_path, const SessionIO& io = {},
                         xe2::Q4PrefixCache* prefix_cache = nullptr,
                         xe2::Q4LiveSlotState* live_state = nullptr,
                         Qwen4PromptVision* vision = nullptr,
                         int system_prefix_tokens = 0,
                         int prefill_layer_slice = 0,
                         int dflash_k_full = 0,
                         int solospec_k = 0,
                         xe2::pd::PdPrefillClient* pd_client = nullptr,
                         uint32_t pd_model_hash32 = 0) {
    // CLI fails closed in run_main if --dflash has sampled top_k outside 1..64.
    // For HTTP requests (io.quiet) that explicitly pass top_k=0 or top_k>64, stay on DFlash-2 using
    // exact full-vocab Leviathan rejection sampling (never silently falling back to serial decode or
    // distorting the requested distribution), and log a per-request note.
    if (dflash && io.quiet && !io.structured && sp.temperature > 0.0f && !sp.has_penalties() &&
        !sp.reports_logprobs() && (sp.top_k < 1 || sp.top_k > 64)) {
        std::fprintf(stderr,
            "[dflash] note: sampled HTTP request has top_k=%d (outside GPU top-64 fast path); "
            "verifying via exact full-vocab Leviathan rejection sampling (pass top_k in 1..64 for fast GPU top-k)\n",
            sp.top_k);
    }
    if (dflash && xe2::structured_spec_allowed(io.structured) && !sp.reports_logprobs()) {
        return run_qwen4_dflash2_session(engine, *dflash, prompt, prefill_chunk, max_tokens, dflash_k, suffix_k,
                                         stop_on_eos, eos_ids, sp, dump_logits_path, io, prefix_cache, live_state,
                                         vision, system_prefix_tokens, prefill_layer_slice, dflash_k_full);
    }
    return run_qwen4_session(engine, prompt, prefill_chunk, max_tokens, mtp_k, stop_on_eos, eos_ids, sp,
                             dump_logits_path, io, prefix_cache, live_state, vision, system_prefix_tokens,
                             prefill_layer_slice, suffix_k, solospec_k, pd_client, pd_model_hash32);
}


static uint16_t eval_f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
}

static void eval_write_f16_rows(std::ofstream& ofs, const float* src, std::vector<uint16_t>& tmp, size_t n) {
    for (size_t i = 0; i < n; ++i) tmp[i] = eval_f32_to_f16(src[i]);
    ofs.write(reinterpret_cast<const char*>(tmp.data()), (std::streamsize)(n * sizeof(uint16_t)));
}

template <typename EngineT, typename StepFn, typename ResetFn, typename PrefillFn>
static int run_eval_seq_logits_impl(EngineT& engine, const std::string& in_path, const std::string& out_path,
                                    int prefill_split, int prefill_chunk,
                                    StepFn&& step, ResetFn&& reset, PrefillFn&& prefill_step) {
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open --eval-seq-logits input: " + in_path);
    int32_t hdr[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int S = hdr[0], L = hdr[1];
    if (S <= 0 || L <= 0) throw std::runtime_error("--eval-seq-logits invalid shape");
    if (prefill_split < 0 || prefill_split >= L) {
        throw std::runtime_error("--eval-prefill-split must satisfy 0 < P < input L");
    }
    if (prefill_split > 0 && prefill_chunk <= 0) throw std::runtime_error("--eval-prefill-split needs a positive prefill chunk");
    std::vector<int32_t> ids((size_t)S * L);
    ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
    if (!ifs) throw std::runtime_error("--eval-seq-logits truncated input");
    const int V = engine.cfg_.vocab_size;
    const int Lout = L - prefill_split;
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open --eval-seq-logits output: " + out_path);
    int32_t ohdr[3] = {S, Lout, V};
    ofs.write(reinterpret_cast<const char*>(ohdr), sizeof(ohdr));

    std::vector<int> pos_buf((size_t)std::max(8, prefill_chunk)), out_tok(8);
    std::vector<float> lg_f32((size_t)8 * V);
    std::vector<uint16_t> lg_f16((size_t)8 * V);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < S; ++s) {
        reset();
        const int* seq = ids.data() + (size_t)s * L;
        for (int p0 = 0; p0 < prefill_split; p0 += prefill_chunk) {
            const int ch = std::min(prefill_chunk, prefill_split - p0);
            for (int i = 0; i < ch; ++i) pos_buf[(size_t)i] = p0 + i;
            prefill_step(seq + p0, pos_buf.data(), ch);
        }
        for (int p0 = prefill_split; p0 < L; p0 += 8) {
            int ch = std::min(8, L - p0);
            for (int i = 0; i < ch; ++i) pos_buf[(size_t)i] = p0 + i;
            step(seq + p0, pos_buf.data(), ch, out_tok.data(), lg_f32.data());
            eval_write_f16_rows(ofs, lg_f32.data(), lg_f16, (size_t)ch * V);
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (prefill_split > 0) {
        std::printf("[eval-seq-logits] S=%d L=%d P=%d scored_L=%d V=%d -> %s in %.2fs\n",
                    S, L, prefill_split, Lout, V, out_path.c_str(), dt);
    } else {
        std::printf("[eval-seq-logits] S=%d L=%d V=%d -> %s in %.2fs\n", S, L, V, out_path.c_str(), dt);
    }
    return 0;
}

template <typename EngineT, typename PrefillFn, typename ReadRowsFn, typename ResetFn>
static int run_eval_prefill_logits_impl(EngineT& engine, const std::string& in_path, const std::string& out_path,
                                        int prefill_chunk, PrefillFn&& prefill_step, ReadRowsFn&& read_rows, ResetFn&& reset) {
    if (prefill_chunk <= 0) throw std::runtime_error("--eval-prefill-logits needs a positive prefill chunk");
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open --eval-prefill-logits input: " + in_path);
    int32_t hdr[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int S = hdr[0], L = hdr[1];
    if (S <= 0 || L <= 0) throw std::runtime_error("--eval-prefill-logits invalid shape");
    std::vector<int32_t> ids((size_t)S * L);
    ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
    if (!ifs) throw std::runtime_error("--eval-prefill-logits truncated input");
    const int V = engine.cfg_.vocab_size;
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open --eval-prefill-logits output: " + out_path);
    int32_t ohdr[3] = {S, L, V};
    ofs.write(reinterpret_cast<const char*>(ohdr), sizeof(ohdr));

    constexpr int kScoreRows = 8;
    std::vector<int> pos_buf((size_t)prefill_chunk);
    std::vector<float> lg_f32((size_t)kScoreRows * V);
    std::vector<uint16_t> lg_f16((size_t)kScoreRows * V);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < S; ++s) {
        reset();
        const int* seq = ids.data() + (size_t)s * L;
        for (int p0 = 0; p0 < L; p0 += prefill_chunk) {
            const int ch = std::min(prefill_chunk, L - p0);
            for (int i = 0; i < ch; ++i) pos_buf[(size_t)i] = p0 + i;
            prefill_step(seq + p0, pos_buf.data(), ch);
            for (int row0 = 0; row0 < ch; row0 += kScoreRows) {
                const int rows = std::min(kScoreRows, ch - row0);
                read_rows(row0, rows, lg_f32.data());
                eval_write_f16_rows(ofs, lg_f32.data(), lg_f16, (size_t)rows * V);
            }
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[eval-prefill-logits] S=%d L=%d V=%d chunk=%d -> %s in %.2fs\n",
                S, L, V, prefill_chunk, out_path.c_str(), dt);
    return 0;
}

template <typename EngineT>
static int run_qwen4_eval_seq_logits(EngineT& engine, const std::string& in_path, const std::string& out_path,
                                     int prefill_split, int prefill_chunk) {
    return run_eval_seq_logits_impl(engine, in_path, out_path, prefill_split, prefill_chunk,
        [&](const int* toks, const int* pos, int rows, int* out, float* logits) {
            engine.forward_batch(toks, pos, rows, out, /*compute_lm_head=*/true, nullptr,
                                 /*is_verify=*/true, /*compute_topk=*/false);
            engine.read_all_logits(logits, rows);
            engine.commit_verify(toks, pos[0], rows);
        },
        [&] { engine.reset_state(); },
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/false);
        });
}

static int run_qwen4_eval_prefill_logits(xe2::Qwen4Engine& engine, const std::string& in_path, const std::string& out_path,
                                         int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*is_verify=*/false, /*compute_topk=*/false);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [&] { engine.reset_state(); });
}

static int run_qwen3_eval_seq_logits(xe2::Qwen3HybridEngine& engine, const std::string& in_path, const std::string& out_path,
                                     int prefill_split, int prefill_chunk) {
    return run_eval_seq_logits_impl(engine, in_path, out_path, prefill_split, prefill_chunk,
        [&](const int* toks, const int* pos, int rows, int* out, float* logits) {
            engine.forward_batch(toks, pos, rows, out, /*compute_lm_head=*/true, nullptr, /*is_verify=*/true);
            engine.read_all_logits(logits, rows);
            engine.commit_gdn_state(pos[0], rows);
        },
        [&] { engine.reset_state(); },
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr, /*is_verify=*/false);
        });
}

static int run_qwen3_eval_prefill_logits(xe2::Qwen3HybridEngine& engine, const std::string& in_path, const std::string& out_path,
                                         int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr, /*is_verify=*/false);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [&] { engine.reset_state(); });
}

static int run_gemma4_eval_seq_logits(xe2::Gemma4Engine& engine, const std::string& in_path, const std::string& out_path,
                                      int prefill_split, int prefill_chunk) {
    return run_eval_seq_logits_impl(engine, in_path, out_path, prefill_split, prefill_chunk,
        [&](const int* toks, const int* pos, int rows, int* out, float* logits) {
            // m_invariant keeps every row on the decode-invariant kernel path, so logits do not depend
            // on whether the row was reached alone or as one row of the 8-row evaluation batch.
            engine.forward_batch(toks, pos, rows, out, /*compute_lm_head=*/true, nullptr,
                                 /*force_prefill_w4a8=*/false, /*m_invariant=*/true);
            engine.read_all_logits(logits, rows);
        },
        [] {},
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*force_prefill_w4a8=*/false, /*m_invariant=*/false);
        });
}

static int run_gemma4_eval_prefill_logits(xe2::Gemma4Engine& engine, const std::string& in_path, const std::string& out_path,
                                          int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr,
                                 /*force_prefill_w4a8=*/false, /*m_invariant=*/false);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [] {});
}

static int run_llama_eval_prefill_logits(xe2::LlamaDenseEngine& engine, const std::string& in_path, const std::string& out_path,
                                         int prefill_chunk) {
    return run_eval_prefill_logits_impl(engine, in_path, out_path, prefill_chunk,
        [&](const int* toks, const int* pos, int rows) {
            engine.forward_batch(toks, pos, rows, nullptr, /*compute_lm_head=*/false, nullptr);
        },
        [&](int row0, int rows, float* dst) { engine.read_prefill_logits_rows(row0, rows, dst); },
        [] {});
}

using Glm5LineageCache = xe2::LineagePrefixCache<xe2::Glm5NextPipeline::PrefixSnap>;
using DsLineageCache = xe2::LineagePrefixCache<xe2::DeepseekV41Pipeline::PrefixSnap>;
using NcLineageCache = xe2::LineagePrefixCache<xe2::NemoChonkPipeline::PrefixSnap>;
using MuseLineageCache = xe2::LineagePrefixCache<xe2::MuseGlimmerPipeline::PrefixSnap>;

// Mistral 5 / NemoChonk session (Nano 95B-A7B & Flash 422B-A24B): lineage prefix cache + Depth-3 MoE MTP
// (exact greedy ndiff=0 and lossless sampled rejection sampling via glm5_spec_decode).
static int run_nemochonk_session(xe2::NemoChonkPipeline& pipe,
                                 const std::vector<int>& prompt,
                                 int max_tokens,
                                 int mtp_k,
                                 int prefill_chunk,
                                 bool stop_on_eos,
                                 const std::set<int>& eos_ids,
                                 const xe2::SamplingParams& sp,
                                 const std::string& dump_logits_path,
                                 const SessionIO& io = {},
                                 NcLineageCache* prefix_cache = nullptr,
                                 int system_prefix_tokens = 0,
                                 int think_open_id = -1) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab = pipe.config().vocab_size;
    const int max_seq = pipe.max_seq_len();
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1 || n_prompt >= max_seq) {
        throw std::runtime_error("nemochonk: prompt must be 1.." + std::to_string(max_seq - 1) + " tokens");
    }
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool want_logits = do_sample || !dump_logits_path.empty();
    const bool spec_on = (mtp_k > 0) && pipe.has_mtp() &&
                         xe2::glm5_spec_request_ok(io.structured != nullptr, (bool)io.thinking_budget, sp.reports_logprobs());
    const bool want_mtp = spec_on;
    xe2::Glm5SpecPlan plan;
    plan.mode = xe2::Glm5SoloMode::Off;
    plan.solo_k = 0;
    plan.mtp_k = want_mtp ? mtp_k : 0;

    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();

    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    PrefixCacheResult pc_res = (prefix_cache && prefix_cache->enabled()) ? PrefixCacheResult::Miss : PrefixCacheResult::Disabled;
    bool cache_committed = false;
    struct CacheFailClosed {
        NcLineageCache* pc;
        bool* ok;
        ~CacheFailClosed() {
            if (pc && !(*ok)) pc->invalidate_all();
        }
    } cache_guard{prefix_cache, &cache_committed};

    if (prefix_cache && prefix_cache->enabled()) {
        xe2::NemoChonkPipeline::PrefixSnap snap;
        auto m = prefix_cache->match_and_prepare(prompt, want_mtp, &snap);
        cached_tokens = m.matched_len;
        miss_pos = m.miss_pos;
        miss_reason = m.miss_reason;
        if (m.kind == NcLineageCache::MatchKind::Live) {
            pc_res = PrefixCacheResult::Live;
        } else if (m.kind == NcLineageCache::MatchKind::Snapshot) {
            pipe.restore_prefix_snapshot(snap);
            pc_res = PrefixCacheResult::Snapshot;
        }
    }

    const std::vector<int32_t> p32(prompt.begin(), prompt.end());
    auto abort_cb = [&]() { return io.should_abort(); };
    const xe2::LineageBreakpoints bp = xe2::plan_lineage_breakpoints(
        prompt, cached_tokens, system_prefix_tokens, think_open_id,
        prefix_cache && prefix_cache->enabled() && prefix_cache->max_bytes() > 0);
    int cur_pos = cached_tokens;
    auto run_checkpoint_seg = [&](int target_pos) -> bool {
        if (target_pos <= cur_pos) return true;
        std::vector<int32_t> sub(p32.begin(), p32.begin() + target_pos);
        const int rc = pipe.prefill_from(sub, cur_pos, prefill_chunk, nullptr, want_mtp, abort_cb, /*skip_output=*/true);
        if (rc < 0 && io.should_abort()) return false;
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + target_pos),
                                        want_mtp, sb, std::move(snap));
        cur_pos = target_pos;
        return true;
    };
    if (bp.system_pos > cur_pos && !run_checkpoint_seg(bp.system_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.pre_think_pos > cur_pos && !run_checkpoint_seg(bp.pre_think_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    int tok = pipe.prefill_from(p32, cur_pos, prefill_chunk, want_logits ? &logits : nullptr,
                                want_mtp, abort_cb, /*skip_output=*/false);
    if (tok < 0 && io.should_abort()) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.capture_prompt_end) {
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(prompt, want_mtp, sb, std::move(snap));
    }
    const int first_argmax = tok;
    tok = budgeted_token(io, [&] {
        return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                         : tok;
    });
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits.data()), (size_t)vocab * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab, dump_logits_path.c_str());
    }
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f min_p=%.4f top_k=%d seed=%llu (%s)\n", sp.temperature, sp.top_p,
                    sp.min_p, sp.top_k, (unsigned long long)sp.seed, do_sample ? "sampled" : "greedy");
        std::printf("[prefill] %d tokens (%d cached) in %.2f ms (%.1f tok/s), first_tok=%d\n", n_prompt, cached_tokens,
                    prefill_ms, std::max(1, n_prompt - cached_tokens) * 1000.0 / std::max(0.001, prefill_ms), tok);
    }
    std::vector<int> gen{tok};
    std::vector<int> kv_tokens(prompt.begin(), prompt.end());
    bool hit_eos = false;
    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
    int pos = n_prompt;
    auto t1 = std::chrono::steady_clock::now();
    int steps = 0;
    xe2::Glm5SpecStats spec_stats;
    // Exact GPU Top-64 / Min-P sampling certificate (512x less D2H + 1000x less CPU work; automatic exact fallback!):
    const bool gpu_topk_eligible = do_sample && !io.structured && !io.thinking_budget &&
                                   !sp.has_penalties() && !sp.reports_logprobs() &&
                                   sp.suppressed_token_id < 0 && sp.temperature > 0.0f &&
                                   ((sp.top_k > 0 && sp.top_k <= xe2::NemoChonkTopKRow::kShardK) || sp.min_p > 0.0f);
    auto topk_row_is_exact = [&](const xe2::NemoChonkTopKRow& row) -> bool {
        if (!gpu_topk_eligible || row.count <= 0) return false;
        if (sp.top_k > 0 && sp.top_k <= xe2::NemoChonkTopKRow::kShardK) return true;
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < row.count; ++i) {
            if (std::isfinite(row.val[i]) && row.val[i] > mx) mx = row.val[i];
        }
        if (!std::isfinite(mx) || !std::isfinite(row.tail_bound)) return false;
        const float cutoff = mx - 30.0f * sp.temperature;
        const float thresh = std::max(cutoff, mx + sp.temperature * std::log(sp.min_p));
        return row.tail_bound < thresh;
    };
    if (spec_on) {
        struct Target {
            xe2::NemoChonkPipeline& p;
            std::vector<int>& kv;
            int forward(const std::vector<int32_t>& t, int at, std::vector<float>* l, bool all) {
                const int r = p.forward(t, at, l, all);
                kv.resize((size_t)at);
                for (int32_t id : t) kv.push_back((int)id);
                return r;
            }
            void rollback(int keep) {
                p.rollback(keep);
                if (keep >= 0 && (size_t)keep < kv.size()) kv.resize((size_t)keep);
            }
        } target{pipe, kv_tokens};
        xe2::Glm5SpecConfig cfg;
        cfg.plan = plan;
        cfg.max_tokens = max_tokens;
        cfg.max_seq = max_seq;
        cfg.vocab = vocab;
        cfg.greedy = !do_sample;
        cfg.eos = &eos_ids;
        cfg.abort = [&]() { return io.should_abort(); };
        auto pick = [&](const float* row) { return sampler.sample_one(row, vocab, sp); };
        auto emit = [&](int t, bool& hit) { emit_token_if_cb(io, t, hit, is_eos(t), stop_on_eos, nullptr); };
        // Zero-full-vocab-D2H multi-row GPU argmax for greedy MTP verify (32 bytes D2H vs 4.2 MiB!)
        cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
            pipe.forward_argmax_rows(t, at, out_toks);
            kv_tokens.resize((size_t)at);
            for (int32_t id : t) kv_tokens.push_back((int)id);
        };
        if (do_sample) {
            if (gpu_topk_eligible) {
                cfg.mtp_propose_dist = [&](const std::vector<int32_t>& hist, int p, int k_req,
                                           std::vector<int32_t>& out_d, std::vector<std::vector<int>>& q_ids,
                                           std::vector<std::vector<float>>& q_probs) {
                    auto sample_tk = [&](const xe2::NemoChonkTopKRow& row, std::vector<int>& ids, std::vector<float>& probs) {
                        if (topk_row_is_exact(row)) {
                            return sampler.sample_topk_with_probs(row.val, row.idx, row.count, sp, ids, probs);
                        }
                        std::vector<float> full_row;
                        pipe.read_last_logits_row(0, full_row);
                        return sampler.sample_with_probs(full_row.data(), vocab, sp, ids, probs);
                    };
                    return pipe.mtp_propose_sampled_topk(hist, p, k_req, sample_tk, out_d, q_ids, q_probs);
                };
                cfg.serial_sample_fast = [&](const std::vector<int32_t>& t, int at) -> int {
                    std::vector<xe2::NemoChonkTopKRow> rows;
                    pipe.forward_topk(t, at, false, rows);
                    kv_tokens.resize((size_t)at);
                    for (int32_t id : t) kv_tokens.push_back((int)id);
                    if (!rows.empty() && topk_row_is_exact(rows[0])) {
                        return sampler.sample_from_topk(rows[0].val, rows[0].idx, rows[0].count, sp);
                    }
                    std::vector<float> full_row;
                    pipe.read_last_logits_row(0, full_row);
                    return sampler.sample_one(full_row.data(), vocab, sp);
                };
                cfg.verify_dist_fast = [&](const std::vector<int32_t>& t, int at, const int* drafts, int k,
                                           const std::vector<std::vector<int>>& q_ids,
                                           const std::vector<std::vector<float>>& q_probs,
                                           int& out_acc, int& out_bonus) {
                    std::vector<xe2::NemoChonkTopKRow> rows;
                    pipe.forward_topk(t, at, true, rows);
                    kv_tokens.resize((size_t)at);
                    for (int32_t id : t) kv_tokens.push_back((int)id);
                    out_acc = 0;
                    out_bonus = 0;
                    bool rejected = false;
                    std::vector<float> full_row;
                    for (int d = 0; d < k; ++d) {
                        int repl = 0;
                        bool ok = false;
                        if (topk_row_is_exact(rows[(size_t)d])) {
                            ok = sampler.verify_draft_token_dist_topk(
                                rows[(size_t)d].val, rows[(size_t)d].idx, rows[(size_t)d].count,
                                drafts[d], q_ids[(size_t)d].data(), q_probs[(size_t)d].data(),
                                (int)q_ids[(size_t)d].size(), sp, repl);
                        } else {
                            pipe.read_last_logits_row(d, full_row);
                            ok = sampler.verify_draft_token_dist(
                                full_row.data(), vocab, drafts[d], q_ids[(size_t)d].data(),
                                q_probs[(size_t)d].data(), (int)q_ids[(size_t)d].size(), sp, repl);
                        }
                        if (ok) {
                            if (eos_ids.count(drafts[d])) {
                                out_bonus = drafts[d];
                                rejected = true;
                                break;
                            }
                            ++out_acc;
                        } else {
                            out_bonus = repl;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        if (topk_row_is_exact(rows[(size_t)k])) {
                            out_bonus = sampler.sample_from_topk(rows[(size_t)k].val, rows[(size_t)k].idx,
                                                                 rows[(size_t)k].count, sp);
                        } else {
                            pipe.read_last_logits_row(k, full_row);
                            out_bonus = sampler.sample_one(full_row.data(), vocab, sp);
                        }
                    }
                };
            } else {
                cfg.mtp_propose_dist = [&](const std::vector<int32_t>& hist, int p, int k_req,
                                           std::vector<int32_t>& out_d, std::vector<std::vector<int>>& q_ids,
                                           std::vector<std::vector<float>>& q_probs) {
                    auto sample_fn = [&](const float* row, int v, std::vector<int>& ids, std::vector<float>& probs) {
                        return sampler.sample_with_probs(row, v, sp, ids, probs);
                    };
                    return pipe.mtp_propose_sampled(hist, p, k_req, sample_fn, out_d, q_ids, q_probs);
                };
            }
            cfg.verify_dist = [&](const float* row, int draft_tok, const int* q_ids, const float* q_probs,
                                  int n_q, int& repl) {
                return sampler.verify_draft_token_dist(row, vocab, draft_tok, q_ids, q_probs, n_q, sp, repl);
            };
        }
        spec_stats = xe2::glm5_spec_decode(target, pipe, pick, emit, cfg, prompt, gen, hit_eos, first_argmax);
        steps = (int)spec_stats.steps();
    } else {
        std::vector<xe2::NemoChonkTopKRow> tk_rows;
        while (!hit_eos && (int)gen.size() < max_tokens && pos < max_seq) {
            if (io.should_abort()) { hit_eos = true; break; }
            const int prev = tok;
            if (gpu_topk_eligible) {
                pipe.forward_topk({(int32_t)tok}, pos, false, tk_rows);
                kv_tokens.push_back(prev);
                if (!tk_rows.empty() && topk_row_is_exact(tk_rows[0])) {
                    tok = sampler.sample_from_topk(tk_rows[0].val, tk_rows[0].idx, tk_rows[0].count, sp);
                } else {
                    pipe.read_last_logits_row(0, logits);
                    tok = sampler.sample_one(logits.data(), vocab, sp);
                }
            } else {
                tok = pipe.forward({(int32_t)tok}, pos, do_sample ? &logits : nullptr);
                kv_tokens.push_back(prev);
                tok = budgeted_token(io, [&] {
                    return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                                     : tok;
                });
            }
            ++pos;
            ++steps;
            gen.push_back(tok);
            emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    if (prefix_cache && prefix_cache->enabled() && !io.should_abort()) {
        prefix_cache->set_live(std::move(kv_tokens), want_mtp);
        cache_committed = true;
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = gen_after_first > 0 && dec_ms > 0.0 ? gen_after_first * 1000.0 / dec_ms : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, (int)spec_stats.drafted, (int)spec_stats.accepted,
               cached_tokens, (int)spec_stats.rounds);
    if (io.stats) {
        io.stats->prefix_result = pc_res;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s\n", gen_after_first, steps, dec_ms, tok_s);
        if (spec_on) {
            const std::string summary = xe2::glm5_spec_summary(plan, spec_stats, pipe.mtp_stats());
            std::fputs(summary.c_str(), stdout);
        }
        const std::string tstats = pipe.tier_stats();
        if (!tstats.empty() && tstats.find("vram=") != std::string::npos) {
            std::printf("[tiers] %s\n", tstats.c_str());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Pair encoded Muse Glimmer images 1:1 with contiguous <|patch|> runs in `prompt` (fail-closed on any mismatch).
static xe2::MuseGlimmerVisionContext align_muse_glimmer_vision_spans(
    int patch_id,
    const std::vector<int>& prompt,
    const std::vector<xe2::MuseGlimmerImageInput>& encoded) {
    xe2::MuseGlimmerVisionContext vctx;
    if (encoded.empty()) return vctx;
    size_t img_idx = 0;
    for (size_t pos = 0; pos < prompt.size();) {
        if (prompt[pos] != patch_id) {
            ++pos;
            continue;
        }
        size_t run_end = pos;
        while (run_end < prompt.size() && prompt[run_end] == patch_id) ++run_end;
        const int run_len = (int)(run_end - pos);
        if (img_idx >= encoded.size()) {
            throw std::runtime_error("Muse Glimmer vision alignment failed: more <|patch|> runs in prompt than images (" +
                                     std::to_string(encoded.size()) + ")");
        }
        const auto& enc = encoded[img_idx];
        if (run_len != enc.num_tokens) {
            throw std::runtime_error("Muse Glimmer vision alignment failed for image " + std::to_string(img_idx) +
                                     ": prompt has " + std::to_string(run_len) +
                                     " <|patch|> tokens but encoder produced " + std::to_string(enc.num_tokens));
        }
        vctx.spans.push_back({(int)pos, enc.num_tokens, enc.embeds_bf16.data()});
        ++img_idx;
        pos = run_end;
    }
    if (img_idx != encoded.size()) {
        throw std::runtime_error("Muse Glimmer vision alignment failed: prompt has " + std::to_string(img_idx) +
                                 " <|patch|> runs for " + std::to_string(encoded.size()) + " images");
    }
    return vctx;
}

static xe2::MuseGlimmerVisionContext build_muse_glimmer_vision_context(
    xe2::MuseGlimmerVisionEncoder* encoder,
    const std::vector<int>& prompt,
    const std::vector<RequestImage>& images,
    std::vector<xe2::MuseGlimmerImageInput>& encoded_storage) {
    encoded_storage.clear();
    if (images.empty()) return {};
    if (!encoder) {
        throw std::runtime_error("Multimodal request received but Muse Glimmer vision encoder is not loaded");
    }
    encoded_storage.reserve(images.size());
    const size_t hidden = (size_t)encoder->out_hidden_size();
    for (size_t i = 0; i < images.size(); ++i) {
        auto enc = encoder->encode_image(images[i].bytes.data(), images[i].bytes.size());
        if (enc.num_tokens <= 0 || enc.embeds_bf16.size() != (size_t)enc.num_tokens * hidden) {
            throw std::runtime_error("Muse Glimmer vision encode produced invalid embedding shape for image " +
                                     std::to_string(i));
        }
        encoded_storage.push_back(std::move(enc));
    }
    return align_muse_glimmer_vision_spans(encoder->image_token_id(), prompt, encoded_storage);
}

// Meta Muse Glimmer 1.5 session (30B dense hybrid SWA-2048/Global-NoPE + DFlash-2 assistant):
// lineage prefix caching (ndiff=0), GPU Top-64 exact sampling, ThinkingBudget, native vision, and DFlash-2 K=1..15.
static int run_muse_glimmer_session(xe2::MuseGlimmerPipeline& pipe,
                                    const std::vector<int>& prompt,
                                    int max_tokens,
                                    int dflash_k,
                                    int prefill_chunk,
                                    bool stop_on_eos,
                                    const std::set<int>& eos_ids,
                                    const xe2::SamplingParams& sp,
                                    const std::string& dump_logits_path,
                                    const SessionIO& io = {},
                                    MuseLineageCache* prefix_cache = nullptr,
                                    int system_prefix_tokens = 0,
                                    int think_open_id = -1,
                                    const xe2::MuseGlimmerVisionContext* vision = nullptr) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab = pipe.config().vocab_size;
    const int max_seq = pipe.max_seq_len();
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1 || n_prompt >= max_seq) {
        throw std::runtime_error("muse_glimmer: prompt must be 1.." + std::to_string(max_seq - 1) + " tokens");
    }
    const bool has_vision = (vision != nullptr && vision->active());
    if (has_vision) {
        // Different images of the same resolution share identical <|patch|> token IDs; bypass and invalidate
        // lineage prefix caching so KV from one image is never restored for another image or text turn.
        if (prefix_cache && prefix_cache->enabled()) prefix_cache->invalidate_all();
        prefix_cache = nullptr;
        pipe.reset();
    }
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool want_logits = do_sample || !dump_logits_path.empty();
    const bool spec_on = (dflash_k > 0) && pipe.has_dflash() &&
                         !io.structured && !io.thinking_budget &&
                         !sp.reports_logprobs() && !sp.has_penalties() &&
                         sp.suppressed_token_id < 0;

    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();

    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    PrefixCacheResult pc_res = (prefix_cache && prefix_cache->enabled()) ? PrefixCacheResult::Miss : PrefixCacheResult::Disabled;
    bool cache_committed = false;
    struct CacheFailClosed {
        MuseLineageCache* pc;
        bool* ok;
        ~CacheFailClosed() {
            if (pc && !(*ok)) pc->invalidate_all();
        }
    } cache_guard{prefix_cache, &cache_committed};

    if (prefix_cache && prefix_cache->enabled()) {
        xe2::MuseGlimmerPipeline::PrefixSnap snap;
        auto m = prefix_cache->match_and_prepare(prompt, spec_on, &snap);
        cached_tokens = m.matched_len;
        miss_pos = m.miss_pos;
        miss_reason = m.miss_reason;
        if (m.kind == MuseLineageCache::MatchKind::Live) {
            pc_res = PrefixCacheResult::Live;
        } else if (m.kind == MuseLineageCache::MatchKind::Snapshot) {
            pipe.restore_prefix_snapshot(snap);
            pc_res = PrefixCacheResult::Snapshot;
        } else {
            pipe.reset_kv();
        }
    }

    const std::vector<int32_t> p32(prompt.begin(), prompt.end());
    auto abort_cb = [&]() { return io.should_abort(); };
    const xe2::LineageBreakpoints bp = xe2::plan_lineage_breakpoints(
        prompt, cached_tokens, system_prefix_tokens, think_open_id,
        prefix_cache && prefix_cache->enabled() && prefix_cache->max_bytes() > 0);
    int cur_pos = cached_tokens;
    auto run_checkpoint_seg = [&](int target_pos) -> bool {
        if (target_pos <= cur_pos) return true;
        std::vector<int32_t> sub(p32.begin(), p32.begin() + target_pos);
        const int rc = pipe.prefill_from(sub, cur_pos, prefill_chunk, nullptr, spec_on, abort_cb, /*skip_output=*/true,
                                         has_vision ? vision : nullptr);
        if (rc < 0 && io.should_abort()) return false;
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + target_pos),
                                        spec_on, sb, std::move(snap));
        cur_pos = target_pos;
        return true;
    };
    if (bp.system_pos > cur_pos && !run_checkpoint_seg(bp.system_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.pre_think_pos > cur_pos && !run_checkpoint_seg(bp.pre_think_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    int tok = pipe.prefill_from(p32, cur_pos, prefill_chunk, want_logits ? &logits : nullptr,
                                spec_on, abort_cb, /*skip_output=*/false,
                                has_vision ? vision : nullptr);
    if (tok < 0 && io.should_abort()) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.capture_prompt_end) {
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(prompt, spec_on, sb, std::move(snap));
    }
    tok = budgeted_token(io, [&] {
        return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                         : tok;
    });
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits.data()), (size_t)vocab * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab, dump_logits_path.c_str());
    }
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f min_p=%.4f top_k=%d seed=%llu (%s)\n", sp.temperature, sp.top_p,
                    sp.min_p, sp.top_k, (unsigned long long)sp.seed, do_sample ? "sampled" : "greedy");
        std::printf("[prefill] %d tokens (%d cached) in %.2f ms (%.1f tok/s), first_tok=%d\n", n_prompt, cached_tokens,
                    prefill_ms, std::max(1, n_prompt - cached_tokens) * 1000.0 / std::max(0.001, prefill_ms), tok);
    }
    std::vector<int> gen{tok};
    std::vector<int> kv_tokens(prompt.begin(), prompt.end());
    bool hit_eos = false;
    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
    int pos = n_prompt;
    auto t1 = std::chrono::steady_clock::now();
    int steps = 0;
    int spec_drafted = 0, spec_accepted = 0, spec_rounds = 0;

    // Exact GPU Top-64 / Min-P sampling certificate (zero full-vocab D2H; exact fallback).
    const bool gpu_topk_eligible = do_sample && !io.structured && !io.thinking_budget &&
                                   !sp.has_penalties() && !sp.reports_logprobs() &&
                                   sp.suppressed_token_id < 0 && sp.temperature > 0.0f &&
                                   ((sp.top_k > 0 && sp.top_k <= xe2::MuseGlimmerTopKRow::kShardK) || sp.min_p > 0.0f);
    auto topk_row_is_exact = [&](const xe2::MuseGlimmerTopKRow& row) -> bool {
        if (!gpu_topk_eligible || row.count <= 0) return false;
        if (sp.top_k > 0 && sp.top_k <= xe2::MuseGlimmerTopKRow::kShardK) return true;
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < row.count; ++i) {
            if (std::isfinite(row.val[i]) && row.val[i] > mx) mx = row.val[i];
        }
        if (!std::isfinite(mx) || !std::isfinite(row.tail_bound)) return false;
        const float cutoff = mx - 30.0f * sp.temperature;
        const float thresh = std::max(cutoff, mx + sp.temperature * std::log(sp.min_p));
        return row.tail_bound < thresh;
    };

    if (spec_on) {
        xe2::SpecBackoffConfig bcfg = xe2::SpecAdaptiveBackoff::default_config();
        if (dflash_k >= 4) {
            // Muse Glimmer DFlash-2 blocks (K=4..15): even 1 accepted draft (2.0 tok/step) beats serial.
            bcfg.collapse_rate = 0.04;
            bcfg.recover_rate = 0.065;
        }
        xe2::SpecAdaptiveBackoff backoff(bcfg);
        while (!hit_eos && (int)gen.size() < max_tokens && pos < max_seq) {
            if (io.should_abort()) { hit_eos = true; break; }
            const int prev_tok = tok;
            const int k_cap = std::min({dflash_k, max_tokens - (int)gen.size() - 1, max_seq - pos - 1});
            xe2::MuseSpecStepResult step = pipe.dflash_spec_step(
                prev_tok, pos, std::max(0, k_cap), (int)gen.size(), max_tokens,
                stop_on_eos, eos_ids, sp, sampler, backoff);
            ++steps;
            if (step.used_draft) {
                ++spec_rounds;
                spec_drafted += step.drafted;
                spec_accepted += step.accepted;
            }
            if (step.emitted.empty()) break;
            kv_tokens.push_back(prev_tok);
            for (int i = 0; i < (int)step.emitted.size(); ++i) {
                const int et = step.emitted[(size_t)i];
                if (i + 1 < step.n_commit) kv_tokens.push_back(et);
                gen.push_back(et);
                emit_token_if_cb(io, et, hit_eos, is_eos(et), stop_on_eos, nullptr);
                if (hit_eos || (int)gen.size() >= max_tokens) break;
            }
            if ((int)kv_tokens.size() < pos + step.n_commit) {
                pipe.rollback_kv((int)kv_tokens.size());
            }
            pos = (int)kv_tokens.size();
            tok = gen.back();
        }
    } else {
        std::vector<xe2::MuseGlimmerTopKRow> tk_rows;
        while (!hit_eos && (int)gen.size() < max_tokens && pos < max_seq) {
            if (io.should_abort()) { hit_eos = true; break; }
            const int prev = tok;
            if (gpu_topk_eligible) {
                pipe.forward_topk({(int32_t)tok}, pos, false, tk_rows);
                kv_tokens.push_back(prev);
                if (!tk_rows.empty() && topk_row_is_exact(tk_rows[0])) {
                    tok = sampler.sample_from_topk(tk_rows[0].val, tk_rows[0].idx, tk_rows[0].count, sp);
                } else {
                    pipe.read_last_logits_row(0, logits);
                    tok = sampler.sample_one(logits.data(), vocab, sp);
                }
            } else {
                tok = pipe.forward({(int32_t)tok}, pos, do_sample ? &logits : nullptr);
                kv_tokens.push_back(prev);
                tok = budgeted_token(io, [&] {
                    return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                                     : tok;
                });
            }
            ++pos;
            ++steps;
            gen.push_back(tok);
            emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    if (prefix_cache && prefix_cache->enabled() && !io.should_abort()) {
        prefix_cache->set_live(std::move(kv_tokens), spec_on);
        cache_committed = true;
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = gen_after_first > 0 && dec_ms > 0.0 ? gen_after_first * 1000.0 / dec_ms : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, spec_drafted, spec_accepted,
               cached_tokens, spec_rounds);
    if (io.stats) {
        io.stats->prefix_result = pc_res;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s\n", gen_after_first, steps, dec_ms, tok_s);
        if (spec_on && spec_rounds > 0) {
            const double acc_pct = spec_drafted > 0 ? 100.0 * (double)spec_accepted / (double)spec_drafted : 0.0;
            const double avg_len = 1.0 + (double)spec_accepted / (double)spec_rounds;
            std::printf("[dflash-2] rounds=%d drafted=%d accepted=%d (%.1f%%, %.2f tok/step) | %s\n",
                        spec_rounds, spec_drafted, spec_accepted, acc_pct, avg_len, pipe.dflash_stats().c_str());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// GLM-5.3-Flash session. The engine is batch-1 like DeepSeek-V4.1. After the prefill the decode is the exact
// speculative driver of src/glm5_spec.hpp: SoloSpec's echo memory and the layer-45 draft block propose, one target
// pass verifies, and every emitted token is the one serial decoding would emit (ndiff = 0, same sampler stream).
// Requests with a grammar, a thinking budget or logprobs take the plain serial loop.
static int run_glm5_session(xe2::Glm5NextPipeline& pipe,
                            const std::vector<int>& prompt,
                            int max_tokens,
                            int prefill_chunk,
                            bool stop_on_eos,
                            const std::set<int>& eos_ids,
                            const xe2::SamplingParams& sp,
                            const std::string& dump_logits_path,
                            const xe2::Glm5SpecPlan& spec_plan,
                            const SessionIO& io = {},
                            Glm5LineageCache* prefix_cache = nullptr,
                            int system_prefix_tokens = 0,
                            int think_open_id = -1) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab = pipe.config().vocab;
    const int max_seq = pipe.max_seq_len();
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1 || n_prompt >= max_seq) {
        throw std::runtime_error("glm5_next: prompt must be 1.." + std::to_string(max_seq - 1) + " tokens");
    }
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool want_logits = do_sample || !dump_logits_path.empty();
    // One plan per process; a request that selects tokens some other way than one argmax / one sampler draw per row
    // takes the serial loop.
    xe2::Glm5SpecPlan plan = spec_plan;
    const bool spec_on = plan.needs_rollback() &&
                         xe2::glm5_spec_request_ok(io.structured != nullptr, (bool)io.thinking_budget, sp.reports_logprobs());
    if (!spec_on) {
        plan.mode = xe2::Glm5SoloMode::Off;
        plan.solo_k = 0;
        plan.mtp_k = 0;
    }
    const bool want_mtp = plan.mtp_k > 0;
    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();

    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    PrefixCacheResult pc_res = (prefix_cache && prefix_cache->enabled()) ? PrefixCacheResult::Miss : PrefixCacheResult::Disabled;
    bool cache_committed = false;
    struct CacheFailClosed {
        Glm5LineageCache* pc;
        bool* ok;
        ~CacheFailClosed() {
            if (pc && !(*ok)) pc->invalidate_all();
        }
    } cache_guard{prefix_cache, &cache_committed};

    if (prefix_cache && prefix_cache->enabled()) {
        xe2::Glm5NextPipeline::PrefixSnap snap;
        auto m = prefix_cache->match_and_prepare(prompt, want_mtp, &snap);
        cached_tokens = m.matched_len;
        miss_pos = m.miss_pos;
        miss_reason = m.miss_reason;
        if (m.kind == Glm5LineageCache::MatchKind::Live) {
            pc_res = PrefixCacheResult::Live;
        } else if (m.kind == Glm5LineageCache::MatchKind::Snapshot) {
            pipe.restore_prefix_snapshot(snap);
            pc_res = PrefixCacheResult::Snapshot;
        }
    }

    const std::vector<int32_t> p32(prompt.begin(), prompt.end());
    auto abort_cb = [&]() { return io.should_abort(); };
    const xe2::LineageBreakpoints bp = xe2::plan_lineage_breakpoints(
        prompt, cached_tokens, system_prefix_tokens, think_open_id,
        prefix_cache && prefix_cache->enabled() && prefix_cache->max_bytes() > 0);
    int cur_pos = cached_tokens;
    auto run_checkpoint_seg = [&](int target_pos) -> bool {
        if (target_pos <= cur_pos) return true;
        std::vector<int32_t> sub(p32.begin(), p32.begin() + target_pos);
        const int rc = pipe.prefill_from(sub, cur_pos, prefill_chunk, nullptr, want_mtp, abort_cb, /*skip_output=*/true);
        if (rc < 0 && io.should_abort()) return false;
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + target_pos),
                                        want_mtp, sb, std::move(snap));
        cur_pos = target_pos;
        return true;
    };
    if (bp.system_pos > cur_pos && !run_checkpoint_seg(bp.system_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.pre_think_pos > cur_pos && !run_checkpoint_seg(bp.pre_think_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    int tok = pipe.prefill_from(p32, cur_pos, prefill_chunk, want_logits ? &logits : nullptr,
                                want_mtp, abort_cb, /*skip_output=*/false);
    if (tok < 0 && io.should_abort()) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.capture_prompt_end) {
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(prompt, want_mtp, sb, std::move(snap));
    }
    const int first_argmax = tok;
    tok = budgeted_token(io, [&] {
        return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                         : tok;
    });
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits.data()), (size_t)vocab * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab, dump_logits_path.c_str());
    }
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n", sp.temperature, sp.top_p,
                    sp.top_k, (unsigned long long)sp.seed, do_sample ? "sampled" : "greedy");
        std::printf("[prefill] %d tokens (%d cached) in %.2f ms (%.1f tok/s), first_tok=%d\n", n_prompt, cached_tokens,
                    prefill_ms, std::max(1, n_prompt - cached_tokens) * 1000.0 / std::max(0.001, prefill_ms), tok);
    }
    std::vector<int> gen{tok};
    std::vector<int> kv_tokens(prompt.begin(), prompt.end());
    bool hit_eos = false;
    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
    int pos = n_prompt;
    auto t1 = std::chrono::steady_clock::now();
    int steps = 0;
    xe2::Glm5SpecStats spec_stats;
    if (spec_on) {
        struct Target {
            xe2::Glm5NextPipeline& p;
            std::vector<int>& kv;
            int forward(const std::vector<int32_t>& t, int at, std::vector<float>* l, bool all) {
                const int r = p.forward(t, at, l, all);
                kv.resize((size_t)at);
                for (int32_t id : t) kv.push_back((int)id);
                return r;
            }
            void rollback(int keep) {
                p.rollback(keep);
                if (keep >= 0 && (size_t)keep < kv.size()) kv.resize((size_t)keep);
            }
        } target{pipe, kv_tokens};
        xe2::Glm5SpecConfig cfg;
        cfg.plan = plan;
        cfg.max_tokens = max_tokens;
        cfg.max_seq = max_seq;
        cfg.vocab = vocab;
        cfg.greedy = !do_sample;
        cfg.eos = &eos_ids;
        cfg.abort = [&]() { return io.should_abort(); };
        const bool glm5_fast_topk = pipe.has_gpu_topk64() && !io.structured && !sp.reports_logprobs();
        if (!do_sample) {
            cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_argmax) {
                pipe.forward_argmax_rows(t, at, out_argmax);
                kv_tokens.resize((size_t)at);
                for (int32_t id : t) kv_tokens.push_back((int)id);
            };
        } else if (glm5_fast_topk) {
            cfg.serial_sample_fast = [&](const std::vector<int32_t>& t, int at) {
                const int r = pipe.forward_sample_topk64(t, at, sampler, sp, /*structured_active=*/false);
                kv_tokens.resize((size_t)at);
                for (int32_t id : t) kv_tokens.push_back((int)id);
                return r;
            };
        }
        auto pick = [&](const float* row) { return sampler.sample_one(row, vocab, sp); };
        auto emit = [&](int t, bool& hit) { emit_token_if_cb(io, t, hit, is_eos(t), stop_on_eos, nullptr); };
        if (plan.mtp_k > 0) {
            if (do_sample) {
                if (glm5_fast_topk) {
                    cfg.mtp_propose_dist = [&](const std::vector<int32_t>& hist, int p, int k_req,
                                               std::vector<int32_t>& out_d, std::vector<std::vector<int>>& q_ids,
                                               std::vector<std::vector<float>>& q_probs) {
                        return pipe.mtp_propose_sampled_topk(hist, p, k_req, sampler, sp, out_d, q_ids, q_probs);
                    };
                    cfg.verify_dist_fast = [&](const std::vector<int32_t>& t, int at, const int* drafts, int k_ver,
                                               const std::vector<std::vector<int>>& q_ids,
                                               const std::vector<std::vector<float>>& q_probs,
                                               int& out_acc, int& out_bonus) {
                        pipe.forward_verify_dist_topk64(t, at, drafts, k_ver, q_ids, q_probs, sampler, sp, eos_ids,
                                                        out_acc, out_bonus);
                        kv_tokens.resize((size_t)at);
                        for (int32_t id : t) kv_tokens.push_back((int)id);
                    };
                } else {
                    cfg.mtp_propose_dist = [&](const std::vector<int32_t>& hist, int p, int k_req,
                                               std::vector<int32_t>& out_d, std::vector<std::vector<int>>& q_ids,
                                               std::vector<std::vector<float>>& q_probs) {
                        auto sample_fn = [&](const float* row, int v, std::vector<int>& ids, std::vector<float>& probs) {
                            return sampler.sample_with_probs(row, v, sp, ids, probs);
                        };
                        return pipe.mtp_propose_sampled(hist, p, k_req, sample_fn, out_d, q_ids, q_probs);
                    };
                }
                cfg.verify_dist = [&](const float* row, int draft_tok, const int* q_ids, const float* q_probs,
                                      int n_q, int& repl) {
                    return sampler.verify_draft_token_dist(row, vocab, draft_tok, q_ids, q_probs, n_q, sp, repl);
                };
            }
            spec_stats = xe2::glm5_spec_decode(target, pipe, pick, emit, cfg, prompt, gen, hit_eos, first_argmax);
        } else {
            xe2::Glm5NoMtp no_mtp;
            spec_stats = xe2::glm5_spec_decode(target, no_mtp, pick, emit, cfg, prompt, gen, hit_eos, first_argmax);
        }
        steps = (int)spec_stats.steps();
    } else {
        const bool glm5_fast_topk = do_sample && pipe.has_gpu_topk64() && !io.structured && !sp.reports_logprobs();
        while (!hit_eos && (int)gen.size() < max_tokens && pos < max_seq) {
            if (io.should_abort()) { hit_eos = true; break; }
            const int prev = tok;
            if (glm5_fast_topk && !(io.thinking_budget && io.thinking_budget->must_force_close())) {
                const int sampled_tok = pipe.forward_sample_topk64({(int32_t)tok}, pos, sampler, sp, /*structured_active=*/false);
                kv_tokens.push_back(prev);
                tok = budgeted_token(io, [&] { return sampled_tok; });
            } else if (glm5_fast_topk) {
                tok = pipe.forward({(int32_t)tok}, pos, nullptr);
                kv_tokens.push_back(prev);
                tok = budgeted_token(io, [&] { return tok; });
            } else {
                tok = pipe.forward({(int32_t)tok}, pos, do_sample ? &logits : nullptr);
                kv_tokens.push_back(prev);
                tok = budgeted_token(io, [&] {
                    return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                                     : tok;
                });
            }
            ++pos;
            ++steps;
            gen.push_back(tok);
            emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    if (prefix_cache && prefix_cache->enabled() && !io.should_abort()) {
        prefix_cache->set_live(std::move(kv_tokens), want_mtp);
        cache_committed = true;
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const int gen_after_first = (int)gen.size() - 1;
    const double tok_s = gen_after_first > 0 && dec_ms > 0.0 ? gen_after_first * 1000.0 / dec_ms : 0.0;
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, (int)spec_stats.drafted, (int)spec_stats.accepted,
               cached_tokens, (int)spec_stats.rounds);
    if (io.stats) {
        io.stats->prefix_result = pc_res;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s\n", gen_after_first, steps, dec_ms, tok_s);
        if (spec_on) {
            const std::string summary = xe2::glm5_spec_summary(plan, spec_stats, plan.mtp_k > 0 ? pipe.mtp_stats() : std::string());
            std::fputs(summary.c_str(), stdout);
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// DeepSeek-V4.1-Flash: prefills the prompt from position 0, then decodes across pipeline stages
// (with native DSpark mtp.0..2 speculative decoding when dspark_k > 0 and weights are loaded).
static int run_dsv41_session(xe2::DeepseekV41Pipeline& pipe,
                             const std::vector<int>& prompt,
                             int max_tokens,
                             int dspark_k,
                             int prefill_chunk,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {},
                             DsLineageCache* prefix_cache = nullptr,
                             int system_prefix_tokens = 0,
                             int think_open_id = -1) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab = pipe.config().vocab;
    const int max_seq = pipe.max_seq_len();
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1 || n_prompt >= max_seq) throw std::runtime_error("deepseek_v41: prompt must be 1.." + std::to_string(max_seq - 1) + " tokens");
    const bool do_sample = sp.needs_cpu_selection() || io.structured != nullptr;
    const bool want_logits = do_sample || !dump_logits_path.empty();
    const bool use_dspark = dspark_k > 0 && pipe.has_dspark() && io.structured == nullptr && !sp.reports_logprobs() && !io.thinking_budget;
    xe2::Sampler sampler(sp, prompt);
    std::vector<float> logits;
    if (prefill_aborted(io, 0, n_prompt, std::chrono::steady_clock::now())) return 0;
    auto t0 = std::chrono::steady_clock::now();

    const bool pc_active = prefix_cache && prefix_cache->enabled() && !pipe.yoco_compact();
    int cached_tokens = 0;
    int miss_pos = -1;
    std::string miss_reason;
    PrefixCacheResult pc_res = pc_active ? PrefixCacheResult::Miss : PrefixCacheResult::Disabled;
    bool cache_committed = false;
    struct CacheFailClosed {
        DsLineageCache* pc;
        bool* ok;
        ~CacheFailClosed() {
            if (pc && !(*ok)) pc->invalidate_all();
        }
    } cache_guard{pc_active ? prefix_cache : nullptr, &cache_committed};

    if (pc_active) {
        xe2::DeepseekV41Pipeline::PrefixSnap snap;
        auto m = prefix_cache->match_and_prepare(prompt, use_dspark, &snap);
        cached_tokens = m.matched_len;
        miss_pos = m.miss_pos;
        miss_reason = m.miss_reason;
        if (m.kind == DsLineageCache::MatchKind::Live) {
            pc_res = PrefixCacheResult::Live;
        } else if (m.kind == DsLineageCache::MatchKind::Snapshot) {
            pipe.restore_prefix_snapshot(snap);
            pc_res = PrefixCacheResult::Snapshot;
        }
    }

    const std::vector<int32_t> p32(prompt.begin(), prompt.end());
    auto abort_cb = [&]() { return io.should_abort(); };
    const xe2::LineageBreakpoints bp = xe2::plan_lineage_breakpoints(
        prompt, cached_tokens, system_prefix_tokens, think_open_id,
        pc_active && prefix_cache->max_bytes() > 0);
    int cur_pos = cached_tokens;
    auto run_checkpoint_seg = [&](int target_pos) -> bool {
        if (target_pos <= cur_pos) return true;
        std::vector<int32_t> sub(p32.begin(), p32.begin() + target_pos);
        const int rc = pipe.prefill_from(sub, cur_pos, prefill_chunk, nullptr, use_dspark, abort_cb, /*skip_output=*/true);
        if (rc < 0 && io.should_abort()) return false;
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + target_pos),
                                        use_dspark, sb, std::move(snap));
        cur_pos = target_pos;
        return true;
    };
    if (bp.system_pos > cur_pos && !run_checkpoint_seg(bp.system_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.pre_think_pos > cur_pos && !run_checkpoint_seg(bp.pre_think_pos)) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    int tok = pipe.prefill_from(p32, cur_pos, prefill_chunk, want_logits ? &logits : nullptr, use_dspark, abort_cb,
                                /*skip_output=*/false);
    if (tok < 0 && io.should_abort()) {
        prefill_aborted(io, cur_pos, n_prompt, t0, cached_tokens);
        return 0;
    }
    if (bp.capture_prompt_end) {
        auto snap = pipe.capture_prefix_snapshot();
        const uint64_t sb = snap.bytes();
        prefix_cache->record_checkpoint(prompt, use_dspark, sb, std::move(snap));
    }
    tok = budgeted_token(io, [&] {
        return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                         : tok;
    });
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits.data()), (size_t)vocab * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab, dump_logits_path.c_str());
    }
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s%s)\n", sp.temperature, sp.top_p, sp.top_k,
                    (unsigned long long)sp.seed, do_sample ? "sampled" : "greedy",
                    use_dspark ? ", dspark" : "");
        std::printf("[prefill] %d tokens (%d cached) in %.2f ms (%.1f tok/s), first_tok=%d\n", n_prompt, cached_tokens,
                    prefill_ms, std::max(1, n_prompt - cached_tokens) * 1000.0 / std::max(0.001, prefill_ms), tok);
    }
    std::vector<int> gen{tok};
    std::vector<int> kv_tokens(prompt.begin(), prompt.end());
    bool hit_eos = false;
    emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
    int pos = n_prompt;
    int total_drafted = 0, total_accepted = 0, dspark_steps = 0;
    double draft_ms = 0.0, verify_ms = 0.0;
    int acc_start_prev = n_prompt, n_acc_prev = 0;
    auto argmax_row = [&](const float* row) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < vocab; ++v) {
            if (std::isfinite(row[v]) && row[v] > best_v) { best_v = row[v]; best = v; }
        }
        return best;
    };
    auto t1 = std::chrono::steady_clock::now();
    if (use_dspark) {
        std::vector<int> draft_toks;
        std::vector<std::vector<int>> q_ids;
        std::vector<std::vector<float>> q_probs;
        std::vector<float> logits_all;
        const int block_sz = pipe.config().dspark_block_size;
        // Hybrid drafters (src/dsv41_spec_hybrid.hpp). Every drafted token is verified by the one target pass below.
        //   XE_DSV41_SUFFIX_HYBRID (default 1): suffix index over the prompt and the committed stream.
        //   XE_DSV41_SOLOSPEC_EXT (default 1): echo memory learned from every verify row + the Jacobi carry, used for a
        //   long exact match, tail extension after a fully confident DSpark proposal and recycling after an early stop.
        const bool use_suffix_hybrid = xe2::ds_env_switch("XE_DSV41_SUFFIX_HYBRID", std::getenv("XE_DSV41_SUFFIX_HYBRID"), true);
        const bool use_solo_ext = xe2::ds_env_switch("XE_DSV41_SOLOSPEC_EXT", std::getenv("XE_DSV41_SOLOSPEC_EXT"), true);
        xe2::SuffixDrafter suffix_drafter(3, 6);
        std::unique_ptr<xe2::DsEchoMemory> echo;
        if (use_suffix_hybrid) {
            std::vector<int> p_int(prompt.begin(), prompt.end());
            suffix_drafter.ingest(p_int.data(), p_int.size());
        }
        if (use_solo_ext) {
            echo = std::make_unique<xe2::DsEchoMemory>();
            echo->ingest_prompt(prompt.data(), (int)prompt.size());
        }
        const xe2::SuffixDrafter* suf = use_suffix_hybrid ? &suffix_drafter : nullptr;
        // Hybrid suffix / echo verify-row cap: with offloaded routed experts, extra rows beyond one DSpark block pull
        // hundreds of cold NVMe experts in one dependent step (S=12: 350 experts, 2.35 s). XE_DSV41_SOLOSPEC_MAX_VERIFY
        // explicitly raises the cap.
        const int solo_max_drafts = xe2::ds_solo_max_verify(
            pipe.expert_offloading(), dspark_k, xe2::DeepseekV41Model::kMaxVerify,
            std::getenv("XE_DSV41_SOLOSPEC_MAX_VERIFY"));
        int suffix_steps = 0, suffix_accepted = 0;
        int echo_steps = 0, ext_steps = 0, ext_tokens = 0, recycle_steps = 0, chain_steps = 0;
        std::vector<int> row_tgt;
        int hyb[xe2::kDsDsparkMaxK];
        // One serial target step (no drafts): the token after `tok`, fed to both history drafters.
        auto serial_step = [&]() {
            const int am = pipe.forward({(int32_t)tok}, pos, do_sample ? &logits : nullptr);
            const int prev = tok;
            kv_tokens.push_back(prev);
            tok = do_sample ? sampler.sample_one(logits.data(), vocab, sp) : am;
            if (use_suffix_hybrid) suffix_drafter.ingest(&prev, 1);
            if (echo) {
                echo->learn_serial(prev, am);
                echo->commit(prev);
                echo->set_carry(-1);
            }
            acc_start_prev = pos;
            n_acc_prev = 1;
            ++pos;
            gen.push_back(tok);
            emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
        };
        while (!hit_eos && (int)gen.size() < max_tokens && pos < max_seq) {
            if (io.should_abort()) { hit_eos = true; break; }
            const int rem = std::min(max_tokens - (int)gen.size(), max_seq - pos);
            // Up to 15 drafts: one verify pass holds kMaxVerify rows. --dspark above dspark_block_size chains blocks
            // inside dspark_propose (XE_DSPARK_CHAIN).
            const int k_cur = std::min(dspark_k, std::min(xe2::DeepseekV41Model::kMaxVerify - 1, rem - 1));
            if (k_cur < 1 || pos + block_sz > max_seq || pos + 1 + k_cur > max_seq) {
                serial_step();
                continue;
            }
            // Most drafts any source may verify in this step (the hybrid drafters may exceed --dspark, capped when
            // routed experts offload so one step cannot pull a huge cold NVMe working set).
            const int k_cap = std::min({solo_max_drafts, rem - 1, max_seq - pos - 1});
            bool used_hist = false;   // the drafts came from history alone (no DSpark proposal this step)
            draft_toks.clear();
            q_ids.clear();
            q_probs.clear();
            // Priority 1: a long exact continuation (suffix match >= 4, else echo contexts of order >= 4) longer than
            // one DSpark block: no draft pass.
            if (use_suffix_hybrid || echo) {
                xe2::DsDraftSrc src = xe2::DsDraftSrc::Suffix;
                const int n = xe2::ds_hybrid_long_match(suf, echo.get(), tok, k_cap, block_sz, hyb, src);
                if (n > 0) {
                    auto td0 = std::chrono::steady_clock::now();
                    if (n_acc_prev > 0) pipe.dspark_ingest_hidden(n_acc_prev, acc_start_prev);
                    draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    draft_toks.assign(hyb, hyb + n);
                    if (do_sample) {
                        for (int j = 0; j < n; ++j) {
                            q_ids.push_back({hyb[j]});
                            q_probs.push_back({1.0f});
                        }
                    }
                    used_hist = true;
                    if (src == xe2::DsDraftSrc::Suffix) ++suffix_steps;
                    else ++echo_steps;
                }
            }
            if (!used_hist) {
                auto td0 = std::chrono::steady_clock::now();
                pipe.dspark_propose(tok, n_acc_prev, acc_start_prev, k_cur, sp, sampler, !do_sample, draft_toks, q_ids, q_probs);
                draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                const xe2::DsDsparkProposeInfo& info = pipe.dspark_last_info();
                if (info.blocks > 1) ++chain_steps;
                int k_dsp = (int)draft_toks.size();
                if (!info.gate_stopped && k_dsp > 0 && k_dsp < k_cap && (use_suffix_hybrid || echo)) {
                    // Priority 2: every DSpark draft passed the gate; append the exact continuation of
                    // [tok, d_0 .. d_{k-1}] (suffix match >= 3, else echo contexts of order >= 3) with q = 1.
                    xe2::DsDraftSrc src = xe2::DsDraftSrc::Suffix;
                    const int n = xe2::ds_hybrid_tail_extend(suf, echo.get(), tok, draft_toks.data(), k_dsp, k_cap - k_dsp, hyb, src);
                    for (int j = 0; j < n; ++j) {
                        draft_toks.push_back(hyb[j]);
                        if (do_sample) {
                            q_ids.push_back({hyb[j]});
                            q_probs.push_back({1.0f});
                        }
                    }
                    if (n > 0) { ++ext_steps; ext_tokens += n; }
                } else if (info.gate_stopped && k_dsp < 2 && echo) {
                    // Priority 3: the gate stopped DSpark early; recycle a >= 3-token chain from earlier verify rows
                    // (the carry may lead it). A chain that starts with the DSpark draft keeps that draft's q.
                    const int n = xe2::ds_hybrid_recycle(echo.get(), tok, k_cap, hyb);
                    if (n > 0) {
                        const int keep = (k_dsp == 1 && hyb[0] == draft_toks[0]) ? 1 : 0;
                        draft_toks.resize((size_t)keep);
                        if (do_sample) { q_ids.resize((size_t)keep); q_probs.resize((size_t)keep); }
                        for (int j = keep; j < n; ++j) {
                            draft_toks.push_back(hyb[j]);
                            if (do_sample) {
                                q_ids.push_back({hyb[j]});
                                q_probs.push_back({1.0f});
                            }
                        }
                        ++recycle_steps;
                    }
                }
            }
            const int k_got = (int)draft_toks.size();
            if (k_got < 1) {
                serial_step();
                continue;
            }
            std::vector<int32_t> verify_ids;
            verify_ids.reserve((size_t)(1 + k_got));
            verify_ids.push_back((int32_t)tok);
            for (int d : draft_toks) verify_ids.push_back((int32_t)d);
            auto tv0 = std::chrono::steady_clock::now();
            pipe.forward(verify_ids, pos, &logits_all, /*all_logits=*/true);
            verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            total_drafted += k_got;
            ++dspark_steps;
            // The target's argmax on every row: computed on the GPU in forward (dsv41_argmax_rows, 4 B per row) so
            // sampled steps never scan S x vocab floats on the CPU. Fallback scans only a row the GPU did not return.
            row_tgt.assign((size_t)(k_got + 1), -1);
            const std::vector<int32_t>& gpu_am = pipe.last_row_argmax();
            if ((int)gpu_am.size() == k_got + 1) {
                for (int j = 0; j <= k_got; ++j) row_tgt[(size_t)j] = gpu_am[(size_t)j];
            } else if (echo) {
                for (int j = 0; j <= k_got; ++j) row_tgt[(size_t)j] = argmax_row(logits_all.data() + (size_t)j * vocab);
            }
            auto tgt_of = [&](int j) {
                int& t = row_tgt[(size_t)j];
                if (t < 0) t = argmax_row(logits_all.data() + (size_t)j * vocab);
                return t;
            };
            int n_draft_acc = 0;
            int next_tok = 0;
            bool rejected = false;
            for (int j = 0; j < k_got; ++j) {
                const float* row = logits_all.data() + (size_t)j * vocab;
                if (!do_sample) {
                    const int target_tok = tgt_of(j);
                    if (target_tok == draft_toks[(size_t)j]) {
                        ++n_draft_acc;
                    } else {
                        next_tok = target_tok;
                        rejected = true;
                        break;
                    }
                } else {
                    int repl = 0;
                    const bool acc = sampler.verify_draft_token_dist(
                        row, vocab, draft_toks[(size_t)j],
                        q_ids[(size_t)j].data(), q_probs[(size_t)j].data(), (int)q_ids[(size_t)j].size(),
                        sp, repl);
                    if (acc) {
                        ++n_draft_acc;
                    } else {
                        next_tok = repl;
                        rejected = true;
                        break;
                    }
                }
            }
            if (!rejected) {
                const float* bonus_row = logits_all.data() + (size_t)k_got * vocab;
                next_tok = do_sample ? sampler.sample_one(bonus_row, vocab, sp) : tgt_of(k_got);
            }
            const auto clamped = xe2::clamp_spec_accepted(
                draft_toks.data(), n_draft_acc, next_tok, (int)gen.size(), max_tokens, stop_on_eos, eos_ids);
            n_draft_acc = clamped.accepted;
            next_tok = clamped.bonus;
            if (clamped.clamped) rejected = false;
            total_accepted += n_draft_acc;
            if (used_hist) suffix_accepted += n_draft_acc;
            const int n_acc_step = clamped.n_commit;
            pipe.rollback(pos + n_acc_step);
            kv_tokens.push_back(tok);
            for (int j = 0; j < n_draft_acc; ++j) kv_tokens.push_back(draft_toks[(size_t)j]);
            acc_start_prev = pos;
            n_acc_prev = n_acc_step;
            pos += n_acc_step;
            if (use_suffix_hybrid) {
                suffix_drafter.ingest(&tok, 1);
                if (n_draft_acc > 0) suffix_drafter.ingest(draft_toks.data(), (size_t)n_draft_acc);
            }
            if (echo) {
                echo->learn_pass(verify_ids.data(), k_got + 1, row_tgt.data());
                echo->commit(tok);
                for (int j = 0; j < n_draft_acc; ++j) echo->commit(draft_toks[(size_t)j]);
                // Jacobi carry: the target's token on the row after the rejected draft (that row saw the rejected token).
                echo->set_carry(rejected && n_draft_acc + 1 <= k_got ? row_tgt[(size_t)(n_draft_acc + 1)] : -1);
            }
            for (int j = 0; j < n_draft_acc && !hit_eos && (int)gen.size() < max_tokens; ++j) {
                const int em = draft_toks[(size_t)j];
                gen.push_back(em);
                emit_token_if_cb(io, em, hit_eos, is_eos(em), stop_on_eos, nullptr);
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(next_tok);
                emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, nullptr);
            }
            tok = next_tok;
        }
        if (!io.quiet && dspark_steps > 0) {
            std::printf("\n[dsv41-hybrid] steps=%d chain=%d suffix=%d echo=%d (accepted %d) ext=%d (+%d tok) recycle=%d",
                        dspark_steps, chain_steps, suffix_steps, echo_steps, suffix_accepted, ext_steps, ext_tokens,
                        recycle_steps);
        }
    } else {
        while (!hit_eos && (int)gen.size() < max_tokens && pos < max_seq) {
            if (io.should_abort()) { hit_eos = true; break; }
            const int prev = tok;
            tok = pipe.forward({(int32_t)tok}, pos, do_sample ? &logits : nullptr);
            kv_tokens.push_back(prev);
            tok = budgeted_token(io, [&] {
                return do_sample ? xe2::sample_structured_target(sampler, logits.data(), vocab, sp, io.structured, eos_ids)
                                 : tok;
            });
            ++pos;
            gen.push_back(tok);
            emit_token_if_cb(io, tok, hit_eos, is_eos(tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    if (pc_active && !io.should_abort()) {
        if (use_dspark && n_acc_prev > 0) pipe.dspark_ingest_hidden(n_acc_prev, acc_start_prev);
        prefix_cache->set_live(std::move(kv_tokens), use_dspark);
        cache_committed = true;
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens);
    if (io.stats) {
        io.stats->prefix_result = pc_res;
        io.stats->cache_miss_pos = miss_pos;
        io.stats->cache_miss_reason = miss_reason;
    }
    if (!io.quiet) {
        const int n = (int)gen.size() - 1;
        std::printf("\n[decode] %d tokens in %.2f ms -> %.2f tok/s", n, dec_ms, n > 0 && dec_ms > 0 ? n * 1000.0 / dec_ms : 0.0);
        if (use_dspark && dspark_steps > 0) {
            std::printf(" [dspark-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.1fms verify=%.1fms]",
                        dspark_k, total_drafted, total_accepted,
                        total_drafted > 0 ? 100.0 * total_accepted / total_drafted : 0.0,
                        (double)(total_accepted + dspark_steps) / (double)dspark_steps,
                        draft_ms, verify_ms);
        }
        std::printf("\n[tiers] %s\n", pipe.tier_stats().c_str());
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static void print_usage() {
    std::fprintf(stderr,
        "xe-serve " XE_SERVE_VERSION " — Native Intel Xe2 Level-Zero Inference Engine\n\n"
        "Usage:\n"
        "  xe-serve --list-devices\n"
        "  xe-serve quickstart [--json] [--ram-gb N] [--vram-gb N] [--gpus N]\n"
        "  xe-serve doctor [--json] [--kernels <dir>] [--models-dir <dir>] [--model <dir>] [--moe-cpu-cold auto|on|off] [--no-color]\n"
        "  xe-serve launcher|ui [--host 127.0.0.1] [--port 8080] [--serve-port 8000] [--models-dir DIR] [--api-key KEY] [--open]\n"
        "  xe-serve inspect <model_dir> [--verify-sha256] [--json]\n"
        "  xe-serve repl --model <dir> [--system <text>] [--no-think] [--config <file.json>]\n"
        "  xe-serve agent|launch <harness> [--model <dir>] [--port 8000] [--max-seq N] [--idle-exit 15m | --keep] [--sync] [-- <args...>]\n"
        "  xe-serve env <harness|openai> [--port 8000] [--api-key <key>]\n"
        "  xe-serve stop [--port 8000] [--all]\n"
        "  xe-serve addon list | path|install|remove <loop|dflash> [--model <dir>] [--depth 2|3]\n"
        "  xe-serve [serve] --model <dir> [--serve] [--host 127.0.0.1] [--port 8000] [--served-model-name <id>]\n"
        "           [--api-key <key>] (or XE_API_KEY / XE_SERVE_API_KEY) [--idle-exit <duration>] [--cors-origin <origin>]\n"
        "           [--loop [DIR] [--loop-depth 2|3]] (experimental third-party Looped-Qwen4 add-on: layers 12-27 run 2-3x/tok;\n"
        "                                             T=3 ~half tok/s & +16.5 KiB VRAM/tok; install: xe-serve addon install loop)\n"
        "           [--vision <file_or_dir> | --no-vision] [--vision-residency auto|vram|ram] [--image <path>] (Native Qwen4 Vision)\n"
        "           [--kernels <dir>] [--device 0] [--pp N|auto [--pp-split a[,b..]] [--devices csv|all|auto]] [--max-seq 32768] [--kv-dtype bf16|bf16-shared|int8-shared]\n"
        "           [--kv-quant bf16|int8|int4|manifold_2b|manifold_s4d2b|manifold_3b|manifold_4b|manifold_5b|k8v4] (full-attention KV cache, default bf16.\n"
        "                                       Qwen4 MoE: all modes, auto int8 with --moe-cache-slots at --max-seq >= 32768;\n"
        "                                       int8 ~2.0x, k8v4 ~2.6x, manifold_5b ~3.1x, int4 ~3.6x, manifold_4b ~3.9x, manifold_3b ~5.1x, manifold_s4d2b/2b ~7.5x.\n"
        "                                       k8v4 (alias asym): K=int8 / V=manifold_4b, 1M context on one 32 GB card; --tp/--pp 1,\n"
        "                                       --max-concurrent 1 and no vision only.\n"
        "                                       Qwen3.5/3.8 hybrid: bf16|int8; Llama/Qwen dense: bf16|int8)\n"
        "           [--dflash2 <drafter_dir> [--dflash2-lmhead <c_int4.safetensors>] [--draft-k 1..15]] (also capped by the drafter's block_size - 1)\n"
        "           [--dflash [drafter_dir] [--dflash-k 1..15] [--dflash-vocab-map <ids.i32|auto>]] (alias --dflash-model; Qwen4 MoE and Qwen3.5/3.8 hybrid up to block_size - 1 <= 15, dense Gemma-4 1..7)\n"
        "           [--dspark N (Inkling-2 1..7; DeepSeek-V4.1 0..15)] [--suffix-draft 1..15] [--prefill-chunk N (DeepSeek-V4.1 up to 49152; GLM-5.3 up to 32768; Qwen4 MoE up to 8192; Qwen3.5 hybrid & Gemma-4 E4B up to 4096; Gemma-4 & Llama EXL3 up to 2048; default auto)] [--int8-lm-head] [--bf16-hc] [--bf16-head] [--mtp-k 0..7] [--mtp-model <dir>] [--mtp-weights <file_or_dir>] [--lora <adapter_dir>] [--lora-scale <float>] [--no-mtp] [--vram-cap <GiB>] [--vram-reserve-mb N] [--moe-cache-slots <N|auto|off>] [--moe-cache-policy global|per-layer|rrip] [--moe-host-gb <GiB|auto>] [--moe-cpu-cold auto|on|off] [--moe-kv-lend 0|1] [--moe-hot-profile <path>] [--prefix-cache-mb N] [--prefix-cache-nvme-dir <dir>] [--prefix-cache-nvme-gb N] [--prefix-cache-system-map 0..256] [--no-prefix-cache] [--no-update-check]\n           [--reasoning-effort off|low|high|xhigh] [--thinking-token-budget <N>] [--thinking-budget-message <text|default|none>] [--no-think]\n"
        "           [--chat <text> [--system <text>] | --prompt <text> | --prompt-ids <csv> | --prompt-file <path>]\n"
        "           [--max-tokens 128] [--greedy | --temp T --top-p P --top-k K --seed S]\n"
        "           [--min-p P] [--presence-penalty P] [--frequency-penalty P] [--repetition-penalty P]\n"
        "           [--penalty-last-n N (default 64; 0 = entire response; applies to presence and frequency penalties)]\n"
        "           [--repetition-guard | --no-repetition-guard] [--repetition-guard-window N (>= 16)]\n"
        "           [--tool-loop-guard 0|3..16] [--solospec [--solospec-k 0..15]]\n"
        "           [--pd-role none|prefill|decode] [--pd-bind <host:port>] [--pd-prefill-peer <host:port>] [--pd-min-tokens N] [--pd-key-env <ENV>]\n"
        "           [--max-generation-seconds S (0 = unlimited)]\n"
        "           [--cors-origin <origin>] [--force-spirv] [--stop-on-eos] [--version]\n\n"
        "  --sse-keep-alive-interval N   Idle streaming heartbeat in seconds (default: 15, 0 disables)\n"
        "  --response-history-mb N        Retained Responses history in MiB (default 512, 0 disables history)\n"
        "  --response-history-max-responses N  Retained response IDs (default 128, 0 disables history)\n"
        "  --response-history-max-expanded-mb N  Expanded input per stateful request in MiB (default 128)\n"
        "  --response-history-in-flight-mb N     Shared workspace budget in MiB (default 1024)\n"
        "  --response-token-cache-mb N    Cache rendered Responses spans and tokens in MiB (default 0, off)\n"
        "  --response-history-ttl N       Response ID lifetime in seconds (default 3600, 0 disables expiry)\n"
        "  --vision-image-cache-mb N      Vision embedding cache in MiB (default 512, 0 disables cache)\n"
        "  --header-timeout D            Max time for a client to send a complete request line and headers (default: 60s)\n"
        "  --keep-alive-timeout D        Max idle wait for the next request on a kept-alive connection (default: 60s)\n"
        "  --request-timeout D           Max time to receive a whole request, body included (default: 300s; streams are not bound)\n"
        "  --max-body-mb N               Max HTTP request body size in MiB (default: 64)\n"
        "  --max-concurrent N           Qwen4 serve: continuous-batching slots (1..32). Llama/Qwen3 dense serve: batching up to 32\n"
        "                                (with live idle-slot prefix reuse); Inkling-2 serve: dense batching up to 16 (no prefix cache).\n"
        "                                Dense multi mode disables suffix/DSpark drafting. Qwen4 unified KV uses rolling admission by\n"
        "                                default; XE_KV_ADMIT_STRICT=1 restores strict prompt+max_tokens admission.\n"
        "  --kv-unified / --no-kv-unified  Qwen4 MoE: hardware-MMU 2 MiB paged unified KV pool shared across all\n"
        "                                serving slots (Issue #25). Default ON on one GPU (not with --loop); --tp/--pp: ON when --max-concurrent > 1.\n"
        "  --kv-pool-mb N                Cap unified paged KV pool size in MiB (0 = auto-size from free VRAM).\n"
        "  --default-max-tokens N        Serve mode: default output token cap (used for both KV admission and generation)\n"
        "                                when a request omits max_tokens / max_completion_tokens / max_output_tokens\n"
        "                                (default unset = fill remaining context up to max_seq / KV pool; Issue #98).\n"
        "  --compact-threshold F         Serve mode: fraction of effective context (0..1, default 0.85; 0 disables) at\n"
        "                                which X-Xe-Compact-Recommended: true and preflight compact_recommended fire so\n"
        "                                clients can summarize/compact before hitting HTTP 400 context_length_exceeded\n"
        "                                (env XE_COMPACT_THRESHOLD).\n"
        "  --log-requests                Serve mode with --max-concurrent >= 2: print one stderr line for every request that\n"
        "                                leaves the batch scheduler (cancelled while queued included): token counts, cache tier\n"
        "                                and miss reason, effective max_tokens (and whether it was the server default), queue\n"
        "                                time, last wait reason, outcome and finish reason (default off).\n"
        "  --vram-reserve-mb N           Driver/runtime VRAM headroom kept free during allocation and auto-sizing\n"
        "                                (128..16384 MiB, default 1024; env when the flag is omitted: XE_VRAM_RESERVE_MB).\n"
        "  --vision-residency auto|vram|ram\n"
        "                                Qwen4 only: where the native Vision weights (851.8 MiB BF16) live. auto (default) uses\n"
        "                                lazy host-RAM-on-first-image for auto-discovered vision on GPUs up to 16 GiB, otherwise vram.\n"
        "                                vram keeps them resident in VRAM (~1.0 GiB with scratch). ram keeps them in host RAM and stages\n"
        "                                one group at a time through a 58.5 MiB VRAM arena while an image encodes, then releases it: no\n"
        "                                weight VRAM between images. Each ram/lazy image pays the host-to-device copy and needs up to 620 MiB\n"
        "                                of free VRAM while it encodes (default XE_VISION_MAX_PIXELS). Env when the flag is omitted:\n"
        "                                XE_VISION_RESIDENCY.\n"
        "  --decode-steps-per-prefill N  With --max-concurrent > 1: decode steps between two prefill chunks while\n"
        "                                slots are answering (1..64, default 1 = strict alternation)\n"
        "  --prefill-layer-slice N       Qwen4 single-GPU: slice each prefill chunk at N-layer boundaries (0 = off, 1..num_layers up to 64;\n"
        "                                env alias XE_PREFILL_LAYER_SLICE=N) so concurrent decode interleaves between\n"
        "                                layer slices (<= 15 ms p99 TBT target during long prefill; bit-exact ndiff = 0).\n"
        "                                Rejects --pp, --tp > 1, and --loop.\n"
        "  --exl3-prefill-dtype auto|int8|int4|fp16  Native EXL3 (mul1) checkpoints: prefill (M > 16) compute policy (env: XE_EXL3_PREFILL_DTYPE).\n"
        "                                auto (default): Zero-Bias W8 x g128 A8 for <=5 bpw Qwen4 routed MoE and INT8 L2-strip dequant-once DPAS\n"
        "                                for <=5 bpw Qwen3.5/3.8 hybrid & Llama (XE_EXL3_DENSE_STRIP=0 disables strips); exact FP16 DPAS for Gemma-4\n"
        "                                (exact FP16 L2-strip at --prefill-chunk >= 1536) and >=6 bpw. int8: force INT8 for <=5 bpw; fp16: exact FP16.\n"
        "  --print-tokens               Print numeric token IDs in --prompt/--chat instead of decoded text\n"
        "  --eval-seq-logits IN OUT     Write teacher-forced decode/verify row logits as [S,L,V] FP16.\n"
        "  --eval-prefill-logits IN OUT Write row logits scored after the real chunked prefill path as [S,L,V] FP16\n"
        "                                (single-GPU Qwen4, Qwen3.5/3.8 hybrid, Gemma-4, Llama/Qwen3 dense; unsupported shapes fail closed).\n"
        "  --eval-prefill-split P       With --eval-seq-logits: prefill [0,P), score [P,L) as [S,L-P,V] FP16.\n"
        "  --moe-cache-slots N|auto|off  Qwen4 MoE / Gemma-4-26B-A4B: keep N routed experts per layer-equivalent on the GPU and the rest\n"
        "                                in pinned host RAM or checkpoint-backed tiers (LRU, bit-exact). auto sizes N from free VRAM and keeps\n"
        "                                every expert resident when all fit. Qwen4 global/rrip accepts 5..512, per-layer 64..512; Gemma-4 accepts\n"
        "                                16..128. Single card. Env: XE_MOE_CACHE_SLOTS. Default off.\n"
        "  --moe-cache-policy global|per-layer|rrip   Qwen4: global (default) decode evicts the least recently used expert of ANY layer;\n"
        "                                per-layer: every layer keeps its own N slots; rrip: RRIP-FP M=5 frequency-priority replacement\n"
        "                                over the global pool. Prefill is per-layer in all three. Env: XE_MOE_CACHE_POLICY.\n"
        "  --moe-host-gb GiB|auto        Qwen4 MoE only: pinned host RAM for the routed experts (with --moe-cache-slots). auto (default):\n"
        "                                the full set when MemAvailable covers it plus 4 GiB, else all the RAM that is free. A value below the\n"
        "                                routed size caps tier 2; the rest is read from the checkpoint on a miss (O_DIRECT where the disk allows it;\n"
        "                                bit-exact). Needs room for 320 experts. Env: XE_MOE_HOST_GB.\n"
        "  --moe-cpu-cold auto|on|off    Run cold RAM-resident experts on the CPU instead of moving them over PCIe. auto (when the flag is used)\n"
        "                                picks CPU only when the detected cores and measured memory bandwidth beat PCIe BCS by 1.25x and the model\n"
        "                                format supports it; on forces it (fails closed for unsupported formats); off keeps PCIe BCS. Qwen4 MoE\n"
        "                                needs --moe-cache-slots. Not set: XE_MOE_CPU_COLD=0|1|fast keeps its engine meaning. `xe-serve doctor`\n"
        "                                prints the decision and why. Env: XE_MOE_CPU_COLD=auto|on|off.\n"
        "  --moe-kv-lend 0|1             Qwen4 MoE only, with --moe-cache-slots and --kv-unified: lend unmapped unified-KV pages to extra\n"
        "                                expert slots while contexts are short, and take them back (drain, evict, unmap) before KV needs them.\n"
        "                                A reserve of 1/16 of the pool is never lent. One residency class only. Bit-exact. Env: XE_MOE_KV_LEND.\n"
        "  --moe-hot-profile PATH        Qwen4 MoE only, with --moe-cache-slots: persistent hot-expert ranking (XEH1, CRC32C, bound to the model\n"
        "                                and layer range; a mismatch fails closed). Fills VRAM slots hottest-first at start, pre-stages the next\n"
        "                                ranks into tier-2 host RAM, saves atomically on shutdown and every 300 s. Env: XE_MOE_HOT_PROFILE.\n"
        "  --ngram-table PATH            Qwen4 MoE only: host PLE N-gram table path (XE4NGR1: ngram_int8_row128.bin or ngram_lm4_row128.bin;\n"
        "                                auto-discovered inside --model when omitted).\n"
        "  --ngram-residency auto|ram|nvme|mmap  Qwen4 MoE only: PLE table residency policy (default auto: RAM when table + 4 GiB margin +\n"
        "                                MoE reserve fit in MemAvailable, else NVMe; invalid values fail closed). Env: XE_NGRAM_RESIDENCY.\n"
        "  --ngram-cache-mb N            Qwen4 MoE only: NVMe PLE row-cache budget in MiB (16..16384, default 256). Env: XE_NGRAM_CACHE_MB.\n"
        "  --prefix-cache-nvme-dir DIR   Qwen4 MoE only: opt-in Tier-3 NVMe prefix-cache spillover directory (XEP3 v1, O_DIRECT with buffered\n"
        "                                fallback, CRC32C fail-closed reload). Cold snapshots evicted from Tier-2 RAM spill here at zero RAM\n"
        "                                cost. Default OFF (zero disk I/O, zero threads). Env: XE_PREFIX_CACHE_NVME_DIR.\n"
        "  --prefix-cache-nvme-gb N      Max disk quota in GiB for Tier-3 NVMe prefix cache (1..4096, default 32). Env: XE_PREFIX_CACHE_NVME_GB.\n"
        "  --prefix-cache-system-map N   Qwen4 MoE only: pin up to N (0..256, default 0=off) distinct system-prompt base snapshots in Tier-2 RAM;\n"
        "                                pinned bases are protected from LRU eviction and immediately spilled to Tier-3 when attached.\n"
        "                                Env: XE_PREFIX_CACHE_SYSTEM_MAP. Invalid values fail closed.\n"
        "  --pp N|auto                   Pipeline parallelism on Qwen4 MoE, DeepSeek-V4.1, GLM-5.3 and NemoChonk: N stages on N GPUs\n"
        "                                (--devices csv|all|auto; automatic picks the strongest N). Qwen4 MoE stage s runs a layer range and passes\n"
        "                                the 4H hyper-connection state to stage s+1 (P2P copy, pinned-host fallback). Gives capacity, not speed:\n"
        "                                stages run one after another. Qwen4 output is bit-identical to --pp 1 and works with resident weights,\n"
        "                                --moe-cache-slots (per stage), --kv-quant int8|int4, the prefix cache and --max-concurrent. Qwen4 rejects\n"
        "                                --tp > 1, --loop, --dflash and --mtp-k > 0. Default split balances resident bytes (non-expert bytes with the cache on).\n"
        "  --pp-split a[,b..]            First layer of stages 1..N-1 (N-1 increasing indices) instead of the balanced split.\n"
        "  --ep N                        DeepSeek-V4.1 / GLM-5.3 / NemoChonk only: pure expert parallelism, N = 1|2 (default 1; env XE_DSV41_EP,\n"
        "                                or XE_GLM5_EP for GLM-5.3). --ep 2 runs the full layer stack on 2 GPUs (--devices csv of 2, or\n"
        "                                strongest 2 visible by default), each owning routed experts e%%2==rank with no expert duplication in\n"
        "                                VRAM/RAM, and all-reduces the routed MoE partial over P2P each layer. MTP (DSpark /\n"
        "                                GLM-5.3 layer-N NextN) runs on rank 0. Rejects --pp > 1, --pp-split, --tp > 1 and --device.\n"
        "  --pp auto                     Zero-config topology for the pipeline families, picked from each GPU's real VRAM and bandwidth\n"
        "                                (the candidates are --devices, default all visible supported GPUs). Qwen4 MoE chooses pp 1 when the model fits\n"
        "                                one GPU; else the fewest GPUs that hold it resident, split in proportion to usable VRAM (a 30.3 GiB and a\n"
        "                                22.5 GiB card get 57 : 43); else every candidate GPU runs a stage and --moe-cache-slots auto turns on\n"
        "                                (--moe-cache-slots off forbids that and fails closed). An explicit --moe-cache-slots keeps your setting.\n"
        "                                Prints one 'topology' line. Ignores --device. Rejects --pp-split, --tp > 1, --loop.\n"
        "  --devices csv|all|auto        GPUs for --tp / --pp / --ep. all = choose from every visible supported GPU; auto = omit. A singleton selects\n"
        "                                one GPU without a parallel mode. A fixed parallel size picks the strongest matching cards; an explicit CSV keeps its\n"
        "                                order except under --pp auto, which may order stronger cards at the pipeline ends. `--devices all` alone means --pp auto.\n"
        "  --tp-ratio A:B|auto           Qwen4 MoE --tp 2: rank0:rank1 share of each split dimension (128-aligned). Only 1:1 (the default)\n"
        "                                runs today; other ratios and auto fail closed before model load until per-rank sharding lands.\n"
        "  --tp-collective-dtype bf16|int8  Qwen4 MoE --tp 2: dtype of prefill (M > 32 rows) all-reduce and SP RS/AG collectives. int8 sends\n"
        "                                per-128-block INT8 + FP32 scales (~1.94x fewer bytes) and is approximate; decode and speculative verify\n"
        "                                (M <= 32) always stay exact BF16. Default bf16. Env alias when the flag is absent: XE_TP_PREFILL_INT8=0|1.\n\n"
        "Supported models (fail-closed DNR-014):\n"
        "  - Qwen3.5 / Qwen3.8 Hybrid (XeBit4, XeBit3.6m, XeBit3) + optional --dflash2\n"
        "  - Inkling-2-Mini (native NVFP4 / MXFP8) + built-in --dspark 1..7\n"
        "  - Gemma-4-26B-A4B / dense Gemma-4-12B (XeBit4) + optional --suffix-draft 1..7\n"
        "    or DFlash block drafting on dense Gemma-4 --dflash <z-lab/gemma4-12B-it-DFlash dir> --dflash-k 1..7\n"
        "  - Qwen4-35B-A3B MoE (XeBit4, XeBit3.6m, XeBit3) + host N-gram (--ngram-table) + built-in --mtp-k 0..7\n"
        "    or DFlash-2 block drafting --dflash <RadixArk/Qwen4-35B-A3B-Dflash2 dir> --dflash-k 1..7 (TP=1 and TP=2)\n"
        "  - Gemma-4-E4B-it (XeBit4) + optional --mtp-model <E4B Assistant directory> --mtp-k 1..7\n"
        "  - Nanbeige4.3-33B / Llama dense (EXL3, XeBit4) + optional --suffix-draft 1..7\n"
        "  - DeepSeek-V4.1-Flash 1017/1214 (EXL3 mul1, native FP8 + MXFP4, or XeBit3 experts / FP8 or LM4 Engram):\n"
        "      --pp N|auto --devices all|<csv> --expert-vram-slots N --moe-host-gb GiB|auto\n"
        "      --engram-dir <dir> (repeatable) --engram-format auto|fp8|lm4 --vram-cap <GiB>\n"
        "      --yoco-prefill-keep N|auto (0 = every layer runs every prompt token) --yoco-prefill-mode exact|compact\n"
        "      --dspark 0..15 (default dspark_block_size; above it the DSpark blocks chain, XE_DSPARK_CHAIN)\n");
}

static std::atomic<xe2::launcher::LauncherServer*> g_active_launcher{nullptr};
static void launcher_signal_handler(int) {
    if (auto* srv = g_active_launcher.load(std::memory_order_acquire)) {
        srv->request_stop();
    }
}

static int run_launcher_subcommand(int argc, char** original_argv) {
    using namespace xe2::launcher;
    LauncherConfig lcfg;
    std::string err;
    const ArgsResult ar = parse_launcher_args(argc - 1, original_argv + 1, lcfg, &err);
    if (ar == ArgsResult::Help) {
        std::fputs(launcher_usage().c_str(), stdout);
        return 0;
    }
    if (ar == ArgsResult::Error) {
        std::fprintf(stderr, "Error: %s\n\n%s", err.c_str(), launcher_usage().c_str());
        return 2;
    }
    if (lcfg.models_dir.empty()) {
        const char* home = std::getenv("HOME");
        lcfg.models_dir = (home && *home) ? (std::string(home) + "/models") : "/tmp/xe-serve-models";
    } else if (lcfg.models_dir.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (home && *home) lcfg.models_dir = std::string(home) + lcfg.models_dir.substr(1);
    }
    try {
        lcfg.models_dir = std::filesystem::weakly_canonical(std::filesystem::absolute(lcfg.models_dir)).string();
    } catch (...) {}

    std::vector<xe2::quickstart::DetectedGpu> detected;
    try {
        for (const auto& d : xe2::L0Runtime::probe_devices()) {
            detected.push_back(xe2::quickstart::DetectedGpu{d.name, d.vram_bytes, d.device_id, d.arch_tag});
        }
    } catch (...) {}

    auto make_hw = [&]() -> HardwareState {
        HardwareState hw;
        hw.devices = detected;
        hw.gpus = detected.empty() ? 1 : (int)detected.size();
        if (!detected.empty()) {
            uint64_t min_vram = detected.front().vram_bytes;
            for (const auto& d : detected) min_vram = std::min(min_vram, d.vram_bytes);
            hw.per_gpu_vram_gb = (double)min_vram / 1073741824.0;
        }
        const HostRam ram = probe_host_ram_gb();
        hw.host_ram_gb = ram.total_gb;
        hw.host_ram_avail_gb = ram.avail_gb;
        hw.storage = probe_storage(lcfg.models_dir);
        return hw;
    };

    const std::string default_serve_host = lcfg.host == "0.0.0.0" ? "0.0.0.0" : "127.0.0.1";

    LauncherCallbacks cb;
    cb.ui_html = []() -> std::string { return std::string(kLauncherUiHtml); };
    cb.build_state_json = [&](const ServerRuntimeState& s, const DownloadRuntimeState& d) -> std::string {
        const HardwareState hw = make_hw();
        const auto recipes = build_catalog(hw, lcfg.models_dir, lcfg.serve_port, default_serve_host);
        std::string base = catalog_state_to_json(hw, recipes, lcfg.models_dir, default_serve_host, lcfg.serve_port);
        if (!base.empty() && base.back() == '}') base.pop_back();
        base += ",\"version\":" + json_stringify(xe2::proto::jv_str(XE_SERVE_VERSION));
        base += ",\"models_dir\":" + json_stringify(xe2::proto::jv_str(lcfg.models_dir));
        base += ",\"serve_port\":" + std::to_string(lcfg.serve_port);
        base += ",\"serve_host\":" + json_stringify(xe2::proto::jv_str(default_serve_host));
        base += ",\"server\":" + server_state_json(s);
        base += ",\"download\":" + download_state_json(d);
        base += "}";
        return base;
    };
    cb.resolve_start = [&](const std::string& recipe_id, const std::string& overrides_json) -> LauncherCallbacks::StartSpec {
        const HardwareState hw = make_hw();
        const auto recipes = build_catalog(hw, lcfg.models_dir, lcfg.serve_port, default_serve_host);
        const Recipe* rec = nullptr;
        for (const auto& r : recipes) {
            if (r.id == recipe_id) { rec = &r; break; }
        }
        if (!rec) throw std::invalid_argument("Unknown recipe_id: " + recipe_id);

        LaunchOverrides ov;
        if (!overrides_json.empty()) {
            const JsonVal j = JsonParser::parse(overrides_json);
            if (j.type == JsonVal::Object) {
                if (j.has("max_seq") && j.at("max_seq").type == JsonVal::Number)
                    ov.max_seq = (int)j.at("max_seq").as_int();
                if (j.has("moe_host_gb") && j.at("moe_host_gb").type == JsonVal::Number)
                    ov.moe_host_gb = (int)j.at("moe_host_gb").as_int();
                if (j.has("kv_quant") && j.at("kv_quant").type == JsonVal::String)
                    ov.kv_quant = j.at("kv_quant").str;
                if (j.has("spec_k") && j.at("spec_k").type == JsonVal::Number)
                    ov.spec_k = (int)j.at("spec_k").as_int();
                if (j.has("compact_threshold") && j.at("compact_threshold").type == JsonVal::Number)
                    ov.compact_threshold = j.at("compact_threshold").num;
                if (j.has("port") && j.at("port").type == JsonVal::Number)
                    ov.port = (int)j.at("port").as_int();
                if (j.has("expose_lan") && j.at("expose_lan").type == JsonVal::Bool)
                    ov.expose_lan = j.at("expose_lan").b;
            }
        }
        LauncherCallbacks::StartSpec spec;
        spec.recipe_id = rec->id;
        spec.port = ov.port > 0 ? ov.port : lcfg.serve_port;
        spec.host = ov.expose_lan ? "0.0.0.0" : default_serve_host;
        spec.serve_argv = build_serve_argv(*rec, ov, lcfg.models_dir, default_serve_host, lcfg.serve_port);
        spec.display_cmd = join_cmd("xe-serve", spec.serve_argv);
        return spec;
    };
    cb.resolve_downloads = [&](const std::string& recipe_id, const std::string& part_id) -> std::vector<LauncherCallbacks::DownloadSpec> {
        const HardwareState hw = make_hw();
        const auto recipes = build_catalog(hw, lcfg.models_dir, lcfg.serve_port, default_serve_host);
        const Recipe* rec = nullptr;
        for (const auto& r : recipes) {
            if (r.id == recipe_id) { rec = &r; break; }
        }
        if (!rec) throw std::invalid_argument("Unknown recipe_id: " + recipe_id);
        std::vector<LauncherCallbacks::DownloadSpec> out;
        const bool want_all = part_id.empty() || part_id == "all";
        for (const auto& p : rec->downloads) {
            if (!want_all && p.id != part_id) continue;
            if (want_all && p.installed) continue;
            LauncherCallbacks::DownloadSpec ds;
            ds.recipe_id = rec->id;
            ds.part_id = p.id;
            ds.repo = p.repo;
            ds.revision = p.revision;
            ds.include = p.include;
            ds.exclude = p.exclude;
            ds.target_dir = p.target_subdir;
            out.push_back(std::move(ds));
        }
        if (out.empty()) {
            if (want_all) throw std::invalid_argument("All downloadable parts for " + recipe_id + " are already installed");
            throw std::invalid_argument("Unknown download part_id: " + part_id);
        }
        return out;
    };

    LauncherServer server(lcfg, std::move(cb));
    if (!server.listen(&err)) {
        std::fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    g_active_launcher.store(&server, std::memory_order_release);
    std::signal(SIGINT, launcher_signal_handler);
    std::signal(SIGTERM, launcher_signal_handler);
    server.serve();
    g_active_launcher.store(nullptr, std::memory_order_release);
    return 0;
}

struct MainTopologyDevice {
    xe2::TopologyGpu topo;
    uint32_t device_id = 0;
    std::string arch_tag;
};

static std::string topology_bdf_string(uint32_t domain, uint32_t bus, uint32_t device, uint32_t function) {
    std::ostringstream os;
    os << std::hex << std::nouppercase << std::setfill('0')
       << std::setw(4) << domain << ':' << std::setw(2) << bus << ':'
       << std::setw(2) << device << '.' << function;
    return os.str();
}

// Enumerate GPUs in exactly L0Runtime's driver/device order without constructing a runtime.
// Peer edges are retained only when Level Zero reports access in both directions. Display
// ownership is matched by PCI BDF, never by assuming DRM cardN and Level Zero ordinal N agree.
static std::vector<MainTopologyDevice> discover_topology_devices() {
    std::vector<MainTopologyDevice> out;
    std::vector<ze_device_handle_t> handles;
    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return out;
    uint32_t drv_count = 0;
    if (zeDriverGet(&drv_count, nullptr) != ZE_RESULT_SUCCESS || drv_count == 0) return out;
    std::vector<ze_driver_handle_t> drivers(drv_count);
    if (zeDriverGet(&drv_count, drivers.data()) != ZE_RESULT_SUCCESS) return out;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        xe2::ze_check(zeDeviceGet(drv, &dc, nullptr), "zeDeviceGet(count)");
        if (dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        xe2::ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            xe2::ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            uint64_t vram = 0;
            uint32_t mc = 0;
            xe2::ze_check(zeDeviceGetMemoryProperties(dev, &mc, nullptr), "zeDeviceGetMemoryProperties(count)");
            if (mc > 0) {
                std::vector<ze_device_memory_properties_t> mp(mc);
                for (auto& m : mp) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                xe2::ze_check(zeDeviceGetMemoryProperties(dev, &mc, mp.data()), "zeDeviceGetMemoryProperties");
                vram = mp[0].totalSize;
            }
            MainTopologyDevice d;
            d.topo.index = (int)out.size();
            d.topo.vram_bytes = vram;
            d.topo.bandwidth_gbps = xe2::gpu_bandwidth_gbps(props.deviceId);
            d.device_id = props.deviceId;
            d.arch_tag = xe2::doctor::battlemage_arch(props.deviceId);
            if (d.arch_tag.empty()) d.arch_tag = "spirv-jit";
            out.push_back(d);
            handles.push_back(dev);
        }
    }
    for (size_t i = 0; i < handles.size(); ++i) {
        for (size_t j = i + 1; j < handles.size(); ++j) {
            ze_bool_t forward = 0, backward = 0;
            const bool both = zeDeviceCanAccessPeer(handles[i], handles[j], &forward) == ZE_RESULT_SUCCESS && forward != 0 &&
                              zeDeviceCanAccessPeer(handles[j], handles[i], &backward) == ZE_RESULT_SUCCESS && backward != 0;
            if (both) {
                out[i].topo.peers.push_back((int)j);
                out[j].topo.peers.push_back((int)i);
            }
        }
    }

    const auto drm_gpus = xe2::doctor::scan_intel_gpus("/sys");
    for (size_t i = 0; i < handles.size(); ++i) {
        ze_pci_ext_properties_t pci{};
        pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        if (zeDevicePciGetPropertiesExt(handles[i], &pci) != ZE_RESULT_SUCCESS) continue;
        const std::string bdf = topology_bdf_string(pci.address.domain, pci.address.bus, pci.address.device, pci.address.function);
        for (const auto& g : drm_gpus) {
            if (g.bdf != bdf) continue;
            out[i].topo.has_display = !xe2::doctor::connected_connectors("/sys", g.card).empty();
            break;
        }
    }
    return out;
}

static std::vector<xe2::TopologyGpu> topology_public_devices(const std::vector<MainTopologyDevice>& devices) {
    std::vector<xe2::TopologyGpu> out;
    out.reserve(devices.size());
    for (const auto& d : devices) out.push_back(d.topo);
    return out;
}

static std::vector<xe2::TopologyGpu> topology_battlemage_preferred_devices(const std::vector<MainTopologyDevice>& devices) {
    bool has_bmg = false;
    for (const auto& d : devices) has_bmg = has_bmg || !xe2::doctor::battlemage_arch(d.device_id).empty();
    std::vector<xe2::TopologyGpu> out;
    out.reserve(devices.size());
    for (const auto& d : devices) {
        if (!has_bmg || !xe2::doctor::battlemage_arch(d.device_id).empty()) out.push_back(d.topo);
    }
    return out;
}

static std::vector<xe2::TopologyGpu> topology_doctor_devices(const std::vector<MainTopologyDevice>& devices) {
    std::vector<xe2::TopologyGpu> out = topology_battlemage_preferred_devices(devices);
    for (auto& topo : out) {
        if (topo.index < 0 || topo.index >= (int)devices.size()) continue;
        const uint64_t known = xe2::doctor::known_vram_bytes(devices[(size_t)topo.index].device_id);
        if (known > 0) topo.vram_bytes = known;   // informational recipes use nominal marketing capacity
    }
    return out;
}

static int run_main(int argc, char** original_argv) {
    if (argc >= 2) {
        const std::string cmd = original_argv[1];
        if (cmd == "inspect") return xe2::run_checkpoint_inspect(argc, original_argv);
        if (cmd == "launcher" || cmd == "ui") return run_launcher_subcommand(argc, original_argv);
        if (cmd == "doctor") {
            return xe2::doctor::run_doctor_subcommand(argc, original_argv, [] {
                int battlemage_visible = 0;
                for (const auto& d : xe2::L0Runtime::probe_devices()) {
                    if (!xe2::doctor::battlemage_arch(d.device_id).empty()) ++battlemage_visible;
                }
                return battlemage_visible;
            }, nullptr, nullptr, [] {
                return topology_doctor_devices(discover_topology_devices());
            });
        }
        if (cmd == "quickstart") {
            auto probe_quickstart = []() -> std::vector<xe2::quickstart::DetectedGpu> {
                std::vector<xe2::quickstart::DetectedGpu> out;
                for (const auto& d : xe2::L0Runtime::probe_devices()) {
                    out.push_back(xe2::quickstart::DetectedGpu{d.name, d.vram_bytes, d.device_id, d.arch_tag});
                }
                return out;
            };
            return xe2::quickstart::run_quickstart_subcommand(argc, original_argv, probe_quickstart);
        }
        auto probe_gpus = []() -> std::vector<xe2::agent::GpuInfo> {
            std::vector<xe2::agent::GpuInfo> out;
            for (const auto& d : xe2::L0Runtime::probe_devices()) {
                out.push_back(xe2::agent::GpuInfo{d.name, d.vram_bytes});
            }
            return out;
        };
        if (cmd == "agent" || cmd == "launch") return xe2::agent::run_agent_subcommand(argc, original_argv, probe_gpus);
        if (cmd == "env") return xe2::agent::run_env_subcommand(argc, original_argv, probe_gpus);
        if (cmd == "stop") return xe2::agent::run_stop_subcommand(argc, original_argv);
        if (cmd == "addon" || cmd == "addons") return xe2::addons::run_addon_subcommand(argc, original_argv);
    }
    const auto argv = xe2::merge_cli_config(argc, original_argv);
    argc = (int)argv.size();
    std::string model_dir;
    std::string kernel_dir;
    std::string kv_dtype_str = "bf16";
    std::string kv_quant_str = "bf16";
    std::string prompt_csv;
    std::string prompt_file;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string dump_logits_path;
    std::string eval_seq_in;
    std::string eval_seq_out;
    std::string eval_prefill_in;
    std::string eval_prefill_out;
    int eval_prefill_split = 0;
    bool eval_prefill_split_set = false;
    std::string dflash2_dir;
    std::string dflash2_lmhead_path;
    bool want_dflash = false;
    std::string dflash_dir; // Qwen4 DFlash-2 drafter (--dflash [DIR] / --dflash-model)
    bool want_loop = false;
    std::string loop_dir;   // Looped-Qwen4-35B-A3B adapter dir (--loop [DIR])
    int loop_depth = 0;     // --loop-depth {1,2,3} (defaults to bundle num_passes or 3 when --loop is set)
    std::string vision_path; // --vision [<file_or_dir>] (Qwen4 Vision ViT weights)
    bool want_vision = false;
    bool no_vision = false;  // --no-vision (explicitly disable vision to save ~1.0 GiB VRAM)
    std::string vision_residency_arg; // --vision-residency <vram|ram>; XE_VISION_RESIDENCY when the flag is absent
    bool vision_residency_flag = false;
    std::vector<std::string> cli_image_paths; // --image <path> for CLI multimodal chat
    std::string verify_vision_png;
    std::string verify_vision_ref;
    std::string dflash_vocab_map; // Qwen4 DFlash-2 compact draft head: raw int32 path, "auto", or "" (sidecar)
    int dflash_k = 7;
    bool set_dflash_k = false;
    std::string ngram_table_path;
    int mtp_k = 0;
    bool mtp_k_set = false;           // --mtp-k was given (glm5_next: 0 turns the draft block off)
    std::string mtp_weights_arg;      // --mtp-weights <dir>
    bool solospec_flag = false;       // --solospec (glm5_next / qwen4_moe / qwen4_exp)
    bool solospec_k_set = false;
    int solospec_k = 0;
    int tool_loop_guard = 0;          // --tool-loop-guard 0|3..16 (env XE_TOOL_LOOP_GUARD)
    bool tool_loop_guard_set = false;
    std::string pd_role_arg = "none"; // --pd-role none|prefill|decode
    std::string pd_bind_arg;          // --pd-bind <host:port>
    std::string pd_peer_arg;          // --pd-prefill-peer <host:port>
    int pd_min_tokens = 512;          // --pd-min-tokens N
    std::string pd_key_env = "XE_PD_KEY"; // --pd-key-env <ENV>
    bool pd_key_env_set = false;
    std::string mtp_model_dir;
    std::string served_model_name;
    std::string host = "127.0.0.1";
    std::string cors_origin;
    std::string api_key;
    bool api_key_flag = false;
    double idle_exit_seconds = 0.0;
    bool explicit_kernels = false;
    int port = 8000;
    int device_idx = 0;
    bool device_set = false;
    int tp_size = 1;
    int pp_size = 1;            // --pp N: pipeline stages, one per GPU
    bool pp_set = false;        // --pp was given
    bool pp_auto = false;       // --pp auto (or --devices all without --pp/--tp): the planner picks pp, the split and the expert cache
    std::string pp_split_arg;   // --pp-split a[,b..]: first layer of stages 1..pp-1; empty = balance resident bytes
    std::string ep_arg;         // --ep N (DeepSeek-V4.1 pure expert parallelism, 1|2); env XE_DSV41_EP
    int ep_size = 1;
    std::vector<std::string> engram_dirs;        // deepseek_v41: --engram-dir (repeatable)
    std::string engram_format_arg = "auto";      // deepseek_v41: --engram-format auto|fp8|lm4
    int expert_vram_slots = -1;                  // deepseek_v41: --expert-vram-slots N (per stage)
    float moe_cache_bias = 0.0f;                 // deepseek_v41: --moe-cache-bias <0..1> (opt-in near-tie cache routing)
    std::string yoco_keep_arg;                   // deepseek_v41: --yoco-prefill-keep N|auto (0 = off); env XE_DSV41_YOCO_KEEP
    std::string yoco_mode_arg;                   // deepseek_v41: --yoco-prefill-mode exact|compact; env XE_DSV41_YOCO_MODE
    bool moe_host_off = false;                   // deepseek_v41: --moe-host-gb off (disables persistent host tier)
    std::optional<xe2::TpRatio> tp_ratio;   // --tp-ratio A:B|auto
    std::optional<std::string> tp_collective_dtype_arg; // --tp-collective-dtype bf16|int8
    std::optional<std::string> exl3_prefill_dtype_arg;  // --exl3-prefill-dtype auto|int8|fp16
    int max_concurrent = 1;
    int decode_steps_per_prefill = 1;
    std::optional<int> prefill_layer_slice_arg; // --prefill-layer-slice N (0 = off, 1..num_layers up to 64); env XE_PREFILL_LAYER_SLICE
    int max_body_mb = 64;
    xe2::responses::HistoryLimits response_history;
    size_t vision_image_cache_bytes = xe2::Qwen4ImageCache::default_capacity_bytes;
    size_t history_ttl_seconds = static_cast<size_t>(response_history.ttl.count());
    struct ResponseLimitOption {
        std::string_view flag;
        const char* environment;
        size_t& value;
        size_t unit;
        long long maximum;
        bool from_cli = false;
    };
    constexpr size_t mib = 1ULL << 20;
    constexpr long long max_mib = 1048576;
    ResponseLimitOption response_limits[] = {
        {"--response-history-mb", "XE_SERVE_RESPONSE_HISTORY_MB", response_history.bytes, mib, max_mib},
        {"--response-history-max-responses", "XE_SERVE_RESPONSE_HISTORY_MAX_RESPONSES", response_history.responses, 1, 16384},
        {"--response-history-max-expanded-mb", "XE_SERVE_RESPONSE_HISTORY_MAX_EXPANDED_MB",
         response_history.expanded_bytes, mib, max_mib},
        {"--response-history-in-flight-mb", "XE_SERVE_RESPONSE_HISTORY_IN_FLIGHT_MB",
         response_history.in_flight_bytes, mib, max_mib},
        {"--response-history-ttl", "XE_SERVE_RESPONSE_HISTORY_TTL", history_ttl_seconds, 1, 31536000},
        {"--response-token-cache-mb", "XE_SERVE_RESPONSE_TOKEN_CACHE_MB", response_history.token_cache_bytes, mib, max_mib},
        {"--vision-image-cache-mb", "XE_SERVE_VISION_IMAGE_CACHE_MB", vision_image_cache_bytes, mib, max_mib},
    };
    auto sse_keep_alive_interval = HttpServerConfig{}.sse_keep_alive_interval;
    double header_timeout_s = HttpServerConfig{}.header_timeout_seconds;
    double keep_alive_timeout_s = HttpServerConfig{}.keep_alive_idle_seconds;
    double request_timeout_s = HttpServerConfig{}.request_timeout_seconds;
    std::string devices_csv;
    bool devices_set = false;
    int max_seq = 32768;
    int max_tokens = 128;
    int default_max_tokens = 0;
    double compact_threshold = HttpServerConfig{}.compact_threshold;
    bool compact_threshold_set = false;
    bool log_requests = false;
    int suffix_k = 0;
    int dspark_k = 0;
    bool dspark_set = false;
    int draft_k = 7;
    bool set_draft_k = false;
    int bench_depth = 0;
    int prefill_chunk = 0;
    std::string moe_cache_arg; // --moe-cache-slots <N|auto|off>; XE_MOE_CACHE_SLOTS when the flag is absent
    std::string moe_policy_arg; // --moe-cache-policy <global|per-layer|rrip>; XE_MOE_CACHE_POLICY when the flag is absent
    std::string moe_host_arg;   // --moe-host-gb <GiB|auto>; XE_MOE_HOST_GB when the flag is absent
    std::string moe_cpu_cold_arg; // --moe-cpu-cold auto|on|off; XE_MOE_CPU_COLD=auto|on|off when the flag is absent
    std::optional<std::string> moe_kv_lend_arg;     // --moe-kv-lend <0|1>; XE_MOE_KV_LEND when the flag is absent
    std::optional<std::string> moe_hot_profile_arg; // --moe-hot-profile <path>; XE_MOE_HOT_PROFILE when the flag is absent
    bool serve_mode = false;
    bool repl_mode = false;
    bool no_graph = false;
    bool verify_w4a8 = false;
    bool dpas_m1 = false;
    bool force_spirv = false;
    bool stop_on_eos = false;
    bool force_greedy = false;
    bool print_token_ids = false;
    bool enable_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    bool cli_effort_explicit = false;
    bool cli_effort_medium = false;
    int thinking_token_budget = -1;
    std::string thinking_budget_message;
    bool prefix_cache_enabled = true;
    bool prefix_cache_asked = false;  // --prefix-cache given (and not undone by a later --no-prefix-cache)
    bool check_updates = true;
    int64_t prefix_cache_mb = -1; // -1 => auto (min(4096 MiB, 25% MemAvailable) when >= 8 GiB free, else 0); N => min(N MiB, 25% MemAvailable)
    bool prefix_cache_nvme_dir_set = false;
    std::string prefix_cache_nvme_dir_arg;
    bool prefix_cache_nvme_gb_set = false;
    std::string prefix_cache_nvme_gb_arg;
    bool prefix_cache_system_map_set = false;
    std::string prefix_cache_system_map_arg;
    int kv_unified_flag = -1;     // -1 => auto (single GPU: ON unless --loop; --tp/--pp: ON when max_concurrent > 1); 0 => off; 1 => on
    bool kv_quant_explicit = false; // --kv-quant given: never auto-switch the KV dtype
    int64_t kv_pool_mb = 0;       // --kv-pool-mb <MiB> (0 => auto from free VRAM)
    std::string vram_reserve_arg; // --vram-reserve-mb <MiB>; XE_VRAM_RESERVE_MB when the flag is absent
    bool set_temp = false, set_top_p = false, set_top_k = false;
    float cli_temp = 0.0f, cli_top_p = 1.0f;
    int cli_top_k = 0;
    uint64_t seed = 42;
    xe2::SamplingParams cli_sampling;

    auto parse_int = [](const std::string& flag, const std::string& s) -> int {
        size_t idx = 0;
        int v = std::stoi(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        return v;
    };
    auto parse_u64 = [](const std::string& flag, const std::string& s) -> uint64_t {
        size_t idx = 0;
        uint64_t v = std::stoull(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
        return v;
    };
    auto parse_f32 = [](const std::string& flag, const std::string& s) -> float {
        size_t idx = 0;
        float v = std::stof(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid float for " + flag + ": " + s);
        if (!std::isfinite(v)) throw std::runtime_error(flag + " must be a finite number (got " + s + ")");
        return v;
    };
    auto parse_f64 = [](const std::string& flag, const std::string& s) -> double {
        size_t idx = 0;
        double v = 0.0;
        try {
            v = std::stod(s, &idx);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid number for " + flag + ": " + s);
        }
        if (idx != s.size()) throw std::runtime_error("Invalid number for " + flag + ": " + s);
        if (!std::isfinite(v)) throw std::runtime_error(flag + " must be a finite number (got " + s + ")");
        return v;
    };
    auto parse_i64 = [](const std::string& flag, const std::string& s) -> long long {
        size_t idx = 0;
        long long v = 0;
        try {
            v = std::stoll(s, &idx);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        }
        if (idx != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        return v;
    };
    auto next_val = [&](const std::string& flag, int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version" || a == "-V") {
            // One line, stable token order; "xe-serve <semver>" stays the leading prefix for older scripts.
            std::printf("xe-serve %s (commit %s, kernel-pack %s/sha256 %.8s, pack-schema %d, api %s, features: %s)\n",
                        XE_SERVE_VERSION, XE_SERVE_BUILD_COMMIT, XE_SERVE_KERNEL_PACK_VERSION,
                        XE_SERVE_KERNEL_PACK_SHA256, XE_SERVE_KERNEL_PACK_SCHEMA, XE_SERVE_API_VERSION,
                        XE_SERVE_FEATURES);
            return 0;
        }
        else if (a == "--list-devices") { xe2::L0Runtime::list_devices(); return 0; }
        else if (a == "--cors-origin") cors_origin = next_val(a, i);
        else if (a == "--api-key") { api_key = next_val(a, i); api_key_flag = true; }
        else if (a == "--idle-exit") {
            std::string derr;
            if (!xe2::proto::parse_duration_seconds(next_val(a, i), idle_exit_seconds, derr)) {
                throw std::runtime_error("--idle-exit: " + derr);
            }
        }
        else if (a == "serve" && i == 1) serve_mode = true;
        else if ((a == "repl" && i == 1) || a == "--repl") repl_mode = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--host") host = next_val(a, i);
        else if (a == "--port") port = parse_int(a, next_val(a, i));
        else if (a == "--served-model-name") served_model_name = next_val(a, i);
        else if (a == "--model") model_dir = next_val(a, i);
        else if (a == "--kernels") { kernel_dir = next_val(a, i); explicit_kernels = true; }
        else if (a == "--device") { device_idx = parse_int(a, next_val(a, i)); device_set = true; }
        else if (a == "--tp") tp_size = parse_int(a, next_val(a, i));
        else if (a == "--tp-ratio") tp_ratio = xe2::q4_parse_tp_ratio(next_val(a, i));
        else if (a == "--tp-collective-dtype") tp_collective_dtype_arg = next_val(a, i);
        else if (a == "--exl3-prefill-dtype") exl3_prefill_dtype_arg = next_val(a, i);
        else if (a == "--pp") {
            const std::string v = next_val(a, i);
            if (v == "auto") { pp_auto = true; pp_set = true; }
            else { pp_size = parse_int(a, v); pp_auto = false; pp_set = true; }
        }
        else if (a == "--pp-split") pp_split_arg = next_val(a, i);
        else if (a == "--ep") ep_arg = next_val(a, i);
        else if (a == "--engram-dir") engram_dirs.push_back(next_val(a, i));
        else if (a == "--engram-format") engram_format_arg = next_val(a, i);
        else if (a == "--expert-vram-slots") expert_vram_slots = parse_int(a, next_val(a, i));
        else if (a == "--yoco-prefill-keep") yoco_keep_arg = next_val(a, i);
        else if (a == "--yoco-prefill-mode") yoco_mode_arg = next_val(a, i);
        else if (a == "--moe-cache-bias") {
            moe_cache_bias = parse_f32(a, next_val(a, i));
            if (!std::isfinite(moe_cache_bias) || moe_cache_bias < 0.0f || moe_cache_bias >= 1.0f) {
                throw std::runtime_error("--moe-cache-bias must be in [0.0, 1.0) (0.0 = off / exact ndiff=0)");
            }
        }
        else if (a == "--devices") { devices_csv = next_val(a, i); devices_set = true; }
        else if (a == "--max-concurrent") max_concurrent = parse_int(a, next_val(a, i));
        else if (a == "--kv-unified") kv_unified_flag = 1;
        else if (a == "--no-kv-unified") kv_unified_flag = 0;
        else if (a == "--kv-pool-mb") {
            const int mb = parse_int(a, next_val(a, i));
            if (mb < 0) throw std::runtime_error("--kv-pool-mb must be >= 0 (0 = auto; got " + std::to_string(mb) + ")");
            kv_pool_mb = mb;
            if (kv_pool_mb > 0 && kv_unified_flag < 0) kv_unified_flag = 1;
        }
        else if (a == "--decode-steps-per-prefill") decode_steps_per_prefill = parse_int(a, next_val(a, i));
        else if (a == "--prefill-layer-slice") prefill_layer_slice_arg = parse_int(a, next_val(a, i));
        else if (a == "--max-body-mb") {
            const int mb = parse_int(a, next_val(a, i));
            if (mb < 1) throw std::runtime_error("--max-body-mb must be >= 1 (got " + std::to_string(mb) + ")");
            max_body_mb = mb;
        }
        else if (a == "--header-timeout" || a == "--keep-alive-timeout" || a == "--request-timeout") {
            // A socket that connects and stays silent holds one of the few HTTP workers until this runs out,
            // so "never" (0) is refused: the limit has to be finite.
            double& target = a == "--header-timeout" ? header_timeout_s
                           : a == "--keep-alive-timeout" ? keep_alive_timeout_s : request_timeout_s;
            std::string derr;
            if (!xe2::proto::parse_duration_seconds(next_val(a, i), target, derr)) throw std::runtime_error(a + ": " + derr);
            if (target <= 0.0) throw std::runtime_error(a + " must be greater than 0 (a finite limit is required)");
        }
        else if (a == "--sse-keep-alive-interval") {
            const int seconds = parse_int(a, next_val(a, i));
            if (seconds < 0) throw std::runtime_error("--sse-keep-alive-interval must be non-negative");
            sse_keep_alive_interval = std::chrono::seconds(seconds);
        }
        else if (a == "--max-seq") max_seq = parse_int(a, next_val(a, i));
        else if (a == "--max-tokens") max_tokens = parse_int(a, next_val(a, i));
        else if (a == "--default-max-tokens") {
            const int n = parse_int(a, next_val(a, i));
            if (n < 1) throw std::runtime_error("--default-max-tokens must be >= 1 (got " + std::to_string(n) + ")");
            default_max_tokens = n;
        }
        else if (a == "--compact-threshold") {
            const double f = parse_f64(a, next_val(a, i));
            if (!std::isfinite(f) || f < 0.0 || f > 1.0)
                throw std::runtime_error("--compact-threshold must be in [0, 1] (got " + std::to_string(f) + ")");
            compact_threshold = f;
            compact_threshold_set = true;
        }
        else if (a == "--log-requests") log_requests = true;
        else if (a == "--suffix-draft") suffix_k = parse_int(a, next_val(a, i));
        else if (a == "--dspark") { dspark_k = parse_int(a, next_val(a, i)); dspark_set = true; }
        else if (a == "--dflash2") dflash2_dir = next_val(a, i);
        else if (a == "--dflash2-lmhead") dflash2_lmhead_path = next_val(a, i);
        else if (a == "--dflash" || a == "--dflash-model") {
            want_dflash = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') dflash_dir = argv[++i];
        }
        else if (a == "--loop" || a == "--loop-adapter") {
            want_loop = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') loop_dir = argv[++i];
        }
        else if (a == "--loop-depth") loop_depth = parse_int(a, next_val(a, i));
        else if (a == "--vision") {
            want_vision = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') vision_path = argv[++i];
        }
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--vision-residency") { vision_residency_flag = true; vision_residency_arg = next_val(a, i); }
        else if (a == "--image") cli_image_paths.push_back(next_val(a, i));
        else if (a == "--verify-vision") {
            verify_vision_png = next_val(a, i);
            verify_vision_ref = next_val(a, i);
        }
        else if (a == "--dflash-k") { dflash_k = parse_int(a, next_val(a, i)); set_dflash_k = true; }
        else if (a == "--dflash-vocab-map") dflash_vocab_map = next_val(a, i);
        else if (a == "--draft-k") { draft_k = parse_int(a, next_val(a, i)); set_draft_k = true; }
        else if (a == "--ngram-table") ngram_table_path = next_val(a, i);
        else if (a == "--ngram-residency") setenv("XE_NGRAM_RESIDENCY", next_val(a, i).c_str(), 1);
        else if (a == "--ngram-cache-mb") setenv("XE_NGRAM_CACHE_MB", next_val(a, i).c_str(), 1);
        else if (a == "--mtp-k") { mtp_k = parse_int(a, next_val(a, i)); mtp_k_set = true; }
        else if (a == "--solospec") solospec_flag = true;
        else if (a == "--solospec-k") { solospec_k = parse_int(a, next_val(a, i)); solospec_k_set = true; }
        else if (a == "--tool-loop-guard") { tool_loop_guard = parse_int(a, next_val(a, i)); tool_loop_guard_set = true; }
        else if (a == "--pd-role") pd_role_arg = next_val(a, i);
        else if (a == "--pd-bind") pd_bind_arg = next_val(a, i);
        else if (a == "--pd-prefill-peer") pd_peer_arg = next_val(a, i);
        else if (a == "--pd-min-tokens") pd_min_tokens = parse_int(a, next_val(a, i));
        else if (a == "--pd-key-env") { pd_key_env = next_val(a, i); pd_key_env_set = true; }
        else if (a == "--mtp-model") mtp_model_dir = next_val(a, i);
        else if (a == "--mtp-weights") {
            std::string mp = next_val(a, i);
            mtp_weights_arg = mp;
            setenv("XE_MTP_WEIGHTS", mp.c_str(), 1);
        }
        else if (a == "--lora") {
            std::string lp = next_val(a, i);
            setenv("XE_LORA", lp.c_str(), 1);
        }
        else if (a == "--lora-scale") setenv("XE_LORA_SCALE", next_val(a, i).c_str(), 1);
        else if (a == "--verify-w4a8") verify_w4a8 = true;
        else if (a == "--dpas-m1") dpas_m1 = true;
        else if (a == "--bench-depth") bench_depth = parse_int(a, next_val(a, i));
        else if (a == "--prefill-chunk") prefill_chunk = parse_int(a, next_val(a, i));
        else if (a == "--moe-cache-slots") moe_cache_arg = next_val(a, i);
        else if (a == "--moe-cache-policy") moe_policy_arg = next_val(a, i);
        else if (a == "--moe-host-gb") moe_host_arg = next_val(a, i);
        else if (a == "--moe-cpu-cold") moe_cpu_cold_arg = next_val(a, i);
        else if (a == "--moe-kv-lend") moe_kv_lend_arg = next_val(a, i);
        else if (a == "--moe-hot-profile") moe_hot_profile_arg = next_val(a, i);
        else if (a == "--kv-dtype") kv_dtype_str = next_val(a, i);
        else if (a == "--kv-quant") { kv_quant_str = next_val(a, i); kv_quant_explicit = true; }
        else if (a == "--prompt-ids") prompt_csv = next_val(a, i);
        else if (a == "--prompt-file") prompt_file = next_val(a, i);
        else if (a == "--prompt") prompt_text = next_val(a, i);
        else if (a == "--chat") {
            if (i + 1 < argc && xe2::cli_chat_has_text(argv[i + 1])) chat_text = next_val(a, i);
            else repl_mode = true;
        }
        else if (a == "--system") system_text = next_val(a, i);
        else if (a == "--bf16-hc") setenv("XE_BF16_HC", "1", 1);
        else if (a == "--bf16-head") { setenv("XE_BF16_LMH", "1", 1); setenv("XE_BF16_HC", "1", 1); }
        else if (a == "--no-bf16-hc") unsetenv("XE_BF16_HC");
        else if (a == "--bf16-lmh" || a == "--no-int8-lm-head") { setenv("XE_BF16_LMH", "1", 1); unsetenv("XE_INT8_LMH"); }
        else if (a == "--no-bf16-lmh") unsetenv("XE_BF16_LMH");
        else if (a == "--int8-lm-head") { setenv("XE_INT8_LMH", "1", 1); unsetenv("XE_BF16_LMH"); }
        else if (a == "--no-mtp") setenv("XE_NO_MTP", "1", 1);
        else if (a == "--vram-cap") {
            // Strict: NaN used to pass `<= 0.0` and then vanish inside atof(), "8garbage" was accepted by
            // std::stod without a full-consumption check, and "1e400" threw out_of_range instead of a message.
            const double cap_gib = parse_f64(a, next_val(a, i));
            if (cap_gib <= 0.0) throw std::runtime_error("--vram-cap must be > 0 GiB");
            if (cap_gib > 1048576.0) throw std::runtime_error("--vram-cap must be <= 1048576 GiB");
            // Hand XE_VRAM_CAP_GIB a normalised form so the L0Runtime re-parse cannot differ from this one.
            char cap_txt[64];
            std::snprintf(cap_txt, sizeof(cap_txt), "%.6g", cap_gib);
            setenv("XE_VRAM_CAP_GIB", cap_txt, 1);
        }
        else if (a == "--vram-reserve-mb") vram_reserve_arg = next_val(a, i);
        else if (a == "--prefix-cache") { prefix_cache_enabled = true; prefix_cache_asked = true; if (prefix_cache_mb == 0) prefix_cache_mb = -1; }
        else if (a == "--update-check") check_updates = true;
        else if (a == "--think") enable_thinking = true;
        else if (a == "--no-greedy") force_greedy = false;
        else if (a == "--no-prefix-cache") { prefix_cache_enabled = false; prefix_cache_asked = false; prefix_cache_mb = 0; }
        else if (a == "--no-update-check") { check_updates = false; }
        else if (a == "--prefix-cache-mb") {
            const long long mb = parse_i64(a, next_val(a, i));
            if (mb < 0 || mb > 262144) throw std::runtime_error("--prefix-cache-mb must be 0..262144");
            prefix_cache_mb = (int64_t)mb;
        }
        else if (a == "--prefix-cache-nvme-dir") {
            prefix_cache_nvme_dir_set = true;
            prefix_cache_nvme_dir_arg = next_val(a, i);
        }
        else if (a == "--prefix-cache-nvme-gb") {
            prefix_cache_nvme_gb_set = true;
            prefix_cache_nvme_gb_arg = next_val(a, i);
        }
        else if (a == "--prefix-cache-system-map") {
            prefix_cache_system_map_set = true;
            prefix_cache_system_map_arg = next_val(a, i);
        }
        else if (a == "--no-think") { enable_thinking = false; default_reasoning_effort = ThinkEffort::Off; cli_effort_explicit = true; cli_effort_medium = false; }
        else if (a == "--thinking-token-budget" && i + 1 < argc) {
            thinking_token_budget = parse_int(a, next_val(a, i));
            if (thinking_token_budget < -1) {
                std::fprintf(stderr, "Error: --thinking-token-budget must be >= -1 (got %d)\n", thinking_token_budget);
                return 1;
            }
            if (thinking_token_budget == 0) {
                enable_thinking = false;
                default_reasoning_effort = ThinkEffort::Off;
                cli_effort_explicit = true;
                cli_effort_medium = false;
            }
        }
        else if (a == "--thinking-budget-message") {
            thinking_budget_message = xe2::normalize_thinking_budget_message(next_val(a, i));
        }
        else if (a == "--reasoning-effort" || a == "--thinking") {
            std::string val = next_val(a, i);
            if (!parse_think_effort_str(val, default_reasoning_effort)) {
                throw std::runtime_error("Invalid " + a + " '" + val + "' (expected off, low, medium, high, or xhigh)");
            }
            enable_thinking = (default_reasoning_effort != ThinkEffort::Off);
            cli_effort_explicit = true;
            std::string k;
            for (unsigned char c : val) {
                if (c <= ' ') continue;
                k.push_back((c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : char(c));
            }
            cli_effort_medium = (k == "medium");
        }
        else if (a == "--dump-logits") dump_logits_path = next_val(a, i);
        else if (a == "--eval-seq-logits") {
            eval_seq_in = next_val(a, i);
            eval_seq_out = next_val(a, i);
        }
        else if (a == "--eval-prefill-logits") {
            eval_prefill_in = next_val(a, i);
            eval_prefill_out = next_val(a, i);
        }
        else if (a == "--eval-prefill-split") { eval_prefill_split = parse_int(a, next_val(a, i)); eval_prefill_split_set = true; }
        else if (a == "--temp") { cli_temp = parse_f32(a, next_val(a, i)); set_temp = true; }
        else if (a == "--top-p") { cli_top_p = parse_f32(a, next_val(a, i)); set_top_p = true; }
        else if (a == "--top-k") { cli_top_k = parse_int(a, next_val(a, i)); set_top_k = true; }
        else if (a == "--seed") seed = parse_u64(a, next_val(a, i));
        else if (a == "--greedy") force_greedy = true;
        else if (a == "--print-tokens") print_token_ids = true;
        else if (a == "--no-graph") { no_graph = true; setenv("XE_NO_GRAPH", "1", 1); }
        else if (a == "--force-spirv") force_spirv = true;
        else if (a == "--stop-on-eos") stop_on_eos = true;
        else if (auto limit = std::ranges::find(response_limits, a, &ResponseLimitOption::flag);
                 limit != std::end(response_limits)) {
            const auto arg = next_val(a, i);
            long long value = 0;
            const auto end = arg.data() + arg.size();
            const auto [last, ec] = std::from_chars(arg.data(), end, value);
            if (ec != std::errc{} || last != end || value < 0 || value > limit->maximum)
                throw std::runtime_error(a + " requires an integer in [0, " + std::to_string(limit->maximum) + "]");
            limit->value = static_cast<size_t>(value) * limit->unit;
            limit->from_cli = true;
        }
        else if (a == "--penalty-last-n") {
            cli_sampling.penalty_last_n = parse_int(a, next_val(a, i));
            if (cli_sampling.penalty_last_n < 0)
                throw std::runtime_error("--penalty-last-n requires a nonnegative integer");
        }
        else if (a == "--no-repetition-guard") cli_sampling.repetition_guard = false;
        else if (a == "--repetition-guard") cli_sampling.repetition_guard = true;
        else if (a == "--repetition-guard-window") {
            cli_sampling.repetition_guard_window = parse_int(a, next_val(a, i));
            if (cli_sampling.repetition_guard_window < 16)
                throw std::runtime_error("--repetition-guard-window requires an integer >= 16");
        }
        else if (a == "--max-generation-seconds") {
            const float value = parse_f32(a, next_val(a, i));
            if (!(value >= 0.0f))
                throw std::runtime_error("--max-generation-seconds requires a nonnegative number");
            cli_sampling.max_generation_seconds = value;
        }
        else if (const auto* option = xe2::sampling_filter_for_flag(a)) {
            const float value = parse_f32(a, next_val(a, i));
            if (!option->accepts(value)) throw std::runtime_error(a + " must be in " + option->interval);
            cli_sampling.*option->field = value;
        }
        else throw std::runtime_error("Unknown CLI flag: " + a);
    }

    if (!eval_seq_in.empty() && !eval_prefill_in.empty()) {
        throw std::runtime_error("Cannot combine --eval-seq-logits with --eval-prefill-logits");
    }
    if (eval_prefill_split_set && eval_seq_in.empty()) {
        throw std::runtime_error("--eval-prefill-split requires --eval-seq-logits");
    }
    if (eval_prefill_split_set && eval_prefill_split <= 0) throw std::runtime_error("--eval-prefill-split must satisfy 0 < P < input L");

    for (auto& limit : response_limits) {
        if (!limit.from_cli) {
            limit.value = static_cast<size_t>(xe2::env_int(limit.environment, limit.value / limit.unit,
                                                           0, limit.maximum, xe2::EmptyIs::Error)) * limit.unit;
        }
    }
    response_history.ttl = std::chrono::seconds(history_ttl_seconds);
    if (repl_mode && serve_mode) throw std::invalid_argument("Cannot combine repl with serve");
    if (repl_mode) serve_mode = true;

    if (device_idx < 0) throw std::runtime_error("--device must be >= 0");
    if (tp_size < 1) throw std::runtime_error("--tp must be >= 1 (got " + std::to_string(tp_size) + ")");
    if (devices_set && devices_csv.empty()) throw std::runtime_error("--devices must not be empty (use auto, all, or a CSV of GPU ordinals)");
    if (devices_csv == "auto") devices_csv.clear();   // auto is identical to omitting --devices
    if (device_set && devices_set)
        throw std::runtime_error("--device and --devices cannot be combined; use --devices for multi-GPU topology");
    ep_size = xe2::dsv41_ep_parse_flag(ep_arg, std::getenv("XE_DSV41_EP"));
    // Validate the topology CSVs before any model or GPU work so a typo in --devices / --pp-split fails
    // immediately instead of after the checkpoint has been opened. The strict device parser also rejects
    // trailing commas, negative ordinals and duplicates before the checkpoint is opened.
    const auto device_ids = devices_csv.empty() || devices_csv == "all" ? std::vector<int>{} : xe2::parse_device_ids(devices_csv);
    if (!pp_split_arg.empty()) (void)parse_csv_ints_named(pp_split_arg, "--pp-split");
    // API key (--api-key wins over XE_API_KEY). Fail closed: a key that is set but empty or malformed
    // must never start an unauthenticated server (e.g. XE_API_KEY=${UNSET_VAR} in a compose file).
    if (api_key_flag && !serve_mode) {
        std::fprintf(stderr, "Error: --api-key requires --serve / serve\n");
        return 1;
    }
    if (serve_mode) {
        if (!repl_mode) {
            xe2::serve_stop.store(0, std::memory_order_relaxed);
            xe2::install_serve_signals();
        }
        (void)xe2::HostPinBudget::process();
        const uint64_t mem_now = xe2::mem_available_bytes();
        if (mem_now != 0 && mem_now <= xe2::HostPinBudget::headroom)
            std::fprintf(stderr, "[host] warning: only %.2f GiB memory available; the pinned-memory budget keeps a 4 GiB floor\n",
                         mem_now / 1073741824.0);
        const char* api_key_env = std::getenv("XE_API_KEY");
        const char* legacy_env = std::getenv("XE_SERVE_API_KEY");
        const char* env_src = nullptr;
        const char* env_val = nullptr;
        if (api_key_env != nullptr) { env_src = "XE_API_KEY"; env_val = api_key_env; }
        else if (legacy_env != nullptr) { env_src = "XE_SERVE_API_KEY"; env_val = legacy_env; }
        const bool api_key_set = api_key_flag || env_val != nullptr;
        if (!api_key_flag && env_val != nullptr) api_key = env_val;
        if (api_key_set) {
            const char* src = api_key_flag ? "--api-key" : env_src;
            if (api_key.empty()) {
                std::fprintf(stderr, "Error: %s is set but empty (refusing to serve without authentication; unset it to disable)\n", src);
                return 1;
            }
            for (unsigned char c : api_key) {
                if (c <= 0x20 || c == 0x7f) {
                    std::fprintf(stderr, "Error: %s must not contain whitespace or control characters\n", src);
                    return 1;
                }
            }
        }
    }
    if (max_seq <= 0) throw std::runtime_error("--max-seq must be > 0");
    if (max_tokens <= 0) throw std::runtime_error("--max-tokens must be > 0");
    if (port <= 0 || port > 65535) throw std::runtime_error("--port must be in 1..65535");
    if (suffix_k < 0) throw std::runtime_error("--suffix-draft must be >= 0");
    if (dspark_k < 0) throw std::runtime_error("--dspark must be >= 0");
    if (bench_depth < 0) throw std::runtime_error("--bench-depth must be >= 0");
    if (prefill_chunk < 0 || prefill_chunk > xe2::kDsPrefillMaxChunk)
        throw std::runtime_error("--prefill-chunk must be in 0.." + std::to_string(xe2::kDsPrefillMaxChunk) + " (0 = auto)");
    const xe2::NvmePrefixCliOptions nvme_prefix_cli = xe2::resolve_nvme_prefix_cli(
        prefix_cache_enabled,
        prefix_cache_nvme_dir_set, prefix_cache_nvme_dir_arg,
        prefix_cache_nvme_gb_set, prefix_cache_nvme_gb_arg);
    if (nvme_prefix_cli.enabled) {
        xe2::verify_nvme_prefix_dir_writable(nvme_prefix_cli.dir);
    }
    const size_t prefix_cache_system_map = xe2::resolve_prefix_cache_system_map_cli(
        prefix_cache_enabled, prefix_cache_system_map_set, prefix_cache_system_map_arg);
    {
        const char* reserve_env = std::getenv("XE_VRAM_RESERVE_MB");
        const bool use_env = vram_reserve_arg.empty() && reserve_env != nullptr;
        const std::string reserve_text = !vram_reserve_arg.empty() ? vram_reserve_arg
                                         : use_env ? std::string(reserve_env)
                                         : std::to_string(xe2::kVramReserveDefaultMb);
        const std::string reserve_source = !vram_reserve_arg.empty() ? "--vram-reserve-mb" : "XE_VRAM_RESERVE_MB";
        const uint64_t reserve_mb = xe2::parse_vram_reserve_mb(reserve_text, reserve_source);
        xe2::set_vram_reserve_bytes(reserve_mb << 20, !vram_reserve_arg.empty() || reserve_env != nullptr);
    }
    xe2::MoeCacheOptions moe_cache;
    {
        if (moe_cache_arg.empty()) {
            if (const char* env = std::getenv("XE_MOE_CACHE_SLOTS")) moe_cache_arg = env;
        }
        if (moe_policy_arg.empty()) {
            if (const char* env = std::getenv("XE_MOE_CACHE_POLICY")) moe_policy_arg = env;
        }
        if (moe_policy_arg.empty() || moe_policy_arg == "global") { moe_cache.global = true; moe_cache.rrip = false; }
        else if (moe_policy_arg == "per-layer") { moe_cache.global = false; moe_cache.rrip = false; }
        else if (moe_policy_arg == "rrip") { moe_cache.global = true; moe_cache.rrip = true; }
        else throw std::runtime_error("--moe-cache-policy must be global, per-layer, or rrip (got '" + moe_policy_arg + "')");
        if (moe_cache_arg == "auto") {
            moe_cache.enabled = true;
        } else if (!moe_cache_arg.empty() && moe_cache_arg != "off" && moe_cache_arg != "0") {
            size_t idx = 0;
            int n = 0;
            try { n = std::stoi(moe_cache_arg, &idx); } catch (...) { idx = 0; }
            if (idx != moe_cache_arg.size() || n < 5 || n > 512) {
                throw std::runtime_error("--moe-cache-slots must be auto, off, or an integer in 5..512 (got '" + moe_cache_arg + "')");
            }
            moe_cache.enabled = true;
            moe_cache.slots = n;
        }
        if (moe_host_arg.empty()) {
            if (const char* env = std::getenv("XE_MOE_HOST_GB")) moe_host_arg = env;
        }
        {
            const bool from_cli = moe_kv_lend_arg.has_value();
            const char* env = from_cli ? nullptr : std::getenv("XE_MOE_KV_LEND");
            moe_cache.kv_lend = xe2::parse_moe_kv_lend(from_cli ? moe_kv_lend_arg->c_str() : env, from_cli ? "--moe-kv-lend" : "XE_MOE_KV_LEND");
        }
        if (!compact_threshold_set) {
            if (const char* env = std::getenv("XE_COMPACT_THRESHOLD"); env && *env) {
                const double f = parse_f64("XE_COMPACT_THRESHOLD", env);
                if (!std::isfinite(f) || f < 0.0 || f > 1.0) {
                    throw std::runtime_error("XE_COMPACT_THRESHOLD must be in [0, 1] (got '" + std::string(env) + "')");
                }
                compact_threshold = f;
            }
        }
        if (!moe_hot_profile_arg) {
            if (const char* env = std::getenv("XE_MOE_HOT_PROFILE")) moe_hot_profile_arg = env;
        }
        if (moe_hot_profile_arg) {
            if (moe_hot_profile_arg->empty()) throw std::runtime_error("--moe-hot-profile (XE_MOE_HOT_PROFILE) needs a file path");
            moe_cache.hot_profile = *moe_hot_profile_arg;
        }
        if (moe_host_arg == "off") {
            moe_host_off = true;
        } else if (!moe_host_arg.empty() && moe_host_arg != "auto") {
            size_t idx = 0;
            double gb = 0.0;
            try { gb = std::stod(moe_host_arg, &idx); } catch (...) { idx = 0; }
            if (idx != moe_host_arg.size() || !std::isfinite(gb) || gb <= 0.0) {
                throw std::runtime_error("--moe-host-gb must be auto, off, or a positive number of GiB (got '" + moe_host_arg + "')");
            }
            moe_cache.host_gb = gb;
        }
        if (moe_cache.enabled && tp_size > 1) {
            throw std::runtime_error("--moe-cache-slots supports --tp 1 only: the cache plans expert residency per card");
        }
        if (devices_csv == "all" && !pp_set && tp_size == 1 && ep_size == 1) pp_auto = true;   // `--devices all` alone: use every GPU the model needs
        if (pp_auto && tp_size > 1) throw std::runtime_error("--pp auto cannot combine with --tp > 1: a pipeline stage is one GPU");
        if (pp_auto && want_loop) throw std::runtime_error("--pp auto cannot combine with --loop: the loop adapter needs one engine (use --pp 1)");
        if (pp_auto && !pp_split_arg.empty()) throw std::runtime_error("--pp-split needs --pp N with N >= 2 (--pp auto computes the split)");
        if (pp_size < 1 || pp_size > 8) throw std::runtime_error("--pp must be in 1..8 (got " + std::to_string(pp_size) + ")");
        if (pp_size > 1 && tp_size > 1) throw std::runtime_error("--pp > 1 cannot combine with --tp > 1: a pipeline stage is one GPU");
        if (pp_size > 1 && want_loop) throw std::runtime_error("--pp > 1 cannot combine with --loop: the loop adapter re-runs layers across the whole stack");
        if (pp_size == 1 && !pp_split_arg.empty()) throw std::runtime_error("--pp-split needs --pp N with N >= 2");
        if (moe_cache.enabled && want_loop) {
            throw std::runtime_error("--moe-cache-slots cannot combine with --loop: the loop adapter re-runs layers on the recorded graph path");
        }
    }
    if (mtp_k < 0 || mtp_k > 7) throw std::runtime_error("--mtp-k must be in 0..7");
    if (dflash_k < 1 || dflash_k > 15) throw std::runtime_error("--dflash-k must be in 1..15");
    if (set_dflash_k && !want_dflash) throw std::runtime_error("--dflash-k needs --dflash [drafter_dir]");
    if (loop_depth != 0 && (loop_depth < 1 || loop_depth > 3)) throw std::runtime_error("--loop-depth must be 1, 2, or 3");
    if (loop_depth > 1 && !want_loop) throw std::runtime_error("--loop-depth > 1 requires --loop [adapter_dir]");
    if (tp_size > 1 && want_loop && (loop_depth == 0 || loop_depth > 1) && max_concurrent > 1)
        throw std::runtime_error("--tp > 1 with --loop currently requires --max-concurrent 1");
    if (tp_ratio) xe2::q4_tp_ratio_check_supported(*tp_ratio, tp_size);
    const bool tp_prefill_int8 =
        xe2::q4_resolve_tp_collective_dtype(tp_collective_dtype_arg ? tp_collective_dtype_arg->c_str() : nullptr,
                                            std::getenv("XE_TP_PREFILL_INT8")) == xe2::Q4TpCollectiveDtype::Int8;
    if (tp_prefill_int8 && tp_size != 2)
        throw std::runtime_error("--tp-collective-dtype int8 (or XE_TP_PREFILL_INT8=1) requires --tp 2 (got --tp " +
                                 std::to_string(tp_size) + ")");
    if (exl3_prefill_dtype_arg) {
        const xe2::Exl3PrefillDtype d = xe2::parse_exl3_prefill_dtype(exl3_prefill_dtype_arg->c_str());
        setenv("XE_EXL3_PREFILL_DTYPE", xe2::exl3_prefill_dtype_name(d), 1);
    } else if (const char* ev = std::getenv("XE_EXL3_PREFILL_DTYPE"); ev && ev[0] != '\0') {
        (void)xe2::parse_exl3_prefill_dtype(ev);
    }
    if ((want_vision || !vision_path.empty()) && no_vision) throw std::runtime_error("--vision and --no-vision cannot both be specified");
    if (!verify_vision_png.empty()) {
        kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
        std::string vpath = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
        if (vpath.empty()) throw std::runtime_error("--verify-vision requires --vision <path> or vision weights inside --model");
        // --verify-vision is the Qwen4 vision tower by definition, so the checkpoint checks of the resolver are met.
        const xe2::VisionResidencyInput residency_in{vision_residency_flag, vision_residency_arg,
                                                     std::getenv("XE_VISION_RESIDENCY"), no_vision, true, true, "qwen4"};
        return run_verify_vision_ref(device_idx, force_spirv, kernel_dir, vpath, model_dir,
                                     verify_vision_png, verify_vision_ref, xe2::resolve_vision_residency(residency_in));
    }
    if (!dflash_vocab_map.empty() && !want_dflash && dflash2_dir.empty()) {
        throw std::runtime_error("--dflash-vocab-map needs --dflash [drafter_dir] or --dflash2 <drafter_dir>");
    }
    if (max_concurrent < 1 || max_concurrent > 32)
        throw std::runtime_error("--max-concurrent must be in 1..32 (the Qwen4 slot pool holds at most 32 concurrent slots)");
    if (decode_steps_per_prefill < 1 || decode_steps_per_prefill > 64)
        throw std::runtime_error("--decode-steps-per-prefill must be in 1..64");
    if (log_requests && (!serve_mode || max_concurrent < 2))
        throw std::runtime_error("--log-requests needs serve mode with --max-concurrent >= 2 (the per-request line "
                                 "comes from the batch scheduler); it would be silently ignored");
    if (decode_steps_per_prefill > 1 && max_concurrent < 2)
        throw std::runtime_error("--decode-steps-per-prefill needs --max-concurrent >= 2 (it orders prefill and decode "
                                 "of different slots); it would be silently ignored");
    const int prefill_layer_slice =
        xe2::q4_resolve_prefill_layer_slice(prefill_layer_slice_arg, std::getenv("XE_PREFILL_LAYER_SLICE"));
    // Fail closed at startup on invalid XE_STRUCTURED_SPEC (must be unset, "", "0", or "1").
    (void)xe2::structured_spec_env_enabled();
    if (serve_mode) xe2::check_for_updates_async(XE_SERVE_VERSION, check_updates);
    if (model_dir.empty()) { print_usage(); return 1; }

    kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
    int n_ctx_train = 0;
    std::string model_type = detect_model_type(model_dir, n_ctx_train);
    // A dense-MLP Qwen4 (no experts) runs on the same engine as the MoE.
    const bool qwen4_dense_type = (model_type == "qwen4" || model_type == "qwen4_text");
    const bool qwen4_moe_type = (model_type == "qwen4_moe" || model_type == "qwen4_moe_text" ||
                                 model_type == "qwen4_exp" || model_type == "qwen4_exp_text" || qwen4_dense_type);
    const bool qwen4_full_type = (model_type == "qwen4_moe" || model_type == "qwen4" ||
                                  model_type == "qwen4_exp" || model_type == "qwen4_exp_text"); // --tp, --max-concurrent, --dflash
    std::string residency_key;
    if (const char* key = std::getenv("XE_SERVE_RESIDENCY_KEY")) {
        residency_key = key;
        ModelResidency::validate(residency_key, host,
            (model_type == "qwen4_moe" || model_type == "qwen4") && serve_mode && !repl_mode &&
            max_concurrent > 1 && tp_size == 1 && pp_size == 1 && !pp_auto &&
            eval_seq_in.empty() && eval_prefill_in.empty());
    }
    const bool dsv41_type = (model_type == "deepseek_v41" || model_type == "deepseek_v41_text");
    const bool glm5_type = (model_type == "glm5_next" || model_type == "glm5_next_text");
    const bool nemochonk_type = (model_type == "nemochonk");
    const bool muse_glimmer_type = (model_type == "muse_glimmer" || model_type == "muse_glimmer_text");
    // XE_GLM5_EP: GLM-5.3's env alias for --ep (XE_DSV41_EP still accepted; --ep flag wins over both).
    if (glm5_type && ep_arg.empty()) {
        const char* ge = std::getenv("XE_GLM5_EP");
        if (ge && *ge) {
            ep_size = xe2::glm5_ep_parse_flag(ep_arg, ge, std::getenv("XE_DSV41_EP"));
            if (devices_csv == "all" && !pp_set && tp_size == 1 && ep_size > 1) pp_auto = false;   // --devices all + --ep 2: first 2 GPUs
        }
    }
    if (ep_size > 1) {
        if (!dsv41_type && !glm5_type && !nemochonk_type) {
            throw std::runtime_error("Fail-closed: --ep 2 is supported on DeepSeek-V4.1, GLM-5.3, and NemoChonk only (got model_type=" + model_type + ")");
        }
        if (!pp_split_arg.empty()) throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --pp-split");
        if (device_set && devices_csv.empty()) {
            throw std::runtime_error("Fail-closed: --ep 2 runs on two GPUs; pass --devices <a,b> instead of --device");
        }
        int ep_nd = 0;
        bool ep_explicit = false;
        if (!devices_csv.empty() && devices_csv != "all") {
            ep_nd = (int)device_ids.size();
            ep_explicit = true;
        } else {
            ep_nd = (int)xe2::L0Runtime::probe_devices().size();
        }
        (void)xe2::dsv41_ep_validate(ep_size, pp_auto ? 2 : pp_size, tp_size, ep_nd, ep_explicit);
    }
    if (!dsv41_type && !glm5_type && !nemochonk_type && (!engram_dirs.empty() || engram_format_arg != "auto" || expert_vram_slots != -1 || moe_cache_bias > 0.0f || moe_host_off)) {
        throw std::runtime_error("--engram-dir / --engram-format / --expert-vram-slots / --moe-cache-bias / --moe-host-gb off are DeepSeek-V4.1/GLM-5.3/NemoChonk only (got model_type=" + model_type + ")");
    }
    if ((glm5_type || nemochonk_type) && (!engram_dirs.empty() || engram_format_arg != "auto" || moe_cache_bias > 0.0f)) {
        throw std::runtime_error("--engram-dir / --engram-format / --moe-cache-bias are DeepSeek-V4.1 only");
    }
    if (!dsv41_type && (!yoco_keep_arg.empty() || !yoco_mode_arg.empty())) {
        throw std::runtime_error("--yoco-prefill-keep / --yoco-prefill-mode are DeepSeek-V4.1 only (got model_type=" + model_type + ")");
    }
    if (glm5_type && (tp_size > 1 || moe_cache.enabled || max_concurrent > 1 || suffix_k > 0 || want_loop || want_dflash || !pp_split_arg.empty())) {
        throw std::runtime_error("glm5_next supports --pp N|auto, batch 1, no --tp / --pp-split / --moe-cache-slots / --dflash / --loop");
    }
    int adaptive_limit = 0;
    if (const char* v = std::getenv("XE_NEMO_ADAPTIVE_MAX_ACTIVE")) {
        if (*v < '0' || *v > '4' || v[1]) throw std::invalid_argument("XE_NEMO_ADAPTIVE_MAX_ACTIVE must be one digit 0..4");
        adaptive_limit = *v - '0';
        if (adaptive_limit && (!nemochonk_type || max_concurrent != 4 || !mtp_k_set || mtp_k != 1))
            throw std::invalid_argument("adaptive Nemo requires NemoChonk --max-concurrent 4 --mtp-k 1");
    }
    const bool nc_four = nemochonk_type && max_concurrent == 4 && (adaptive_limit || xe2::env_flag_on("XE_B3_FOUR"));
    const bool nc_pair = nemochonk_type && (max_concurrent == 2 || nc_four) && (adaptive_limit || xe2::env_flag_on("XE_NEMO_PAIR"));
    const bool nc_b2 = nc_pair && (adaptive_limit || xe2::env_flag_on("XE_NEMO_B2"));
    if (nc_four && nc_b2 && mtp_k == 1) {
        if (xe2::env_flag_on("XE_B43_SPLIT") || xe2::env_flag_on("XE_NC_GRAPH_REPLAY"))
            throw std::invalid_argument("four-slot MTP requires unsplit, eager verification");
        for (const char* key : {"XE_B43_LINEAR", "XE_B43_MOE", "XE_B3_DRAFT_PAIR"}) {
            if ((std::getenv(key) && std::string(std::getenv(key)) != "1") || setenv(key,"1",1))
                throw std::invalid_argument(std::string("four-slot MTP requires ")+key+"=1");
        }
    }
    const int b3_chunk = prefill_chunk ? prefill_chunk : 64;
    const char* b7_profile = std::getenv("XE_NEMO_B7_PROFILE");
    const bool b8=xe2::env_flag_on("XE_NEMO_B8");
    if(b8 && (b7_profile || !nc_b2 || !nc_four || max_seq!=131072 || b3_chunk!=128 ||
              (mtp_k==1 && adaptive_limit!=2) || (mtp_k!=0 && mtp_k!=1)))
        throw std::invalid_argument("B8 requires four B2 slots, max-seq 131072, chunk 128, depth 0 or adaptive depth 1 threshold 2");
    if (b7_profile && !b7::allowed(b7_profile,max_concurrent,max_seq,nc_b2,mtp_k,b3_chunk,enable_thinking))
        throw std::invalid_argument("B7 requires a matching 4x32k, 4x64k or 2x128k B2 profile, chunk 128, depth 0..1, no thinking");
    const int b3_limit = (b7_profile || b8) ? max_seq : (nc_b2 && xe2::env_flag_on("XE_B3_LONG") ? 65536 : 8192);
    if (nc_pair && (!serve_mode || host != "127.0.0.1" || tp_size != 2 || ep_size != 1 || pp_auto || pp_size != 1 ||
                    !mtp_k_set || mtp_k < 0 || mtp_k > (nc_b2 ? 3 : 0) || !force_greedy || (enable_thinking && !(nc_b2 && xe2::env_flag_on("XE_B3_THINK"))) || prefix_cache_enabled ||
                    (nc_four && (!nc_b2 || mtp_k > 1 || (mtp_k && !adaptive_limit && !xe2::env_flag_on("XE_B4_SPEC")) || (!b8 && !b7_profile && max_seq > 8192) || b3_chunk > 128 || enable_thinking)) ||
                    max_seq < 32 || max_seq > b3_limit || (nc_b2 && (b3_chunk < 1 || b3_chunk > 512)) || expert_vram_slots > 0 || !xe2::env_flag_on("XE_TP_NO_P2P")))
        throw std::runtime_error("Experimental Nemo pair: loopback serve, TP2 host relay, --mtp-k 0 (B2: 0..3) --greedy --no-think --no-prefix-cache --max-seq 32..8192 (B3 long opt-in: 65536); B2 chunk 1..512; four slots require depth 0..1, no thinking, chunk <=128, context <=8192");
    if (nemochonk_type && (tp_size > 2 || (tp_size > 1 && (ep_size > 1 || (pp_set && pp_size > 1))) || moe_cache.enabled || (max_concurrent > 1 && !nc_pair) || suffix_k > 0 || want_loop || want_dflash || !pp_split_arg.empty())) {
        throw std::runtime_error("nemochonk supports --tp 2, --pp N|auto, or --ep 2 (exclusive), batch 1, no --pp-split / --moe-cache-slots / --dflash / --loop");
    }
    if (muse_glimmer_type && (tp_size > 2 || (tp_size > 1 && (pp_set && pp_size > 1)) || ep_size > 1 || moe_cache.enabled || max_concurrent > 1 || suffix_k > 0 || want_loop || mtp_k > 0 || !pp_split_arg.empty())) {
        throw std::runtime_error("muse_glimmer supports 1x GPU, --tp 2, or --pp N|auto (exclusive), --dflash [dir], --kv-quant bf16|int4, batch 1, no --ep / --pp-split / --moe-cache-slots / --mtp-k / --loop");
    }
    if (!tool_loop_guard_set) {
        if (const char* ev = std::getenv("XE_TOOL_LOOP_GUARD"); ev && ev[0] != '\0') {
            tool_loop_guard = parse_int("XE_TOOL_LOOP_GUARD", ev);
        }
    }
    if (!xe2::ToolLoopGuard::valid_threshold(tool_loop_guard)) {
        throw std::runtime_error("--tool-loop-guard must be 0 or in 3..16 (got " + std::to_string(tool_loop_guard) + ")");
    }
    if (!glm5_type && !qwen4_full_type && (solospec_flag || solospec_k_set)) {
        throw std::runtime_error("--solospec / --solospec-k are supported on qwen4, qwen4_moe, qwen4_exp, and glm5_next only (got model_type=" + model_type + ")");
    }
    int q4_solospec_k = 0;
    if (qwen4_full_type && (solospec_flag || solospec_k_set)) {
        if (solospec_k_set && (solospec_k < 0 || solospec_k > xe2::kQ4SoloSpecMaxDraft)) {
            throw std::runtime_error("--solospec-k must be in 0.." + std::to_string(xe2::kQ4SoloSpecMaxDraft) +
                                     " on Qwen4 (got " + std::to_string(solospec_k) + ")");
        }
        q4_solospec_k = solospec_k_set ? solospec_k : (solospec_flag ? xe2::kQ4SoloSpecDefaultDraft : 0);
        if (q4_solospec_k > 0) {
            if (mtp_k > 0 || want_dflash) {
                throw std::runtime_error("--solospec cannot combine with --mtp-k > 0 or --dflash on Qwen4");
            }
            if (pp_size > 1 || pp_auto) {
                throw std::runtime_error("--solospec cannot combine with --pp > 1 on Qwen4");
            }
            if (max_concurrent > 1) {
                throw std::runtime_error("--solospec on Qwen4 requires --max-concurrent 1");
            }
        }
    }
    xe2::pd::PdRole pd_role = xe2::pd::PdRole::None;
    if (pd_role_arg == "none" || pd_role_arg.empty()) pd_role = xe2::pd::PdRole::None;
    else if (pd_role_arg == "prefill") pd_role = xe2::pd::PdRole::Prefill;
    else if (pd_role_arg == "decode") pd_role = xe2::pd::PdRole::Decode;
    else throw std::runtime_error("--pd-role must be none, prefill, or decode (got '" + pd_role_arg + "')");
    if (pd_min_tokens < 1) throw std::runtime_error("--pd-min-tokens must be >= 1");
    if (pd_role != xe2::pd::PdRole::None) {
        if (!qwen4_moe_type || !serve_mode || tp_size != 1 || pp_size != 1 || pp_auto || max_concurrent > 1) {
            throw std::runtime_error("Disaggregated P4DX (--pd-role) currently supports single-GPU Qwen4 serve (--max-concurrent 1) only");
        }
        if (pd_role == xe2::pd::PdRole::Decode && pd_peer_arg.empty()) {
            throw std::runtime_error("--pd-role decode requires --pd-prefill-peer <host:port>");
        }
    } else if (!pd_bind_arg.empty() || !pd_peer_arg.empty()) {
        throw std::runtime_error("--pd-bind and --pd-prefill-peer require --pd-role prefill|decode");
    }
    if (glm5_type && mtp_k_set && (mtp_k < 0 || mtp_k > xe2::kGlm5MtpMaxK)) {
        throw std::runtime_error("--mtp-k must be in 0.." + std::to_string(xe2::kGlm5MtpMaxK) + " on glm5_next (got " + std::to_string(mtp_k) + ")");
    }
    if (nemochonk_type && mtp_k_set && (mtp_k < 0 || mtp_k > xe2::kNemoChonkMtpMaxK)) {
        throw std::runtime_error("--mtp-k must be in 0.." + std::to_string(xe2::kNemoChonkMtpMaxK) + " on nemochonk (got " + std::to_string(mtp_k) + ")");
    }
    if (nemochonk_type && mtp_k_set && mtp_k > 0 && xe2::env_flag_on("XE_NO_MTP")) {
        throw std::runtime_error("--mtp-k > 0 and --no-mtp cannot be combined");
    }
    if (glm5_type && !mtp_weights_arg.empty() && xe2::env_flag_on("XE_NO_MTP")) {
        throw std::runtime_error("--mtp-weights and --no-mtp cannot be combined");
    }
    if (glm5_type && mtp_k_set && mtp_k > 0 && xe2::env_flag_on("XE_NO_MTP")) {
        throw std::runtime_error("--mtp-k > 0 and --no-mtp cannot be combined");
    }
    if (glm5_type && prefill_chunk > 32768) {
        throw std::runtime_error("--prefill-chunk must be in 0..32768 on GLM-5.3 (got " + std::to_string(prefill_chunk) + ")");
    }
    if (nemochonk_type && prefill_chunk > 32768) {
        throw std::runtime_error("--prefill-chunk must be in 0..32768 on NemoChonk (got " + std::to_string(prefill_chunk) + ")");
    }
    if (!dsv41_type && !glm5_type && !nemochonk_type && prefill_chunk > 8192) {
        throw std::runtime_error("--prefill-chunk must be in 0..8192 (0 = auto); DeepSeek-V4.1 accepts up to " +
                                 std::to_string(xe2::kDsPrefillMaxChunk) + " and GLM-5.3/NemoChonk up to 32768");
    }
    if (dsv41_type && (tp_size > 1 || moe_cache.enabled || max_concurrent > 1 || suffix_k > 0 || want_loop || want_dflash || !pp_split_arg.empty())) {
        throw std::runtime_error("deepseek_v41 supports --pp N|auto (not --tp / --pp-split) and --dspark 0..15, batch 1, no --moe-cache-slots / --dflash / --loop");
    }
    if (dsv41_type && dspark_set) xe2::ds_dspark_check_k(dspark_k);
    // Vision residency. The flag is a request and fails closed when the checkpoint cannot honour it; the environment
    // alone is a default. Resolved once: the auto-sizers and both serving paths read it.
    std::string vision_weights_path = (qwen4_moe_type && !no_vision)
        ? xe2::vision::discover_vision_weights_path(model_dir, vision_path) : std::string();
    // Upstream checkpoints can occasionally embed unsupported (e.g. non-mul1 EXL3 or corrupt) model.visual.* tensors.
    // Standard BF16, F16/F32, and EXL3 mul1 vision weights validate and load natively; when auto-discovered vision
    // fails validation (and the user did not pass --vision or --image), auto-disable it cleanly instead of failing
    // text startup; explicit --vision / --image still fails closed.
    if (!vision_weights_path.empty() && !want_vision && vision_path.empty() && cli_image_paths.empty() &&
        vision_weights_path == model_dir) {
        try {
            xe2::Qwen4VisionConfig probe_vcfg;
            xe2::vision::load_vision_config_from_dir(model_dir, probe_vcfg);
            xe2::SafetensorsStore probe_vst;
            xe2::vision::open_vision_safetensors(probe_vst, vision_weights_path);
            std::string probe_err;
            if (!xe2::vision::validate_vision_safetensors(probe_vst, probe_vcfg, probe_err)) {
                std::fprintf(stderr,
                    "[Vision] Auto-disabled embedded vision weights (%s); pass --vision <bf16-vision-sidecar> "
                    "for multimodal or --no-vision to silence.\n", probe_err.c_str());
                no_vision = true;
                vision_weights_path.clear();
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr,
                "[Vision] Auto-disabled embedded vision weights (%s); pass --vision <bf16-vision-sidecar> "
                "for multimodal or --no-vision to silence.\n", ex.what());
            no_vision = true;
            vision_weights_path.clear();
        }
    }
    const xe2::VisionWeightResidency vision_residency_requested = xe2::resolve_vision_residency({
        vision_residency_flag, vision_residency_arg, std::getenv("XE_VISION_RESIDENCY"), no_vision,
        !vision_weights_path.empty(), qwen4_moe_type, model_type});
    xe2::Qwen4VisionConfig vision_cfg; // kept for the host-only lazy HTTP image probe below
    const bool vision_cfg_loaded = !vision_weights_path.empty();
    if (vision_cfg_loaded) xe2::vision::load_vision_config_from_dir(model_dir, vision_cfg);

    // `auto` is resolved here, not in the parser: explicit weights/images stay eager, while an auto-discovered
    // encoder on a known <=16 GiB rank-0 GPU stays unresolved (lazy host RAM until the first image).
    const bool vision_explicit = want_vision || !vision_path.empty() || !cli_image_paths.empty();
    const bool vision_auto_discovery = !vision_weights_path.empty() && !vision_explicit;
    xe2::VisionWeightResidency vision_residency = vision_residency_requested;
    uint64_t vision_reserve_bytes = 0; // VRAM the auto-sizers leave for the vision encoder
    auto recalc_vision_reserve = [&] {
        vision_reserve_bytes = vision_cfg_loaded ? xe2::vision::vision_vram_reserve_bytes(vision_cfg, vision_residency) : 0ULL;
    };
    auto probe_vision_device_vram = [&](int dev) -> uint64_t {
        if (vision_residency_requested != xe2::VisionWeightResidency::Auto || !vision_auto_discovery) return 0;
        std::vector<xe2::L0Runtime::GpuDeviceInfo> visible;
        try {
            visible = xe2::L0Runtime::probe_devices();
        } catch (...) {
            return 0;
        }
        if (dev < 0 || dev >= (int)visible.size()) return 0;
        uint64_t bytes = visible[(size_t)dev].vram_bytes;
        if (bytes == 0) return 0; // unknown stays unknown: a cap cannot prove the <=16 GiB lazy boundary
        const double cap_gib = xe2::env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error);
        if (cap_gib > 0.0) bytes = std::min<uint64_t>(bytes, (uint64_t)(cap_gib * 1073741824.0));
        return bytes;
    };
    auto apply_vision_auto_decision = [&](uint64_t rank0_vram) {
        if (vision_residency_requested != xe2::VisionWeightResidency::Auto) return;
        vision_residency = xe2::vision_lazy(xe2::VisionWeightResidency::Auto, vision_explicit, rank0_vram)
            ? xe2::VisionWeightResidency::Auto
            : xe2::VisionWeightResidency::Device;
    };
    if (qwen4_moe_type && moe_cache.enabled && moe_cache.slots > 0) {
        const int n_min = moe_cache.global ? 5 : 64;
        if (moe_cache.slots < n_min || moe_cache.slots > 512) {
            throw std::runtime_error("--moe-cache-slots must be in " + std::to_string(n_min) +
                                     "..512 for Qwen4 --moe-cache-policy " + (moe_cache.rrip ? "rrip" : (moe_cache.global ? "global" : "per-layer")) +
                                     " (got " + std::to_string(moe_cache.slots) + ")");
        }
    }
    if (qwen4_moe_type && moe_cache.host_gb >= 0.0 && !moe_cache.enabled) {
        throw std::runtime_error("--moe-host-gb needs --moe-cache-slots <N|auto>: it sizes the host side of the expert cache");
    }
    if (moe_cpu_cold_arg.empty()) {
        // XE_MOE_CPU_COLD keeps its 0|1|fast meaning for the engine; auto|on|off are resolved here.
        if (const char* env = std::getenv("XE_MOE_CPU_COLD")) {
            xe2::hwpolicy::CpuColdRequest probe_req;
            if (xe2::hwpolicy::parse_cpu_cold_request(env, probe_req)) moe_cpu_cold_arg = env;
        }
    }
    if (!moe_cpu_cold_arg.empty()) {
        xe2::hwpolicy::CpuColdRequest cold_req;
        if (!xe2::hwpolicy::parse_cpu_cold_request(moe_cpu_cold_arg, cold_req)) {
            throw std::runtime_error("--moe-cpu-cold must be auto, on, or off (got '" + moe_cpu_cold_arg + "')");
        }
        bool profile_known = false;
        xe2::hwpolicy::ModelProfile cold_profile = xe2::doctor::load_model_profile(
            model_dir, xe2::doctor::gpu_topology(xe2::doctor::scan_intel_gpus("/sys")), profile_known);
        cold_profile.model_type = model_type;
        if (!profile_known || cold_profile.format == xe2::hwpolicy::ModelFormat::Unknown) {
            cold_profile.format = xe2::Exl3Config::is_exl3_dir(model_dir) ? xe2::hwpolicy::ModelFormat::Exl3Mul1
                                  : qwen4_moe_type ? xe2::hwpolicy::ModelFormat::XeBit : xe2::hwpolicy::ModelFormat::Unknown;
        }
        cold_profile.moe = qwen4_moe_type ? !qwen4_dense_type : (dsv41_type || cold_profile.moe);
        cold_profile.expert_offload = qwen4_moe_type ? moe_cache.enabled : cold_profile.moe;
        xe2::hwpolicy::Topology cold_topo = xe2::doctor::detect_host_topology(false);
        if (cold_req == xe2::hwpolicy::CpuColdRequest::Auto && xe2::hwpolicy::cpu_cold_wants_bandwidth_probe(cold_topo, cold_profile)) {
            cold_topo = xe2::doctor::detect_host_topology(true);
        }
        const xe2::hwpolicy::Decision cold = xe2::hwpolicy::resolve_cpu_cold(cold_req, cold_topo, cold_profile);
        if (cold.error) throw std::runtime_error(cold.reason);
        setenv("XE_MOE_CPU_COLD", cold.env_value.c_str(), 1);
        std::fprintf(stderr, "[hw-policy] --moe-cpu-cold %s -> %s (%s)\n", moe_cpu_cold_arg.c_str(), cold.policy.c_str(), cold.reason.c_str());
    }
    if (moe_cache.kv_lend) {
        if (!qwen4_moe_type) throw std::runtime_error("--moe-kv-lend is Qwen4 MoE only (got model_type=" + model_type + ")");
        if (!moe_cache.enabled) throw std::runtime_error("--moe-kv-lend needs --moe-cache-slots <N|auto>: it sizes the expert cache");
    }
    if (!moe_cache.hot_profile.empty()) {
        if (!qwen4_moe_type && !dsv41_type && !nemochonk_type) {
            throw std::runtime_error("--moe-hot-profile is Qwen4 MoE / DeepSeek-V4.1 / NemoChonk only (got model_type=" + model_type + ")");
        }
        if (qwen4_moe_type && !moe_cache.enabled) {
            throw std::runtime_error("--moe-hot-profile on Qwen4 MoE needs --moe-cache-slots <N|auto>");
        }
    }
    if (model_type == "gemma4") {
        if (!moe_policy_arg.empty() && (moe_policy_arg == "global" || moe_policy_arg == "rrip")) {
            throw std::runtime_error("--moe-cache-policy global/rrip is Qwen4 MoE only; Gemma-4 uses per-layer expert cache slots");
        }
        if (!moe_host_arg.empty() && moe_host_arg != "auto") {
            throw std::runtime_error("--moe-host-gb is Qwen4 MoE only; Gemma-4 does not use the Qwen4 host expert tier");
        }
    } else if (!qwen4_moe_type && !dsv41_type && !glm5_type && !nemochonk_type && moe_cache.host_gb >= 0.0) {
        throw std::runtime_error("--moe-host-gb is Qwen4 MoE / DeepSeek-V4.1 / GLM-5.3 / NemoChonk only (got model_type=" + model_type + ")");
    }
    const bool dense_batch = max_concurrent > 1 && xe2::dense_batch_model(model_type);
    if (dense_batch) {
        if (!serve_mode) {
            throw std::runtime_error("--max-concurrent > 1 on " + model_type + " is serve-mode only; it would be silently ignored");
        }
        if (model_type == "inkling2_loop" && max_concurrent > 16) {
            throw std::runtime_error("--max-concurrent must be <= 16 on inkling2_loop (got " + std::to_string(max_concurrent) + ")");
        }
        if (suffix_k > 0 || dspark_k > 0) {
            throw std::runtime_error("--max-concurrent > 1 dense batching does not support --suffix-draft or --dspark");
        }
        if (tp_size != 1 || pp_size != 1 || pp_auto) {
            throw std::runtime_error("--max-concurrent > 1 dense batching does not support --tp or --pp");
        }
        if (prefix_cache_mb > 0 || (model_type == "inkling2_loop" && prefix_cache_asked)) {
            throw std::runtime_error("Dense batching supports live Llama/Qwen3 prefixes only; no host budget");
        }
    }
    if (max_concurrent > 1 && !qwen4_full_type && !dense_batch && !nc_pair) {
        throw std::runtime_error("--max-concurrent > 1 is currently supported on qwen4_moe, serve-mode llama/qwen3, and serve-mode inkling2_loop only (got model_type=" +
                                 model_type + "); it would be silently ignored");
    }
    if (max_concurrent > 8 && moe_cache.enabled) {
        throw std::runtime_error("--max-concurrent > 8 cannot combine with --moe-cache-slots (max 8 concurrent slots with MoE cache)");
    }
    if (xe2::env_flag_on("XE_MTP_ADAPTIVE_K") &&
        (!qwen4_full_type || !serve_mode || max_concurrent < 2 || mtp_k != 3 || tp_size != 1 || pp_size != 1 || pp_auto))
        throw std::runtime_error("XE_MTP_ADAPTIVE_K requires single-GPU Qwen4 serve with --max-concurrent >= 2 and --mtp-k 3");
    xe2::q4_check_prefill_layer_slice_supported(prefill_layer_slice, tp_size, pp_size, pp_auto, want_loop, qwen4_full_type);
    const bool qwen3_hybrid_type = (model_type == "qwen3_5" || model_type == "qwen3_5_text");
    const bool llama_dense_type = (model_type == "llama" || model_type == "qwen3");
    const bool gemma4_chunk_type = (model_type == "gemma4" || model_type == "gemma4_text");
    // NemotronH runs on the serial single-GPU engine (src/nemotron_h_model.hpp); refuse what it does not implement.
    std::string nemotron_chat_family = "nemotron_h";
    if (model_type == "nemotron_h") {
        xe2::NemotronHCliRequest r;
        r.serve = serve_mode;
        r.images = !cli_image_paths.empty();
        r.suffix_k = suffix_k;
        r.moe_cache = moe_cache.enabled;
        r.prefix_cache = xe2::nemotron_h_prefix_cache_requested(prefix_cache_asked, prefix_cache_mb);
        r.kv_dtype = kv_dtype_str;
        r.kv_quant = kv_quant_str;
        r.tp = tp_size;
        r.pp = pp_size;
        r.max_concurrent = max_concurrent;
        r.mtp_k = mtp_k;
        r.loop = want_loop;
        r.ngram_table = !ngram_table_path.empty();
        const char* lora = std::getenv("XE_LORA");
        r.lora = lora && *lora;
        r.eval_seq_logits = !eval_seq_in.empty();
        r.dflash = want_dflash;
        r.dflash_dir = !dflash_dir.empty();
        r.dflash_k = dflash_k;
        r.dflash_max_k = xe2::NemotronHDFlashDrafter::kMaxDraft;
        r.dflash_vocab_map = !dflash_vocab_map.empty();
        r.dflash2 = !dflash2_dir.empty();
        const std::string why = xe2::nemotron_h_cli_refusal(r);
        if (!why.empty()) throw std::runtime_error("nemotron_h: " + why + " (fail-closed)");
        // serve renders every chat request with the C++ copy of the checkpoint's template: refuse a different one.
        if (serve_mode || !chat_text.empty()) {
            nemotron_chat_family = xe2::nemotron_h_chat_family(xe2::nemotron_h_check_chat_template(model_dir));
        }
    }
    if (model_type == "inkling2_loop" && prefill_chunk > 2048) {
        throw std::runtime_error("--prefill-chunk > 2048 is not supported on inkling2_loop (engine max_m = 2048)");
    }
    if (muse_glimmer_type && prefill_chunk > 4096) {
        throw std::runtime_error("--prefill-chunk must be in 0..4096 on muse_glimmer (got " + std::to_string(prefill_chunk) + ")");
    }
    if (!qwen4_moe_type && !qwen3_hybrid_type && !gemma4_chunk_type && !llama_dense_type && !dsv41_type && !glm5_type && !nemochonk_type && !muse_glimmer_type &&
        model_type != "nemotron_h" && model_type != "inkling2_loop" && prefill_chunk > 128) {
        // Gemma-4 and Llama/Qwen3 validate the chunk in the engine (E4B up to 4096, Gemma-4/Llama EXL3 up to 2048).
        throw std::runtime_error("--prefill-chunk > 128 is only supported on qwen4_moe, qwen3_5, nemotron_h, llama/qwen3, inkling2_loop, Gemma-4, deepseek_v41, glm53, nemochonk and muse_glimmer");
    }
    xe2::Q4KvLayout kv_layout = xe2::q4_kv_layout_from_cli(kv_quant_str);
    const xe2::Q4KvQuant kv_quant = kv_layout.asymmetric() ? xe2::Q4KvQuant::Bf16 : kv_layout.k_quant;
    if (qwen3_hybrid_type && (kv_layout.asymmetric() || (kv_quant != xe2::Q4KvQuant::Bf16 && kv_quant != xe2::Q4KvQuant::Int8))) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is not supported on Qwen3.5/3.8 hybrid models (use int8 or bf16)");
    }
    if (llama_dense_type && (kv_layout.asymmetric() || (kv_quant != xe2::Q4KvQuant::Bf16 && kv_quant != xe2::Q4KvQuant::Int8))) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is not supported on Llama/Qwen dense models (use int8 or bf16)");
    }
    if (muse_glimmer_type && (kv_layout.asymmetric() || (kv_quant != xe2::Q4KvQuant::Bf16 && kv_quant != xe2::Q4KvQuant::Int4))) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is not supported on muse_glimmer (use bf16 or int4 for QAT fractional_q4 global KV)");
    }
    if ((kv_layout.asymmetric() || kv_quant != xe2::Q4KvQuant::Bf16) && !qwen4_moe_type && !qwen3_hybrid_type && !llama_dense_type && !muse_glimmer_type) {
        throw std::runtime_error("--kv-quant " + kv_quant_str + " is supported on Qwen4 MoE (int8, int4, manifold_2b..5b, k8v4), Qwen3.5/3.8 hybrid (int8), Llama/Qwen dense (int8) and Muse Glimmer (int4) only (got model_type=" + model_type + ")");
    }
    const xe2::Q3KvQuant q3_kv_quant = (kv_quant == xe2::Q4KvQuant::Int8) ? xe2::Q3KvQuant::Int8 : xe2::Q3KvQuant::Bf16;

    if (model_type == "inkling2_loop" && suffix_k > 13) {
        std::fprintf(stderr, "Inkling-2-Mini supports --suffix-draft <= 13 (got %d)\n", suffix_k);
        return 1;
    }
    if (model_type == "inkling2_loop" && dspark_k > 7) {
        std::fprintf(stderr, "Inkling-2-Mini DSpark supports --dspark 1..7 (got %d)\n", dspark_k);
        return 1;
    }
    if (model_type != "qwen3_5" && model_type != "qwen3_5_text" && !dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2 is currently supported on Qwen3.5/Qwen3.8 hybrid models (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    if (want_loop) {
        if (model_type != "qwen4_moe") {
            std::fprintf(stderr, "Error: --loop is supported on Qwen4 MoE only (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (loop_depth == 1) {
            std::printf("[loop] disabled (--loop-depth 1 control arm; base model only, no adapter loaded)\n");
            loop_dir.clear();
        } else {
            xe2::addons::LoopChoice lc = xe2::addons::resolve_loop(loop_dir, loop_depth, model_dir);
            loop_dir = lc.dir;
            loop_depth = lc.depth;
        }
    }
    const bool gemma4_type = (model_type == "gemma4" || model_type == "gemma4_text");
    const bool eval_seq_supported = qwen4_moe_type || qwen3_hybrid_type || gemma4_type;
    const bool eval_prefill_supported = eval_seq_supported || llama_dense_type;
    if (!eval_seq_in.empty() && !eval_seq_supported) {
        throw std::runtime_error("Fail-closed: --eval-seq-logits is supported on Qwen4, Qwen3.5/3.8 hybrid, and Gemma-4 only (got model_type=" + model_type + ")");
    }
    if (!eval_prefill_in.empty() && !eval_prefill_supported) {
        throw std::runtime_error("Fail-closed: --eval-prefill-logits is supported on Qwen4, Qwen3.5/3.8 hybrid, Gemma-4, and Llama/Qwen3 dense only (got model_type=" + model_type + ")");
    }
    if (want_dflash && qwen3_hybrid_type) {
        if (!dflash2_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash and --dflash2 cannot both be specified\n");
            return 1;
        }
        if (dflash_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash on Qwen3.5/Qwen3.8 needs the drafter directory path\n");
            return 1;
        }
        dflash2_dir = dflash_dir;
        dflash_dir.clear();
        want_dflash = false;
        if (set_dflash_k && !set_draft_k) draft_k = dflash_k;
    }
    if (!mtp_model_dir.empty()) {
        if (!gemma4_type) throw std::runtime_error("--mtp-model is only supported on Gemma-4 E4B and 26B-A4B");
        if (mtp_k > 0 && (want_dflash || suffix_k > 0)) {
            throw std::runtime_error("Gemma-4 MTP cannot combine with --dflash or --suffix-draft");
        }
    } else if (gemma4_type && mtp_k > 0) {
        throw std::runtime_error("Gemma-4 MTP requires --mtp-model <Gemma-4 Assistant directory>");
    }
    if (want_dflash) {
        if (!qwen4_full_type && !gemma4_type && !muse_glimmer_type && model_type != "nemotron_h") {
            std::fprintf(stderr, "Error: --dflash is for Qwen4 MoE, Qwen3.5/3.8 hybrid, dense Gemma-4, Muse Glimmer 1.5 and NemotronH (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (muse_glimmer_type) {
            if (!dflash_vocab_map.empty()) {
                std::fprintf(stderr, "Error: --dflash-vocab-map is Qwen4/Qwen3.5-only (Muse Glimmer uses native target lm_head + CandidateSelector)\n");
                return 1;
            }
            if (dflash_dir.empty()) {
                std::string base = model_dir;
                while (base.size() > 1 && base.back() == '/') base.pop_back();
                const std::string sib = base + "-assistant";
                if (fs::is_directory(sib)) {
                    dflash_dir = sib;
                } else {
                    std::fprintf(stderr, "Error: --dflash on Muse Glimmer needs the assistant directory (e.g. --dflash <model>-assistant)\n");
                    return 1;
                }
            }
            if (!set_dflash_k) dflash_k = 15;
            if (dflash_k < 1 || dflash_k > 15) {
                std::fprintf(stderr, "Error: --dflash-k on Muse Glimmer must be in 1..15 (got %d)\n", dflash_k);
                return 1;
            }
        }
        if (gemma4_type && dflash_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash on Gemma-4 needs the drafter directory (e.g. z-lab/gemma4-12B-it-DFlash)\n");
            return 1;
        }
        if (gemma4_type && !dflash_vocab_map.empty()) {
            std::fprintf(stderr, "Error: --dflash-vocab-map is Qwen4/Qwen3.5-only\n");
            return 1;
        }
        if (gemma4_type && suffix_k > 0) {
            std::fprintf(stderr, "Error: --dflash and --suffix-draft are mutually exclusive\n");
            return 1;
        }
        if (gemma4_type) {
            const xe2::Gemma4Config gc = read_gemma4_config(model_dir);
            if (gc.enable_moe) {
                std::fprintf(stderr, "Error: --dflash on Gemma-4 needs a dense checkpoint (got %s); the MoE model has no DFlash drafter\n",
                             xe2::gemma4_model_label(gc).c_str());
                return 1;
            }
            if (moe_cache.enabled) {
                std::fprintf(stderr, "Error: --dflash on dense Gemma-4 cannot combine with --moe-cache-slots (MoE only)\n");
                return 1;
            }
            if (dflash_k > 7) {
                std::fprintf(stderr, "Error: --dflash on dense Gemma-4 supports --dflash-k in 1..7 (got %d)\n", dflash_k);
                return 1;
            }
        }
        if (dflash_dir.empty()) dflash_dir = xe2::addons::resolve_dir("dflash", model_dir);
        if (!gemma4_type && !muse_glimmer_type && model_type != "nemotron_h") {
            // XE_DFLASH_COMPACT_V=0 is the full target head. Do not pick up a sidecar over that.
            // An explicit path or "auto" still loads the map (n_fixed 0 then keeps the whole file).
            const char* compact_env = std::getenv("XE_DFLASH_COMPACT_V");
            const bool allow_sidecar = !(compact_env && std::string(compact_env) == "0");
            const std::string spec = dflash_vocab_map;
            dflash_vocab_map = xe2::resolve_dflash_vocab_map(spec, dflash_dir, model_dir, allow_sidecar);
            if (dflash_vocab_map != spec) {
                std::printf("[dflash] vocab map %s -> %s\n",
                            spec.empty() ? "sidecar" : spec.c_str(), dflash_vocab_map.c_str());
            }
        }
        if (mtp_k > 0) {
            std::fprintf(stderr, "Error: --dflash and --mtp-k are mutually exclusive\n");
            return 1;
        }
        if (serve_mode && max_concurrent > 1) {
            const int slot_cap = (tp_size == 1 && moe_cache.enabled) ? 2 : xe2::kSwarmMaxSlots;
            const bool tp2_swarm_off = xe2::env_flag_on("XE_NO_TP2_SWARM") ||
                (std::getenv("XE_EXPERIMENTAL_TP2_SWARM") != nullptr && !xe2::env_flag_on("XE_EXPERIMENTAL_TP2_SWARM"));
            const char* bad = nullptr;
            if (tp_size > 2) bad = "batched --dflash supports --tp 1 or --tp 2 only";
            else if (pp_auto || pp_size != 1) bad = "batched --dflash cannot combine with pipeline parallelism";
            else if (want_loop || !loop_dir.empty()) bad = "batched --dflash cannot combine with --loop";
            else if (tp_size == 2 && moe_cache.enabled) bad = "batched --dflash on --tp 2 cannot combine with --moe-cache-slots";
            else if (tp_size == 2 && tp2_swarm_off) bad = "XE_NO_TP2_SWARM=1 disables batched --dflash on --tp 2";
            else if (max_concurrent > slot_cap) bad = "batched --dflash exceeds its concurrent-slot limit";
            if (bad) {
                std::fprintf(stderr, "Error: %s (use 2..%d slots on %s without --loop)\n", bad, slot_cap,
                             tp_size == 2 ? "two TP GPUs" : "one GPU");
                return 1;
            }
        }
    }
    if (model_type != "inkling2_loop" && !dsv41_type && dspark_k > 0) {
        std::fprintf(stderr, "Error: --dspark is only supported on Inkling-2-Mini and DeepSeek-V4.1-Flash (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    const char* lora_cli = std::getenv("XE_LORA");
    if (lora_cli && lora_cli[0] != '\0') {
        if (!qwen4_moe_type) {
            std::fprintf(stderr, "Error: --lora is only supported on Qwen4 MoE model types (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (tp_size > 1 || pp_size > 1) {
            std::fprintf(stderr, "Error: --lora is currently supported on a single GPU only (got --tp %d, --pp %d)\n", tp_size, pp_size);
            return 1;
        }
    }
    const char* mtp_weights_cli = std::getenv("XE_MTP_WEIGHTS");
    if (mtp_weights_cli && mtp_weights_cli[0] != '\0') {
        if (!qwen4_moe_type && !qwen3_hybrid_type && !glm5_type) {
            std::fprintf(stderr, "Error: --mtp-weights is only supported on Qwen4 MoE, Qwen3.5/Qwen3.8 hybrid and GLM-5.3 (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (xe2::env_flag_on("XE_NO_MTP")) {
            std::fprintf(stderr, "Error: --mtp-weights and --no-mtp cannot be combined\n");
            return 1;
        }
        if (!dflash_dir.empty() || !dflash2_dir.empty()) {
            std::fprintf(stderr, "Error: --mtp-weights and --dflash/--dflash2 cannot be combined\n");
            return 1;
        }
        if (pp_size > 1 && !glm5_type) {  // GLM-5.3 loads the block on its last pipeline stage
            std::fprintf(stderr, "Error: --mtp-weights cannot combine with --pp > 1\n");
            return 1;
        }
    }
    if (qwen3_hybrid_type) {
        if (mtp_k < 0 || mtp_k > 7) {
            std::fprintf(stderr, "Error: --mtp-k must be in 0..7 on Qwen3.5/Qwen3.8 (got %d)\n", mtp_k);
            return 1;
        }
        if (mtp_k > 0 && !dflash2_dir.empty()) {
            std::fprintf(stderr, "Error: --dflash/--dflash2 and --mtp-k are mutually exclusive\n");
            return 1;
        }
        if (!dflash2_dir.empty() && !xe2::env_flag_on("XE_NO_MTP")) {
            setenv("XE_NO_MTP", "1", 1);
        }
        if (mtp_k == 0 && !(mtp_weights_cli && mtp_weights_cli[0] != '\0') && !xe2::env_flag_on("XE_NO_MTP")) {
            setenv("XE_NO_MTP", "1", 1);
        }
    }
    if (qwen4_moe_type && !dflash_dir.empty() && !xe2::env_flag_on("XE_NO_MTP")) {
        setenv("XE_NO_MTP", "1", 1);
    }
    if (qwen4_moe_type && suffix_k > 0) {
        if (dflash_dir.empty() && mtp_k <= 0) {
            std::fprintf(stderr, "Error: --suffix-draft on Qwen4 MoE requires --dflash or --mtp-k (greedy C=1 suffix extension)\n");
            return 1;
        }
        if (suffix_k > 15) {
            std::fprintf(stderr, "Error: --suffix-draft on Qwen4 MoE must be in 0..15 (got %d)\n", suffix_k);
            return 1;
        }
        // The multi-slot scheduler drafts with DFlash-2 only; it has no suffix drafter.
        if (max_concurrent > 1) {
            std::fprintf(stderr, "Error: --suffix-draft on Qwen4 MoE needs --max-concurrent 1 (the multi-slot scheduler has no suffix drafter)\n");
            return 1;
        }
    }
    const int suffix_cap = (qwen3_hybrid_type || qwen4_moe_type) ? xe2::kQ3MaxVerifyRows - 1 : 7;
    if (model_type != "inkling2_loop" && suffix_k > suffix_cap) {
        std::fprintf(stderr, "Model supports --suffix-draft <= %d (got %d)\n", suffix_cap, suffix_k);
        return 1;
    }
    const int df_block = (qwen4_moe_type && !dflash_dir.empty()) ? xe2::peek_dflash2_block_size(dflash_dir) : 0;
    const int q4_ext_k = df_block > 0
        ? std::min(15, (dflash_k >= df_block) ? std::max(dflash_k, suffix_k) : (dflash_k + suffix_k))
        : 0;
    const auto q4_chain_default = [&](int verify_rows) {
        return !(serve_mode && max_concurrent > 1) &&
               xe2::q4_dflash2_needs_chain(dflash_k, df_block, verify_rows);
    };
    if (!dflash2_lmhead_path.empty() && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2-lmhead requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (set_draft_k && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --draft-k requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (!dflash2_dir.empty() && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dflash2 and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (dspark_k > 0 && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dspark and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (draft_k < 1 || draft_k > xe2::kQ3MaxVerifyRows - 1) {
        std::fprintf(stderr, "Error: --draft-k must be in 1..%d (got %d)\n", xe2::kQ3MaxVerifyRows - 1, draft_k);
        return 1;
    }
    if (!dflash2_dir.empty()) {
        if (!fs::is_directory(dflash2_dir) || !fs::is_regular_file(fs::path(dflash2_dir) / "config.json")) {
            std::fprintf(stderr, "Error: --dflash2 directory does not exist or is missing config.json: %s\n", dflash2_dir.c_str());
            return 1;
        }
    }
    if (!dflash2_lmhead_path.empty() && !fs::is_regular_file(dflash2_lmhead_path)) {
        std::fprintf(stderr, "Error: --dflash2-lmhead file does not exist: %s\n", dflash2_lmhead_path.c_str());
        return 1;
    }
    if (serve_mode && (!chat_text.empty() || !prompt_text.empty() || !prompt_csv.empty() || !prompt_file.empty())) {
        std::fprintf(stderr, "Error: --serve / serve cannot be combined with CLI prompt flags (--chat, --prompt, --prompt-ids, --prompt-file)\n");
        return 1;
    }

    // Load native C++ tokenizer when needed (--serve, --chat, --prompt, or a budget: its reasoning tags)
    Tokenizer tok;
    const bool text_mode = !chat_text.empty() || !prompt_text.empty();
    if (serve_mode || text_mode || thinking_token_budget >= 0) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load(model_dir)) {
            std::fprintf(stderr, "Error: failed to load %s/tokenizer.json\n", model_dir.c_str());
            return 1;
        }
        auto tt1 = std::chrono::steady_clock::now();
        double tms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        std::printf("[tokenizer] Loaded %zu tokens in %.1f ms\n", tok.vocab_size(), tms);
        if (tok.is_o11y_flash_template()) {
            std::printf("[tokenizer] O11y-1 Flash chat template (SHA-256 %.12s...)\n", Tokenizer::kO11yFlashChatTemplateSha256);
        } else if (!tok.o11y_template_unknown_sha256().empty()) {
            std::fprintf(stderr,
                         "[tokenizer] Warning: chat template looks like O11y-1 Flash but its SHA-256 %s is not the "
                         "supported revision; chat requests for qwen3_5 models will be refused\n",
                         tok.o11y_template_unknown_sha256().c_str());
        }
    }

    std::vector<int> prompt;
    std::vector<RequestImage> cli_images;
    if (!serve_mode) {
        if (!chat_text.empty()) {
            std::vector<ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text, ""});
            ChatMessage umsg;
            umsg.role = "user";
            umsg.content = chat_text;
            if (!cli_image_paths.empty() && !muse_glimmer_type) {
                xe2::Qwen4VisionConfig vcfg;
                xe2::vision::load_vision_config_from_dir(model_dir, vcfg);
                for (const auto& ipath : cli_image_paths) {
                    std::ifstream ifs(ipath, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Cannot open --image file: " + ipath);
                    RequestImage rimg;
                    rimg.bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0;
                    std::vector<uint8_t> rgb_tmp;
                    std::string ierr;
                    if (!xe2::vision::decode_image_rgb(rimg.bytes.data(), rimg.bytes.size(), src_w, src_h, rgb_tmp, ierr) ||
                        !xe2::vision::smart_resize(src_h, src_w, vcfg.patch_size * vcfg.spatial_merge_size,
                                                   vcfg.min_pixels, vcfg.max_pixels, dst_h, dst_w, ierr)) {
                        throw std::runtime_error("Invalid --image " + ipath + ": " + ierr);
                    }
                    rimg.grid_h = dst_h / vcfg.patch_size;
                    rimg.grid_w = dst_w / vcfg.patch_size;
                    rimg.num_tokens = (rimg.grid_h / vcfg.spatial_merge_size) * (rimg.grid_w / vcfg.spatial_merge_size);
                    rimg.content_hash = xe2::vision::hash_bytes_fnv1a64(rimg.bytes.data(), rimg.bytes.size());
                    umsg.parts.push_back({ChatContentPart::Kind::Image, "", rimg.num_tokens});
                    cli_images.push_back(std::move(rimg));
                }
                umsg.parts.push_back({ChatContentPart::Kind::Text, chat_text, 0});
            }
            msgs.push_back(std::move(umsg));
            ChatTemplateOptions copt;
            copt.add_generation_prompt = true;
            copt.enable_thinking = (model_type != "gemma4") ? enable_thinking : false;
            copt.effort = copt.enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            copt.effort_explicit = copt.enable_thinking && cli_effort_explicit;
            copt.is_medium_effort = copt.enable_thinking && cli_effort_medium;
            const std::string& chat_family = (model_type == "nemotron_h") ? nemotron_chat_family : model_type;
            prompt = tok.encode_chat(chat_family, msgs, copt);
            stop_on_eos = true;
        } else if (!prompt_text.empty()) {
            prompt = tok.encode(prompt_text, false);
        } else {
            if (!prompt_file.empty()) {
                std::ifstream pfs(prompt_file);
                if (!pfs) { std::fprintf(stderr, "Error: cannot open --prompt-file %s\n", prompt_file.c_str()); return 1; }
                prompt_csv.assign((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
            }
            prompt = prompt_csv.empty() ? std::vector<int>{2, 105, 2364, 107} : parse_csv_ints(prompt_csv);
        }
        if (prompt.empty()) { std::fprintf(stderr, "Error: prompt cannot be empty\n"); return 1; }
        if (bench_depth > 0) {
            std::vector<int> rep;
            rep.reserve(bench_depth);
            for (int i = 0; i < bench_depth; ++i) rep.push_back(prompt[i % prompt.size()]);
            prompt = std::move(rep);
        }
        if ((int)prompt.size() >= max_seq) {
            std::fprintf(stderr, "Error: prompt length %zu >= max_seq %d\n", prompt.size(), max_seq);
            return 1;
        }
    }

    xe2::SamplingParams sp = load_model_card_sampling(model_dir);
    const int model_card_top_k = sp.top_k;
    sp.seed = seed;
    xe2::copy_sampling_filters(cli_sampling, sp);
    if (force_greedy) { sp.temperature = 0.0f; sp.top_p = 1.0f; sp.top_k = 0; }
    else {
        if (set_temp) sp.temperature = cli_temp;
        if (set_top_p) sp.top_p = cli_top_p;
        if (set_top_k) sp.top_k = cli_top_k;
    }
    if (sp.temperature < 0.0f) throw std::runtime_error("--temp must be >= 0");
    if (sp.top_p <= 0.0f || sp.top_p > 1.0f) throw std::runtime_error("--top-p must be in (0, 1]");
    if (sp.top_k < 0) throw std::runtime_error("--top-k must be >= 0");
    if (!dflash_dir.empty() && xe2::dflash_sampled_needs_topk64(model_type, sp.temperature, sp.has_penalties(), sp.top_k)) {
        throw std::runtime_error("--dflash with sampled decoding (temperature " + std::to_string(sp.temperature) +
                                 ") needs --top-k 1..64 (got " + std::to_string(sp.top_k) +
                                 "): drafts are verified against the exact GPU top-64 list. Use --greedy or set --top-k");
    }

    // EOS ids: generation_config.json, else config.json / tokenizer_config.json (src/eos_ids.hpp).
    // Fail closed when nothing names one: generating until EOS with another family's ids never stops.
    const xe2::EosIds eos_info = xe2::load_eos_ids(model_dir, model_type, [&](const std::string& t) -> int {
        return tok.is_loaded() ? (int)tok.token_to_id(t) : -1;
    });
    if (eos_info.ids.empty() && (serve_mode || stop_on_eos)) {
        std::fprintf(stderr,
                     "Error: no EOS token id found for %s (fail-closed). Add generation_config.json with \"eos_token_id\", "
                     "or \"eos_token_id\" to config.json, or \"eos_token\" to tokenizer_config.json.\n",
                     model_dir.c_str());
        return 1;
    }
    if (!eos_info.ids.empty() && eos_info.source != "generation_config.json") {
        std::string list;
        for (int id : eos_info.ids) list += (list.empty() ? "" : ", ") + std::to_string(id);
        std::fprintf(stderr, "[sampling] Notice: no eos_token_id in generation_config.json; using %s from %s.\n",
                     list.c_str(), eos_info.source.c_str());
    }
    auto eos_ids = eos_info.ids;

    const auto serve_or_repl = [&](HttpServerConfig cfg, const Tokenizer& tokenizer, GenerateFn generate,
                                   ModelResidency* residency = nullptr) {
        cfg.response_history = response_history;
        cfg.vision_image_cache_bytes = vision_image_cache_bytes;
        cfg.n_ctx_train = n_ctx_train;
        cfg.tool_loop_guard = tool_loop_guard;
        if (residency) return residency->publish(std::move(cfg), std::move(generate));
        if (repl_mode)
            return xe2::run_cli_repl(cfg, tokenizer, generate, system_text, max_tokens, std::cin, std::cout);
        if (xe2::serve_stop.load(std::memory_order_relaxed)) return 0;
        return run_openai_http_server(cfg, tokenizer, std::move(generate));
    };

    // Helper for streaming text CLI output (--chat / --prompt)
    auto make_cli_io = [&](Tokenizer::StreamDecoder*& out_dec) -> SessionIO {
        SessionIO io;
        if (thinking_token_budget >= 0) {
            // --chat, --prompt and --prompt-ids alike: the state the final prompt ids leave the model in.
            xe2::ThinkingBudget tb;
            std::string err;
            if (!request_thinking_budget(tok, model_type, tok.prompt_reasoning(model_type, prompt), thinking_token_budget,
                                         /*path_enforces=*/true, tb, err, -1, thinking_budget_message))
                throw std::invalid_argument("--thinking-token-budget: " + err);
            if (tb.enabled()) io.thinking_budget = std::make_shared<xe2::ThinkingBudget>(tb);
        }
        if (text_mode && !print_token_ids) {
            io.print_tokens = false;
            out_dec = new Tokenizer::StreamDecoder(tok, /*skip_special=*/true);
            io.on_token = [out_dec](int32_t tid, const xe2::TokenLogprobInfo*) -> bool {
                std::string s = out_dec->push(tid);
                if (!s.empty()) {
                    std::fwrite(s.data(), 1, s.size(), stdout);
                    std::fflush(stdout);
                }
                return true;
            };
        }
        return io;
    };
    auto finish_cli_io = [&](Tokenizer::StreamDecoder* dec) {
        if (dec) {
            std::string tail = dec->finish();
            if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
            std::printf("\n");
            std::fflush(stdout);
            delete dec;
        }
    };

    // Unified topology selection. The ordinals are Level Zero ordinals end to end; automatic
    // choices prefer Battlemage, capacity, bandwidth and display-free cards without assuming DRM order.
    std::vector<MainTopologyDevice> topology_devices = discover_topology_devices();
    std::vector<xe2::TopologyGpu> topology_pool = topology_public_devices(topology_devices);
    std::vector<xe2::TopologyGpu> topology_auto_pool = topology_battlemage_preferred_devices(topology_devices);
    const double topology_cap_gib = xe2::env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error);
    const uint64_t topology_cap_bytes = topology_cap_gib > 0.0 ? (uint64_t)(topology_cap_gib * 1073741824.0) : 0;
    auto stage_fit_vram = [&](uint64_t physical) {
        return topology_cap_bytes ? std::min(physical, topology_cap_bytes) : physical;
    };

    const bool moe_pp_family = dsv41_type || nemochonk_type || glm5_type;
    const bool implicit_moe_pp = moe_pp_family && !pp_set && !device_set && devices_csv.empty();
    const bool fixed_parallel = tp_size > 1 || ep_size > 1 || (pp_set && !pp_auto && pp_size > 1);
    const bool parallel_topology = fixed_parallel || pp_auto || implicit_moe_pp;
    std::vector<int> explicit_topology_ids;
    if (device_set && !pp_auto) explicit_topology_ids.push_back(device_idx);   // --pp auto ignores --device, as documented
    else if (!devices_csv.empty() && devices_csv != "all") explicit_topology_ids = device_ids;
    if (explicit_topology_ids.size() > 1 && !parallel_topology) {
        throw std::runtime_error("--devices lists multiple GPUs but no parallel mode was requested (use --tp N, --ep 2, --pp N, or --pp auto)");
    }

    int topology_count = 1;
    bool topology_tp = false;
    if (tp_size > 1) {
        topology_count = tp_size;
        topology_tp = true;
    } else if (ep_size > 1) {
        topology_count = ep_size;
    } else if (pp_set && !pp_auto) {
        topology_count = pp_size;
    } else if (pp_auto || implicit_moe_pp) {
        topology_count = 0;
    }
    auto choose_topology = [&](int count, bool tp) {
        const bool explicit_ids = !explicit_topology_ids.empty();
        return xe2::select_devices(explicit_ids ? topology_pool : topology_auto_pool,
                                   explicit_ids ? explicit_topology_ids : std::vector<int>{}, count, tp);
    };
    std::vector<int> selected = choose_topology(topology_count, topology_tp);
    const bool automatic_moe_pp = implicit_moe_pp || (pp_auto && moe_pp_family && explicit_topology_ids.empty());

    if (automatic_moe_pp && (dsv41_type || nemochonk_type) && selected.size() >= 3) {
        bool homogeneous = true;
        for (size_t i = 1; i < selected.size(); ++i) {
            const auto& a = topology_devices[(size_t)selected[0]].topo;
            const auto& b = topology_devices[(size_t)selected[i]].topo;
            homogeneous = homogeneous && a.vram_bytes == b.vram_bytes && a.bandwidth_gbps == b.bandwidth_gbps;
        }
        if (!homogeneous) {
            // `selected` is already strongest-first; rotating it puts the second-strongest card at the
            // front, keeps smaller cards inside, and moves the strongest card to the heavier tail end.
            std::rotate(selected.begin(), selected.begin() + 1, selected.end());
        }
    }
    if (glm5_type && (pp_auto || implicit_moe_pp) && selected.size() > 2) {
        // GLM auto uses at most the two strongest candidates. Explicit CSVs still keep their
        // relative order after the weaker candidates are dropped.
        std::vector<int> strongest = selected;
        std::stable_sort(strongest.begin(), strongest.end(), [&](int a, int b) {
            return xe2::topology_stronger(topology_devices[(size_t)a].topo, topology_devices[(size_t)b].topo);
        });
        strongest.resize(2);
        std::vector<int> glm_selected;
        for (int id : selected) {
            if (std::find(strongest.begin(), strongest.end(), id) != strongest.end()) glm_selected.push_back(id);
        }
        selected = std::move(glm_selected);
    }

    if (pp_auto && !qwen4_moe_type && !moe_pp_family && !muse_glimmer_type) {
        std::fprintf(stderr, "[xe-serve] --pp auto: model_type=%s runs on one GPU (pipeline stages are Qwen4 MoE, DeepSeek-V4.1, GLM-5.3, NemoChonk and Muse Glimmer only)\n", model_type.c_str());
        pp_auto = false;
        pp_size = 1;
        selected = explicit_topology_ids.empty() ? choose_topology(1, false) : std::vector<int>{explicit_topology_ids.front()};
    } else if (pp_auto && qwen4_moe_type) {
        std::vector<xe2::PPDevice> cand;
        cand.reserve(selected.size());
        for (int id : selected) {
            const auto& d = topology_devices[(size_t)id];
            cand.push_back({id, stage_fit_vram(d.topo.vram_bytes), d.topo.bandwidth_gbps});
        }
        const std::vector<int> candidate_ids = selected;
        const xe2::PPCacheMode mode = (moe_cache_arg == "off" || moe_cache_arg == "0") ? xe2::PPCacheMode::Off
                                      : (moe_cache.enabled ? xe2::PPCacheMode::On : xe2::PPCacheMode::Auto);
        const xe2::PPCensus census = xe2::qwen4_pp_census(model_dir);
        const xe2::PPPlan plan = xe2::pp_auto_plan(census, cand, mode);
        pp_size = plan.pp();
        if (plan.moe_cache) moe_cache.enabled = true;   // slots stay auto (0) and --moe-host-gb stays auto unless the user set them
        selected = plan.devices;
        if (pp_size > 1) {
            pp_split_arg = xe2::topology_ids(std::vector<int>(plan.bounds.begin() + 1, plan.bounds.end() - 1));
        }
        auto g = [](uint64_t b) { char t[32]; std::snprintf(t, sizeof(t), "%.1f", (double)b / 1073741824.0); return std::string(t); };
        std::string gpus, stages;
        for (size_t i = 0; i < candidate_ids.size(); ++i) {
            const auto& d = topology_devices[(size_t)candidate_ids[i]];
            gpus += (i ? ", " : "") + std::to_string(candidate_ids[i]) + ":" + g(stage_fit_vram(d.topo.vram_bytes)) + " GiB " + d.arch_tag;
        }
        for (int k = 0; k < plan.pp(); ++k)
            stages += (k ? " + " : "") + std::string("gpu") + std::to_string(plan.devices[(size_t)k]) + " layers [" + std::to_string(plan.bounds[(size_t)k]) + "," +
                      std::to_string(plan.bounds[(size_t)k + 1]) + ") " + g(plan.stage_bytes[(size_t)k]) + "/" + g(plan.stage_usable[(size_t)k]) + " GiB";
        const char* experts = plan.moe_cache ? (mode == xe2::PPCacheMode::On ? "experts: cached per --moe-cache-slots"
                                                                             : "experts: streamed from host RAM (--moe-cache-slots auto, --moe-host-gb auto)")
                                             : "experts: resident in VRAM";
        std::fprintf(stderr, "[xe-serve] topology (--pp auto): %zu GPU%s [%s] -> pp=%d | %s | %s\n", candidate_ids.size(), candidate_ids.size() == 1 ? "" : "s",
                     gpus.c_str(), pp_size, stages.c_str(), experts);
    }
    if (selected.empty()) throw std::runtime_error("Fail-closed: GPU topology selection produced no device");
    device_idx = selected.front();

    // Sample both sides of model loading so a concurrent checkpoint replacement
    // cannot label an already-loaded model with its successor's cache identity.
    const auto nvme_sources = [&]() -> std::string {
        if (!nvme_prefix_cli.enabled || !qwen4_moe_type || !serve_mode) return {};
        auto env = [](const char* name) {
            const char* value = std::getenv(name);
            return std::string(value ? value : "");
        };
        return xe2::q4_nvme_source_tag(
            {model_dir, ngram_table_path, env("XE_LORA"), env("XE_MTP_WEIGHTS"), loop_dir,
             vision_weights_path, dflash_dir, dflash_vocab_map, kernel_dir},
            {XE_SERVE_VERSION, XE_SERVE_BUILD_COMMIT, env("XE_LORA_SCALE"), env("XE_LOOP_ZERO_GATES"),
             env("XE_MOE_CPU_COLD"), env("XE_DF_KV_INT8"), env("XE_DFLASH_TP"),
             env("XE_DFLASH_W4"), env("XE_DFLASH_BF16"), env("XE_DFLASH_INGEST_BF16"),
             std::to_string(tp_prefill_int8), std::to_string(force_spirv)});
    };
    const auto initial_sources = nvme_sources();
    const auto nvme_identity = [&](const xe2::Qwen4Engine& engine, const std::string& placement) {
        if (initial_sources != nvme_sources())
            throw std::runtime_error("XEP3 inputs changed during model loading, restart with stable files");
        const auto& cfg = engine.cfg_;
        return xe2::compute_q4_model_identity_hash(
            model_dir, cfg.num_layers, cfg.hidden_size, cfg.num_kv_heads, cfg.head_dim, cfg.vocab_size,
            tp_size, pp_size, engine.has_loop_adapter() ? engine.loop_depth() : 1,
            initial_sources + placement + (moe_cache.enabled ? "/cached" : "/resident"));
    };

    // Lazy vision construction is shared by single-GPU and TP/PP serving. The factory publishes the unique_ptr only
    // after the encoder's output width is proven to match the decoder; callers invoke it on the GPU owner, never in
    // the HTTP probe callback.
    auto make_lazy_vision_factory = [&](auto& runtime, std::unique_ptr<xe2::Qwen4VisionEncoder>& owner,
                                        int decoder_hidden_size) -> std::function<xe2::Qwen4VisionEncoder*()> {
        if (vision_residency != xe2::VisionWeightResidency::Auto || vision_weights_path.empty()) return {};
        return [&runtime, &owner, &kernel_dir, &model_dir, &vision_weights_path, decoder_hidden_size,
                vision_image_cache_bytes]() mutable -> xe2::Qwen4VisionEncoder* {
            return xe2::lazy_on_demand<xe2::Qwen4VisionEncoder>(owner.get(), true, [&]() -> xe2::Qwen4VisionEncoder* {
                auto made = std::make_unique<xe2::Qwen4VisionEncoder>(runtime, kernel_dir, vision_weights_path, model_dir,
                                                                      xe2::VisionWeightResidency::HostRam,
                                                                      vision_image_cache_bytes);
                if (made->cfg_.out_hidden_size != decoder_hidden_size) {
                    throw std::runtime_error("Fail-closed: vision out_hidden_size (" + std::to_string(made->cfg_.out_hidden_size) +
                                             ") does not match decoder hidden_size (" + std::to_string(decoder_hidden_size) + ")");
                }
                owner = std::move(made);
                std::printf("[vision] lazy encoder loaded on first image (residency=ram: %.1f MiB of weights in host RAM)\n",
                            (double)owner->host_weight_bytes() / 1048576.0);
                return owner.get();
            });
        };
    };
    auto vision_encoder_for = [](std::unique_ptr<xe2::Qwen4VisionEncoder>& owner,
                                 const std::function<xe2::Qwen4VisionEncoder*()>& lazy,
                                 const std::vector<RequestImage>& images) -> xe2::Qwen4VisionEncoder* {
        return xe2::lazy_on_demand<xe2::Qwen4VisionEncoder>(owner.get(), !images.empty(), [&]() -> xe2::Qwen4VisionEncoder* {
            return lazy ? lazy() : nullptr;
        });
    };
    // HTTP admission probe for lazy mode: parse dimensions and apply the preprocessor geometry on the host only.
    // It intentionally performs no Level Zero call and does not construct the encoder.
    auto host_lazy_vision_probe = [vision_cfg](const uint8_t* bytes, size_t len, int& out_grid_h, int& out_grid_w,
                                               int& out_num_tokens, std::string& err) -> bool {
        if (!bytes || len == 0 || len > (size_t)INT32_MAX) {
            err = "Empty or oversized image buffer";
            return false;
        }
        int w = 0, h = 0, comp = 0;
        bool webp_handled = false;
        if (!xe2::webp::probe_webp_info_if_magic(bytes, len, w, h, webp_handled, err)) {
            if (webp_handled) return false;
            if (!stbi_info_from_memory(bytes, (int)len, &w, &h, &comp)) {
                const char* reason = stbi_failure_reason();
                err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
                return false;
            }
        }
        int rh = 0, rw = 0;
        if (!xe2::vision::smart_resize(h, w, vision_cfg.patch_size * vision_cfg.spatial_merge_size,
                                       vision_cfg.min_pixels, vision_cfg.max_pixels, rh, rw, err)) {
            return false;
        }
        out_grid_h = rh / vision_cfg.patch_size;
        out_grid_w = rw / vision_cfg.patch_size;
        out_num_tokens = (out_grid_h / vision_cfg.spatial_merge_size) * (out_grid_w / vision_cfg.spatial_merge_size);
        return true;
    };
    // Serving body shared by the tensor-parallel and pipeline-parallel groups: both expose the surface the Qwen4
    // serving templates use (forward_batch, slots, prefix snapshots, logits readback).
    auto serve_qwen4_group = [&](auto& tp_engine, int chunk, const char* par_label, int par_size) -> int {
        using GroupT = std::remove_reference_t<decltype(tp_engine)>;
        if (!tp_engine.l0s_.empty()) {
            apply_vision_auto_decision(tp_engine.l0s_[0]->total_vram_bytes_);
            recalc_vision_reserve();
        }
        if (no_graph) tp_engine.set_use_graph_replay(false);
        if (!loop_dir.empty() && loop_depth > 1) tp_engine.attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
        std::unique_ptr<xe2::Qwen4DFlash2Drafter> dflash;
        std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafter_ptrs{};
        std::vector<std::unique_ptr<xe2::Qwen4DFlash2Drafter>> extra_dflash;
        std::vector<uint64_t> drafter_vram_by_rank(tp_engine.l0s_.size(), 0ULL);
        if (!dflash_dir.empty()) {
            std::vector<uint64_t> before(tp_engine.l0s_.size(), 0ULL);
            for (size_t r = 0; r < tp_engine.l0s_.size(); ++r) {
                before[r] = tp_engine.l0s_[r]->alloc_device_bytes_.load(std::memory_order_relaxed);
            }
            const bool q4_enable_chain = q4_chain_default(tp_engine.max_decode_batch_);
            if constexpr (std::is_same_v<GroupT, xe2::Qwen4TPGroup>) {
                // The group is passed so XE_DFLASH_TP=1 can split the drafter across its GPUs.
                dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(tp_engine, kernel_dir, dflash_dir, model_dir,
                                                                    dflash_vocab_map, nullptr, q4_enable_chain);
            } else {
                dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(*tp_engine.ranks_[0], kernel_dir, dflash_dir, model_dir,
                                                                    dflash_vocab_map, nullptr, q4_enable_chain);
            }
            drafter_ptrs[0] = dflash.get();
            if constexpr (std::is_same_v<GroupT, xe2::Qwen4TPGroup>) {
                if (max_concurrent > 1) {
                    // The leader has already resolved a non-EXL3 sharded vocabulary to the copied compact head;
                    // propagate that environment before followers initialize, while leaving EXL3 behavior unchanged.
                    const auto& target = *tp_engine.ranks_.front();
                    if (dflash->is_xedraft() && !target.lm_head_exl3_.is_exl3 && target.vocab_local_ < target.cfg_.vocab_size &&
                        ::setenv("XE_DFLASH_HEAD_INPLACE", "0", 1) != 0) {
                        throw std::runtime_error("Cannot propagate copied XeDraft head for sharded vocabulary");
                    }
                    const int n_df = std::min(max_concurrent, xe2::kSwarmMaxSlots);
                    for (int slot = 1; slot < n_df; ++slot) {
                        extra_dflash.push_back(std::make_unique<xe2::Qwen4DFlash2Drafter>(
                            tp_engine, kernel_dir, dflash_dir, model_dir, dflash_vocab_map, dflash.get(),
                            q4_enable_chain));
                        drafter_ptrs[(size_t)slot] = extra_dflash.back().get();
                    }
                    if (serve_mode) {
                        std::printf("[dflash] --tp 2 swarm: %d drafters, k=%d\n", n_df, std::min(dflash_k, 7));
                    }
                }
            }
            for (size_t r = 0; r < tp_engine.l0s_.size(); ++r) {
                const uint64_t after = tp_engine.l0s_[r]->alloc_device_bytes_.load(std::memory_order_relaxed);
                drafter_vram_by_rank[r] = (after >= before[r]) ? (after - before[r]) : 0ULL;
            }
        }
        std::unique_ptr<xe2::Qwen4VisionEncoder> vision_enc;
        int vision_vram_mib = 0;
        uint64_t vision_vram_bytes = 0;
        if (no_vision) {
            std::printf("[vision] disabled (--no-vision; saves ~1.0 GiB VRAM for KV cache)\n");
        } else {
            std::string resolved_vis = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
            if (want_vision && resolved_vis.empty()) {
                throw std::runtime_error("--vision requested but no qwen4_vision.safetensors found in --model or given path");
            }
            if (!resolved_vis.empty() && vision_residency != xe2::VisionWeightResidency::Auto) {
                uint64_t vram_before = tp_engine.l0s_[0]->alloc_device_bytes_;
                vision_enc = std::make_unique<xe2::Qwen4VisionEncoder>(*tp_engine.l0s_[0], kernel_dir, resolved_vis, model_dir,
                                                                    vision_residency, vision_image_cache_bytes);
                if (vision_enc->cfg_.out_hidden_size != tp_engine.cfg_.hidden_size) {
                    throw std::runtime_error("Fail-closed: vision out_hidden_size (" + std::to_string(vision_enc->cfg_.out_hidden_size) +
                                             ") does not match decoder hidden_size (" + std::to_string(tp_engine.cfg_.hidden_size) + ")");
                }
                const uint64_t vram_after = tp_engine.l0s_[0]->alloc_device_bytes_.load(std::memory_order_relaxed);
                vision_vram_bytes = (vram_after >= vram_before) ? (vram_after - vram_before) : 0ULL;
                double wt_mib = (double)vision_vram_bytes / (1024.0 * 1024.0);
                vision_vram_mib = (int)std::lround(wt_mib);
                print_vision_enabled(*vision_enc, wt_mib, vision_reserve_bytes);
            }
        }
        auto lazy_vision = make_lazy_vision_factory(*tp_engine.l0s_[0], vision_enc, tp_engine.cfg_.hidden_size);
        if (lazy_vision) {
            std::printf("[vision] auto-discovered weights: lazy host-RAM residency; encoder loads on the first image\n");
        }
        auto emit_group_mem_summary = [&](uint64_t pc_bytes, uint64_t pc_nvme_bytes) {
            xe2::MemSummary ms;
            uint64_t moe_host_total = 0;
            for (size_t r = 0; r < tp_engine.ranks_.size(); ++r) {
                const uint64_t vis_b = (r == 0) ? vision_vram_bytes : 0ULL;
                const int physical_id = r < selected.size() ? selected[r] : (int)r;
                ms.devices.push_back(tp_engine.ranks_[r]->vram_breakdown(physical_id, vis_b, drafter_vram_by_rank[r]));
                moe_host_total += tp_engine.ranks_[r]->moe_pinned_bytes_;
            }
            ms.ram.available_bytes = xe2::read_host_mem_available_bytes();
            if (!tp_engine.ranks_.empty()) {
                ms.ram.ple_table_bytes = tp_engine.ranks_[0]->ngram_table_.table_bytes();
                ms.ram.ple_mode = tp_engine.ranks_[0]->ngram_table_.residency_mode_label();
                if (ms.ram.ple_mode == "nvme") {
                    ms.ram.ple_nvme_cache_bytes = (uint64_t)tp_engine.ranks_[0]->ngram_table_.cache_bytes();
                }
            }
            ms.ram.moe_host_bytes = moe_host_total;
            ms.ram.vision_ram_bytes = vision_enc ? vision_enc->host_weight_bytes() : 0ULL;
            ms.ram.prefix_cache_bytes = pc_bytes;
            ms.ram.prefix_nvme_quota_bytes = pc_nvme_bytes;
            xe2::print_mem_summary_stderr(ms);
        };
        if (eval_seq_in.empty() && eval_prefill_in.empty()) {
            const int wm = dflash ? (q4_ext_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : 1);
            tp_engine.warmup_graphs(wm, /*include_topk=*/true);
        }
        if (!eval_seq_in.empty()) return run_qwen4_eval_seq_logits(tp_engine, eval_seq_in, eval_seq_out, eval_prefill_split, chunk);
        if (!eval_prefill_in.empty()) throw std::runtime_error("Fail-closed: --eval-prefill-logits is not supported with --tp/--pp");
        if (serve_mode) {
            HttpServerConfig hcfg;
            hcfg.host = host; hcfg.port = port; hcfg.cors_origin = cors_origin;
            hcfg.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hcfg.model_family = model_type;
            hcfg.device_name = tp_engine.l0s_[0]->device_name_ + " x" + std::to_string(par_size) + " (" + par_label + "=" + std::to_string(par_size) + ")";
            double vram_tot = 0.0;
            for (const auto& l : tp_engine.l0s_) vram_tot += (double)l->alloc_device_bytes_ / 1073741824.0;
            hcfg.vram_gib = vram_tot;
            hcfg.vram_bytes = [&tp_engine] {
                uint64_t total = 0;
                for (const auto& l : tp_engine.l0s_) total += l->alloc_device_bytes_.load(std::memory_order_relaxed);
                return total;
            };
            hcfg.kv_pool_vram_bytes = [&tp_engine] {
                uint64_t total = 0;
                for (const auto& l : tp_engine.l0s_) total += l->vmem_physical_bytes();
                return total;
            };
            hcfg.max_seq = tp_engine.max_seq_;
            hcfg.default_max_tokens = default_max_tokens;
            hcfg.compact_threshold = compact_threshold;
            hcfg.max_concurrent = max_concurrent;
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.sse_keep_alive_interval = sse_keep_alive_interval;
            hcfg.header_timeout_seconds = header_timeout_s;
            hcfg.keep_alive_idle_seconds = keep_alive_timeout_s;
            hcfg.request_timeout_seconds = request_timeout_s;
            hcfg.default_sampling = sp;
            hcfg.model_card_top_k = model_card_top_k;
            hcfg.default_thinking = enable_thinking;
            hcfg.default_reasoning_effort = default_reasoning_effort;
            hcfg.default_thinking_token_budget = thinking_token_budget;
            hcfg.default_thinking_budget_message = thinking_budget_message;
            hcfg.thinking_budget_enforced = true;
            hcfg.api_key = api_key;
            hcfg.idle_exit_seconds = idle_exit_seconds;
            hcfg.version = XE_SERVE_VERSION;
            xe2::Q4PrefixCache prefix_cache(prefix_cache_enabled, prefix_cache_mb);
            if (prefix_cache_system_map > 0) prefix_cache.set_system_map_limit(prefix_cache_system_map);
            std::shared_ptr<xe2::NvmePrefixStore> nvme_store;
            if (nvme_prefix_cli.enabled && prefix_cache.enabled() && prefix_cache.max_bytes() > 0) {
                xe2::NvmePrefixConfig ncfg;
                ncfg.dir = nvme_prefix_cli.dir;
                ncfg.max_bytes = nvme_prefix_cli.max_bytes();
                ncfg.kv_layout = kv_layout;
                std::string placement = par_label;
                for (const auto& rank : tp_engine.ranks_) placement += "/" + std::to_string(rank->local_layers());
                ncfg.model_identity_hash = nvme_identity(*tp_engine.ranks_[0], placement);
                nvme_store = std::make_shared<xe2::NvmePrefixStore>(std::move(ncfg));
                prefix_cache.attach_tier3(nvme_store);
            }
            hcfg.prefix_cache = prefix_cache.enabled();
            hcfg.prefix_cache_bytes = [&prefix_cache] { return prefix_cache.cur_bytes(); };
            hcfg.prefix_cache_refusals = [&prefix_cache] { return prefix_cache.capture_refusal_stats(); };
            hcfg.vision = (vision_enc != nullptr || lazy_vision);
            hcfg.vision_vram_mib = vision_vram_mib;
            hcfg.loop_depth = tp_engine.ranks_[0]->has_loop_adapter() ? tp_engine.ranks_[0]->loop_depth() : 1;
            if (tp_engine.ranks_[0]->has_loop_adapter()) {
                hcfg.loop_sha256 = tp_engine.ranks_[0]->loop_sha256();
                hcfg.loop_zero_gates = tp_engine.ranks_[0]->loop_zero_gates();
            }
            hcfg.drafter = dflash ? "dflash" : (mtp_k > 0 ? "mtp" : (q4_solospec_k > 0 ? "solospec" : "none"));
            // A prompt the unified KV pool cannot hold is refused as HTTP 400 before any header is sent.
            hcfg.kv_pool_capacity_tokens = [&tp_engine] { return tp_engine.kv_unified() ? tp_engine.kv_pool_capacity_tokens() : 0; };
            hcfg.kv_pool_free_tokens = [&tp_engine] { return tp_engine.kv_unified() ? tp_engine.kv_pool_free_tokens() : -1; };
            hcfg.kv_pool_explain = [&tp_engine](int tokens) {
                return xe2::kv_admit_message(tp_engine.kv_pool_alone(tokens), tokens, tp_engine.kv_pool_capacity_tokens(),
                                             tp_engine.kv_pool_chunk_bytes());
            };
            if (vision_enc) {
                xe2::Qwen4VisionEncoder* vp = vision_enc.get();
                hcfg.vision_image_cache_stats = [vp] { return vp->image_cache_stats(); };
                hcfg.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image_tokens(b, n, gh, gw, nt, e);
                };
            } else if (lazy_vision) {
                hcfg.vision_probe = host_lazy_vision_probe; // host-only: never constructs the encoder or touches L0
            }
            std::string t3_note;
            if (nvme_store) {
                t3_note = " + nvme tier3=" + nvme_store->config().dir + " (quota=" +
                          std::to_string(nvme_prefix_cli.max_gb) + " GiB, io=" +
                          xe2::nvme_io_mode_name(nvme_store->io_mode()) + ")";
            }
            if (prefix_cache_system_map > 0)
                t3_note += " + system_map=" + std::to_string(prefix_cache_system_map) + " pinned";
            std::printf("[prefix-cache] %s (live-slot reuse%s%s)\n",
                        prefix_cache.enabled() ? "enabled" : "disabled",
                        (prefix_cache.enabled() && prefix_cache.max_bytes() > 0)
                            ? (" + host LRU budget=" + std::to_string(prefix_cache.max_bytes() >> 20) + " MiB").c_str()
                            : (prefix_cache.enabled() ? " only, host LRU=0 MiB" : ""),
                        t3_note.c_str());
            if (max_concurrent > 1) {
                Qwen4BatchScheduler<GroupT> sched(tp_engine, max_concurrent, chunk, mtp_k, eos_ids,
                                                  &prefix_cache, vision_enc.get(), decode_steps_per_prefill,
                                                  drafter_ptrs, std::min(dflash_k, 7), 0, nullptr, lazy_vision);
                hcfg.kv_pool_exhausted = [&sched] { return sched.kv_pool_exhausted(); };
                hcfg.queue_wait = sched.queue_wait_stats();
                sched.set_request_log(log_requests);
                emit_group_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                       nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL);
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    return sched.submit(req, std::move(cb));
                });
            }
            emit_group_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                   nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL);
            xe2::Q4LiveSlotState live_state;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                xe2::Qwen4VisionEncoder* venc = vision_encoder_for(vision_enc, lazy_vision, req.images);
                Qwen4PromptVision vision(venc, req.prompt_ids, req.images);
                run_qwen4_any(tp_engine, dflash.get(), dflash_k, suffix_k, req.prompt_ids, chunk, req.max_tokens,
                              mtp_k, req.stop_on_eos, eos_ids, req.sampling, "", io, &prefix_cache, &live_state,
                              &vision, req.system_prefix_tokens, 0, 0, q4_solospec_k);
                return st;
            });
        }
        emit_group_mem_summary(0ULL, 0ULL);
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        xe2::Qwen4VisionEncoder* venc = vision_encoder_for(vision_enc, lazy_vision, cli_images);
        Qwen4PromptVision vision(venc, prompt, cli_images);
        int rc = run_qwen4_any(tp_engine, dflash.get(), dflash_k, suffix_k, prompt, chunk, max_tokens,
                               mtp_k, stop_on_eos, eos_ids, sp, dump_logits_path, io,
                               nullptr, nullptr, &vision, 0, 0, 0, q4_solospec_k);
        finish_cli_io(dec);
        return rc;
    };

    if (dsv41_type) {
        xe2::DeepseekV41PipelineOptions po;
        po.force_spirv = force_spirv;
        po.ep = ep_size;
        if (ep_size > 1) {
            po.pp = 1;
        } else {
            if (pp_auto || implicit_moe_pp) po.pp = 0;
            else po.pp = pp_size;
        }
        po.devices = selected;
        po.host_tier_disabled = moe_host_off;
        if (!moe_host_off && moe_cache.host_gb > 0.0) po.host_budget_bytes = (uint64_t)(moe_cache.host_gb * 1073741824.0);
        po.model.kernel_dir = kernel_dir;
        po.model.max_seq_len = max_seq;
        po.model.expert_vram_slots = expert_vram_slots;
        po.model.moe_cache_bias = moe_cache_bias;
        po.model.moe_hot_profile = moe_cache.hot_profile;
        po.model.host_tier_disabled = moe_host_off;
        if (!vram_reserve_arg.empty() || std::getenv("XE_VRAM_RESERVE_MB") != nullptr) {
            po.model.vram_reserve_bytes = xe2::vram_reserve_bytes();
        }
        po.model.engram_dirs = engram_dirs;
        po.yoco = xe2::ds_yoco_resolve(yoco_keep_arg, std::getenv("XE_DSV41_YOCO_KEEP"), yoco_mode_arg,
                                       std::getenv("XE_DSV41_YOCO_MODE"));
        po.model.load_dspark = !dspark_set || dspark_k > 0;
        if (engram_format_arg == "auto") po.model.engram_format = xe2::DsEngramFormat::Auto;
        else if (engram_format_arg == "fp8") po.model.engram_format = xe2::DsEngramFormat::Fp8;
        else if (engram_format_arg == "lm4") po.model.engram_format = xe2::DsEngramFormat::Lm4;
        else throw std::runtime_error("--engram-format must be auto, fp8 or lm4 (got " + engram_format_arg + ")");
        xe2::DeepseekV41Pipeline pipe(model_dir, po);
        int eff_dspark_k = 0;
        if (dspark_set) {
            if (dspark_k > 0) {
                if (!pipe.has_dspark()) throw std::runtime_error("deepseek_v41: --dspark requested but checkpoint has no mtp.* DSpark weights");
                // Up to 15 drafts (16 exact verify rows): above dspark_block_size the DSpark blocks chain
                // (XE_DSPARK_CHAIN, src/dsv41_spec_hybrid.hpp). Fail closed on bad chain variables before serving.
                xe2::ds_dspark_check_k(dspark_k);
                (void)xe2::ds_dspark_chain_resolve(std::getenv("XE_DSPARK_CHAIN"), std::getenv("XE_DSPARK_CHAIN_CUM"),
                                                   dspark_k, pipe.config().dspark_block_size);
                eff_dspark_k = dspark_k;
            }
        } else if (pipe.has_dspark()) {
            eff_dspark_k = pipe.config().dspark_block_size;
        }
        std::printf("[deepseek_v41] %s%s\n", pipe.describe().c_str(),
                    eff_dspark_k > 0 ? (" | --dspark " + std::to_string(eff_dspark_k)).c_str() : "");
        if (serve_mode) {
            HttpServerConfig hc;
            hc.host = host;
            hc.port = port;
            hc.cors_origin = cors_origin;
            hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hc.model_family = model_type;
            hc.device_name = "pipeline x" + std::to_string(pipe.num_stages());
            hc.max_seq = pipe.max_seq_len();
            hc.default_max_tokens = default_max_tokens;
            hc.compact_threshold = compact_threshold;
            hc.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hc.sse_keep_alive_interval = sse_keep_alive_interval;
            hc.header_timeout_seconds = header_timeout_s;
            hc.keep_alive_idle_seconds = keep_alive_timeout_s;
            hc.request_timeout_seconds = request_timeout_s;
            hc.default_sampling = sp;
            hc.model_card_top_k = model_card_top_k;
            hc.default_thinking = enable_thinking;
            hc.default_reasoning_effort = enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            hc.default_thinking_token_budget = thinking_token_budget;
            hc.default_thinking_budget_message = thinking_budget_message;
            hc.thinking_budget_enforced = true;
            hc.api_key = api_key;
            hc.idle_exit_seconds = idle_exit_seconds;
            hc.version = XE_SERVE_VERSION;
            hc.drafter = eff_dspark_k > 0 ? "dspark" : "none";
            const bool ds_pc_on = prefix_cache_enabled && !pipe.yoco_compact();
            const uint64_t ds_pc_budget = (prefix_cache_mb >= 0) ? ((uint64_t)prefix_cache_mb << 20) : (512ULL << 20);
            DsLineageCache ds_pc(ds_pc_on, ds_pc_budget);
            hc.prefix_cache = ds_pc.enabled();
            hc.prefix_cache_bytes = [&ds_pc] { return ds_pc.cur_bytes(); };
            const int ds_think_open = tok.reasoning_block(model_type).open_id;
            std::printf("[prefix-cache] %s (%s)\n",
                        ds_pc.enabled() ? "enabled" : "disabled",
                        ds_pc.enabled()
                            ? (ds_pc.max_bytes() > 0
                                   ? ("lineage live-slot + checkpoint host budget=" + std::to_string(ds_pc.max_bytes() >> 20) + " MiB").c_str()
                                   : "lineage live-slot only, checkpoint budget=0 MiB")
                            : (pipe.yoco_compact() ? "incompatible with --yoco-prefill-mode compact" : "--no-prefix-cache"));
            return serve_or_repl(hc, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_dsv41_session(pipe, req.prompt_ids, req.max_tokens, eff_dspark_k, prefill_chunk, req.stop_on_eos,
                                  eos_ids, req.sampling, "", io, ds_pc.enabled() ? &ds_pc : nullptr,
                                  req.system_prefix_tokens, ds_think_open);
                pipe.save_hot_profile();
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_dsv41_session(pipe, prompt, max_tokens, eff_dspark_k, prefill_chunk, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        pipe.save_hot_profile();
        finish_cli_io(dec);
        return rc;
    }
    if (nemochonk_type) {
        xe2::NemoChonkPipelineOptions po;
        po.force_spirv = force_spirv;
        po.ep = ep_size;
        po.tp = tp_size;
        if (tp_size > 1 || ep_size > 1) {
            po.pp = 1;
        } else {
            if (pp_auto || implicit_moe_pp) po.pp = 0;
            else po.pp = pp_size;
        }
        po.devices = selected;
        po.host_tier_disabled = moe_host_off;
        if (!moe_host_off && moe_cache.host_gb > 0.0) po.host_budget_bytes = (uint64_t)(moe_cache.host_gb * 1073741824.0);
        po.model.kernel_dir = kernel_dir;
        po.model.max_seq_len = max_seq;
        if (expert_vram_slots > 0) po.model.expert_vram_slots = expert_vram_slots;
        po.model.host_tier_disabled = moe_host_off;
        po.model.moe_hot_profile = moe_cache.hot_profile;
        if (!vram_reserve_arg.empty() || std::getenv("XE_VRAM_RESERVE_MB") != nullptr) {
            po.model.vram_reserve_bytes = xe2::vram_reserve_bytes();
        }
        const xe2::NemoChonkConfig nc_cfg = xe2::NemoChonkConfig::from_file(model_dir + "/params.json");
        const bool nc_no_mtp = xe2::env_flag_on("XE_NO_MTP") || (mtp_k_set && mtp_k == 0);
        const int nc_mtp_k = nc_no_mtp ? 0 : (mtp_k_set ? mtp_k : (nc_cfg.has_mtp ? std::min(nc_cfg.mtp_depth, xe2::kNemoChonkMtpMaxK) : 0));
        po.model.rollback = (nc_mtp_k > 0);
        po.model.mtp_disable = nc_no_mtp;
        po.pair_mode = nc_pair;
        po.model.b8_pages=b8;
        po.pair_width = nc_four ? 4 : 2;
        xe2::NemoChonkPipeline pipe(model_dir, po);
        const int eff_mtp_k = pipe.has_mtp() ? nc_mtp_k : 0;
        std::printf("[nemochonk] %s | mtp_k=%d\n", pipe.describe().c_str(), eff_mtp_k);
        if (serve_mode) {
            HttpServerConfig hc;
            hc.host = host;
            hc.port = port;
            hc.cors_origin = cors_origin;
            hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hc.model_family = model_type;
            hc.device_name = (pipe.tp2() ? "tp2 x" : (pipe.ep2() ? "ep2 x" : "pipeline x")) + std::to_string(pipe.num_stages());
            hc.max_seq = pipe.max_seq_len();
            hc.default_max_tokens = default_max_tokens;
            hc.compact_threshold = compact_threshold;
            hc.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hc.sse_keep_alive_interval = sse_keep_alive_interval;
            hc.header_timeout_seconds = header_timeout_s;
            hc.keep_alive_idle_seconds = keep_alive_timeout_s;
            hc.request_timeout_seconds = request_timeout_s;
            hc.default_sampling = sp;
            hc.model_card_top_k = model_card_top_k;
            hc.default_thinking = enable_thinking;
            hc.default_reasoning_effort = enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            hc.default_thinking_token_budget = thinking_token_budget;
            hc.thinking_budget_enforced = true;
            hc.api_key = api_key;
            hc.idle_exit_seconds = idle_exit_seconds;
            hc.version = XE_SERVE_VERSION;
            hc.drafter = eff_mtp_k > 0 ? "mtp" : "none";
            // Explicit laboratory-only trace; never enabled by default.
            const bool trace_b2 = host == "127.0.0.1" && xe2::env_flag_on("XE_B2_SYNTHETIC_TRACE");
            auto traced = [&](TokenCallback cb, std::vector<int>& ids) -> TokenCallback {
                if (!trace_b2) return cb;
                return [cb=std::move(cb), &ids](int32_t t, const xe2::TokenLogprobInfo* info) {
                    ids.push_back(t); return cb(t, info);
                };
            };
            auto dump_trace = [&](const GenerateRequest& req, const std::vector<int>& ids) {
                if (!trace_b2) return;
                std::string line = "[synthetic] input=";
                for (int t : req.prompt_ids) line += std::to_string(t) + ",";
                line += " output=";
                for (int t : ids) line += std::to_string(t) + ",";
                std::fprintf(stderr, "%s\n", line.c_str());
            };
            if (nc_b2) {
                if (eff_mtp_k != mtp_k) throw std::runtime_error("B2: requested MTP unavailable");
                if(b8){
                    if(pipe.max_seq_len()!=131072)throw std::runtime_error("B8 window mismatch");
                    std::fprintf(stderr,"[B8] 4x65536 pooled, per request max 131072\n");
                }
                if (b7_profile) {
                    if (pipe.max_seq_len()!=max_seq) throw std::runtime_error("B7 effective slot window mismatch");
                    std::fprintf(stderr,"[B7] profile=%s slots=%d window=%d total=%d\n",b7_profile,max_concurrent,max_seq,max_seq*max_concurrent);
                }
                hc.max_concurrent = max_concurrent;
                hc.prefix_cache = b8;
                hc.thinking_budget_enforced = true;
                hc.default_thinking_budget_message = thinking_budget_message;
                xe2::NemoB2Scheduler scheduler(nc_cfg.vocab_size, pipe.max_seq_len(), eos_ids, eff_mtp_k, b3_chunk,
                    [&pipe](const auto& ids, const auto& pos, const auto& in, const auto& depth, auto& out, auto& drafts, auto& accepted) {
                        pipe.b2_step(ids, pos, in, depth, out, drafts, accepted);
                    },max_concurrent,adaptive_limit,b8);
                std::fprintf(stderr,"[b2] chunk=%d depth=%d\n",b3_chunk,eff_mtp_k);
                return serve_or_repl(hc, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    std::vector<int> tokens;
                    auto result = scheduler.submit(req, traced(std::move(cb), tokens));
                    dump_trace(req, tokens);
                    auto s = scheduler.metrics();
                    std::fprintf(stderr,"[lifecycle] cancelled=%llu failures=%llu rejected=%llu\n",(unsigned long long)s.cancelled,(unsigned long long)s.failures,(unsigned long long)s.rejected);
                    if (adaptive_limit) std::fprintf(stderr,"[adaptive] limit=%d on=%llu off=%llu switches=%llu w1=%llu w2=%llu w3=%llu w4=%llu\n",adaptive_limit,
                        (unsigned long long)s.policy_on,(unsigned long long)s.policy_off,(unsigned long long)s.policy_switches,
                        (unsigned long long)s.policy_by_active[1],(unsigned long long)s.policy_by_active[2],
                        (unsigned long long)s.policy_by_active[3],(unsigned long long)s.policy_by_active[4]);
                    if (nc_four) std::fprintf(stderr,"[four] decode_quads=%llu spec_quads=%llu\n",(unsigned long long)s.decode_quads,(unsigned long long)s.spec_quads);
                    std::fprintf(stderr,"[b2] steps=%llu decode_pairs=%llu prefill_pairs=%llu mixed_pairs=%llu spec_pairs=%llu unequal_pairs=%llu drafted=%llu accepted=%llu\n",
                        (unsigned long long)s.dispatches,(unsigned long long)s.decode_pairs,(unsigned long long)s.prefill_pairs,
                        (unsigned long long)s.mixed_pairs,(unsigned long long)s.spec_pairs,(unsigned long long)s.unequal_pairs,
                        (unsigned long long)s.drafted,(unsigned long long)s.accepted);
                    return result;
                });
            }
            if (nc_pair) {
                hc.max_concurrent = 2;
                hc.prefix_cache = false;
                hc.thinking_budget_enforced = false;
                hc.drafter = "none";
                xe2::NemoPairScheduler scheduler(nc_cfg.vocab_size, pipe.max_seq_len(), eos_ids,
                    [&pipe](const auto& tokens, const auto& slots, const auto& positions, auto& next) {
                        pipe.decode_pair(tokens, slots, positions, next);
                    });
                std::fprintf(stderr, "[nemo-pair] experimental greedy TP2; 2 independent slots\n");
                return serve_or_repl(hc, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    auto result = scheduler.submit(req, std::move(cb));
                    auto s = scheduler.metrics();
                    std::fprintf(stderr, "[nemo-pair] steps=%llu decode_pairs=%llu prefill_pairs=%llu mixed_pairs=%llu\n",
                        (unsigned long long)s.dispatches, (unsigned long long)s.decode_pairs,
                        (unsigned long long)s.prefill_pairs, (unsigned long long)s.mixed_pairs);
                    return result;
                });
            }
            const uint64_t nc_pc_budget = (prefix_cache_mb >= 0) ? ((uint64_t)prefix_cache_mb << 20) : (512ULL << 20);
            NcLineageCache nc_pc(prefix_cache_enabled, nc_pc_budget);
            hc.prefix_cache = nc_pc.enabled();
            hc.prefix_cache_bytes = [&nc_pc] { return nc_pc.cur_bytes(); };
            const int nc_think_open = tok.reasoning_block(model_type).open_id;
            std::printf("[prefix-cache] %s (%s)\n",
                        nc_pc.enabled() ? "enabled" : "disabled",
                        nc_pc.enabled()
                            ? (nc_pc.max_bytes() > 0
                                   ? ("lineage live-slot + checkpoint host budget=" + std::to_string(nc_pc.max_bytes() >> 20) + " MiB").c_str()
                                   : "lineage live-slot only, checkpoint budget=0 MiB")
                            : "--no-prefix-cache");
            return serve_or_repl(hc, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                std::vector<int> tokens;
                SessionIO io = make_server_io(req, traced(std::move(cb), tokens), st);
                run_nemochonk_session(pipe, req.prompt_ids, req.max_tokens, eff_mtp_k, prefill_chunk,
                                      req.stop_on_eos, eos_ids, req.sampling, "", io,
                                      nc_pc.enabled() ? &nc_pc : nullptr, req.system_prefix_tokens, nc_think_open);
                dump_trace(req, tokens);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_nemochonk_session(pipe, prompt, max_tokens, eff_mtp_k, prefill_chunk, stop_on_eos, eos_ids, sp,
                                       dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }
    if (muse_glimmer_type) {
        xe2::MuseGlimmerPipelineOptions po;
        po.force_spirv = force_spirv;
        po.tp = tp_size;
        if (tp_size > 1) {
            po.pp = 1;
        } else {
            if (pp_auto) po.pp = 0;
            else if (pp_set) po.pp = pp_size;
            else po.pp = 1;
        }
        po.devices = selected;
        po.model.kernel_dir = kernel_dir;
        po.model.max_seq_len = max_seq;
        po.model.kv_quant = (kv_quant == xe2::Q4KvQuant::Int4) ? xe2::MuseKvQuant::Q4 : xe2::MuseKvQuant::BF16;
        if (want_dflash && !dflash_dir.empty()) {
            po.model.dflash_dir = dflash_dir;
            po.model.dflash_k = dflash_k;
        }
        xe2::MuseGlimmerPipeline pipe(model_dir, po);
        const int eff_dflash_k = pipe.has_dflash() ? std::min(dflash_k, pipe.dflash_max_k()) : 0;
        std::printf("[muse_glimmer] %s | dflash_k=%d\n", pipe.describe().c_str(), eff_dflash_k);
        if (!vision_path.empty()) {
            throw std::runtime_error("Fail-closed: muse_glimmer loads embedded vision weights from --model; separate --vision <path> is not supported");
        }
        std::unique_ptr<xe2::MuseGlimmerVisionEncoder> mg_vision;
        int mg_vision_vram_mib = 0;
        if (no_vision) {
            std::printf("[MuseVision] Disabled (--no-vision)\n");
        } else if (xe2::MuseGlimmerVisionEncoder::has_vision_weights(model_dir)) {
            mg_vision = std::make_unique<xe2::MuseGlimmerVisionEncoder>(pipe.primary_runtime(), kernel_dir, model_dir);
            if (mg_vision->out_hidden_size() != pipe.config().hidden_size) {
                throw std::runtime_error("Fail-closed: Muse Glimmer vision out_hidden_size (" +
                                         std::to_string(mg_vision->out_hidden_size()) +
                                         ") does not match decoder hidden_size (" +
                                         std::to_string(pipe.config().hidden_size) + ")");
            }
            const size_t vis_bytes = mg_vision->weight_vram_bytes();
            mg_vision_vram_mib = (int)std::lround((double)vis_bytes / (1024.0 * 1024.0));
            std::printf("[MuseVision] Enabled: 50L ViT + adapter + proj (%.2f GiB VRAM, image_token_id=%d)\n",
                        (double)vis_bytes / 1073741824.0, mg_vision->image_token_id());
        } else {
            if (want_vision || !cli_image_paths.empty()) {
                throw std::runtime_error("Fail-closed: --vision / --image requested on muse_glimmer but checkpoint has no vision weights");
            }
            std::printf("[MuseVision] No vision weights in checkpoint (text-only)\n");
        }
        if (!cli_image_paths.empty() && !mg_vision) {
            throw std::runtime_error("Fail-closed: --image on muse_glimmer requires the vision encoder (remove --no-vision)");
        }
        if (serve_mode) {
            HttpServerConfig hc;
            hc.host = host;
            hc.port = port;
            hc.cors_origin = cors_origin;
            hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hc.model_family = model_type;
            hc.device_name = (pipe.tp2() ? "tp2 x" : "pipeline x") + std::to_string(pipe.num_stages());
            hc.vram_gib = (double)pipe.allocated_vram_bytes() / (1024.0 * 1024.0 * 1024.0);
            hc.vram_bytes = [&pipe] { return pipe.allocated_vram_bytes(); };
            hc.max_seq = pipe.max_seq_len();
            hc.default_max_tokens = default_max_tokens;
            hc.compact_threshold = compact_threshold;
            hc.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hc.sse_keep_alive_interval = sse_keep_alive_interval;
            hc.header_timeout_seconds = header_timeout_s;
            hc.keep_alive_idle_seconds = keep_alive_timeout_s;
            hc.request_timeout_seconds = request_timeout_s;
            hc.default_sampling = sp;
            hc.model_card_top_k = model_card_top_k;
            hc.default_thinking = enable_thinking;
            hc.default_reasoning_effort = enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            hc.default_effort_explicit = hc.default_thinking && cli_effort_explicit;
            hc.default_effort_medium = hc.default_thinking && cli_effort_medium;
            hc.default_thinking_token_budget = thinking_token_budget;
            hc.default_thinking_budget_message = thinking_budget_message;
            hc.thinking_budget_enforced = true;
            hc.api_key = api_key;
            hc.idle_exit_seconds = idle_exit_seconds;
            hc.version = XE_SERVE_VERSION;
            hc.drafter = eff_dflash_k > 0 ? "dflash2" : "none";
            hc.vision = (mg_vision != nullptr);
            hc.vision_vram_mib = mg_vision_vram_mib;
            if (mg_vision) {
                xe2::MuseGlimmerVisionEncoder* vp = mg_vision.get();
                hc.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image(b, n, gh, gw, nt, e);
                };
            }
            const uint64_t mg_pc_budget = (prefix_cache_mb >= 0) ? ((uint64_t)prefix_cache_mb << 20) : (1024ULL << 20);
            MuseLineageCache mg_pc(prefix_cache_enabled, mg_pc_budget);
            hc.prefix_cache = mg_pc.enabled();
            hc.prefix_cache_bytes = [&mg_pc] { return mg_pc.cur_bytes(); };
            const int mg_think_open = tok.reasoning_block(model_type).open_id;
            std::printf("[prefix-cache] %s (%s)\n",
                        mg_pc.enabled() ? "enabled" : "disabled",
                        mg_pc.enabled()
                            ? (mg_pc.max_bytes() > 0
                                   ? ("lineage live-slot + checkpoint host budget=" + std::to_string(mg_pc.max_bytes() >> 20) + " MiB").c_str()
                                   : "lineage live-slot only, checkpoint budget=0 MiB")
                            : "--no-prefix-cache");
            return serve_or_repl(hc, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                std::vector<xe2::MuseGlimmerImageInput> req_mg_encoded;
                xe2::MuseGlimmerVisionContext req_vctx;
                if (!req.images.empty()) {
                    req_vctx = build_muse_glimmer_vision_context(
                        mg_vision.get(), req.prompt_ids, req.images, req_mg_encoded);
                }
                const bool has_vis = req_vctx.active();
                if (has_vis && mg_pc.enabled()) {
                    mg_pc.invalidate_all();
                }
                run_muse_glimmer_session(pipe, req.prompt_ids, req.max_tokens, eff_dflash_k, prefill_chunk,
                                         req.stop_on_eos, eos_ids, req.sampling, "", io,
                                         (!has_vis && mg_pc.enabled()) ? &mg_pc : nullptr,
                                         req.system_prefix_tokens, mg_think_open,
                                         has_vis ? &req_vctx : nullptr);
                return st;
            });
        }
        std::vector<xe2::MuseGlimmerImageInput> cli_mg_encoded;
        xe2::MuseGlimmerVisionContext cli_vctx;
        if (!cli_image_paths.empty()) {
            if (chat_text.empty()) {
                throw std::runtime_error("Fail-closed: --image on muse_glimmer requires --chat <text>");
            }
            std::vector<ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text, ""});
            ChatMessage umsg;
            umsg.role = "user";
            umsg.content = chat_text;
            cli_mg_encoded.reserve(cli_image_paths.size());
            const size_t hidden = (size_t)mg_vision->out_hidden_size();
            for (const auto& ipath : cli_image_paths) {
                auto enc = mg_vision->encode_image_file(ipath);
                if (enc.num_tokens <= 0 || enc.embeds_bf16.size() != (size_t)enc.num_tokens * hidden) {
                    throw std::runtime_error("Muse Glimmer vision encode produced invalid embedding shape for --image " + ipath);
                }
                umsg.parts.push_back({ChatContentPart::Kind::Image, "", enc.num_tokens});
                cli_mg_encoded.push_back(std::move(enc));
            }
            umsg.parts.push_back({ChatContentPart::Kind::Text, chat_text, 0});
            msgs.push_back(std::move(umsg));
            ChatTemplateOptions copt;
            copt.add_generation_prompt = true;
            copt.enable_thinking = enable_thinking;
            copt.effort = copt.enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            copt.effort_explicit = copt.enable_thinking && cli_effort_explicit;
            copt.is_medium_effort = copt.enable_thinking && cli_effort_medium;
            prompt = tok.encode_chat(model_type, msgs, copt);
            stop_on_eos = true;
            if ((int)prompt.size() >= max_seq) {
                throw std::runtime_error("Prompt length " + std::to_string(prompt.size()) +
                                         " >= max_seq " + std::to_string(max_seq));
            }
            cli_vctx = align_muse_glimmer_vision_spans(mg_vision->image_token_id(), prompt, cli_mg_encoded);
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_muse_glimmer_session(pipe, prompt, max_tokens, eff_dflash_k, prefill_chunk, stop_on_eos, eos_ids, sp,
                                          dump_logits_path, io, nullptr, 0, -1,
                                          cli_vctx.active() ? &cli_vctx : nullptr);
        finish_cli_io(dec);
        return rc;
    }
    if (glm5_type) {
        xe2::Glm5NextPipelineOptions po;
        po.force_spirv = force_spirv;
        po.ep = ep_size;
        if (ep_size > 1) {
            po.pp = 1;
        } else {
            if (pp_auto || implicit_moe_pp) po.pp = 0;
            else po.pp = pp_size;
        }
        po.devices = selected;
        po.host_tier_disabled = moe_host_off;
        if (!moe_host_off && moe_cache.host_gb > 0.0) po.host_budget_bytes = (uint64_t)(moe_cache.host_gb * 1073741824.0);
        po.model.kernel_dir = kernel_dir;
        po.model.max_seq_len = max_seq;
        if (expert_vram_slots > 0) po.model.expert_vram_slots = expert_vram_slots;
        po.model.host_tier_disabled = moe_host_off;
        if (!vram_reserve_arg.empty() || std::getenv("XE_VRAM_RESERVE_MB") != nullptr) {
            po.model.vram_reserve_bytes = xe2::vram_reserve_bytes();
        }
        // One speculation plan for the process, resolved before the weights load: the draft block is present with a
        // --mtp-weights sidecar or when the checkpoint keeps layer 45, and the rollback snapshots are allocated at load.
        // A request with a grammar, a thinking budget or logprobs still decodes serially.
        const xe2::Glm5NextConfig glm5_cfg = xe2::Glm5NextConfig::from_file(model_dir + "/config.json");
        const bool glm5_no_mtp = xe2::env_flag_on("XE_NO_MTP");
        xe2::Glm5SpecCli glm5_cli;
        glm5_cli.solospec = solospec_flag;
        glm5_cli.solospec_k_set = solospec_k_set;
        glm5_cli.solospec_k = solospec_k;
        glm5_cli.mtp_k_set = mtp_k_set || glm5_no_mtp;  // --no-mtp is --mtp-k 0
        glm5_cli.mtp_k = glm5_no_mtp ? 0 : mtp_k;
        glm5_cli.have_block = !mtp_weights_arg.empty() || glm5_cfg.has_mtp();
        const xe2::Glm5SpecPlan glm5_plan = xe2::glm5_resolve_spec_plan(
            glm5_cli, std::getenv("XE_GLM5_SOLOSPEC"), std::getenv("XE_GLM5_SOLOSPEC_K"),
            std::getenv("XE_GLM5_SOLOSPEC_ADAPTIVE_K"));
        po.model.rollback = glm5_plan.needs_rollback();
        po.model.mtp_weights_dir = mtp_weights_arg;
        po.model.mtp_disable = glm5_no_mtp;  // --no-mtp: do not spend VRAM/host RAM on a bundled layer 45
        xe2::Glm5NextPipeline pipe(model_dir, po);
        if (glm5_plan.mtp_k > 0 && !pipe.has_mtp()) {
            throw std::runtime_error("glm5_next: --mtp-k " + std::to_string(glm5_plan.mtp_k) +
                                     " needs the layer-45 draft block, but the pipeline loaded none (pass --mtp-weights <sidecar_dir>)");
        }
        std::printf("[glm5_next] %s | %s\n", pipe.describe().c_str(), glm5_plan.describe().c_str());
        if (serve_mode) {
            HttpServerConfig hc;
            hc.host = host;
            hc.port = port;
            hc.cors_origin = cors_origin;
            hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hc.model_family = model_type;
            hc.device_name = "pipeline x" + std::to_string(pipe.num_stages());
            hc.max_seq = pipe.max_seq_len();
            hc.default_max_tokens = default_max_tokens;
            hc.compact_threshold = compact_threshold;
            hc.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hc.sse_keep_alive_interval = sse_keep_alive_interval;
            hc.header_timeout_seconds = header_timeout_s;
            hc.keep_alive_idle_seconds = keep_alive_timeout_s;
            hc.request_timeout_seconds = request_timeout_s;
            hc.default_sampling = sp;
            hc.model_card_top_k = model_card_top_k;
            hc.default_thinking = enable_thinking;
            hc.default_reasoning_effort = enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            hc.default_thinking_token_budget = thinking_token_budget;
            hc.default_thinking_budget_message = thinking_budget_message;
            hc.thinking_budget_enforced = true;
            hc.api_key = api_key;
            hc.idle_exit_seconds = idle_exit_seconds;
            hc.version = XE_SERVE_VERSION;
            hc.drafter = glm5_plan.mtp_k > 0 ? "mtp" : (glm5_plan.solo_k > 0 ? "solospec" : "none");
            const uint64_t glm5_pc_budget = (prefix_cache_mb >= 0) ? ((uint64_t)prefix_cache_mb << 20) : (512ULL << 20);
            Glm5LineageCache glm5_pc(prefix_cache_enabled, glm5_pc_budget);
            hc.prefix_cache = glm5_pc.enabled();
            hc.prefix_cache_bytes = [&glm5_pc] { return glm5_pc.cur_bytes(); };
            const int glm5_think_open = tok.reasoning_block(model_type).open_id;
            std::printf("[prefix-cache] %s (%s)\n",
                        glm5_pc.enabled() ? "enabled" : "disabled",
                        glm5_pc.enabled()
                            ? (glm5_pc.max_bytes() > 0
                                   ? ("lineage live-slot + checkpoint host budget=" + std::to_string(glm5_pc.max_bytes() >> 20) + " MiB").c_str()
                                   : "lineage live-slot only, checkpoint budget=0 MiB")
                            : "--no-prefix-cache");
            return serve_or_repl(hc, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_glm5_session(pipe, req.prompt_ids, req.max_tokens, prefill_chunk, req.stop_on_eos,
                                 eos_ids, req.sampling, "", glm5_plan, io, glm5_pc.enabled() ? &glm5_pc : nullptr,
                                 req.system_prefix_tokens, glm5_think_open);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_glm5_session(pipe, prompt, max_tokens, prefill_chunk, stop_on_eos, eos_ids, sp,
                                  dump_logits_path, glm5_plan, io);
        finish_cli_io(dec);
        return rc;
    }

    // --pp auto may choose a different rank 0 than --device. Re-resolve auto before TP/PP sizing uses the vision
    // reserve; the single-GPU path re-resolves from the constructed L0 runtime below.
    // Explicit vram/ram and explicit vision requests are unaffected.
    if (tp_size > 1 || pp_size > 1) {
        apply_vision_auto_decision(probe_vision_device_vram(selected.front()));
        recalc_vision_reserve();
    }
    if (kv_layout.asymmetric()) {
        xe2::q4_kv_layout_check_serve(kv_layout, {qwen4_moe_type, tp_size, pp_size, max_concurrent,
                                                  !no_vision && !xe2::vision::discover_vision_weights_path(model_dir, vision_path).empty()});
    }

    auto make_http_cfg_for = [&](const std::string& device_name, uint64_t alloc_bytes,
                                 int engine_max_seq) -> HttpServerConfig {
        HttpServerConfig hc;
        hc.host = host;
        hc.port = port;
        hc.cors_origin = cors_origin;
        hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
        hc.model_family = model_type;
        hc.device_name = device_name;
        hc.vram_gib = (double)alloc_bytes / (1024.0 * 1024.0 * 1024.0);
        hc.max_seq = engine_max_seq;
        hc.default_max_tokens = default_max_tokens;
        hc.compact_threshold = compact_threshold;
        hc.sse_keep_alive_interval = sse_keep_alive_interval;
        hc.header_timeout_seconds = header_timeout_s;
        hc.keep_alive_idle_seconds = keep_alive_timeout_s;
        hc.request_timeout_seconds = request_timeout_s;
        hc.default_sampling = sp;
        hc.model_card_top_k = model_card_top_k;
        hc.default_thinking = (model_type != "gemma4") ? enable_thinking : false;
        hc.default_reasoning_effort = hc.default_thinking ? default_reasoning_effort : ThinkEffort::Off;
        hc.default_effort_explicit = hc.default_thinking && cli_effort_explicit;
        hc.default_effort_medium = hc.default_thinking && cli_effort_medium;
        hc.default_thinking_token_budget = thinking_token_budget;
        hc.default_thinking_budget_message = thinking_budget_message;
        hc.api_key = api_key;
        hc.idle_exit_seconds = idle_exit_seconds;
        hc.version = XE_SERVE_VERSION;
        return hc;
    };

    // Qwen3 hybrid sessions, shared by the single-GPU path and --tp 2 (rank 0 of the group drives its peer).
    auto run_qwen3 = [&](xe2::Qwen3HybridEngine& engine, const auto& http_cfg) -> int {
        const int chunk = engine.max_batch_;
        if (no_graph) engine.use_graph_replay_ = false;
        if (verify_w4a8 || dpas_m1) engine.set_gemm_numerics(verify_w4a8, dpas_m1);
        if (mtp_k > 0 && !engine.cfg_.has_mtp) {
            throw std::runtime_error("Fail-closed: --mtp-k > 0 requires native MTP weights in --model or --mtp-weights <file_or_dir>");
        }
        if (!dflash2_dir.empty()) {
            xe2::Qwen3DFlash2Drafter dflash2(engine, kernel_dir, dflash2_dir, dflash2_lmhead_path, dflash_vocab_map);
            if (set_draft_k && draft_k > dflash2.cfg_.block_size - 1) {
                throw std::runtime_error("--draft-k " + std::to_string(draft_k) + " exceeds this drafter's block_size - 1 = " +
                                         std::to_string(dflash2.cfg_.block_size - 1));
            }
            if (serve_mode) {
                auto hcfg = http_cfg(engine.max_seq_);
                hcfg.prefix_cache = prefix_cache_enabled;
                hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
                hcfg.drafter = "dflash";
                hcfg.thinking_budget_enforced = true; // budgeted requests take the serial session
                SimpleLivePrefixState live_state;
                SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io = make_server_io(req, std::move(cb), st);
                    if (!xe2::structured_spec_allowed(io.structured) || req.sampling.reports_logprobs() || io.thinking_budget)
                        run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                            0, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr, 0);
                    else
                        run_qwen3_dflash2_session(engine, dflash2, req.prompt_ids, chunk, req.max_tokens,
                                              draft_k, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = io.thinking_budget
                ? run_qwen3_hybrid_session(engine, prompt, chunk, max_tokens, 0, stop_on_eos, eos_ids, sp, dump_logits_path, io)
                : run_qwen3_dflash2_session(engine, dflash2, prompt, chunk, max_tokens,
                                            draft_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            auto hcfg = http_cfg(engine.max_seq_);
            hcfg.prefix_cache = prefix_cache_enabled;
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.drafter = (mtp_k > 0) ? "mtp" : "none";
            hcfg.thinking_budget_enforced = true;
            SimpleLivePrefixState live_state;
            SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                         suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr, mtp_k);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_qwen3_hybrid_session(engine, prompt, chunk, max_tokens,
                                          suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io, nullptr, mtp_k);
        finish_cli_io(dec);
        return rc;
    };

    if (tp_size > 1) {
        if (!qwen4_full_type && !qwen3_hybrid_type) {
            std::fprintf(stderr, "Error: --tp > 1 is currently supported on qwen4_moe and qwen3_5 (got %s)\n", model_type.c_str());
            return 1;
        }
        if (qwen3_hybrid_type && (tp_ratio || tp_prefill_int8)) {
            std::fprintf(stderr, "Error: --tp-ratio and --tp-collective-dtype int8 support Qwen4 MoE only (got %s)\n", model_type.c_str());
            return 1;
        }
        if (qwen3_hybrid_type && tp_size != 2) {
            std::fprintf(stderr, "Error: --tp for qwen3_5 supports exactly 2 GPUs (got %d)\n", tp_size);
            return 1;
        }
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "%s supports --kv-dtype bf16 only\n", qwen3_hybrid_type ? "Qwen3Hybrid engine" : "Qwen4 MoE engine");
            return 1;
        }
        std::vector<int> dev_list = selected;
        if ((int)dev_list.size() != tp_size) {
            throw std::runtime_error("--devices count must match --tp " + std::to_string(tp_size));
        }
        if (qwen3_hybrid_type) {
            std::string q3_mtp_path = (mtp_weights_cli && mtp_weights_cli[0] != '\0') ? mtp_weights_cli : "";
            xe2::Qwen3HybridTPGroup group(dev_list, force_spirv, kernel_dir, model_dir, max_seq, prefill_chunk,
                                          q3_kv_quant, q3_mtp_path);
            return run_qwen3(group.leader(), [&](int engine_max_seq) {
                return make_http_cfg_for(group.leader_l0().device_name_ + " x" + std::to_string(tp_size) +
                                             " (TP=" + std::to_string(tp_size) + ")",
                                         group.alloc_device_bytes(), engine_max_seq);
            });
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        const bool kv_unified = (kv_unified_flag == 1) || (kv_unified_flag == -1 && max_concurrent > 1 && loop_depth <= 1);
        const size_t kv_pool_bytes = (kv_pool_mb > 0) ? ((size_t)kv_pool_mb << 20) : 0;
        if (prefill_chunk == 0 && tp_size == 2 && max_seq >= 4096 && loop_depth <= 1) {
            // Auto-upgrade TP=2 to 4096-token prefill chunks when per-GPU VRAM leaves >= 2.5 GiB headroom
            // (enables full-layer BCS/CCS overlap + doubles MoE rows/expert; keeps 2x B50 16 GiB safe at 2048).
            try {
                uint64_t min_vram = UINT64_MAX;
                for (int d : dev_list) {
                    if (d < 0 || d >= (int)topology_devices.size()) { min_vram = 0; break; }
                    const uint64_t vb = stage_fit_vram(topology_devices.at((size_t)d).topo.vram_bytes);
                    min_vram = std::min(min_vram, vb);
                }
                if (min_vram != UINT64_MAX && min_vram >= (20ULL << 30)) {
                    const auto census = xe2::qwen4_pp_census(model_dir);
                    uint64_t layer_sum = 0;
                    for (uint64_t b : census.layer_bytes) layer_sum += b;
                    // Conservative per-rank weight estimate (replicated norms/HC/embeddings + sharded layers/lm_head).
                    uint64_t est_bytes = census.front_extra + census.back_extra / (uint64_t)tp_size +
                                         layer_sum / (uint64_t)tp_size;
                    const uint64_t kv_slot_bytes = qwen4_paged_kv_slot_bytes(model_dir, max_seq, kv_layout, !xe2::env_flag_on("XE_NO_MTP")) / (uint64_t)tp_size;
                    const uint64_t kv_all_slots = kv_slot_bytes * (uint64_t)std::max(1, max_concurrent);
                    est_bytes += !kv_unified ? kv_all_slots
                               : (kv_pool_bytes > 0) ? kv_pool_bytes
                               : std::min(kv_all_slots, std::max<uint64_t>(kv_slot_bytes, 4ULL << 30));
                    if (max_concurrent > 1) est_bytes += (uint64_t)(max_concurrent - 1) * (76ULL << 20);
                    est_bytes += vision_reserve_bytes;
                    if (!dflash_dir.empty()) est_bytes += 1536ULL << 20;
                    if (min_vram >= (28ULL << 30) && max_seq >= 8192 &&
                        min_vram > est_bytes + xe2::vram_reserve_bytes() + (5120ULL << 20)) {
                        chunk = 8192;
                    } else if (min_vram > est_bytes + xe2::vram_reserve_bytes() + (2560ULL << 20)) {
                        chunk = 4096;
                    }
                }
            } catch (...) {}
        }
        int req_decode_batch = std::max(8, max_concurrent);
        if (mtp_k > 0 && max_concurrent > 1) {
            req_decode_batch = std::max(req_decode_batch, std::min(xe2::kQ4ExactVerifyRows, max_concurrent * (mtp_k + 1)));
        }
        if (q4_ext_k > 7) {
            req_decode_batch = std::max(req_decode_batch, std::min(16, q4_ext_k + 1));
        }
        if (q4_solospec_k > 7) {
            req_decode_batch = std::max(req_decode_batch, std::min(16, q4_solospec_k + 1));
        }
        req_decode_batch = std::max(req_decode_batch, df_block);
        if (!dflash_dir.empty() && max_concurrent > 1) {
            req_decode_batch = std::max(req_decode_batch,
                                        std::min(xe2::kMaxMultiSlotVerifyM, max_concurrent * (std::min(dflash_k, 7) + 1)));
        }
        req_decode_batch = std::clamp(req_decode_batch, 8, std::min(32, chunk));
        xe2::Qwen4TPGroup tp_engine(dev_list, force_spirv, kernel_dir, model_dir, ngram_table_path, max_seq, chunk, kv_quant,
                                    kv_unified, kv_pool_bytes, req_decode_batch);
        tp_engine.set_tp_prefill_int8(tp_prefill_int8);
        if (tp_prefill_int8) {
            std::fprintf(stderr, "[Qwen4-TP2] prefill collectives (AR + SP RS/AG): INT8 per-128-block + FP32 scale for M > %d rows "
                                 "(approximate); decode / verify stay exact BF16\n", xe2::kQ4TpInt8MaxExactRows);
        }
        return serve_qwen4_group(tp_engine, chunk, "TP", tp_size);
    }

    if (pp_size > 1) {
        if (!qwen4_moe_type) {
            std::fprintf(stderr, "Error: --pp > 1 is currently supported on Qwen4 MoE model types (got %s)\n", model_type.c_str());
            return 1;
        }
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen4 MoE engine supports --kv-dtype bf16 only\n");
            return 1;
        }
        if (!dflash_dir.empty()) throw std::runtime_error("--pp > 1 cannot combine with --dflash: speculative verify needs one engine");
        if (mtp_k > 0) throw std::runtime_error("--pp > 1 cannot combine with --mtp-k > 0: the MTP head needs the embedding and the last hidden state on one GPU");
        if (q4_solospec_k > 0) throw std::runtime_error("--pp > 1 cannot combine with --solospec: speculative verify needs one engine");
        std::vector<int> dev_list = selected;
        if ((int)dev_list.size() != pp_size) throw std::runtime_error("--devices count must match --pp " + std::to_string(pp_size));
        const std::vector<int> pp_split = pp_split_arg.empty() ? std::vector<int>{} : parse_csv_ints_named(pp_split_arg, "--pp-split");
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        const bool kv_unified = (kv_unified_flag == 1) || (kv_unified_flag == -1 && max_concurrent > 1 && !moe_cache.enabled);
        const size_t kv_pool_bytes = (kv_pool_mb > 0) ? ((size_t)kv_pool_mb << 20) : 0;
        const int req_decode_batch = std::clamp(std::max(8, max_concurrent), 8, std::min(32, chunk));
        xe2::Qwen4PPGroup pp_engine(dev_list, force_spirv, kernel_dir, model_dir, ngram_table_path, max_seq, chunk, kv_quant,
                                    pp_split, moe_cache, kv_unified, kv_pool_bytes, req_decode_batch);
        return serve_qwen4_group(pp_engine, chunk, "PP", pp_size);
    }

    auto device_http_cfg = [&](xe2::L0Runtime& l0, int engine_max_seq) -> HttpServerConfig {
        HttpServerConfig cfg = make_http_cfg_for(l0.device_name_, l0.alloc_device_bytes_, engine_max_seq);
        cfg.vram_bytes = [&l0] { return l0.alloc_device_bytes_.load(std::memory_order_relaxed); };
        cfg.kv_pool_vram_bytes = [&l0] { return l0.vmem_physical_bytes(); };
        return cfg;
    };

    auto serve_dense_batch = [&](xe2::L0Runtime& l0_rt, auto& engine, int chunk) {
        auto hcfg = device_http_cfg(l0_rt, engine.max_seq_);
        hcfg.max_concurrent = max_concurrent;
        hcfg.thinking_budget_enforced = true;
        hcfg.prefix_cache = prefix_cache_enabled && model_type != "inkling2_loop";
        xe2::DenseBatchScheduler scheduler(engine, chunk, eos_ids, decode_steps_per_prefill, hcfg.prefix_cache, log_requests);
        hcfg.queue_wait = scheduler.queue_wait_stats();
        return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
            return scheduler.submit(req, std::move(cb));
        });
    };

    if (model_type == "inkling2_loop") {
        xe2::L0Runtime l0(device_idx);
        l0.force_spirv_ = force_spirv;
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Inkling-2-Mini supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        xe2::Inkling2Engine engine(l0, kernel_dir, model_dir, max_seq, max_concurrent);
        // Prompt chunks of 2048 rows (clamped to engine.max_m_): the prefill MoE reads each expert once per 32-route tile.
        int chunk = (prefill_chunk > 0) ? prefill_chunk : std::min(2048, engine.max_m_);
        if (no_graph) engine.use_graph_replay_ = false;

        if (dspark_k > 0) {
            xe2::Inkling2DSparkDrafter dspark(engine, kernel_dir, model_dir);
            if (serve_mode) {
                auto hcfg = device_http_cfg(l0, engine.max_seq_);
                hcfg.thinking_budget_enforced = true; // budgeted requests take the serial session
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io = make_server_io(req, std::move(cb), st);
                    if (io.structured || req.sampling.reports_logprobs() || io.thinking_budget)
                        run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                            0, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    else
                        run_inkling2_dspark_session(engine, dspark, req.prompt_ids, chunk, req.max_tokens,
                                                dspark_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = io.thinking_budget
                ? run_inkling2_session(engine, prompt, chunk, max_tokens, 0, stop_on_eos, eos_ids, sp, dump_logits_path, io)
                : run_inkling2_dspark_session(engine, dspark, prompt, chunk, max_tokens,
                                              dspark_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            if (max_concurrent > 1) {
                if (chunk > engine.max_m_) {
                    throw std::runtime_error("Fail-closed: Inkling-2 dense batching --prefill-chunk must be <= " +
                                             std::to_string(engine.max_m_) + " (got " + std::to_string(chunk) + ")");
                }
                return serve_dense_batch(l0, engine, chunk);
            }
            auto hcfg = device_http_cfg(l0, engine.max_seq_);
            hcfg.thinking_budget_enforced = true;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                     suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_inkling2_session(engine, prompt, chunk, max_tokens,
                                      suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    auto run_q4_device = [&](ModelResidency* residency) -> int {
        auto* release = residency ? residency->track_release() : nullptr;
        xe2::L0Runtime l0(device_idx);
        l0.teardown_confirmed_ = release;
        l0.force_spirv_ = force_spirv;
        apply_vision_auto_decision(l0.total_vram_bytes_);
        recalc_vision_reserve();
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen4 MoE engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        if (moe_cache.enabled && prefill_chunk == 0) {
            // Prefill scratch grows with the chunk; the cache wants the VRAM for expert slots instead.
            // Unset or 0 means no cap (as in L0Runtime), so only a real cap of at most 10 GiB shrinks the chunk.
            const double cap_gib = xe2::env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error);
            chunk = (cap_gib > 0.0 && cap_gib <= 10.0) ? 512 : 1024;
        }
        if (moe_cache.enabled) {
            // VRAM the slots must leave free for allocations made after the engine: Vision and the DFlash drafter.
            // vram keeps the historical 1 GiB for the resident weights; ram needs only one encode's transient.
            if (!vision_weights_path.empty()) moe_cache.reserve_bytes += vision_reserve_bytes;
            if (!dflash_dir.empty()) {
                moe_cache.reserve_bytes += xe2::estimate_dflash_vram_reserve_bytes(
                    dflash_dir, std::max(1, max_concurrent),
                    std::getenv("XE_DFLASH_W4"), std::getenv("XE_DFLASH_HOST_SEL"));
            }
        }
        if (!kv_quant_explicit && kv_layout == xe2::Q4KvLayout::symmetric(xe2::Q4KvQuant::Bf16) && moe_cache.enabled && max_seq >= 32768 &&
            (model_type == "qwen4_moe" || model_type == "qwen4_moe_text")) {
            kv_layout = xe2::Q4KvLayout::symmetric(xe2::Q4KvQuant::Int8);
            std::fprintf(stderr, "[Qwen4] Auto-enabling --kv-quant int8 for low-VRAM MoE offload (pass --kv-quant bf16 to override)\n");
        }
        // Demand-paged KV maps VRAM only as a slot's context grows. Older drivers without virtual memory fall back to
        // static KV inside Qwen4Engine. The loop adapter keeps static KV.
        const bool kv_unified = (kv_unified_flag == 1) || (kv_unified_flag == -1 && loop_depth <= 1);
        const size_t kv_pool_bytes = (kv_pool_mb > 0) ? ((size_t)kv_pool_mb << 20) : 0;
        const uint64_t kv_slot_bytes = qwen4_paged_kv_slot_bytes(model_dir, max_seq, kv_layout, !xe2::env_flag_on("XE_NO_MTP"));
        const uint64_t kv_all_slots = kv_slot_bytes * (uint64_t)std::max(1, max_concurrent);
        if (kv_unified && moe_cache.enabled) {
            // The expert cache must leave the KV pages free. Reserve what every slot maps at max_seq, but past one full
            // slot cap it at 2 GiB: with more slots the pool is shared and the scheduler evicts idle slots.
            const uint64_t kv_reserve = (kv_pool_bytes > 0) ? kv_pool_bytes
                                      : std::min(kv_all_slots, std::max<uint64_t>(kv_slot_bytes, 2ULL << 30));
            moe_cache.reserve_bytes += kv_reserve + (64ULL << 20);
            std::fprintf(stderr, "[Qwen4] Unified paged KV reserve for the MoE cache: %.1f MiB (%d slot(s) x %.1f MiB at max_seq %d, kv=%s)\n",
                         (double)kv_reserve / 1048576.0, std::max(1, max_concurrent), (double)kv_slot_bytes / 1048576.0,
                         max_seq, xe2::q4_kv_layout_name(kv_layout).c_str());
        }
        int req_decode_batch = std::max(8, max_concurrent);
        if (q4_ext_k > 7) {
            req_decode_batch = std::max(req_decode_batch, std::min(16, q4_ext_k + 1));
        }
        if (q4_solospec_k > 7) {
            req_decode_batch = std::max(req_decode_batch, std::min(16, q4_solospec_k + 1));
        }
        // One DFlash-2 drafter block must fit one verify batch (a block_size 16 drafter loads with the default
        // --dflash-k), and the C = 1 locality ceiling may draft up to that block.
        req_decode_batch = std::max(req_decode_batch, df_block);
        xe2::LocalityKPlan locality_k;
        if (!dflash_dir.empty()) {
            xe2::LocalityKInputs li;
            li.mode = xe2::locality_k_mode();
            li.expert_union = xe2::adaptive_k_u_enabled();
            const char* ak = std::getenv("XE_DFLASH_ADAPTIVE_K");
            li.adaptive_k = !(ak != nullptr && std::string(ak) == "0");
            li.max_concurrent = max_concurrent;
            li.moe_cache = moe_cache.enabled;
            li.gpus = 1;
            li.block_size = df_block;
            li.dflash_k = dflash_k;
            li.dflash_k_set = set_dflash_k;
            locality_k = xe2::plan_locality_k(li);
            if (locality_k.on()) {
                std::printf("[dflash2-q4] locality-K: C = 1 draft ceiling %d, lifts to %d while XE_ADAPTIVE_K_U "
                            "locality (rho < %.2f) and acceptance hold\n", locality_k.base, locality_k.full,
                            xe2::Qwen4LocalityKCeiling::kRhoOn);
            }
        }
        const int dflash_k_full = locality_k.on() ? locality_k.full : 0;
        if (!moe_cache.enabled && l0.total_vram_bytes_ >= (20ULL << 30)) {
            if (mtp_k > 0 && max_concurrent > 1) {
                req_decode_batch = std::max(req_decode_batch, std::min(xe2::kQ4ExactVerifyRows, max_concurrent * (mtp_k + 1)));
            }
            if (!dflash_dir.empty() && max_concurrent > 1 && max_concurrent <= xe2::kSwarmMaxSlots) {
                req_decode_batch = std::max(req_decode_batch, std::min(xe2::kMaxMultiSlotVerifyM, max_concurrent * (std::min(dflash_k, 7) + 1)));
            }
        }
        if (prefill_chunk == 0 && !moe_cache.enabled && max_seq >= 4096 && l0.total_vram_bytes_ >= (20ULL << 30)) {
            // Auto-upgrade to 4096-token prefill chunks when resident weights + KV + post-engine reserves
            // leave >= 3.5 GiB headroom (M=2048 -> M=4096 scratch delta is ~0.81 GiB).
            try {
                const auto census = xe2::qwen4_pp_census(model_dir);
                uint64_t est_bytes = census.front_extra + census.back_extra;
                for (uint64_t b : census.layer_bytes) est_bytes += b;
                // Unified KV with several slots shares one oversubscribed pool: count 4 GiB, or one full slot if larger.
                est_bytes += !kv_unified ? kv_all_slots
                           : (kv_pool_bytes > 0) ? kv_pool_bytes
                           : std::min(kv_all_slots, std::max<uint64_t>(kv_slot_bytes, 4ULL << 30));
                if (max_concurrent > 1) est_bytes += (uint64_t)(max_concurrent - 1) * (76ULL << 20);
                if (req_decode_batch > 8) est_bytes += 96ULL << 20;
                est_bytes += vision_reserve_bytes;
                if (!dflash_dir.empty()) est_bytes += 1536ULL << 20;
                if (l0.total_vram_bytes_ > est_bytes + xe2::vram_reserve_bytes() + (2560ULL << 20)) {
                    chunk = 4096;
                    // On 28+ GiB single-GPU EXL3 (e.g. B70 32 GiB), M=8192 adds ~1.0 GiB scratch and doubles
                    // MoE rows/expert on >=8K prompts while preserving 1M single-card fit and multi-slot KV pools.
                    if (xe2::Exl3Config::is_exl3_dir(model_dir) && max_concurrent <= 1 && loop_depth <= 1 &&
                        max_seq >= 8192 && max_seq <= 278528 && l0.total_vram_bytes_ >= (28ULL << 30) &&
                        l0.total_vram_bytes_ > est_bytes + xe2::vram_reserve_bytes() + (4608ULL << 20)) {
                        chunk = 8192;
                    }
                }
            } catch (...) {}
        }
        req_decode_batch = std::clamp(req_decode_batch, 8, std::min(32, chunk));
        xe2::Qwen4Engine engine(l0, kernel_dir, model_dir, ngram_table_path, max_seq, chunk, 0, 1, nullptr, moe_cache, kv_layout,
                                0, -1, kv_unified, kv_pool_bytes, req_decode_batch);
        if (no_graph) engine.use_graph_replay_ = false;
        if (prefill_layer_slice > 0) {
            xe2::q4_check_prefill_layer_slice_supported(prefill_layer_slice, tp_size, pp_size, pp_auto, want_loop,
                                                        qwen4_full_type, engine.cfg_.num_layers);
            std::printf("[prefill-layer-slice] enabled: %d layers/slice across %d layers (lazy stash arena)\n",
                        prefill_layer_slice, engine.cfg_.num_layers);
        }
        if (!loop_dir.empty() && loop_depth > 1) engine.attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
        std::unique_ptr<xe2::Qwen4DFlash2Drafter> dflash;
        uint64_t drafter_vram_bytes = 0;
        if (!dflash_dir.empty()) {
            const uint64_t df_before = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
            dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(engine, kernel_dir, dflash_dir, model_dir,
                                                                dflash_vocab_map, nullptr, q4_chain_default(engine.max_decode_batch_));
            const uint64_t df_after = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
            drafter_vram_bytes = (df_after >= df_before) ? (df_after - df_before) : 0ULL;
        }
        std::unique_ptr<xe2::Qwen4VisionEncoder> vision_enc;
        int vision_vram_mib = 0;
        uint64_t vision_vram_bytes = 0;
        if (no_vision) {
            std::printf("[vision] disabled (--no-vision; saves ~1.0 GiB VRAM for KV cache)\n");
        } else {
            std::string resolved_vis = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
            if (!resolved_vis.empty() && vision_residency != xe2::VisionWeightResidency::Auto) {
                uint64_t vram_before = l0.alloc_device_bytes_;
                vision_enc = std::make_unique<xe2::Qwen4VisionEncoder>(l0, kernel_dir, resolved_vis, model_dir,
                                                                    vision_residency, vision_image_cache_bytes);
                if (vision_enc->cfg_.out_hidden_size != engine.cfg_.hidden_size) {
                    throw std::runtime_error("Fail-closed: vision out_hidden_size (" + std::to_string(vision_enc->cfg_.out_hidden_size) +
                                             ") does not match decoder hidden_size (" + std::to_string(engine.cfg_.hidden_size) + ")");
                }
                const uint64_t vram_after = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
                vision_vram_bytes = (vram_after >= vram_before) ? (vram_after - vram_before) : 0ULL;
                double wt_mib = (double)vision_vram_bytes / (1024.0 * 1024.0);
                vision_vram_mib = (int)std::lround(wt_mib);
                print_vision_enabled(*vision_enc, wt_mib, vision_reserve_bytes);
            }
        }
        auto lazy_vision = make_lazy_vision_factory(l0, vision_enc, engine.cfg_.hidden_size);
        if (lazy_vision) {
            std::printf("[vision] auto-discovered weights: lazy host-RAM residency; encoder loads on the first image\n");
        }
        auto emit_single_mem_summary = [&](uint64_t pc_bytes, uint64_t pc_nvme_bytes, uint64_t extra_df_bytes) {
            xe2::MemSummary ms;
            ms.devices.push_back(engine.vram_breakdown(device_idx, vision_vram_bytes, drafter_vram_bytes + extra_df_bytes));
            ms.ram.available_bytes = xe2::read_host_mem_available_bytes();
            ms.ram.ple_table_bytes = engine.ngram_table_.table_bytes();
            ms.ram.ple_mode = engine.ngram_table_.residency_mode_label();
            if (ms.ram.ple_mode == "nvme") {
                ms.ram.ple_nvme_cache_bytes = (uint64_t)engine.ngram_table_.cache_bytes();
            }
            ms.ram.moe_host_bytes = engine.moe_pinned_bytes_;
            ms.ram.vision_ram_bytes = vision_enc ? vision_enc->host_weight_bytes() : 0ULL;
            ms.ram.prefix_cache_bytes = pc_bytes;
            ms.ram.prefix_nvme_quota_bytes = pc_nvme_bytes;
            xe2::print_mem_summary_stderr(ms);
        };
        if (eval_seq_in.empty() && eval_prefill_in.empty()) {
            const int wm = dflash ? (q4_ext_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : (q4_solospec_k > 0 ? (q4_solospec_k + 1) : 1));
            engine.warmup_graphs(wm, /*include_topk=*/serve_mode || (sp.temperature > 0.0f));
        }
        if (!eval_seq_in.empty()) return run_qwen4_eval_seq_logits(engine, eval_seq_in, eval_seq_out, eval_prefill_split, chunk);
        if (!eval_prefill_in.empty()) return run_qwen4_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, engine.max_batch_);
        if (serve_mode) {
            auto hcfg = device_http_cfg(l0, engine.max_seq_);
            hcfg.max_concurrent = max_concurrent;
            hcfg.thinking_budget_enforced = true;
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            xe2::Q4PrefixCache prefix_cache(prefix_cache_enabled, prefix_cache_mb);
            if (prefix_cache_system_map > 0) prefix_cache.set_system_map_limit(prefix_cache_system_map);
            if (!xe2::env_flag_on("XE_NO_VRAM_RADIX_CACHE") && prefix_cache.max_bytes() && l0.vmem_cache_available()) {
                prefix_cache.vram = {std::make_shared<xe2::Q4VramRadixCache>(l0), nvme_identity(engine, "single")};
            }
            // A cancelled session can return before its final flush. The cache dies before the engine.
            struct SnapshotGuard {
                xe2::Qwen4Engine& engine;
                ~SnapshotGuard() { engine.flush_async_prefix_entry(); }
            } snapshot_guard{engine};
            std::shared_ptr<xe2::NvmePrefixStore> nvme_store;
            if (nvme_prefix_cli.enabled && prefix_cache.enabled() && prefix_cache.max_bytes() > 0) {
                xe2::NvmePrefixConfig ncfg;
                ncfg.dir = nvme_prefix_cli.dir;
                ncfg.max_bytes = nvme_prefix_cli.max_bytes();
                ncfg.kv_layout = kv_layout;
                ncfg.model_identity_hash = nvme_identity(engine, "single");
                nvme_store = std::make_shared<xe2::NvmePrefixStore>(std::move(ncfg));
                prefix_cache.attach_tier3(nvme_store);
            }
            hcfg.prefix_cache = prefix_cache.enabled();
            hcfg.prefix_cache_bytes = [&prefix_cache] { return prefix_cache.cur_bytes(); };
            hcfg.prefix_cache_refusals = [&prefix_cache] { return prefix_cache.capture_refusal_stats(); };
            hcfg.vision = (vision_enc != nullptr || lazy_vision);
            hcfg.vision_vram_mib = vision_vram_mib;
            hcfg.loop_depth = engine.has_loop_adapter() ? engine.loop_depth() : 1;
            if (engine.has_loop_adapter()) {
                hcfg.loop_sha256 = engine.loop_sha256();
                hcfg.loop_zero_gates = engine.loop_zero_gates();
            }
            hcfg.drafter = dflash ? "dflash" : (mtp_k > 0 ? "mtp" : (q4_solospec_k > 0 ? "solospec" : "none"));
            // A prompt the unified KV pool cannot hold is refused as HTTP 400 before any header is sent.
            hcfg.kv_pool_capacity_tokens = [&engine] { return engine.kv_unified() ? engine.kv_pool_capacity_tokens() : 0; };
            hcfg.kv_pool_free_tokens = [&engine] { return engine.kv_unified() ? engine.kv_pool_free_tokens() : -1; };
            hcfg.kv_pool_explain = [&engine](int tokens) {
                return xe2::kv_admit_message(engine.kv_pool_alone(tokens), tokens, engine.kv_pool_capacity_tokens(),
                                             engine.kv_pool_chunk_bytes());
            };
            if (vision_enc) {
                xe2::Qwen4VisionEncoder* vp = vision_enc.get();
                hcfg.vision_image_cache_stats = [vp] { return vp->image_cache_stats(); };
                hcfg.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image_tokens(b, n, gh, gw, nt, e);
                };
            } else if (lazy_vision) {
                hcfg.vision_probe = host_lazy_vision_probe; // host-only: never constructs the encoder or touches L0
            }
            std::string t3_note;
            if (nvme_store) {
                t3_note = " + nvme tier3=" + nvme_store->config().dir + " (quota=" +
                          std::to_string(nvme_prefix_cli.max_gb) + " GiB, io=" +
                          xe2::nvme_io_mode_name(nvme_store->io_mode()) + ")";
            }
            if (prefix_cache_system_map > 0)
                t3_note += " + system_map=" + std::to_string(prefix_cache_system_map) + " pinned";
            std::printf("[prefix-cache] %s (live-slot reuse%s%s)\n",
                        prefix_cache.enabled() ? "enabled" : "disabled",
                        (prefix_cache.enabled() && prefix_cache.max_bytes() > 0)
                            ? (" + host LRU budget=" + std::to_string(prefix_cache.max_bytes() >> 20) + " MiB").c_str()
                            : (prefix_cache.enabled() ? " only, host LRU=0 MiB" : ""),
                        t3_note.c_str());
            if (max_concurrent > 1) {
                std::vector<std::unique_ptr<xe2::Qwen4DFlash2Drafter>> extra_dflash;
                std::array<xe2::Qwen4DFlash2Drafter*, xe2::kSwarmMaxSlots> drafter_ptrs{};
                uint64_t extra_df_bytes = 0;
                if (dflash) {
                    const uint64_t ex_before = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
                    drafter_ptrs[0] = dflash.get();
                    const int n_df = std::min(max_concurrent, xe2::kSwarmMaxSlots);
                    for (int s = 1; s < n_df; ++s) {
                        extra_dflash.push_back(std::make_unique<xe2::Qwen4DFlash2Drafter>(
                            engine, kernel_dir, dflash_dir, model_dir, dflash_vocab_map, dflash.get()));
                        drafter_ptrs[(size_t)s] = extra_dflash.back().get();
                    }
                    const uint64_t ex_after = l0.alloc_device_bytes_.load(std::memory_order_relaxed);
                    extra_df_bytes = (ex_after >= ex_before) ? (ex_after - ex_before) : 0ULL;
                }
                Qwen4BatchScheduler<xe2::Qwen4Engine> sched(engine, max_concurrent, chunk, mtp_k, eos_ids,
                                                          &prefix_cache, vision_enc.get(), decode_steps_per_prefill,
                                                          drafter_ptrs, std::min(dflash_k, 7), prefill_layer_slice,
                                                          residency ? residency->queue : nullptr, lazy_vision);
                hcfg.vram_gib = (double)l0.alloc_device_bytes_ / 1073741824.0;
                hcfg.kv_pool_exhausted = [&sched] { return sched.kv_pool_exhausted(); };
                hcfg.queue_wait = sched.queue_wait_stats();
                sched.set_request_log(log_requests);
                emit_single_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                        nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL, extra_df_bytes);
                GenerateFn submit = [&sched](const GenerateRequest& req, TokenCallback cb) {
                    return sched.submit(req, std::move(cb));
                };
                return serve_or_repl(hcfg, tok, std::move(submit), residency);
            }
            emit_single_mem_summary(prefix_cache.enabled() ? (uint64_t)prefix_cache.max_bytes() : 0ULL,
                                    nvme_store ? nvme_prefix_cli.max_bytes() : 0ULL, 0ULL);
            xe2::Q4LiveSlotState live_state;
            std::mutex pd_gpu_mu;
            const uint32_t pd_hash32 = static_cast<uint32_t>(nvme_identity(engine, "single"));
            std::unique_ptr<xe2::pd::PdPrefillWorkerServer> pd_server;
            std::unique_ptr<xe2::pd::PdPrefillClient> pd_client;
            if (pd_role != xe2::pd::PdRole::None) {
                xe2::pd::PdDisaggConfig pd_cfg;
                pd_cfg.role = pd_role;
                pd_cfg.min_tokens = static_cast<uint32_t>(pd_min_tokens);
                pd_cfg.max_request_tokens = static_cast<uint32_t>(engine.max_seq_);
                pd_cfg.vocab_size = engine.cfg_.vocab_size;
                pd_cfg.kv_layout = xe2::q4_kv_layout_name(engine.kv_layout_);
                if (!pd_key_env.empty()) {
                    if (const char* kv = std::getenv(pd_key_env.c_str()); kv && kv[0] != '\0') pd_cfg.shared_key = kv;
                }
                if (pd_key_env_set && pd_cfg.shared_key.empty()) {
                    throw std::runtime_error("Fail-closed: --pd-key-env '" + pd_key_env + "' is unset or empty");
                }
                const auto pd_exp = xe2::pd::q4_make_pd_expected_model(engine, pd_hash32);
                if (pd_role == xe2::pd::PdRole::Prefill) {
                    if (!pd_bind_arg.empty()) {
                        if (!xe2::pd::parse_pd_bind_host_port(pd_bind_arg, pd_cfg.bind_host, pd_cfg.bind_port)) {
                            throw std::runtime_error("--pd-bind must be <host:port> (got '" + pd_bind_arg + "')");
                        }
                    } else {
                        pd_cfg.bind_host = host;
                        if (port <= 0 || port >= 65535) {
                            throw std::runtime_error("--pd-role prefill requires --pd-bind <host:port> when --port is at 65535");
                        }
                        pd_cfg.bind_port = static_cast<uint16_t>(port + 1);
                    }
                    if (pd_cfg.shared_key.empty() && !xe2::pd::is_pd_loopback_host(pd_cfg.bind_host)) {
                        throw std::runtime_error("Fail-closed: non-loopback --pd-bind (" + pd_cfg.bind_host +
                                                 ") requires a non-empty shared key in $" + pd_key_env);
                    }
                    pd_server = std::make_unique<xe2::pd::PdPrefillWorkerServer>(
                        pd_cfg, pd_exp,
                        [&](const xe2::pd::PdPrefillRequest& preq, xe2::pd::PdFrameWriter& writer, std::string& err) -> bool {
                            if (preq.prompt_ids.empty() || (int)preq.prompt_ids.size() > engine.max_seq_) {
                                err = "PD prompt length out of range";
                                return false;
                            }
                            xe2::PdSnapshot pd_snap;
                            {
                                std::lock_guard<std::mutex> glk(pd_gpu_mu);
                                live_state.invalidate();
                                engine.reset_state();
                                engine.clear_vision_context();
                                std::vector<int> pos_buf((size_t)std::max(chunk, 1));
                                int p = 0;
                                int first_tok = 0;
                                const int n_p = static_cast<int>(preq.prompt_ids.size());
                                while (p < n_p) {
                                    if (writer.cancelled()) { err = "PD cancelled"; return false; }
                                    const int c = std::min(chunk, n_p - p);
                                    for (int k = 0; k < c; ++k) pos_buf[(size_t)k] = p + k;
                                    const bool last = (p + c == n_p);
                                    engine.forward_batch(preq.prompt_ids.data() + p, pos_buf.data(), c,
                                                         last ? &first_tok : nullptr, last, nullptr, false, false);
                                    p += c;
                                }
                                const auto rs = engine.capture_rank_snapshot(n_p, /*include_mtp=*/false);
                                pd_snap = xe2::pd::q4_rank_snapshot_to_pd(engine, pd_hash32, rs, static_cast<uint32_t>(first_tok));
                            }
                            return writer.send_snapshot(pd_snap, preq.request_id, preq.slot_epoch);
                        });
                    std::string pd_err;
                    if (!pd_server->start(pd_err)) {
                        throw std::runtime_error("Failed to start P4DX prefill worker server: " + pd_err);
                    }
                    std::printf("[pd-disagg] prefill worker listening on %s:%u (hash=%08x, kv=%s)\n",
                                pd_cfg.bind_host.c_str(), pd_server->bound_port(), pd_hash32, pd_cfg.kv_layout.c_str());
                } else {
                    std::string peer_host;
                    uint16_t peer_port = 0;
                    if (!xe2::pd::parse_pd_bind_host_port(pd_peer_arg, peer_host, peer_port) || peer_port == 0) {
                        throw std::runtime_error("--pd-prefill-peer must be <host:port> (got '" + pd_peer_arg + "')");
                    }
                    if (pd_cfg.shared_key.empty() && !xe2::pd::is_pd_loopback_host(peer_host)) {
                        throw std::runtime_error("Fail-closed: non-loopback --pd-prefill-peer (" + peer_host +
                                                 ") requires a non-empty shared key in $" + pd_key_env);
                    }
                    pd_cfg.prefill_peer = pd_peer_arg;
                    pd_client = std::make_unique<xe2::pd::PdPrefillClient>(pd_cfg, pd_exp);
                    std::printf("[pd-disagg] decode worker delegating prompts >= %d tokens to %s (hash=%08x, kv=%s)\n",
                                pd_min_tokens, pd_cfg.prefill_peer.c_str(), pd_hash32, pd_cfg.kv_layout.c_str());
                }
            }
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                std::unique_lock<std::mutex> glk(pd_gpu_mu, std::defer_lock);
                if (pd_server) glk.lock();
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                xe2::Qwen4VisionEncoder* venc = vision_encoder_for(vision_enc, lazy_vision, req.images);
                Qwen4PromptVision vision(venc, req.prompt_ids, req.images);
                run_qwen4_any(engine, dflash.get(), dflash_k, suffix_k, req.prompt_ids, chunk, req.max_tokens,
                              mtp_k, req.stop_on_eos, eos_ids, req.sampling, "", io, &prefix_cache, &live_state,
                              &vision, req.system_prefix_tokens, prefill_layer_slice, dflash_k_full,
                              q4_solospec_k, pd_client.get(), pd_hash32);
                return st;
            });
        }
        emit_single_mem_summary(0ULL, 0ULL, 0ULL);
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        xe2::Qwen4VisionEncoder* venc = vision_encoder_for(vision_enc, lazy_vision, cli_images);
        Qwen4PromptVision vision(venc, prompt, cli_images);
        int rc = run_qwen4_any(engine, dflash.get(), dflash_k, suffix_k, prompt, chunk, max_tokens,
                               mtp_k, stop_on_eos, eos_ids, sp, dump_logits_path, io,
                               nullptr, nullptr, &vision, 0, prefill_layer_slice, dflash_k_full, q4_solospec_k);
        finish_cli_io(dec);
        return rc;
    };

    if (qwen4_moe_type) {
        if (!residency_key.empty()) {
            ModelResidency residency(residency_key, run_q4_device);
            if (residency.change(true) != 200) return 1;
            const auto listener = residency.listener();
            return run_openai_http_server(listener, tok, {}, &residency);
        }
        return run_q4_device(nullptr);
    }

    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;
    auto make_http_cfg = [&](int engine_max_seq) { return device_http_cfg(l0, engine_max_seq); };

    if (qwen3_hybrid_type) {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen3Hybrid engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        std::string q3_mtp_path = (mtp_weights_cli && mtp_weights_cli[0] != '\0') ? mtp_weights_cli : "";
        xe2::Qwen3HybridEngine engine(l0, kernel_dir, model_dir, max_seq, prefill_chunk, q3_kv_quant, {}, 0, q3_mtp_path);
        if (!eval_seq_in.empty()) return run_qwen3_eval_seq_logits(engine, eval_seq_in, eval_seq_out, eval_prefill_split, engine.max_batch_);
        if (!eval_prefill_in.empty()) return run_qwen3_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, engine.max_batch_);
        return run_qwen3(engine, make_http_cfg);
    }

    if (model_type == "nemotron_h") {
        xe2::NemotronHEngine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;
        // --prefill-chunk 1 runs the prompt one decode step per token; serial, serve and DFlash share the chunk size.
        const int chunk = xe2::nemotron_h_prefill_chunk(prefill_chunk, xe2::NemotronHEngine::kMaxChunk);
        if (serve_mode) {
            // One sequence: KV for max_seq and the Mamba state are allocated with the engine, so max_seq is the whole
            // admission limit (prepare_openai_request refuses a longer prompt with HTTP 400). Each request starts at
            // position 0, which clears the recurrent state; serial requests may reuse the single-slot lineage prefix cache.
            std::unique_ptr<xe2::NemotronHDFlashDrafter> drafter;
            if (!dflash_dir.empty()) {
                drafter = std::make_unique<xe2::NemotronHDFlashDrafter>(engine, kernel_dir, dflash_dir);
            }
            auto hcfg = make_http_cfg(engine.max_seq_);
            hcfg.model_family = nemotron_chat_family;
            xe2::NemotronHCache cache(prefix_cache_enabled && !drafter && prefix_cache_mb != 0,
                                      prefix_cache_mb < 0 ? (512ULL << 20) : uint64_t(prefix_cache_mb) << 20);
            std::atomic<uint64_t> cache_bytes{0};
            hcfg.prefix_cache = cache.enabled();
            hcfg.prefix_cache_bytes = [&cache_bytes] { return cache_bytes.load(std::memory_order_acquire); };
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.thinking_budget_enforced = true;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                const char* bypass = drafter
                    ? xe2::nemotron_h_dflash_bypass(req.sampling.reports_logprobs(), false, io.structured,
                                                    io.thinking_budget != nullptr)
                    : "disabled";
                try {
                    if (drafter && !bypass) {
                        run_nemotron_h_dflash_session(engine, *drafter, req.prompt_ids, chunk, req.max_tokens, dflash_k,
                                                      req.stop_on_eos, eos_ids, req.sampling, io);
                    } else {
                        run_llama_session(engine, req.prompt_ids, chunk, req.max_tokens, 0, req.stop_on_eos, eos_ids,
                                          req.sampling, "", io, nullptr, cache.enabled() ? &cache : nullptr,
                                          req.system_prefix_tokens);
                    }
                    cache_bytes.store(cache.cur_bytes(), std::memory_order_release);
                } catch (...) {
                    cache_bytes.store(cache.cur_bytes(), std::memory_order_release);
                    throw;
                }
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        if (!dflash_dir.empty()) {
            // Decided before the drafter loads: a bypassed run must not load it or enable the engine's taps.
            const char* bypass = xe2::nemotron_h_dflash_bypass(sp.reports_logprobs(), !dump_logits_path.empty(), io.structured,
                                                               io.thinking_budget != nullptr);
            if (bypass) {
                std::printf("[dflash-nh] bypassed: %s needs serial decode; the drafter is not loaded\n", bypass);
            } else {
                xe2::NemotronHDFlashDrafter drafter(engine, kernel_dir, dflash_dir);
                int rc = run_nemotron_h_dflash_session(engine, drafter, prompt, chunk, max_tokens, dflash_k, stop_on_eos, eos_ids,
                                                       sp, io);
                finish_cli_io(dec);
                return rc;
            }
        }
        int rc = run_llama_session(engine, prompt, chunk, max_tokens, 0, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "llama" || model_type == "qwen3") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Llama/Qwen dense engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        const char* llama_i8_env = std::getenv("XE_LLAMA_KV_INT8");
        const bool llama_i8_env_off = llama_i8_env != nullptr && llama_i8_env[0] != '\0' && std::strcmp(llama_i8_env, "0") == 0;
        const bool llama_kv_int8 = (kv_quant == xe2::Q4KvQuant::Int8 || (!kv_quant_explicit && xe2::env_flag_on("XE_LLAMA_KV_INT8"))) && !llama_i8_env_off;
        if (kv_quant == xe2::Q4KvQuant::Int8 && !llama_kv_int8) {
            std::fprintf(stderr, "[llama] XE_LLAMA_KV_INT8=0: using BF16 KV despite --kv-quant int8\n");
        }
        xe2::LlamaDenseEngine engine(l0, kernel_dir, model_dir, max_seq, llama_kv_int8, max_concurrent);
        if (prefill_chunk > engine.max_batch_) {
            throw std::runtime_error("Fail-closed: Llama/Qwen3 --prefill-chunk must be in [1, " +
                                     std::to_string(engine.max_batch_) + "] (got " + std::to_string(prefill_chunk) + ")");
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk
                                        : (engine.cfg_.is_exl3 ? engine.max_batch_ : 128);
        if (no_graph) engine.use_graph_replay_ = false;
        if (!eval_prefill_in.empty()) return run_llama_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, chunk);
        if (serve_mode) {
            if (max_concurrent > 1) return serve_dense_batch(l0, engine, chunk);
            auto hcfg = make_http_cfg(engine.max_seq_);
            hcfg.prefix_cache = prefix_cache_enabled;
            hcfg.thinking_budget_enforced = true;
            SimpleLivePrefixState live_state;
            SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
            std::printf("[prefix-cache] %s (live-slot reuse)\n", prefix_cache_enabled ? "enabled" : "disabled");
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io = make_server_io(req, std::move(cb), st);
                run_llama_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                  suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io, live_ptr);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_llama_session(engine, prompt, chunk, max_tokens,
                                   suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type != "gemma4") {
        throw std::runtime_error(
            "Unsupported model_type '" + model_type + "' (fail-closed DNR-014). "
            "Supported families: qwen3_5 / qwen3_5_text (XeBit4/3.6m/3), inkling2_loop (NVFP4/MXFP8), gemma4 (XeBit4), llama (XeBit4). "
            "For arbitrary BF16/FP8/AWQ/GGUF models, use vLLM XPU or llama.cpp.");
    }
    xe2::KvDtype kv_dtype = xe2::KvDtype::BF16;
    if (kv_dtype_str == "bf16") kv_dtype = xe2::KvDtype::BF16;
    else if (kv_dtype_str == "bf16-shared") kv_dtype = xe2::KvDtype::BF16_SHARED;
    else if (kv_dtype_str == "int8-shared") kv_dtype = xe2::KvDtype::INT8_SHARED;
    else { std::fprintf(stderr, "Unsupported --kv-dtype: %s\n", kv_dtype_str.c_str()); return 1; }
    const bool g4_has_drafter = !dflash_dir.empty() || mtp_k > 0;
    xe2::Gemma4Engine engine(l0, kernel_dir, model_dir, max_seq, kv_dtype, moe_cache, prefill_chunk,
                             /*allow_t2_default=*/prefix_cache_enabled, /*has_drafter=*/g4_has_drafter);
    // The engine owns its prefill row limit (128, or the E4B chunk); never exceed it.
    int chunk = (prefill_chunk > 0) ? std::min(prefill_chunk, engine.max_batch_) : engine.max_batch_;
    if (no_graph) engine.use_graph_replay_ = false;
    if (!eval_seq_in.empty()) return run_gemma4_eval_seq_logits(engine, eval_seq_in, eval_seq_out, eval_prefill_split, chunk);
    if (!eval_prefill_in.empty()) return run_gemma4_eval_prefill_logits(engine, eval_prefill_in, eval_prefill_out, chunk);
    std::unique_ptr<xe2::Gemma4DFlashDrafter> g4_dflash;
    if (!dflash_dir.empty()) g4_dflash = std::make_unique<xe2::Gemma4DFlashDrafter>(engine, kernel_dir, dflash_dir);
    std::unique_ptr<xe2::Gemma4MtpDrafter> g4_mtp;
    if (mtp_k > 0) g4_mtp = std::make_unique<xe2::Gemma4MtpDrafter>(engine, mtp_model_dir);
    if (engine.t2_cache_ && (g4_dflash || g4_mtp)) {
        throw std::runtime_error("Fail-closed: XE_GEMMA4_PREFIX_CACHE=1 (gemma4_t2_v1) does not snapshot drafter state; "
                                 "drop --dflash / --mtp-k or set XE_GEMMA4_PREFIX_CACHE=0");
    }
    // Logprobs, --dump-logits, a thinking budget and structured output under XE_NO_STRUCTURED_SPEC=1 use the serial path.
    auto run_gemma4_any = [&](const std::vector<int>& p, int max_tok, bool stop_eos, const xe2::SamplingParams& s,
                              const std::string& dump_path, const SessionIO& io, SimpleLivePrefixState* live = nullptr) {
        if (xe2::structured_spec_allowed(io.structured) && !s.reports_logprobs() && dump_path.empty() && !io.thinking_budget) {
            if (g4_dflash) return run_gemma4_spec_session(engine, *g4_dflash, p, chunk, max_tok, dflash_k, stop_eos, eos_ids, s, io, live);
            if (g4_mtp) return run_gemma4_spec_session(engine, *g4_mtp, p, chunk, max_tok, mtp_k, stop_eos, eos_ids, s, io, live);
        }
        return run_gemma4_session(engine, p, chunk, max_tok, suffix_k, stop_eos, eos_ids, s, dump_path, io, live);
    };
    if (serve_mode) {
        auto hcfg = make_http_cfg(engine.max_seq_);
        hcfg.prefix_cache = prefix_cache_enabled;
        hcfg.drafter = g4_mtp ? "mtp" : (g4_dflash ? "dflash" : "none");
        hcfg.thinking_budget_enforced = true; // budgeted requests take the serial session
        SimpleLivePrefixState live_state;
        SimpleLivePrefixState* live_ptr = prefix_cache_enabled ? &live_state : nullptr;
        return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
            GenerateStats st;
            SessionIO io = make_server_io(req, std::move(cb), st);
            run_gemma4_any(req.prompt_ids, req.max_tokens, req.stop_on_eos, req.sampling, "", io, live_ptr);
            return st;
        });
    }
    Tokenizer::StreamDecoder* dec = nullptr;
    SessionIO io = make_cli_io(dec);
    int rc = run_gemma4_any(prompt, max_tokens, stop_on_eos, sp, dump_logits_path, io);
    finish_cli_io(dec);
    return rc;
}

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
