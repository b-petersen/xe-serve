// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "qwen4_image_cache.hpp"
#include "qwen4_prefix_cache.hpp"
#include "queue_wait_stats.hpp"
#include "response_history.hpp"
#include "sampler.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"
#include "version.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct RequestImage {
    std::vector<uint8_t> bytes;
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
    uint64_t content_hash = 0;
};

struct GenerateRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<RequestImage> images;
    int max_tokens = 512;
    bool max_tokens_defaulted = false; // the client sent no max_tokens / max_completion_tokens (observability only)
    xe2::SamplingParams sampling;
    std::shared_ptr<xe2::StructuredOutput> structured;
    std::vector<std::string> stop_strings;
    bool stop_on_eos = true;
    // Polled by backends on their owning thread between prefill chunks / queue waits: true means the
    // client is gone or the server is stopping, so the slot can be released before the first token.
    std::function<bool()> abort_probe;
    // Chat requests only: token length of the leading system / developer block (system prompt + tool
    // definitions). The engine ends a prefill chunk there so requests sharing the block restore the
    // Tier-2 prefix-cache state at that boundary; 0 = none (raw completions, CLI prompts).
    int system_prefix_tokens = 0;
    std::function<void()> on_start;
    // Reports each token counted in completion_tokens, before EOS or socket handling.
    std::function<void()> on_generated_token;
    // Opt-in hard token budget for reasoning blocks (RFC #24), in its starting state; Disabled = uncapped.
    // Built by request_thinking_budget. Each session works on its own copy.
    xe2::ThinkingBudget thinking_budget;
    int thinking_close_id = -1;
    // Tool requests on <think> families: the <tool_call> token, which also ends a reasoning block; -1 = none.
    int thinking_tool_call_id = -1;
    std::string b8_session; // optional opaque loopback cache partition
};

enum class PrefixCacheResult { Disabled, Live, Snapshot, Miss };

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int prefill_tokens = 0; // Newly computed tokens. May be partial when prefill is cancelled.
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop"; // "stop", "length", "repetition" (n-gram loop guard), "timeout" (generation budget)
    int spec_drafted = 0;
    int spec_accepted = 0;
    int spec_batched_steps = 0; // verify passes with drafts from two independent requests
    int spec_rounds = 0; // speculative decoding rounds: verify passes that drafted (k > 0)
    PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
    int cache_miss_pos = -1;            // Cache-Miss Inspector: first diverging token index (-1 when hit/disabled)
    std::string cache_miss_reason;      // Cache-Miss Inspector: empty/token_mismatch/mode_mismatch_*/split_mismatch/image_mismatch/budget_zero/evicted_by_budget/capture_refused
    // Set by the backend when the decode path that actually ran is outside the greedy parity
    // guarantee (ndiff = 0 vs serial greedy), e.g. "g4df_batch_verify". Empty = covered.
    // The server reports it as X-Xe-Exact: false + X-Xe-Exact-Reason.
    std::string inexact_reason;

    // Tokens produced inside decode_ms. The first completion token comes from prefill.
    int decode_tokens() const { return completion_tokens > 1 ? completion_tokens - 1 : 0; }
};

// Callback invoked for each generated token id. Return false to abort early (e.g. client disconnect or stop string).
using TokenCallback = std::function<bool(int32_t token_id, const xe2::TokenLogprobInfo*)>;

// Backend inference callback provided by main.cpp for the loaded model
using GenerateFn = std::function<GenerateStats(const GenerateRequest& req, TokenCallback on_token)>;

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string cors_origin; // Empty by default (no wildcard CORS on localhost); opt-in via --cors-origin
    std::string model_id;
    std::string model_family;
    std::string device_name;
    double vram_gib = 0.0;
    // Dynamic VRAM observability. vram_bytes is the accurate live total (including demand-paged KV);
    // kv_pool_vram_bytes reports the physical pages currently held by unified KV pools. Both optional.
    std::function<uint64_t()> vram_bytes;
    std::function<uint64_t()> kv_pool_vram_bytes;
    int max_seq = 4096;
    int n_ctx_train = 0;
    int default_max_tokens = 0; // --default-max-tokens N (0 = fill remaining context up to max_seq / KV pool)
    int max_concurrent = 1;
    size_t max_body_bytes = 64ULL * 1024ULL * 1024ULL; // --max-body-mb (default 64 MiB for Vision & 256K+ prompts)
    std::chrono::milliseconds sse_keep_alive_interval{std::chrono::seconds(15)};
    // Request-read budgets. A worker serves one connection at a time and there are only max(8, 4 x --max-concurrent)
    // of them, so a socket that connects and says nothing must not keep one for minutes.
    // header_timeout_seconds: from the moment a worker starts reading a request until its headers are complete.
    // keep_alive_idle_seconds: how long a finished connection may wait for its next request.
    // request_timeout_seconds: headers plus body, for a slow upload. Streams are not bound by any of them.
    double header_timeout_seconds = 60.0;
    double keep_alive_idle_seconds = 60.0;
    double request_timeout_seconds = 300.0;
    xe2::SamplingParams default_sampling;
    // Model-card top_k from generation_config.json (preserved even when the server starts with --greedy
    // so OpenAI HTTP requests that raise temperature > 0 without setting top_k inherit the model card's
    // top_k for fast exact GPU top-64 DFlash-2, while explicit top_k=0 requests are never distorted).
    int model_card_top_k = 0;
    bool default_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    bool default_effort_explicit = false;
    bool default_effort_medium = false;
    int default_thinking_token_budget = -1;
    std::string default_thinking_budget_message;
    // Set by a serve path whose sessions apply GenerateRequest::thinking_budget. Off, a positive budget is
    // refused with HTTP 400 (xe2::thinking_budget_supported) instead of being ignored.
    bool thinking_budget_enforced = false;
    // Empty = no authentication. Otherwise every route except GET /health, GET /v1/health and CORS
    // preflight requires "Authorization: Bearer <api_key>" or "x-api-key: <api_key>" (--api-key / XE_API_KEY / XE_SERVE_API_KEY).
    std::string api_key;
    // Exit the serve loop after this many seconds with no requests in flight (0 = never).
    double idle_exit_seconds = 0.0;
    // True when the backend restores prompt prefixes (reported via GenerateStats::cached_tokens).
    bool prefix_cache = false;
    std::function<uint64_t()> prefix_cache_bytes;
    // Capture-refusal telemetry. Null when the backend has no Tier-2 cache to report on.
    std::function<xe2::Q4CaptureRefusalStats()> prefix_cache_refusals;
    // Unified KV pool scheduler counter. Null when the backend has no unified paged KV pool.
    std::function<uint64_t()> kv_pool_exhausted;
    std::shared_ptr<const xe2::QueueWaitStats> queue_wait; // scheduler queue gauges/histogram for /metrics; null = not exported
    // Largest prompt+generation (tokens) the backend's unified KV pool can hold for one request; 0 or a null
    // function = no limit beyond max_seq. A prompt that cannot fit is the client's input, so it is refused
    // with HTTP 400 before any response header is sent, and max_tokens is clamped to what remains.
    std::function<int()> kv_pool_capacity_tokens;
    // Live free KV-pool capacity (tokens available right now for a new sequence across unmapped pages);
    // null or negative = not reported. Used by /health for live context headroom visibility.
    std::function<int()> kv_pool_free_tokens;
    // Chunk-level reason for that refusal: what `tokens` positions need against the pool (optional).
    std::function<std::string(int tokens)> kv_pool_explain;
    // Fraction of effective_max_seq at which the server advises clients to compact/summarize context
    // via X-Xe-Compact-Recommended and preflight endpoints (0.0 = disabled, default 0.85, range [0, 1]).
    double compact_threshold = 0.85;
    bool vision = false;
    int vision_vram_mib = 0;
    int loop_depth = 1;
    std::string loop_sha256;
    bool loop_zero_gates = false;
    std::string drafter = "none";
    // Behavioral cross-turn & intra-turn tool-loop guard (#167): 0 = disabled, 3..16 = consecutive identical
    // canonical tool-call multisets before HTTP 400 history refusal or intra-turn finish_reason="tool_loop".
    int tool_loop_guard = 0;
    // CPU-only image header + smart_resize probe (validates image and computes exact merged token count
    // before touching the GPU, so /v1/messages/count_tokens and 400 validation need no GPU lock).
    using VisionProbeFn = std::function<bool(const uint8_t* bytes, size_t len,
                                             int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                                             std::string& err)>;
    VisionProbeFn vision_probe;
    xe2::responses::HistoryLimits response_history;
    size_t vision_image_cache_bytes = xe2::Qwen4ImageCache::default_capacity_bytes;
    std::function<xe2::Qwen4ImageCache::Stats()> vision_image_cache_stats;
    std::string version = XE_SERVE_VERSION;
};

// A request's reasoning budget in its starting state: `budget` (-1 = none) on the family's reasoning block, starting
// where the final prompt ids leave the reasoning (Tokenizer::prompt_reasoning). The one constructor for the HTTP
// request path, the REPL and CLI prompts. false sets err (HTTP 400 before headers, or a CLI / startup error): a budget
// is applied exactly or refused, never accepted and ignored.
inline bool request_thinking_budget(const Tokenizer& tok, const std::string& family, PromptReasoning prompt, int budget,
                                    bool path_enforces, xe2::ThinkingBudget& out, std::string& err, int tool_call_id = -1,
                                    const std::string& close_message = "") {
    if (prompt == PromptReasoning::Unknown && budget >= 0) {
        err = "thinking budget " + std::to_string(budget) + " cannot be enforced: the prompt ends inside the '" + family +
              "' reasoning open tag; end the prompt before or after the whole tag, or omit the budget";
        return false;
    }
    std::vector<int> prefix_toks;
    const std::string norm_msg = xe2::normalize_thinking_budget_message(close_message);
    if (budget > 0 && !norm_msg.empty()) {
        prefix_toks = tok.encode(norm_msg, /*add_special=*/false);
    }
    out = xe2::ThinkingBudget(budget, prompt == PromptReasoning::Open, tok.reasoning_block(family), tool_call_id,
                              std::move(prefix_toks));
    return xe2::thinking_budget_supported(out, path_enforces, family, err);
}

// Where a one-message chat prompt rendered with `opt` leaves the reasoning: the server defaults, for the startup budget
// check and /v1/capabilities.
inline PromptReasoning default_prompt_reasoning(const Tokenizer& tok, const std::string& family,
                                                const ChatTemplateOptions& opt) {
    return tok.prompt_reasoning(family, tok.encode_chat(family, {ChatMessage{"user", "hi", ""}}, opt));
}

// --thinking-token-budget is the default of every request, so a value the serve path cannot apply fails at startup
// instead of turning every request into an HTTP 400. Throws std::invalid_argument.
inline void check_default_thinking_budget(const HttpServerConfig& cfg, const Tokenizer& tok) {
    ChatTemplateOptions opt;
    opt.enable_thinking = cfg.default_thinking;
    opt.effort = cfg.default_reasoning_effort;
    opt.effort_explicit = cfg.default_effort_explicit;
    opt.is_medium_effort = cfg.default_effort_medium;
    xe2::ThinkingBudget probe;
    std::string err;
    if (!request_thinking_budget(tok, cfg.model_family, default_prompt_reasoning(tok, cfg.model_family, opt),
                                 cfg.default_thinking_token_budget, cfg.thinking_budget_enforced, probe, err))
        throw std::invalid_argument("--thinking-token-budget: " + err);
}

class ModelResidency;
int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn generate_fn, ModelResidency* residency = nullptr);
