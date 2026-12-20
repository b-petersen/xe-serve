// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "http_server.hpp"
#include "model_residency.hpp"
#include "thinking_budget.hpp"
#include "qwen4_vision.hpp"
#include "anthropic_api.hpp"
#include "gemma_tool_format.hpp"
#include "http_connection.hpp"
#include "http_metrics.hpp"
#include "http_observability.hpp"
#include "http_sse.hpp"
#include "http_worker_pool.hpp"
#include "sampling_filter_json.hpp"
#include "json_mini.hpp"
#include "response_history.hpp"
#include "responses_api.hpp"
#include "tool_loop_guard.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {

// Shutdown flag written from a signal handler and read from every connection thread. It must be a
// lock-free atomic: that is the only object the C++ standard lets a handler and other threads share
// without a data race, and a plain volatile integer gives no such guarantee.
auto& g_stop_server = xe2::serve_stop;

bool stop_requested() {
    return g_stop_server.load(std::memory_order_relaxed) != 0;
}

using xe2::to_lower_ascii;

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Request headers a browser may send cross-origin. The official OpenAI and Anthropic SDKs add the
// x-stainless-* family (platform, runtime, retry, timeout), anthropic-* and openai-* headers to every call,
// so a preflight that omits them blocks the SDK before the request is made. Access-Control-Allow-Headers
// has no prefix wildcard, so a preflight echoes the requested names once every one of them is allowed.
const char* const kCorsDefaultHeaders =
    "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, "
    "openai-organization, openai-project";

bool cors_header_allowed(const std::string& lower_name) {
    static const char* const exact[] = {"content-type", "authorization", "x-api-key", "anthropic-version", "anthropic-beta",
                                        "anthropic-dangerous-direct-browser-access", "openai-organization", "openai-project"};
    for (const char* e : exact) if (lower_name == e) return true;
    constexpr std::string_view stainless = "x-stainless-";
    if (lower_name.size() <= stainless.size() || lower_name.compare(0, stainless.size(), stainless) != 0) return false;
    for (char c : lower_name) {
        if (!(std::islower((unsigned char)c) || std::isdigit((unsigned char)c) || c == '-')) return false;
    }
    return true;
}

// Value for Access-Control-Allow-Headers on a preflight: the requested list when every name is allowed,
// else the fixed list (the browser then refuses the unlisted header, as before).
std::string cors_preflight_allow_headers(const std::string& requested) {
    std::string echoed;
    std::istringstream names(requested);
    std::string name;
    while (std::getline(names, name, ',')) {
        const size_t b = name.find_first_not_of(" \t"), e = name.find_last_not_of(" \t");
        if (b == std::string::npos) continue;
        name = name.substr(b, e - b + 1);
        if (!cors_header_allowed(to_lower_ascii(name))) return kCorsDefaultHeaders;
        echoed += (echoed.empty() ? "" : ", ") + name;
    }
    return echoed.empty() ? std::string(kCorsDefaultHeaders) : echoed;
}

// The origin is whatever --cors-origin names, unchanged; with none configured no CORS header is sent.
std::string build_cors_headers(const std::string& cors_origin, const std::string& allow_headers = kCorsDefaultHeaders,
                               bool preflight = false) {
    if (cors_origin.empty()) return "";
    return "Access-Control-Allow-Origin: " + cors_origin + "\r\n"
           "Access-Control-Allow-Headers: " + allow_headers + "\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
           (preflight
                ? "Access-Control-Max-Age: 600\r\nVary: Access-Control-Request-Headers\r\n"
                : "Access-Control-Expose-Headers: X-Xe-Exact, X-Xe-Exact-Reason, X-Xe-Cache-Status, "
                  "X-Xe-Cache-Matched, X-Xe-Cache-Miss-Pos, X-Xe-Cache-Miss-Reason, X-Xe-Context-Limit, "
                  "X-Xe-Context-Used, X-Xe-Context-Remaining, X-Xe-Context-Pressure, X-Xe-Compact-Recommended\r\n");
}

bool send_http_body(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin, const char* content_type, bool keep_alive = false,
                    const std::string& extra_headers = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << build_cors_headers(cors_origin)
        << extra_headers
        << (keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=60, max=100\r\n" : "Connection: close\r\n")
        << "\r\n" << body;
    return send_str(fd, oss.str());
}

bool send_http_json(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin, bool keep_alive = false,
                    const std::string& extra_headers = "") {
    return send_http_body(fd, status, status_text, body, cors_origin, "application/json; charset=utf-8",
                          keep_alive, extra_headers);
}

const char* prefix_cache_status_str(PrefixCacheResult r) {
    switch (r) {
        case PrefixCacheResult::Live:     return "live";
        case PrefixCacheResult::Snapshot: return "snapshot";
        case PrefixCacheResult::Miss:     return "miss";
        default:                          return "disabled";
    }
}

// Why the served path is outside the greedy parity guarantee, or nullptr when it is covered.
// Derived from what ran (backend stats + the request's own sampling), never from CLI flags:
// a drafter flag on a sampled request must not claim exactness.
const char* response_inexact_reason(const GenerateStats& st, const xe2::SamplingParams& sp) {
    if (!st.inexact_reason.empty()) return st.inexact_reason.c_str();
    if (sp.temperature > 0.0f) return "sampling";
    return nullptr;
}

struct ContextBudget {
    int max_seq = 0;
    int kv_pool_capacity = 0;    // 0 when not reported or no unified KV pool
    int effective_max_seq = 0;   // min(max_seq, kv_pool_capacity) when kv_pool_capacity > 0
    int kv_pool_free = -1;       // live free tokens in the pool (-1 when not reported)
    int kv_pool_used = -1;       // live used tokens in the pool (-1 when not reported)
    double compact_threshold = 0.0;
    int compact_at_tokens = 0;   // 0 when disabled
};

ContextBudget compute_context_budget(const HttpServerConfig& cfg) {
    ContextBudget b;
    b.max_seq = cfg.max_seq > 0 ? cfg.max_seq : 0;
    b.effective_max_seq = b.max_seq;
    if (cfg.kv_pool_capacity_tokens) {
        const int pool = cfg.kv_pool_capacity_tokens();
        if (pool > 0) {
            b.kv_pool_capacity = pool;
            if (b.effective_max_seq == 0 || pool < b.effective_max_seq) b.effective_max_seq = pool;
        }
    }
    if (cfg.kv_pool_free_tokens) {
        const int free_tok = cfg.kv_pool_free_tokens();
        if (free_tok >= 0) {
            const int cap = (b.kv_pool_capacity > 0) ? b.kv_pool_capacity : b.effective_max_seq;
            b.kv_pool_free = (cap > 0 && free_tok > cap) ? cap : free_tok;
            b.kv_pool_used = (cap > b.kv_pool_free) ? (cap - b.kv_pool_free) : 0;
        }
    }
    if (cfg.compact_threshold > 0.0 && cfg.compact_threshold <= 1.0 && b.effective_max_seq > 0) {
        b.compact_threshold = cfg.compact_threshold;
        const int at = (int)std::floor((double)b.effective_max_seq * b.compact_threshold);
        b.compact_at_tokens = std::clamp(at, 1, b.effective_max_seq);
    }
    return b;
}

std::string build_context_headers(const ContextBudget& b, int used_tokens) {
    if (b.effective_max_seq <= 0) return "";
    const int used = used_tokens > 0 ? used_tokens : 0;
    const int remaining = (b.effective_max_seq > used) ? (b.effective_max_seq - used) : 0;
    const double ratio = std::clamp((double)used / (double)b.effective_max_seq, 0.0, 1.0);
    char pbuf[24];
    std::snprintf(pbuf, sizeof(pbuf), "%.3f", ratio);
    std::string h = "X-Xe-Context-Limit: " + std::to_string(b.effective_max_seq) + "\r\n" +
                    "X-Xe-Context-Used: " + std::to_string(used) + "\r\n" +
                    "X-Xe-Context-Remaining: " + std::to_string(remaining) + "\r\n" +
                    "X-Xe-Context-Pressure: " + std::string(pbuf) + "\r\n";
    if ((b.compact_at_tokens > 0 && used >= b.compact_at_tokens) || used >= b.effective_max_seq) {
        h += "X-Xe-Compact-Recommended: true\r\n";
    }
    return h;
}

// Headers of a completed non-streaming generation: X-Xe-Exact always, X-Xe-Cache-* when the
// prefix cache is enabled, and X-Xe-Context-* budget/compaction signals. Streaming responses send
// X-Xe-Context-* on the initial SSE header using prompt_tokens (before decode starts).
std::string build_generation_headers(const HttpServerConfig& cfg, const GenerateStats& st, const xe2::SamplingParams& sp) {
    std::string h;
    if (const char* reason = response_inexact_reason(st, sp)) {
        h += "X-Xe-Exact: false\r\nX-Xe-Exact-Reason: ";
        h += reason;
        h += "\r\n";
    } else {
        h += "X-Xe-Exact: true\r\n";
    }
    if (st.prefix_result != PrefixCacheResult::Disabled) {
        h += "X-Xe-Cache-Status: ";
        h += prefix_cache_status_str(st.prefix_result);
        h += "\r\nX-Xe-Cache-Matched: " + std::to_string(st.cached_tokens) + "\r\n";
        if (st.prefix_result == PrefixCacheResult::Miss && st.cache_miss_pos >= 0) {
            h += "X-Xe-Cache-Miss-Pos: " + std::to_string(st.cache_miss_pos) + "\r\n";
            if (!st.cache_miss_reason.empty()) {
                h += "X-Xe-Cache-Miss-Reason: " + st.cache_miss_reason + "\r\n";
            }
        }
    }
    h += build_context_headers(compute_context_budget(cfg), st.prompt_tokens + st.completion_tokens);
    return h;
}

void send_http_error(int fd, int status, const char* status_text, const std::string& message,
                     const std::string& cors_origin, const char* type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":" + json_escape(message) +
                       ",\"type\":" + json_escape(type) + "}}";
    send_http_json(fd, status, status_text, body, cors_origin);
}

// 401 for a missing or wrong API key. One message for both cases: the response must not tell a
// caller whether a key was close.
void send_http_unauthorized(int fd, const std::string& cors_origin) {
    const std::string body =
        "{\"error\":{\"message\":\"Missing or invalid API key (expected 'Authorization: Bearer <key>')\","
        "\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}";
    std::ostringstream oss;
    oss << "HTTP/1.1 401 Unauthorized\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "WWW-Authenticate: Bearer\r\n"
        << build_cors_headers(cors_origin)
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool send_sse_headers(int fd, const std::string& cors_origin, const std::string& extra_headers = "") {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n" +
        build_cors_headers(cors_origin) +
        extra_headers +
        "\r\n";
    return send_str(fd, hdr);
}

using xe2::HttpRequest;

bool is_health_path(const std::string& path) { return path == "/health" || path == "/v1/health"; }

bool residency_route(const std::string& path) {
    return path == "/v1/residency" || path == "/v1/load" || path == "/v1/unload";
}

bool controller_authorized(const HttpRequest& req, const ModelResidency& model) {
    const auto key = req.headers.find("x-xe-residency-key");
    return !req.headers.contains("origin") && key != req.headers.end() &&
           xe2::proto::constant_time_equal(key->second, model.key);
}

// Routes that answer without credentials even when --api-key is set: CORS preflight and the health probe.
bool is_public_route(const HttpRequest& req) {
    return req.method == "OPTIONS" || (req.method == "GET" && is_health_path(req.path));
}

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
// Budgets for reading one request. The per-recv socket timeout alone lets a trickle feed hold a worker
// thread for as long as it likes; these bound it (HttpServerConfig documents the defaults).
struct ReadLimits {
    double header_seconds = 60.0;  // until the request line and headers are complete
    double request_seconds = 300.0; // until the body is complete (counted from the start of the read)
};

// Returns 0 on success, or HTTP status code (400/408/413, 503 while the server is stopping) on error.
int read_http_request(int fd, HttpRequest& req, std::string& read_ahead, size_t max_body_bytes = kMaxBodyBytes,
                      const std::string& api_key = "", const ReadLimits& limits = {},
                      const ModelResidency* residency = nullptr) {
    std::string raw;
    raw.swap(read_ahead);
    raw.reserve(16384);
    char buf[65536];
    size_t hdr_end = raw.find("\r\n\r\n");
    const auto t_start = std::chrono::steady_clock::now();
    bool headers_done = false;
    auto read_expired = [&]() {
        const double budget = headers_done ? limits.request_seconds : limits.header_seconds;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() > budget;
    };
    // Waits for the next bytes in short slices so a shutdown is noticed even when the peer never
    // sends anything (a blocking recv would hold its thread, and the drain, for the socket timeout).
    // Returns 0 with n > 0 on data, otherwise the HTTP status to reply with.
    auto recv_step = [&](ssize_t& n) -> int {
        while (true) {
            if (stop_requested()) return 503;
            if (read_expired()) return 408;
            pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 200);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return 400;
            }
            if (pr == 0) continue;
            n = ::recv(fd, buf, sizeof(buf), 0);
            return n > 0 ? 0 : 400;
        }
    };

    while (hdr_end == std::string::npos) {
        ssize_t n = 0;
        int st = recv_step(n);
        if (st != 0) return st;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) return 413;
    }
    if (hdr_end > kMaxHeaderBytes) return 413;
    headers_done = true;

    std::string hdr_block = raw.substr(0, hdr_end);
    std::string rest = raw.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string version, extra;
        if (!(iss >> req.method >> req.path >> version) || iss >> extra) return 400;
        if (version != "HTTP/1.1" && version != "HTTP/1.0") return 400;
        req.keep_alive = version == "HTTP/1.1";
        size_t qpos = req.path.find('?');
        req.has_query = qpos != std::string::npos;
        if (req.has_query) req.path = req.path.substr(0, qpos);
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_block.size() : next + 2;
        if (!xe2::add_request_header(req.headers, line)) return 400;
    }
    if (auto it = req.headers.find("connection"); it != req.headers.end())
        req.keep_alive = req.keep_alive && !xe2::connection_closes(it->second);

    // A caller that cannot authenticate never gets its body buffered: one announced 64 MiB upload that
    // is never sent used to hold a worker for the whole read budget. The handler sees the same
    // headers, answers 401 and closes the connection.
    if (!api_key.empty() && !is_public_route(req) && !xe2::proto::is_authorized_headers(req.headers, api_key)) {
        read_ahead.clear();
        req.keep_alive = false;
        return 0;
    }

    if (residency && residency_route(req.path)) {
        req.keep_alive = false;
        if (!controller_authorized(req, *residency)) return 0;
        max_body_bytes = std::min<size_t>(64, max_body_bytes);
    }

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = te_it != req.headers.end();
    if (is_chunked && (to_lower_ascii(te_it->second) != "chunked" || req.headers.contains("content-length")))
        return 400;
    auto ex_it = req.headers.find("expect");
    const bool wants_continue = (ex_it != req.headers.end() &&
                                 to_lower_ascii(ex_it->second).find("100-continue") != std::string::npos);
    // A client that sent Expect: 100-continue waits for this before uploading its body.
    auto send_continue = [&]() -> bool {
        return !wants_continue || send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    };

    if (is_chunked) {
        if (!send_continue()) return 400;
        std::string decoded;
        std::string stream = std::move(rest);
        auto ensure_bytes = [&](size_t need) -> int {
            if (need > max_body_bytes + 2) return 413;
            while (stream.size() < need) {
                ssize_t n = 0;
                int st = recv_step(n);
                if (st != 0) return st;
                stream.append(buf, (size_t)n);
            }
            return 0;
        };
        while (true) {
            size_t crlf = stream.find("\r\n");
            while (crlf == std::string::npos) {
                if (stream.size() > 64) return 400; // chunk-size line too long
                ssize_t n = 0;
                int st = recv_step(n);
                if (st != 0) return st;

                stream.append(buf, (size_t)n);
                crlf = stream.find("\r\n");
            }
            if (crlf > 64) return 400;
            std::string hex = stream.substr(0, crlf);
            size_t semi = hex.find(';');
            if (semi != std::string::npos) hex = hex.substr(0, semi);
            // Trim whitespace around chunk size hex
            size_t hs = 0, he = hex.size();
            while (hs < he && (hex[hs] == ' ' || hex[hs] == '\t')) ++hs;
            while (he > hs && (hex[he - 1] == ' ' || hex[he - 1] == '\t')) --he;
            hex = hex.substr(hs, he - hs);
            if (hex.empty() || hex.size() > 16) return 400;
            for (char ch : hex) {
                if (!std::isxdigit((unsigned char)ch)) return 400;
            }
            size_t chunk_len = 0;
            try {
                size_t idx = 0;
                chunk_len = std::stoull(hex, &idx, 16);
                if (idx != hex.size()) return 400;
            } catch (...) {
                return 400;
            }
            stream.erase(0, crlf + 2);
            if (chunk_len == 0) break;
            // Overflow-safe body limit check
            if (chunk_len > max_body_bytes || decoded.size() > max_body_bytes - chunk_len) return 413;

            int erc = ensure_bytes(chunk_len + 2);
            if (erc != 0) return erc;
            if (stream[chunk_len] != '\r' || stream[chunk_len + 1] != '\n') return 400;
            decoded.append(stream.data(), chunk_len);
            stream.erase(0, chunk_len + 2);
        }
        if (const int st = xe2::read_chunk_trailers(stream, read_ahead, kMaxHeaderBytes, ensure_bytes)) return st;
        req.body = std::move(decoded);
        return 0;
    }

    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        std::string cls = cl_it->second;
        while (!cls.empty() && (cls.back() == ' ' || cls.back() == '\t')) cls.pop_back();
        if (cls.empty()) return 400;
        for (char ch : cls) if (!std::isdigit((unsigned char)ch)) return 400;
        size_t content_len = 0;
        try {
            size_t idx = 0;
            content_len = std::stoull(cls, &idx, 10);
            if (idx != cls.size()) return 400;
        } catch (...) {
            return 400;
        }
        if (content_len > max_body_bytes) return 413;
        if (content_len > rest.size() && !send_continue()) return 400;
        while (rest.size() < content_len) {
            ssize_t n = 0;
            int st = recv_step(n);
            if (st != 0) return st;

            rest.append(buf, (size_t)n);
        }
        req.body.assign(rest, 0, content_len);
        read_ahead = rest.substr(content_len);
    } else {
        read_ahead = std::move(rest);
    }
    return 0;
}

std::string make_request_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%llx-%llx", prefix, (unsigned long long)ts, (unsigned long long)n);
    return std::string(buf);
}

bool is_reasoning_tag_token(const std::string& raw, const std::string& model_family = "") {
    if (raw == "<think>" || raw == "</think>"
        || raw == "[THINK]" || raw == "[/THINK]"
        || raw == "<|channel>" || raw == "<channel|>"
        || raw == "<|content_thinking|>" || raw == "<|content_text|>") {
        return true;
    }
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") {
        return raw == "<|start|>" || raw == "<|message|>" || raw == "<|eom|>";
    }
    return false;
}

// How a family's chat template writes tool calls, and so how the model's output is parsed back.
enum class ToolFormat {
    Qwen,         // <tool_call>...</tool_call> (Qwen4 XML or Hermes JSON body)
    Gemma,        // <|tool_call>call:name{...}<tool_call|>
    GemmaLegacy,  // <|call>call:name{...}<call|>
    DeepSeekDsml, // <｜DSML｜ calls><｜DSML｜ invoke name="..."><｜DSML｜ parameter ...>...</｜DSML｜ calls>
    Glm,          // <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>
    MistralV15,   // [TOOL_CALLS]name[ARGS]{...}
    MuseAtem,     // <atem:function_calls><atem:invoke name="..."><atem:parameter ...>...</atem:function_calls>
};

constexpr std::string_view kDsml = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";

ToolFormat tool_format_for(const std::string& model_family, const Tokenizer& tok) {
    if (model_family == "gemma4")
        return tok.token_to_id("<|tool_call>") < 0 && tok.token_to_id("<|call>") >= 0 ? ToolFormat::GemmaLegacy
                                                                                       : ToolFormat::Gemma;
    if (model_family == "deepseek_v41" || model_family == "deepseek_v41_text") return ToolFormat::DeepSeekDsml;
    if (model_family == "glm5_next" || model_family == "glm5_next_text") return ToolFormat::Glm;
    if (model_family == "nemochonk" || model_family == "nemochonk_text" ||
        model_family == "mistral5" || model_family == "mistral_large5") return ToolFormat::MistralV15;
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") return ToolFormat::MuseAtem;
    if (model_family == "nemotron_h" || model_family == "nemotron_h_cascade3") return ToolFormat::Qwen;
    return ToolFormat::Qwen;
}

bool is_tool_tag_token(const std::string& raw, ToolFormat fmt) {
    switch (fmt) {
        case ToolFormat::Qwen: return raw == "<tool_call>" || raw == "</tool_call>";
        case ToolFormat::DeepSeekDsml: return raw == kDsml;
        case ToolFormat::Glm:
            return raw == "<tool_call>" || raw == "</tool_call>" || raw == "<arg_key>" || raw == "</arg_key>" ||
                   raw == "<arg_value>" || raw == "</arg_value>";
        case ToolFormat::MistralV15:
            return raw == "[TOOL_CALLS]" || raw == "[ARGS]" || raw == "[CALL_ID]";
        case ToolFormat::Gemma:
        case ToolFormat::GemmaLegacy:
            return raw == "<|tool_call>" || raw == "<tool_call|>" || raw == "<|call>" || raw == "<call|>" ||
                   raw == xe2::gemma_quote;
        case ToolFormat::MuseAtem:
            return false; // <atem:function_calls> is ordinary BPE text, not a special control token
    }
    return false;
}

std::string make_tool_call_id() {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "call_%llx%04llx", (unsigned long long)(ts & 0xFFFFFFFFULL), (unsigned long long)(n & 0xFFFFULL));
    return std::string(buf);
}

struct ToolParamSchema {
    std::unordered_map<std::string, std::string> param_types;
};

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolParseOut {
    std::string content;
    std::vector<ParsedToolCall> calls;
};

std::string ascii_trim(std::string_view in) {
    size_t a = 0, b = in.size();
    while (a < b && (in[a] == ' ' || in[a] == '\t' || in[a] == '\r' || in[a] == '\n')) ++a;
    while (b > a && (in[b - 1] == ' ' || in[b - 1] == '\t' || in[b - 1] == '\r' || in[b - 1] == '\n')) --b;
    return std::string(in.substr(a, b - a));
}

bool is_all_ascii_ws(std::string_view in) {
    for (char c : in) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

std::string strip_one_outer_newline(std::string_view in) {
    size_t a = 0, b = in.size();
    if (a < b && in[a] == '\r') ++a;
    if (a < b && in[a] == '\n') ++a;
    if (b > a && in[b - 1] == '\n') --b;
    if (b > a && in[b - 1] == '\r') --b;
    return std::string(in.substr(a, b - a));
}

std::string schema_type_of_prop(const JsonVal& prop) {
    if (prop.type != JsonVal::Object || !prop.has("type")) return "";
    const auto& tv = prop.at("type");
    if (tv.type == JsonVal::String) return tv.str;
    if (tv.type == JsonVal::Array) {
        for (const auto& item : tv.arr) {
            if (item.type == JsonVal::String && item.str != "null") return item.str;
        }
    }
    return "";
}

JsonVal coerce_tool_param_value(const std::string& raw, const std::string& declared_type, bool preserve_nested_order = false) {
    JsonVal str_val;
    str_val.type = JsonVal::String;
    str_val.str = raw;

    if (declared_type == "string") return str_val;

    std::string trimmed = ascii_trim(raw);
    if (trimmed.empty()) return str_val;

    auto try_bool = [&](const std::string& t, JsonVal& out_b) -> bool {
        if (t == "true" || t == "True" || t == "TRUE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = true; return true;
        }
        if (t == "false" || t == "False" || t == "FALSE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = false; return true;
        }
        return false;
    };

    if (!declared_type.empty()) {
        JsonVal parsed;
        if (declared_type == "boolean" && try_bool(trimmed, parsed)) return parsed;
        if (declared_type == "null" && (trimmed == "null" || trimmed == "None")) {
            return JsonVal{};
        }
        if (JsonParser::try_parse_strict(trimmed, parsed, false, preserve_nested_order ? JsonParser::Order::All : JsonParser::Order::None)) {
            if ((declared_type == "integer" || declared_type == "number") && parsed.type == JsonVal::Number) return parsed;
            if (declared_type == "boolean" && parsed.type == JsonVal::Bool) return parsed;
            if (declared_type == "array" && parsed.type == JsonVal::Array) return parsed;
            if (declared_type == "object" && parsed.type == JsonVal::Object) return parsed;
            if (declared_type == "null" && parsed.type == JsonVal::Null) return parsed;
        }
        return str_val;
    }

    // Untyped parameter: parse clean JSON / Python booleans, null, objects, arrays, and numbers
    JsonVal bval;
    if (try_bool(trimmed, bval)) return bval;
    if (trimmed == "null" || trimmed == "None") return JsonVal{};
    char c0 = trimmed[0];
    if (c0 == '{' || c0 == '[' || c0 == '-' || (c0 >= '0' && c0 <= '9')) {
        JsonVal parsed;
        if (JsonParser::try_parse_strict(trimmed, parsed, false, preserve_nested_order ? JsonParser::Order::All : JsonParser::Order::None) && parsed.type != JsonVal::String) {
            return parsed;
        }
    }
    return str_val;
}

// Qwen4 XML. Consume the entire body so a truncated parameter cannot turn into a zero-argument call.
bool parse_xml_tool_call(std::string_view body,
                         const std::unordered_map<std::string, ToolParamSchema>& schemas,
                         ParsedToolCall& out) {
    constexpr std::string_view fn_open = "<function=", fn_close = "</function>";
    constexpr std::string_view param_open = "<parameter=", param_close = "</parameter>";
    if (!body.starts_with(fn_open) || !body.ends_with(fn_close)) return false;
    body.remove_prefix(fn_open.size());
    body.remove_suffix(fn_close.size());
    const size_t gt = body.find('>');
    if (gt == std::string_view::npos) return false;
    const auto name = ascii_trim(body.substr(0, gt));
    const auto schema = schemas.find(name);
    if (schema == schemas.end()) return false;
    body.remove_prefix(gt + 1);

    JsonVal args;
    args.type = JsonVal::Object;
    while (true) {
        const size_t start = body.find_first_not_of(" \t\r\n");
        if (start == std::string_view::npos) break;
        body.remove_prefix(start);
        if (!body.starts_with(param_open)) return false;
        body.remove_prefix(param_open.size());
        const size_t param_gt = body.find('>');
        if (param_gt == std::string_view::npos) return false;
        const auto key = ascii_trim(body.substr(0, param_gt));
        if (key.empty() || key.find('<') != std::string::npos || args.obj.contains(key)) return false;
        body.remove_prefix(param_gt + 1);
        // Qwen4 has no control ID for </parameter>. Limit the search to this
        // field, then prefer a final closing line over literal tags in its value.
        // Keep inline syntax strict, including duplicate inline closing tags.
        const auto field = body.substr(0, body.find(param_open));
        const size_t end = field.rfind(param_close);
        if (end == field.npos) return false;
        if (field.find(param_close) != end &&
            (!(field.starts_with('\n') || field.starts_with("\r\n")) || field[end - 1] != '\n')) return false;
        const auto value = strip_one_outer_newline(body.substr(0, end));
        const auto& types = schema->second.param_types;
        const auto type = types.find(key);
        args.key_order.push_back(key);
        args.obj[key] = coerce_tool_param_value(value, type == types.end() ? "" : type->second);
        body.remove_prefix(end + param_close.size());
    }
    out.name = name;
    out.arguments_json = json_stringify_ordered(args);
    return true;
}

bool parse_tool_call_body(const std::string& body,
                          const std::unordered_map<std::string, ToolParamSchema>& schemas,
                          ParsedToolCall& out) {
    // Qwen3 / Hermes JSON arguments may contain literal Qwen4 markup.
    const std::string trimmed = ascii_trim(body);
    if (!trimmed.empty() && trimmed[0] == '{') {
        JsonVal jv;
        if (!JsonParser::try_parse_strict(trimmed, jv, /*unique_fields=*/true, JsonParser::Order::Arguments) || jv.type != JsonVal::Object) return false;
        if (!jv.has("name") || jv.at("name").type != JsonVal::String || !schemas.contains(jv.at("name").str)) return false;
        out.name = jv.at("name").str;
        if (!jv.has("arguments") || jv.at("arguments").type == JsonVal::Null) {
            out.arguments_json = "{}";
        } else if (jv.at("arguments").type == JsonVal::Object) {
            out.arguments_json = json_stringify_ordered(jv.at("arguments"));
        } else if (jv.at("arguments").type == JsonVal::String) {
            std::string astr = ascii_trim(jv.at("arguments").str);
            JsonVal parsed_args;
            if (astr.empty()) {
                out.arguments_json = "{}";
            } else if (JsonParser::try_parse_strict(astr, parsed_args, /*unique_fields=*/true, JsonParser::Order::All) && parsed_args.type == JsonVal::Object) {
                out.arguments_json = json_stringify_ordered(parsed_args);
            } else {
                return false;
            }
        } else {
            return false;
        }
        return true;
    }
    return parse_xml_tool_call(trimmed, schemas, out);
}

// GLM-5.3 XML body: the function name as bare text, then alternating <arg_key>/<arg_value> pairs.
// String parameters are written raw by the template; non-strings are JSON. The schema decides when both parse.
bool parse_glm_tool_call_body(const std::string& body,
                              const std::unordered_map<std::string, ToolParamSchema>& schemas,
                              ParsedToolCall& out) {
    const size_t first_key = body.find("<arg_key>");
    const std::string name = ascii_trim(body.substr(0, first_key));
    if (name.empty() || name.find('<') != std::string::npos) return false;
    const auto sit = schemas.find(name);
    JsonVal args;
    args.type = JsonVal::Object;
    size_t cur = first_key;
    while (cur != std::string::npos) {
        if (cur != first_key && cur != body.find("<arg_key>", cur)) return false;
        const size_t key_open = cur;
        if (body.compare(key_open, 9, "<arg_key>") != 0) return false;
        const size_t key_close = body.find("</arg_key>", key_open + 9);
        if (key_close == std::string::npos) return false;
        const std::string key = body.substr(key_open + 9, key_close - (key_open + 9));
        if (key.empty()) return false;
        const size_t val_open = key_close + 10;
        if (body.compare(val_open, 11, "<arg_value>") != 0) return false;
        const size_t val_close = body.find("</arg_value>", val_open + 11);
        if (val_close == std::string::npos) return false;
        const std::string raw = body.substr(val_open + 11, val_close - (val_open + 11));
        std::string declared;
        if (sit != schemas.end()) {
            const auto pit = sit->second.param_types.find(key);
            if (pit != sit->second.param_types.end()) declared = pit->second;
        }
        if (!args.obj.count(key)) args.key_order.push_back(key);
        args.obj[key] = coerce_tool_param_value(raw, declared, true);
        cur = val_close + 12;
        if (cur == body.size()) break;
        if (body.compare(cur, 9, "<arg_key>") != 0) return false;
    }
    if (first_key == std::string::npos && !is_all_ascii_ws(body.substr(name.size()))) return false;
    out.name = name;
    out.arguments_json = json_stringify_ordered(args);
    return true;
}

// DeepSeek DSML tags: "<｜DSML｜" (or "</｜DSML｜"), optional spaces, a tag name, then '>' or, with `attrs`,
// space-separated attributes up to '>'. Partial: `s` ends before the tag at `at` is decided.
enum class TagMatch { None, Partial, Full };

TagMatch dsml_tag_at(std::string_view s, size_t at, bool closing, std::initializer_list<std::string_view> names,
                     bool attrs, size_t& end) {
    const std::string head = std::string(closing ? "</" : "<") + std::string(kDsml);
    const size_t n = std::min(head.size(), s.size() - at);
    if (s.substr(at, n) != std::string_view(head).substr(0, n)) return TagMatch::None;
    if (n < head.size()) return TagMatch::Partial;
    size_t p = at + head.size();
    while (p < s.size() && s[p] == ' ') ++p;
    if (p == s.size()) return TagMatch::Partial;
    for (const std::string_view name : names) {
        const size_t m = std::min(name.size(), s.size() - p);
        if (s.substr(p, m) != name.substr(0, m)) continue;
        if (m < name.size()) return TagMatch::Partial;
        size_t q = p + name.size();
        if (q == s.size()) return TagMatch::Partial;
        if (s[q] == '>') {
            end = q + 1;
            return TagMatch::Full;
        }
        if (!attrs || s[q] != ' ') continue;
        for (bool quoted = false; q < s.size(); ++q) {
            if (s[q] == '"') quoted = !quoted;
            else if (s[q] == '>' && !quoted) {
                end = q + 1;
                return TagMatch::Full;
            }
        }
        return TagMatch::Partial;
    }
    return TagMatch::None;
}

// First tag in `s` from `from` (Partial ones included). npos when there is none.
size_t find_dsml_tag(std::string_view s, size_t from, bool closing, std::initializer_list<std::string_view> names,
                     bool attrs, size_t& end, TagMatch& kind) {
    for (size_t at = s.find('<', from); at != std::string_view::npos; at = s.find('<', at + 1)) {
        kind = dsml_tag_at(s, at, closing, names, attrs, end);
        if (kind != TagMatch::None) return at;
    }
    kind = TagMatch::None;
    return std::string_view::npos;
}

// `key="value"` in a DSML tag. `present` reports whether the attribute is there at all.
std::string dsml_attr(std::string_view tag, std::string_view key, bool* present = nullptr) {
    for (size_t i = tag.find(key); i != std::string_view::npos; i = tag.find(key, i + 1)) {
        if (i == 0 || tag[i - 1] != ' ' || tag.substr(i + key.size(), 2) != "=\"") continue;
        const size_t v = i + key.size() + 2, q = tag.find('"', v);
        if (q == std::string_view::npos) break;
        if (present) *present = true;
        return std::string(tag.substr(v, q - v));
    }
    if (present) *present = false;
    return "";
}

// One `<｜DSML｜ invoke name="...">` ... (up to, not including, its closing tag). Parameters keep the order the model
// wrote them in. string="true": the text as is; string="false": JSON; no string attribute: typed by the schema.
bool parse_dsml_invoke(std::string_view body, const std::unordered_map<std::string, ToolParamSchema>& schemas,
                       ParsedToolCall& out) {
    size_t end = 0;
    TagMatch kind;
    const size_t at = find_dsml_tag(body, 0, false, {"invoke"}, true, end, kind);
    if (at == std::string_view::npos || kind != TagMatch::Full || !is_all_ascii_ws(std::string(body.substr(0, at)))) return false;
    const std::string name = dsml_attr(body.substr(at, end - at), "name");
    if (name.empty()) return false;
    const auto sit = schemas.find(name);
    JsonVal args;
    args.type = JsonVal::Object;
    for (size_t cur = end;;) {
        size_t pend = 0;
        const size_t p = find_dsml_tag(body, cur, false, {"parameter"}, true, pend, kind);
        if (p == std::string_view::npos) {
            if (!is_all_ascii_ws(std::string(body.substr(cur)))) return false;
            break;
        }
        if (kind != TagMatch::Full || !is_all_ascii_ws(std::string(body.substr(cur, p - cur)))) return false;
        size_t cend = 0;
        const size_t c = find_dsml_tag(body, pend, true, {"parameter"}, false, cend, kind);
        if (c == std::string_view::npos || kind != TagMatch::Full) return false;
        const std::string_view tag = body.substr(p, pend - p);
        const std::string pname = dsml_attr(tag, "name");
        bool has_string = false;
        const std::string string_attr = dsml_attr(tag, "string", &has_string);
        const std::string raw(body.substr(pend, c - pend));
        std::string declared;
        if (sit != schemas.end()) {
            const auto pit = sit->second.param_types.find(pname);
            if (pit != sit->second.param_types.end()) declared = pit->second;
        }
        JsonVal v;
        if (has_string && string_attr == "true") {
            v.type = JsonVal::String;
            v.str = raw;
        } else if (!(has_string && string_attr == "false" &&
                     JsonParser::try_parse_strict(raw, v, false, JsonParser::Order::All))) {
            v = coerce_tool_param_value(raw, declared);
        }
        if (!pname.empty()) {
            if (!args.obj.count(pname)) args.key_order.push_back(pname);
            args.obj[pname] = std::move(v);
        }
        cur = cend;
    }
    out.name = name;
    out.arguments_json = json_stringify_ordered(args);
    return true;
}

class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(const std::unordered_map<std::string, ToolParamSchema>& schemas,
                                  ToolFormat format = ToolFormat::Qwen)
        : schemas_(schemas), format_(format),
          open_(format == ToolFormat::Gemma ? "<|tool_call>" : format == ToolFormat::GemmaLegacy ? "<|call>" : "<tool_call>"),
          close_(format == ToolFormat::Gemma ? "<tool_call|>" : format == ToolFormat::GemmaLegacy ? "<call|>" : "</tool_call>") {
        if (format_ == ToolFormat::MuseAtem) {
            for (const auto& [name, sc] : schemas_) muse_schemas_[name] = sc.param_types;
            muse_parser_ = std::make_unique<xe2::MuseAtemStreamParser>(&muse_schemas_);
        }
    }

    // Enable after consuming the template's synthetic tool_choice prefix. Only
    // generated control tokens can frame a call from here on.
    void use_qwen_controls(const Tokenizer& tok) {
        const auto open = tok.token_to_id(open_), close = tok.token_to_id(close_);
        if (open < 0 || close < 0 || !tok.is_special_token(open) || !tok.is_special_token(close)) return;
        open_id_ = open;
        close_id_ = close;
        visible_bytes_ = received_bytes_;
    }

    // Stop strings can delay or split a tag. Mark its end in visible UTF-8 bytes
    // before filtering and consume it only once all its bytes cleared the filter.
    void note_visible_token(int32_t id, std::string_view piece) {
        if (open_id_ < 0) return;
        visible_bytes_ += piece.size();
        if ((id == open_id_ && piece.ends_with(open_)) || (id == close_id_ && piece.ends_with(close_))) {
            if (next_control_ == control_ends_.size()) {
                control_ends_.clear();
                next_control_ = 0;
            }
            control_ends_.push_back(visible_bytes_);
        }
    }

    ToolParseOut push(const std::string& text) {
        ToolParseOut out;
        if (text.empty()) return out;
        if (format_ == ToolFormat::MuseAtem) {
            auto mo = muse_parser_->push(text);
            out.content = std::move(mo.content);
            for (auto& mc : mo.calls) {
                ParsedToolCall tc;
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                tc.name = std::move(mc.name);
                tc.arguments_json = std::move(mc.arguments_json);
                out.calls.push_back(std::move(tc));
            }
            return out;
        }
        hold_ += text;
        if (format_ == ToolFormat::DeepSeekDsml) {
            push_dsml(out);
            return out;
        }
        if (format_ == ToolFormat::MistralV15) {
            push_mistral_v15(out);
            return out;
        }
        const bool gemma = format_ == ToolFormat::Gemma || format_ == ToolFormat::GemmaLegacy;
        received_bytes_ += text.size();

        while (true) {
            if (!in_call_) {
                size_t pos = open_id_ >= 0 ? find_control(open_) : hold_.find(open_);
                if (pos != std::string::npos) {
                    std::string pre = hold_.substr(0, pos);
                    if (!pre.empty() && !(next_index_ > 0 && is_all_ascii_ws(pre))) {
                        out.content += pre;
                    }
                    hold_.erase(0, pos + open_.size());
                    in_call_ = true;
                    continue;
                }
                size_t keep = 0;
                for (size_t k = std::min(hold_.size(), open_.size() - 1); k > 0; --k) {
                    if (hold_.compare(hold_.size() - k, k, open_, 0, k) == 0) { keep = k; break; }
                }
                // Also hold whitespace before a partial second opener. A stop
                // filter can split the tag even if it was a single control ID.
                if (next_index_ > 0 && is_all_ascii_ws(std::string_view(hold_).substr(0, hold_.size() - keep))) break;
                if (hold_.size() > keep) {
                    out.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            } else {
                size_t pos = gemma ? xe2::find_gemma_call_end(hold_, close_)
                           : format_ == ToolFormat::Glm ? hold_.find(close_)
                           : open_id_ >= 0 ? find_control(close_) : find_text_close();
                if (pos != std::string::npos) {
                    std::string body = hold_.substr(0, pos);
                    hold_.erase(0, pos + close_.size());
                    in_call_ = false;
                    ParsedToolCall tc;
                    const bool valid = gemma
                        ? xe2::parse_gemma_tool_call(body, tc.name, tc.arguments_json) && schemas_.contains(tc.name)
                        : format_ == ToolFormat::Glm ? parse_glm_tool_call_body(body, schemas_, tc)
                                                     : parse_tool_call_body(body, schemas_, tc);
                    if (valid) {
                        tc.index = next_index_++;
                        tc.id = make_tool_call_id();
                        out.calls.push_back(std::move(tc));
                    } else {
                        out.content += open_ + body + close_;
                    }
                    continue;
                }
                break;
            }
        }
        return out;
    }

    ToolParseOut finish(bool length_limited = false) {
        ToolParseOut out;
        if (format_ == ToolFormat::MuseAtem) {
            auto mo = muse_parser_->finish(length_limited);
            out.content = std::move(mo.content);
            for (auto& mc : mo.calls) {
                ParsedToolCall tc;
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                tc.name = std::move(mc.name);
                tc.arguments_json = std::move(mc.arguments_json);
                out.calls.push_back(std::move(tc));
            }
            return out;
        }
        if (format_ == ToolFormat::DeepSeekDsml) {
            finish_dsml(out);
            return out;
        }
        if (format_ == ToolFormat::MistralV15) {
            finish_mistral_v15(out);
            return out;
        }
        if (in_call_) {
            ParsedToolCall tc;
            // Recover only a complete XML function when the model omitted the outer closing tag.
            if (format_ == ToolFormat::Qwen && parse_xml_tool_call(ascii_trim(hold_), schemas_, tc)) {
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                out.calls.push_back(std::move(tc));
            } else if (!(length_limited && format_ == ToolFormat::Qwen)) {
                out.content += open_ + hold_;
            }
            hold_.clear();
            in_call_ = false;
        } else if (!hold_.empty()) {
            if (!(next_index_ > 0 && is_all_ascii_ws(hold_))) {
                out.content += hold_;
            }
            hold_.clear();
        }
        return out;
    }

private:
    // DSML: text before a calls block is content, without the whitespace the template writes before the block
    // ("\n\n<｜DSML｜ calls>"), so a client that sends the reply back re-renders the same prompt. Each invoke becomes a
    // tool call as soon as its closing tag arrives.
    void push_dsml(ToolParseOut& out) {
        while (true) {
            if (!in_call_) {
                size_t end = 0;
                TagMatch kind;
                const size_t at = find_dsml_tag(hold_, 0, false, {"calls", "function_calls"}, false, end, kind);
                if (at != std::string::npos && kind == TagMatch::Full) {
                    std::string pre = hold_.substr(0, at);
                    size_t text_end = pre.size();
                    while (text_end > 0 && is_all_ascii_ws(std::string(1, pre[text_end - 1]))) --text_end;
                    emit_dsml_text(out, pre.substr(0, text_end));
                    open_ = pre.substr(text_end) + hold_.substr(at, end - at);
                    hold_.erase(0, end);
                    in_call_ = true;
                    block_out_ = 0;
                    continue;
                }
                // Hold a partial open tag and the whitespace before it (or trailing whitespace that may precede one).
                size_t keep = at == std::string::npos ? hold_.size() : at;
                while (keep > 0 && is_all_ascii_ws(std::string(1, hold_[keep - 1]))) --keep;
                emit_dsml_text(out, hold_.substr(0, keep));
                hold_.erase(0, keep);
                return;
            }
            size_t iend = 0, cend = 0;
            TagMatch ikind, ckind;
            const size_t ic = find_dsml_tag(hold_, 0, true, {"invoke"}, false, iend, ikind);
            const size_t cc = find_dsml_tag(hold_, 0, true, {"calls", "function_calls"}, false, cend, ckind);
            if (ic != std::string::npos && ikind == TagMatch::Full && (cc == std::string::npos || ic < cc)) {
                ParsedToolCall tc;
                if (parse_dsml_invoke(std::string_view(hold_).substr(0, ic), schemas_, tc)) {
                    tc.index = next_index_++;
                    tc.id = make_tool_call_id();
                    out.calls.push_back(std::move(tc));
                } else {
                    out.content += (block_out_ == 0 ? open_ : "") + hold_.substr(0, iend);
                }
                ++block_out_;
                hold_.erase(0, iend);
                continue;
            }
            if (cc != std::string::npos && ckind == TagMatch::Full && (ic == std::string::npos || cc < ic)) {
                const std::string rest = hold_.substr(0, cc);
                if (!is_all_ascii_ws(rest)) out.content += (block_out_ == 0 ? open_ : "") + rest + hold_.substr(cc, cend - cc);
                hold_.erase(0, cend);
                in_call_ = false;
                continue;
            }
            return;
        }
    }

    void emit_dsml_text(ToolParseOut& out, const std::string& text) {
        if (text.empty() || (next_index_ > 0 && is_all_ascii_ws(text))) return;
        out.content += text;
    }

    // End of output: a calls block cut short keeps the invokes that closed; anything else left is content.
    void finish_dsml(ToolParseOut& out) {
        if (in_call_) {
            const size_t start = hold_.find_first_not_of(" \t\r\n");
            size_t end = 0;
            const bool cut_close = start != std::string::npos &&
                                   dsml_tag_at(hold_, start, true, {"calls", "function_calls"}, false, end) == TagMatch::Partial;
            if (start != std::string::npos && !cut_close) out.content += (block_out_ == 0 ? open_ : "") + hold_;
            else if (block_out_ == 0) out.content += open_;
        } else {
            emit_dsml_text(out, hold_);
        }
        hold_.clear();
        in_call_ = false;
    }

    // Mistral v15 tool-call parser: [TOOL_CALLS]name[ARGS]{json_object} (optionally repeated).
    static size_t find_complete_json_object_end(const std::string& s, size_t start) {
        size_t i = start;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] != '{') return std::string::npos;
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (esc) { esc = false; }
                else if (c == '\\') { esc = true; }
                else if (c == '"') { in_str = false; }
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') {
                    if (--depth == 0) return i + 1;
                }
            }
        }
        return std::string::npos;
    }

    size_t find_control(std::string_view tag) {
        while (next_control_ < control_ends_.size() && control_ends_[next_control_] <= received_bytes_) {
            const size_t end = control_ends_[next_control_++];
            const size_t base = received_bytes_ - hold_.size();
            if (end >= base + tag.size() && std::string_view(hold_).substr(0, end - base).ends_with(tag))
                return end - base - tag.size();
        }
        return std::string::npos;
    }

    void push_mistral_v15(ToolParseOut& out) {
        static constexpr std::string_view kCalls = "[TOOL_CALLS]";
        static constexpr std::string_view kArgs = "[ARGS]";
        while (true) {
            if (!in_call_) {
                size_t pos = hold_.find(kCalls);
                if (pos != std::string::npos) {
                    std::string pre = hold_.substr(0, pos);
                    if (!pre.empty() && !(next_index_ > 0 && is_all_ascii_ws(pre))) out.content += pre;
                    hold_.erase(0, pos + kCalls.size());
                    in_call_ = true;
                    continue;
                }
                if (next_index_ > 0 && is_all_ascii_ws(hold_)) break;
                size_t keep = 0;
                for (size_t k = std::min(hold_.size(), kCalls.size() - 1); k > 0; --k) {
                    if (hold_.compare(hold_.size() - k, k, kCalls.data(), k) == 0) { keep = k; break; }
                }
                if (hold_.size() > keep) {
                    out.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            }
            size_t args_pos = hold_.find(kArgs);
            if (args_pos == std::string::npos) break;
            size_t json_start = args_pos + kArgs.size();
            size_t json_end = find_complete_json_object_end(hold_, json_start);
            if (json_end == std::string::npos) break;
            std::string name_raw = ascii_trim(hold_.substr(0, args_pos));
            std::string call_id;
            size_t cid_pos = name_raw.find("[CALL_ID]");
            if (cid_pos != std::string::npos) {
                call_id = ascii_trim(name_raw.substr(cid_pos + 9));
                name_raw = ascii_trim(name_raw.substr(0, cid_pos));
            }
            std::string args_raw = ascii_trim(hold_.substr(json_start, json_end - json_start));
            JsonVal parsed;
            bool ok = !name_raw.empty() &&
                      JsonParser::try_parse_strict(args_raw, parsed, false, JsonParser::Order::All) &&
                      parsed.type == JsonVal::Object;
            if (ok) {
                ParsedToolCall tc;
                tc.index = next_index_++;
                tc.id = call_id.empty() ? make_tool_call_id() : std::move(call_id);
                tc.name = std::move(name_raw);
                tc.arguments_json = json_stringify_ordered(parsed);
                out.calls.push_back(std::move(tc));
            } else {
                out.content += std::string(kCalls) + hold_.substr(0, json_end);
            }
            hold_.erase(0, json_end);
            in_call_ = false;
        }
    }

    void finish_mistral_v15(ToolParseOut& out) {
        if (in_call_) {
            out.content += "[TOOL_CALLS]" + hold_;
        } else if (!hold_.empty() && !(next_index_ > 0 && is_all_ascii_ws(hold_))) {
            out.content += hold_;
        }
        hold_.clear();
        in_call_ = false;
    }

    // Text-only tokenizers and direct parser users have no control IDs. Ignore
    // close spellings inside quoted JSON strings or an unfinished XML parameter.
    size_t find_text_close() const {
        const std::string_view text = hold_;
        size_t pos = text.find(close_);
        if (pos == text.npos) return pos;
        const size_t start = text.find_first_not_of(" \t\r\n");
        if (text.substr(start).starts_with('{')) {
            bool quoted = false;
            for (size_t i = start; i < text.size(); ++i) {
                if (quoted && text[i] == '\\') ++i;
                else if (quoted && (text[i] == '\r' || text[i] == '\n')) return pos; // malformed string
                else if (text[i] == '"') {
                    quoted = !quoted;
                    // A broken string can run into the first key of the next
                    // call. A real end quote must be followed by JSON punctuation.
                    if (!quoted && i > pos) {
                        const size_t next = text.find_first_not_of(" \t\r\n", i + 1);
                        if (next != text.npos && std::string_view(":,]}").find(text[next]) == text.npos) return pos;
                    }
                } else if (!quoted && text.substr(i).starts_with(close_)) return i;
            }
            return text.npos;
        }
        if (!text.substr(start).starts_with("<function=")) return pos;
        while (pos != text.npos) {
            const size_t param = text.rfind("<parameter=", pos);
            if (param == text.npos || text.substr(param, pos - param).find("</parameter>") != text.npos) break;
            const size_t next = text.find(close_, pos + close_.size());
            if (text.find(open_, pos + close_.size()) < next) break; // next call after a truncated parameter
            pos = next;
        }
        return pos;
    }

    int32_t open_id_ = -1, close_id_ = -1;
    size_t visible_bytes_ = 0, received_bytes_ = 0, next_control_ = 0;
    std::vector<size_t> control_ends_;
    const std::unordered_map<std::string, ToolParamSchema>& schemas_;
    ToolFormat format_;
    std::string open_, close_; // DSML: open_ is the calls tag as the model wrote it, with the whitespace before it
    bool in_call_ = false;
    std::string hold_;
    int next_index_ = 0;
    int block_out_ = 0; // DSML: invokes of the open calls block already returned (as calls, or as text)
    xe2::MuseAtemSchemaMap muse_schemas_;
    std::unique_ptr<xe2::MuseAtemStreamParser> muse_parser_;
};

// Families whose chat template renders OpenAI tools and whose output the tool-call parser understands.
bool family_supports_tools(const std::string& model_family, const Tokenizer& tok) {
    return tok.supports_tool_calling(model_family);
}

bool parse_tools_and_choice(const JsonVal& jbody,
                            bool is_chat,
                            const std::string& model_family,
                            const Tokenizer& tok,
                            ChatTemplateOptions& chat_opt,
                            std::unordered_map<std::string, ToolParamSchema>& tool_schemas,
                            std::string& err) {
    if (!is_chat) return true;
    tool_schemas.clear();
    chat_opt.tools_json.clear();
    chat_opt.tool_choice_mode.clear();
    chat_opt.tool_choice_name.clear();

    if (jbody.has("tools") && jbody.at("tools").type != JsonVal::Null) {
        const auto& jtools = jbody.at("tools");
        if (jtools.type != JsonVal::Array) {
            err = "'tools' must be an array";
            return false;
        }
        for (size_t i = 0; i < jtools.arr.size(); ++i) {
            const auto& t = jtools.arr[i];
            if (t.type != JsonVal::Object) {
                err = "tools[" + std::to_string(i) + "] must be an object";
                return false;
            }
            if (!t.has("type") || t.at("type").type != JsonVal::String || t.at("type").str != "function") {
                err = "tools[" + std::to_string(i) + "].type must be \"function\"";
                return false;
            }
            if (!t.has("function") || t.at("function").type != JsonVal::Object) {
                err = "tools[" + std::to_string(i) + "].function must be an object";
                return false;
            }
            const auto& fn = t.at("function");
            if (!fn.has("name") || fn.at("name").type != JsonVal::String || fn.at("name").str.empty()) {
                err = "tools[" + std::to_string(i) + "].function.name must be a non-empty string";
                return false;
            }
            if (fn.has("description") && fn.at("description").type != JsonVal::Null && fn.at("description").type != JsonVal::String) {
                err = "tools[" + std::to_string(i) + "].function.description must be a string";
                return false;
            }
            ToolParamSchema schema;
            if (fn.has("parameters") && fn.at("parameters").type != JsonVal::Null) {
                if (fn.at("parameters").type != JsonVal::Object) {
                    err = "tools[" + std::to_string(i) + "].function.parameters must be a JSON Schema object";
                    return false;
                }
                const auto& params = fn.at("parameters");
                if (params.has("properties") && params.at("properties").type == JsonVal::Object) {
                    for (const auto& kv : params.at("properties").obj) {
                        std::string ty = schema_type_of_prop(kv.second);
                        if (!ty.empty()) schema.param_types[kv.first] = std::move(ty);
                    }
                }
            }
            tool_schemas[fn.at("name").str] = std::move(schema);
            chat_opt.tools_json.push_back(json_stringify_py(t));
        }
    }

    if (jbody.has("tool_choice") && jbody.at("tool_choice").type != JsonVal::Null) {
        const auto& tc = jbody.at("tool_choice");
        if (tc.type == JsonVal::String) {
            if (tc.str != "auto" && tc.str != "none" && tc.str != "required") {
                err = "Invalid 'tool_choice': expected \"auto\", \"none\", \"required\", or a function object";
                return false;
            }
            chat_opt.tool_choice_mode = tc.str;
        } else if (tc.type == JsonVal::Object) {
            if (!tc.has("type") || tc.at("type").type != JsonVal::String || tc.at("type").str != "function" ||
                !tc.has("function") || tc.at("function").type != JsonVal::Object ||
                !tc.at("function").has("name") || tc.at("function").at("name").type != JsonVal::String ||
                tc.at("function").at("name").str.empty()) {
                err = "Invalid 'tool_choice' object: expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}";
                return false;
            }
            chat_opt.tool_choice_mode = "function";
            chat_opt.tool_choice_name = tc.at("function").at("name").str;
        } else {
            err = "Invalid 'tool_choice': expected string or object";
            return false;
        }
    }

    if (!chat_opt.tools_json.empty() && !tok.supports_tool_calling(model_family)) {
        err = "Tool calling is unavailable for model family '" + model_family + "'";
        return false;
    }
    if (chat_opt.tool_choice_mode == "none") {
        chat_opt.tools_json.clear();
        tool_schemas.clear();
        return true;
    }

    if ((chat_opt.tool_choice_mode == "required" || chat_opt.tool_choice_mode == "function") &&
        chat_opt.tools_json.empty()) {
        err = "'tool_choice' requires a non-empty 'tools' array";
        return false;
    }

    if (chat_opt.tool_choice_mode == "function" &&
        tool_schemas.find(chat_opt.tool_choice_name) == tool_schemas.end()) {
        err = "'tool_choice' references unknown function '" + chat_opt.tool_choice_name + "'";
        return false;
    }


    return true;
}

// True when `s` is strict JSON text in the sense of RFC 8259 for what JsonParser accepts leniently: no unescaped
// control characters inside strings, only the defined escapes (backslash-u with four hex digits) and no duplicate
// object keys. Only such text is kept verbatim for the O11y-1 Flash renderer.
static bool strict_json_text(const std::string& s) {
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        if (!in_str) {
            if (c == '"') in_str = true;
            continue;
        }
        if (c == '"') {
            in_str = false;
        } else if (c < 0x20) {
            return false;
        } else if (c == '\\') {
            if (++i >= s.size()) return false;
            const char e = s[i];
            if (e == 'u') {
                for (int k = 0; k < 4; ++k) {
                    if (++i >= s.size() || !std::isxdigit((unsigned char)s[i])) return false;
                }
            } else if (std::string_view("\"\\/bfnrt").find(e) == std::string_view::npos) {
                return false;
            }
        }
    }
    JsonVal unique;
    return !in_str && JsonParser::try_parse_strict(s, unique, /*unique_fields=*/true);
}

bool parse_message_tool_calls(const JsonVal& jtc_arr, std::vector<ChatToolCall>& out, std::string& err) {
    if (jtc_arr.type != JsonVal::Array) {
        err = "tool_calls must be an array";
        return false;
    }
    for (size_t i = 0; i < jtc_arr.arr.size(); ++i) {
        const auto& item = jtc_arr.arr[i];
        if (item.type != JsonVal::Object) {
            err = "tool_calls[" + std::to_string(i) + "] must be an object";
            return false;
        }
        ChatToolCall tc;
        if (item.has("id") && item.at("id").type == JsonVal::String) {
            tc.id = item.at("id").str;
        }
        const JsonVal* fn = &item;
        if (item.has("function") && item.at("function").type == JsonVal::Object) {
            fn = &item.at("function");
        }
        if (!fn->has("name") || fn->at("name").type != JsonVal::String || fn->at("name").str.empty()) {
            err = "tool_calls[" + std::to_string(i) + "].function.name must be a non-empty string";
            return false;
        }
        tc.name = fn->at("name").str;
        if (!fn->has("arguments") || fn->at("arguments").type == JsonVal::Null) {
            tc.arguments_json = "{}";
        } else if (fn->at("arguments").type == JsonVal::Object) {
            tc.arguments_json = json_stringify_ordered(fn->at("arguments"));
        } else if (fn->at("arguments").type == JsonVal::String) {
            std::string astr = ascii_trim(fn->at("arguments").str);
            if (astr.empty()) {
                tc.arguments_json = "{}";
            } else {
                JsonVal parsed;
                if (!JsonParser::try_parse_strict(astr, parsed, false, JsonParser::Order::All) || parsed.type != JsonVal::Object) {
                    err = "tool_calls[" + std::to_string(i) + "].function.arguments must be a valid JSON object string";
                    return false;
                }
                tc.arguments_json = json_stringify_ordered(parsed);
                // The O11y-1 Flash template passes a string `arguments` through as text (numbers such as 1.0 or
                // 1e2 and escapes stay as written), so keep the client text, compacted outside strings, for that
                // renderer when it is strict JSON. Otherwise (control characters, invalid escapes, duplicate keys)
                // it renders the re-serialized arguments_json above, like every other path.
                const bool keep_raw = strict_json_text(astr);
                std::string compact;
                compact.reserve(astr.size());
                bool in_s = false, esc = false;
                for (char ch : astr) {
                    if (in_s) {
                        compact.push_back(ch);
                        if (esc) esc = false;
                        else if (ch == '\\') esc = true;
                        else if (ch == '"') in_s = false;
                    } else if (ch == '"') {
                        compact.push_back(ch);
                        in_s = true;
                    } else if (ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') {
                        compact.push_back(ch);
                    }
                }
                if (keep_raw) tc.arguments_raw = std::move(compact);
            }
        } else {
            err = "tool_calls[" + std::to_string(i) + "].function.arguments must be a JSON string or object";
            return false;
        }
        out.push_back(std::move(tc));
    }
    return true;
}

std::string format_tool_call_json(const ParsedToolCall& tc, bool include_index) {
    std::string out = "{";
    if (include_index) out += "\"index\":" + std::to_string(tc.index) + ",";
    out += "\"id\":" + json_escape(tc.id) +
           ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(tc.name) +
           ",\"arguments\":" + json_escape(tc.arguments_json) + "}}";
    return out;
}

// Message content -> text or multimodal parts. On failure returns false with a client-facing reason.
bool extract_message_content(const JsonVal& content_val, bool vision_enabled,
                             const HttpServerConfig::VisionProbeFn& vision_probe,
                             ChatMessage& msg, std::vector<RequestImage>& images, std::string& err) {
    if (content_val.type == JsonVal::String) {
        msg.content = content_val.str;
        return true;
    }
    if (content_val.type == JsonVal::Array) {
        bool has_image = false;
        std::vector<ChatContentPart> parts;
        auto push_text = [&](const std::string& t) {
            msg.content += t;
            if (!t.empty()) {
                if (!parts.empty() && parts.back().kind == ChatContentPart::Kind::Text) {
                    parts.back().text += t;
                } else {
                    parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, t, 0});
                }
            }
        };
        for (const auto& part : content_val.arr) {
            if (part.type == JsonVal::String) {
                push_text(part.str);
                continue;
            }
            if (part.type == JsonVal::Object) {
                if (part.has("type") && part.at("type").type == JsonVal::String) {
                    const std::string& ty = part.at("type").str;
                    if (ty == "image_url") {
                        if (!vision_enabled || !vision_probe) {
                            err = "Chat content part type 'image_url' is not supported (this server is text only)";
                            return false;
                        }
                        std::string_view url;
                        if (part.has("image_url")) {
                            const auto& iu = part.at("image_url");
                            if (iu.type == JsonVal::String) url = iu.str;
                            else if (iu.type == JsonVal::Object && iu.has("url") && iu.at("url").type == JsonVal::String) {
                                url = iu.at("url").str;
                            }
                        }
                        if (url.empty()) {
                            err = "image_url content part requires a non-empty 'image_url.url' string";
                            return false;
                        }
                        RequestImage img;
                        if (!xe2::vision::parse_image_data_uri(url, img.bytes, err)) return false;
                        if (!vision_probe(img.bytes.data(), img.bytes.size(),
                                          img.grid_h, img.grid_w, img.num_tokens, err)) {
                            return false;
                        }
                        img.content_hash = xe2::vision::hash_bytes_fnv1a64(img.bytes.data(), img.bytes.size());
                        images.push_back(std::move(img));
                        parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", images.back().num_tokens});
                        has_image = true;
                        continue;
                    }
                    if (ty != "text" && ty != "refusal") {
                        err = "Chat content part type '" + ty.substr(0, 32) + "' is not supported (this server is text only)";
                        return false;
                    }
                    if (ty == "refusal" && part.has("refusal") && part.at("refusal").type == JsonVal::String) {
                        push_text(part.at("refusal").str);
                        continue;
                    }
                }
                if (part.has("text") && part.at("text").type == JsonVal::String) push_text(part.at("text").str);
            }
        }
        if (has_image) msg.parts = std::move(parts);
        return true;
    }
    return true;
}

// Scalar request knobs. Absent and null mean "use the default"; any other JSON type is a client bug
// and is refused. Falling back to the default hid it: "stream":"true" returned a plain body and
// "max_tokens":"64" generated up to the context limit.
bool read_optional_bool(const JsonVal& obj, const char* key, bool& out, bool& present, std::string& err) {
    present = false;
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return true;
    if (obj.at(key).type != JsonVal::Bool) {
        err = std::string(key) + " must be a boolean";
        return false;
    }
    out = obj.at(key).b;
    present = true;
    return true;
}

bool check_optional_number(const JsonVal& obj, const char* key, std::string& err) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null || obj.at(key).type == JsonVal::Number) return true;
    err = std::string(key) + " must be a number";
    return false;
}

// Resolves a request's thinking controls into chat-template options. Any explicit "off" wins over any
// "on": a client that disables thinking never pays for it because of an effort word, and an effort of
// off/none/false/0 wins over enable_thinking=true.
//   effort source : reasoning_effort > reasoning.effort (OpenRouter style) > chat_template_kwargs.reasoning_effort
//   switch source : enable_thinking > chat_template_kwargs.enable_thinking (JSON booleans only)
bool parse_thinking_options(const JsonVal& body, bool default_thinking, ThinkEffort default_effort,
                            ChatTemplateOptions& opt, std::string& err,
                            bool default_effort_explicit = false, bool default_effort_medium = false) {
    if (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type != JsonVal::Null &&
        body.at("chat_template_kwargs").type != JsonVal::Object) {
        err = "chat_template_kwargs must be an object";
        return false;
    }
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* eff = nullptr;
    if (body.has("reasoning_effort") && body.at("reasoning_effort").type != JsonVal::Null) {
        eff = &body.at("reasoning_effort");
    } else if (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object &&
               body.at("reasoning").has("effort") && body.at("reasoning").at("effort").type != JsonVal::Null) {
        eff = &body.at("reasoning").at("effort");
    } else if (ctk && ctk->has("reasoning_effort") && ctk->at("reasoning_effort").type != JsonVal::Null) {
        eff = &ctk->at("reasoning_effort");
    }

    bool eff_off = false;
    bool eff_on = false;
    bool is_explicit = default_effort_explicit;
    bool is_medium = default_effort_medium;
    int numeric_effort = 0;
    ThinkEffort level = (default_effort == ThinkEffort::Off) ? ThinkEffort::High : default_effort;
    if (eff) {
        if (eff->type == JsonVal::Bool) {
            if (eff->b) eff_on = true; else eff_off = true;
        } else if (eff->type == JsonVal::Number) {
            if (eff->num == 0.0) {
                eff_off = true;
            } else if (std::isfinite(eff->num) && eff->num >= 1.0 && eff->num <= 100.0 && std::floor(eff->num) == eff->num) {
                eff_on = true;
                numeric_effort = static_cast<int>(eff->num);
                level = (numeric_effort <= 50) ? ThinkEffort::Low
                      : (numeric_effort >= 90) ? ThinkEffort::XHigh
                                               : ThinkEffort::High;
            } else {
                err = "reasoning_effort numeric value must be 0 or an integer in [1, 100]";
                return false;
            }
        } else if (eff->type == JsonVal::String) {
            std::string k = to_lower_ascii(eff->str);
            size_t a = k.find_first_not_of(" \t\r\n"), b = k.find_last_not_of(" \t\r\n");
            k = (a == std::string::npos) ? "" : k.substr(a, b - a + 1);
            if (k == "off" || k == "none" || k == "false" || k == "0" || k == "disabled") { eff_off = true; is_explicit = true; is_medium = false; }
            else if (k == "minimal" || k == "low") { eff_on = true; level = ThinkEffort::Low; is_explicit = true; is_medium = false; }
            else if (k == "medium") { eff_on = true; level = ThinkEffort::High; is_explicit = true; is_medium = true; }
            else if (k == "high") { eff_on = true; level = ThinkEffort::High; is_explicit = true; is_medium = false; }
            else if (k == "xhigh" || k == "max" || k == "ultra") { eff_on = true; level = ThinkEffort::XHigh; is_explicit = true; is_medium = false; }
            else if (!k.empty() && std::all_of(k.begin(), k.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; })) {
                int v = 0;
                bool overflow = false;
                for (char ch : k) {
                    v = v * 10 + (ch - '0');
                    if (v > 100) { overflow = true; break; }
                }
                if (overflow || v < 1 || v > 100) {
                    err = "reasoning_effort numeric value must be 0 or an integer in [1, 100]";
                    return false;
                }
                eff_on = true;
                is_explicit = true;
                is_medium = false;
                numeric_effort = v;
                level = (numeric_effort <= 50) ? ThinkEffort::Low
                      : (numeric_effort >= 90) ? ThinkEffort::XHigh
                                               : ThinkEffort::High;
            }
            // anything else ("auto", "default", unknown) carries no signal: the switch decides
        }
    }

    bool have_et = false;
    bool et = false;
    // A string such as "false" used to be ignored, which left thinking ON for a client that asked it off.
    if (!read_optional_bool(body, "enable_thinking", et, have_et, err)) return false;
    if (!have_et && ctk && !read_optional_bool(*ctk, "enable_thinking", et, have_et, err)) return false;

    bool thinking;
    if (eff_off) thinking = false;
    else if (have_et) thinking = et;
    else if (eff_on) thinking = true;
    else thinking = default_thinking && (default_effort != ThinkEffort::Off);

    opt.enable_thinking = thinking;
    opt.effort = thinking ? level : ThinkEffort::Off;
    opt.effort_explicit = thinking && is_explicit;
    opt.is_medium_effort = thinking && is_medium;
    opt.effort_numeric = thinking ? numeric_effort : 0;
    if (ctk) {
        bool preserve = false, have_preserve = false;
        if (!read_optional_bool(*ctk, "preserve_thinking", preserve, have_preserve, err)) return false;
        if (have_preserve) opt.preserve_thinking = preserve;
    }
    return true;
}

constexpr double kMaxTemperature = 2.0;

std::string json_number_text(const JsonVal& v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", v.num);
    return buf;
}

// Applies per-request sampling overrides. Returns false (with a client-facing reason) on values the
// sampler could not honour, instead of silently substituting a different distribution.
bool parse_sampling_overrides(const JsonVal& body, const xe2::SamplingParams& defaults, xe2::SamplingParams& s,
                              std::string& err, size_t vocab_size, int model_card_top_k = 0) {
    s = defaults;
    for (const char* key : {"temperature", "top_p", "top_k", "seed"}) {
        if (!check_optional_number(body, key, err)) return false;
    }
    // Ranges of the OpenAI API (Responses shares them); the Messages adapter narrows temperature to 0..1.
    // A value outside them used to be clamped, so a client typo changed the distribution without a word.
    if (body.has("temperature") && body.at("temperature").type == JsonVal::Number) {
        const double t = body.at("temperature").as_double(defaults.temperature);
        if (!(t >= 0.0 && t <= kMaxTemperature)) {
            err = "temperature must be between 0 and 2 (got " + json_number_text(body.at("temperature")) + ")";
            return false;
        }
        s.temperature = (float)t;
        if (s.temperature == 0.0f) {
            s.top_k = 0;
            s.top_p = 1.0f;
        }
    }
    if (body.has("top_p") && body.at("top_p").type == JsonVal::Number) {
        const double p = body.at("top_p").as_double(defaults.top_p);
        if (!(p >= 0.0 && p <= 1.0)) {
            err = "top_p must be between 0 and 1 (got " + json_number_text(body.at("top_p")) + ")";
            return false;
        }
        // Both nucleus filters keep the first candidate before testing the cumulative mass.
        // Zero therefore selects just the best token, even with an unrestricted vocabulary.
        s.top_p = (float)p;
    }
    const bool explicit_top_k = body.has("top_k") && body.at("top_k").type == JsonVal::Number;
    if (explicit_top_k) {
        int64_t k = body.at("top_k").as_int(defaults.top_k);
        // Out-of-int values used to wrap through the (int) cast (2^32 became 0 = "disabled").
        if (k < 0) k = 0;
        if (k > 2147483647LL) k = 2147483647LL;
        s.top_k = (int)k;
    } else if (s.temperature > 0.0f && s.top_k == 0 && model_card_top_k > 0) {
        // OpenAI clients omit top_k; inherit the model-card top_k when sampling is enabled and the
        // server default had top_k=0 (e.g. started with --greedy), never altering explicit top_k=0.
        s.top_k = model_card_top_k;
    }
    if (!xe2::parse_sampling_filters(body, s, err, vocab_size)) return false;
    if (body.has("typical_p") && body.at("typical_p").type != JsonVal::Null) {
        if (body.at("typical_p").type != JsonVal::Number || !std::isfinite(body.at("typical_p").as_double(1.0))) {
            err = "typical_p must be a finite number";
            return false;
        }
        if (std::fabs(body.at("typical_p").as_double(1.0) - 1.0) > 1e-6) {
            err = "typical_p is not supported by xe-serve (omit or pass 1.0)";
            return false;
        }
    }
    if (body.has("seed") && body.at("seed").type == JsonVal::Number) {
        s.seed = (uint64_t)body.at("seed").as_int((int64_t)defaults.seed);
    } else {
        auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        s.seed = (uint64_t)now ^ 0x9E3779B97F4A7C15ULL;
    }
    return true;
}

// Every generated piece is scanned against every stop string on the backend's token callback, so an
// unbounded list is an unbounded per-token cost for the whole scheduler, and a long stop string holds
// output back until that many bytes exist. Both are capped.
constexpr size_t kMaxStopStrings = 16;
constexpr size_t kMaxStopStringBytes = 1024;

bool parse_stop_strings(const JsonVal& body, std::vector<std::string>& stops, std::string& err) {
    stops.clear();
    if (!body.has("stop") || body.at("stop").type == JsonVal::Null) return true;
    const auto& sv = body.at("stop");
    const std::vector<JsonVal> single = {sv};
    if (sv.type != JsonVal::String && sv.type != JsonVal::Array) {
        err = "stop must be a string or an array of strings";
        return false;
    }
    const auto& items = sv.type == JsonVal::Array ? sv.arr : single;
    if (items.size() > kMaxStopStrings) {
        err = "stop accepts at most " + std::to_string(kMaxStopStrings) + " strings";
        return false;
    }
    for (const auto& item : items) {
        if (item.type != JsonVal::String) {
            err = "stop must be a string or an array of strings";
            return false;
        }
        if (item.str.size() > kMaxStopStringBytes) {
            err = "each stop string must be at most " + std::to_string(kMaxStopStringBytes) + " bytes";
            return false;
        }
        if (!item.str.empty()) stops.push_back(item.str);
    }
    return true;
}

std::string build_timings_json(const GenerateStats& st) {
    // cache_n/processed follow the http_metrics.hpp contract: cached clamped to [0, prompt].
    const int cache_n = st.cached_tokens < 0 ? 0 : std::min(st.cached_tokens, std::max(0, st.prompt_tokens));
    const int new_prompt_toks = std::max(0, st.prompt_tokens - cache_n);
    double pre_tps = (st.prefill_ms > 0.0) ? (1000.0 * (new_prompt_toks > 0 ? new_prompt_toks : st.prompt_tokens) / st.prefill_ms) : 0.0;
    const int decoded = st.decode_tokens();
    double dec_tps = (decoded > 0 && st.decode_ms > 0.0) ? (1000.0 * decoded / st.decode_ms) : 0.0;
    // prompt_n is the llama-server contract: tokens actually processed
    // (prompt_tokens - cached_tokens); the whole prompt is prompt_n + cache_n.
    char buf[768];
    std::string json;
    if (st.spec_drafted > 0) {
        double acc = 100.0 * (double)st.spec_accepted / (double)st.spec_drafted;
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"cache_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
            "\"spec_drafted\":%d,\"spec_accepted\":%d,\"spec_accept_rate\":%.2f,"
            "\"draft_n\":%d,\"draft_n_accepted\":%d",
            new_prompt_toks, cache_n, st.prefill_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_tps,
            st.spec_drafted, st.spec_accepted, acc,
            st.spec_drafted, st.spec_accepted);
        json = buf;
        if (st.spec_batched_steps > 0)
            json += ",\"spec_batched_steps\":" + std::to_string(st.spec_batched_steps);
        if (st.spec_rounds > 0)
            json += ",\"draft_rounds\":" + std::to_string(st.spec_rounds);
    } else {
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"cache_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f",
            new_prompt_toks, cache_n, st.prefill_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_tps);
        json = buf;
    }
    if (st.prefix_result != PrefixCacheResult::Disabled) {
        json += ",\"cache_status\":\"";
        json += prefix_cache_status_str(st.prefix_result);
        json += "\",\"cache_matched\":" + std::to_string(st.cached_tokens);
        if (st.prefix_result == PrefixCacheResult::Miss && st.cache_miss_pos >= 0) {
            json += ",\"cache_miss_pos\":" + std::to_string(st.cache_miss_pos);
            if (!st.cache_miss_reason.empty()) {
                json += ",\"cache_miss_reason\":" + json_escape(st.cache_miss_reason);
            }
        }
    }
    return json + '}';
}

// Holdback filter ensuring stop strings spanning multiple tokens NEVER leak their prefix.
class StopStringFilter {
public:
    explicit StopStringFilter(const std::vector<std::string>& stops) : stops_(stops) {
        for (const auto& s : stops_) max_len_ = std::max(max_len_, s.size());
    }
    bool active() const { return max_len_ > 0; }
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; } // the stop string that ended generation

    // Feeds a piece, returns safe-to-emit prefix (guaranteed not to contain or begin a matched stop string).
    std::string push(const std::string& piece) {
        if (!active() || piece.empty()) return piece;
        buf_ += piece;
        size_t earliest = std::string::npos;
        const std::string* hit = nullptr;
        for (const auto& st : stops_) {
            size_t pos = buf_.find(st);
            if (pos != std::string::npos && pos < earliest) { earliest = pos; hit = &st; }
        }
        if (earliest != std::string::npos) {
            stopped_ = true;
            if (hit) matched_ = *hit;
            std::string safe = buf_.substr(0, earliest);
            buf_.clear();
            return safe;
        }
        size_t hold = max_len_ - 1;
        if (buf_.size() <= hold) return "";
        size_t emit_len = buf_.size() - hold;
        // Back up to a UTF-8 character boundary so multi-byte glyphs are never split across SSE chunks
        while (emit_len > 0 && ((unsigned char)buf_[emit_len] & 0xC0) == 0x80) --emit_len;
        if (emit_len == 0) return "";
        std::string safe = buf_.substr(0, emit_len);
        buf_.erase(0, emit_len);
        return safe;
    }

    std::string finish() {
        std::string rem = std::move(buf_);
        buf_.clear();
        return rem;
    }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    bool stopped_ = false;
    std::string matched_;
    std::string buf_;
};


// ---- shared request pipeline -----------------------------------------------------------------
// Every protocol (chat/completions, Messages, Responses) is validated and rendered through one
// OpenAI-shaped body, and generated through one loop; protocols differ only in how they encode
// the resulting events.

const char* http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

void send_anthropic_error(int fd, int status, const std::string& message, const std::string& cors_origin,
                          const std::string& extra_headers = "") {
    send_http_json(fd, status, http_status_text(status),
                   xe2::anthropic::error_body(xe2::anthropic::error_type_for_status(status), message),
                   cors_origin, /*keep_alive=*/false, extra_headers);
}

void send_openai_error(int fd, int status, const std::string& message, const std::string& type,
                       const std::string& code, const std::string& cors_origin,
                       const std::string& extra_headers = "") {
    send_http_json(fd, status, http_status_text(status), xe2::responses::error_body(message, type, code),
                   cors_origin, /*keep_alive=*/false, extra_headers);
}

// A response ID grants access to its continuation. Use unguessable IDs, including on loopback.
std::string random_response_id() {
    uint8_t bytes[24];
    ssize_t n;
    do { n = ::getrandom(bytes, sizeof(bytes), 0); } while (n < 0 && errno == EINTR);
    if (n != sizeof(bytes)) throw std::runtime_error("Could not allocate a response ID");
    const char* hex = "0123456789abcdef";
    std::string id = "resp_";
    for (uint8_t b : bytes) {
        id += hex[b >> 4];
        id += hex[b & 15];
    }
    return id;
}

struct PreparedChat {
    bool is_chat = true;
    bool stream = false;
    bool include_usage = false;
    ChatTemplateOptions chat_opt;
    std::unordered_map<std::string, ToolParamSchema> tool_schemas;
    bool tools_enabled = false;
    PromptReasoning prompt_reasoning = PromptReasoning::None; // Tokenizer::prompt_reasoning of greq.prompt_ids
    GenerateRequest greq;
};

struct PrepError {
    std::string message;
    bool context_overflow = false; // prompt does not leave room for one generated token
    bool pool_limited = false;     // the limit is the KV pool capacity, not max_seq (message names the remedies)
    int prompt_tokens = 0;
    int context_limit = 0;         // largest accepted prompt length (tokens), set with context_overflow
};

// Token length of a chat prompt's leading system / developer block (system prompt + tool definitions).
// The chat templates encode span by span, so encoding that block alone reproduces an exact token prefix
// of the full prompt; when it does not (other templates), there is no boundary to hand out and this
// returns 0. The engine splits every prefill of the prompt there (qwen4_prefix_cache.hpp), so requests
// that share the block but differ in the user turn restore the Tier-2 prefix-cache state at the split.
static int chat_system_prefix_tokens(const Tokenizer& tok, const std::string& model_family,
                                     const std::vector<ChatMessage>& msgs, const ChatTemplateOptions& opt,
                                     const std::vector<int32_t>& full_ids, int explicit_bp_msg_idx = -1) {
    auto encode_prefix_n = [&](size_t n_msgs) -> int {
        if (n_msgs == 0 || n_msgs >= msgs.size()) return 0;
        ChatTemplateOptions head_opt = opt;
        head_opt.add_generation_prompt = false;
        const std::vector<int32_t> head = tok.encode_chat(
            model_family, std::vector<ChatMessage>(msgs.begin(), msgs.begin() + (ptrdiff_t)n_msgs), head_opt);
        if (head.empty() || head.size() >= full_ids.size()) return 0;
        if (std::memcmp(head.data(), full_ids.data(), head.size() * sizeof(int32_t)) != 0) return 0;
        return (int)head.size();
    };
    if (explicit_bp_msg_idx >= 0 && (size_t)(explicit_bp_msg_idx + 1) < msgs.size()) {
        int bp_tok = encode_prefix_n((size_t)(explicit_bp_msg_idx + 1));
        if (bp_tok > 0) return bp_tok;
    }
    size_t n_sys = 0;
    while (n_sys < msgs.size() && (msgs[n_sys].role == "system" || msgs[n_sys].role == "developer")) ++n_sys;
    return encode_prefix_n(n_sys);
}

// Validates an OpenAI-shaped body and renders its prompt. All failures are client errors (HTTP 400).
// `count_only` stops once the prompt is rendered (token counting needs no generation limits).
struct StructuredVocabCache {
    std::once_flag once;
    std::shared_ptr<const xe2::StructuredVocabulary> vocab;
};

bool prepare_openai_request(const HttpServerConfig& cfg, const Tokenizer& tok, const JsonVal& jbody, bool is_chat,
                            bool count_only, PreparedChat& p, PrepError& e,
                            StructuredVocabCache* vocab_cache = nullptr,
                            bool allow_prompt_ids = true, bool allow_empty_prompt = false,
                            Tokenizer::ChatReuse* reuse = nullptr) {
    p.is_chat = is_chat;
    // Options that change the shape of the answer cannot be ignored: n=3 used to return one choice.
    // Only the value that matches what the server does (one plain completion) is accepted.
    for (const char* key : {"n", "best_of"}) {
        if (!jbody.has(key) || jbody.at(key).type == JsonVal::Null) continue;
        const JsonVal& v = jbody.at(key);
        if (v.type != JsonVal::Number || !v.is_int || v.i64 != 1) {
            e.message = std::string(key) + " is not supported: xe-serve returns exactly one choice (omit it or pass 1)";
            return false;
        }
    }
    if (!is_chat) {
        if (jbody.has("echo") && jbody.at("echo").type != JsonVal::Null &&
            !(jbody.at("echo").type == JsonVal::Bool && !jbody.at("echo").b)) {
            e.message = "echo is not supported (omit it or pass false)";
            return false;
        }
        if (jbody.has("suffix") && jbody.at("suffix").type != JsonVal::Null) {
            e.message = "suffix is not supported (omit it)";
            return false;
        }
    }
    bool have_flag = false;
    if (!read_optional_bool(jbody, "stream", p.stream, have_flag, e.message)) return false;
    if (jbody.has("stream_options") && jbody.at("stream_options").type != JsonVal::Null) {
        const auto& so = jbody.at("stream_options");
        if (so.type != JsonVal::Object) {
            e.message = "stream_options must be an object";
            return false;
        }
        if (!read_optional_bool(so, "include_usage", p.include_usage, have_flag, e.message)) {
            e.message = "stream_options." + e.message;
            return false;
        }
    }

    p.chat_opt.add_generation_prompt = true;
    if (!parse_thinking_options(jbody, cfg.default_thinking, cfg.default_reasoning_effort, p.chat_opt, e.message,
                                cfg.default_effort_explicit, cfg.default_effort_medium)) return false;
    int req_think_budget = -1;
    if (!xe2::parse_thinking_token_budget(jbody, cfg.default_thinking_token_budget, req_think_budget, e.message)) {
        return false;
    }
    std::string req_think_budget_msg;
    if (!xe2::parse_thinking_budget_message(jbody, cfg.default_thinking_budget_message, req_think_budget_msg, e.message)) {
        return false;
    }
    if (req_think_budget == 0) {
        p.chat_opt.enable_thinking = false;
        p.chat_opt.effort = ThinkEffort::Off;
        p.chat_opt.effort_numeric = 0;
    }
    if (is_chat && jbody.has("functions") && jbody.at("functions").type == JsonVal::Array && !jbody.at("functions").arr.empty()) {
        e.message = "Legacy 'functions' / 'function_call' are not supported by xe-serve; use OpenAI 'tools' / 'tool_choice' instead.";
        return false;
    }
    if (!parse_tools_and_choice(jbody, is_chat, cfg.model_family, tok, p.chat_opt, p.tool_schemas, e.message)) return false;
    p.tools_enabled = is_chat && !p.chat_opt.tools_json.empty();

    GenerateRequest& greq = p.greq;
    if (is_chat) {
        if (!jbody.has("messages") || jbody.at("messages").type != JsonVal::Array || jbody.at("messages").arr.empty()) {
            e.message = "Missing non-empty 'messages' array";
            return false;
        }
        std::vector<ChatMessage> msgs;
        std::vector<std::pair<size_t, size_t>> msg_images; // per message: [first, count) into greq.images
        const auto& jmsgs = jbody.at("messages");
        for (size_t mi = 0; mi < jmsgs.arr.size(); ++mi) {
            const auto& jm = jmsgs.arr[mi];
            if (jm.type != JsonVal::Object || !jm.has("role") || jm.at("role").type != JsonVal::String) {
                e.message = "messages[" + std::to_string(mi) + "] must be an object with a string 'role'";
                return false;
            }
            ChatMessage m;
            m.role = jm.at("role").str;
            // The role name is spliced into control-token scaffolding, so only known roles
            // may pass: anything else could open or close turns of its own.
            if (!Tokenizer::is_supported_role(m.role)) {
                e.message = "Unsupported message role at messages[" + std::to_string(mi) +
                            "]: expected system, user, assistant, tool or developer";
                return false;
            }
            const size_t first_image = greq.images.size();
            if (jm.has("content")) {
                std::string cerr;
                if (!extract_message_content(jm.at("content"), cfg.vision, cfg.vision_probe, m, greq.images, cerr)) {
                    e.message = "messages[" + std::to_string(mi) + "]." + cerr;
                    return false;
                }
            }
            msg_images.emplace_back(first_image, greq.images.size() - first_image);
            if (m.role == "assistant") {
                // Prior-turn reasoning is rendered back into the template; `reasoning` wins
                // over the deprecated `reasoning_content` spelling.
                if (jm.has("reasoning") && jm.at("reasoning").type == JsonVal::String) {
                    m.reasoning = jm.at("reasoning").str;
                } else if (jm.has("reasoning_content") && jm.at("reasoning_content").type == JsonVal::String) {
                    m.reasoning = jm.at("reasoning_content").str;
                }
                if (jm.has("tool_calls") && jm.at("tool_calls").type != JsonVal::Null) {
                    std::string tc_err;
                    if (!parse_message_tool_calls(jm.at("tool_calls"), m.tool_calls, tc_err)) {
                        e.message = "messages[" + std::to_string(mi) + "]." + tc_err;
                        return false;
                    }
                }
            } else if (m.role == "tool") {
                if (jm.has("tool_call_id") && jm.at("tool_call_id").type == JsonVal::String) {
                    m.tool_call_id = jm.at("tool_call_id").str;
                }
                if (jm.has("name") && jm.at("name").type == JsonVal::String) {
                    m.name = jm.at("name").str;
                }
            }
            msgs.push_back(std::move(m));
        }
        if (!count_only && cfg.tool_loop_guard > 0) {
            if (!xe2::ToolLoopGuard::valid_threshold(cfg.tool_loop_guard)) {
                e.message = "tool_loop_guard threshold must be 0 or in [3, 16]";
                return false;
            }
            xe2::ToolLoopGuard hist_guard(cfg.tool_loop_guard, xe2::ToolLoopGuard::Action::Refuse);
            if (const auto trig = hist_guard.check_history(msgs)) {
                e.message = std::string(trig->diagnostic);
                return false;
            }
        }
        int explicit_bp = -1;
        if (jbody.has("_xe_cache_breakpoint_msg_idx") && jbody.at("_xe_cache_breakpoint_msg_idx").type == JsonVal::Number) {
            explicit_bp = (int)jbody.at("_xe_cache_breakpoint_msg_idx").as_int(-1);
        }
        size_t n_sys = 0;
        while (n_sys < msgs.size() && (msgs[n_sys].role == "system" || msgs[n_sys].role == "developer")) ++n_sys;
        const size_t desired_prefix_msgs =
            (explicit_bp >= 0 && (size_t)(explicit_bp + 1) < msgs.size())
                ? (size_t)(explicit_bp + 1)
                : n_sys;
        try {
            int prefix_tokens = 0;
            greq.prompt_ids = tok.encode_chat_with_prefix(cfg.model_family, msgs, p.chat_opt,
                                                          desired_prefix_msgs, &prefix_tokens, reuse);
            if (prefix_tokens == 0 && explicit_bp >= 0 && (size_t)(explicit_bp + 1) < msgs.size() && n_sys > 0 &&
                n_sys != (size_t)(explicit_bp + 1)) {
                prefix_tokens = chat_system_prefix_tokens(tok, cfg.model_family, msgs, p.chat_opt, greq.prompt_ids, -1);
            }
            greq.system_prefix_tokens = prefix_tokens;
        } catch (const std::invalid_argument& ex) {
            e.message = ex.what();
            return false;
        }
        if (!greq.images.empty()) {
            // The vision encoder pairs images with <|image_pad|> runs by position, so images follow the
            // rendered order (tool turns may be reordered to match assistant.tool_calls[].id).
            std::vector<RequestImage> rendered;
            rendered.reserve(greq.images.size());
            for (size_t mi : tok.chat_image_message_order(cfg.model_family, msgs, p.chat_opt)) {
                const auto [first, count] = msg_images[mi];
                for (size_t k = 0; k < count; ++k) rendered.push_back(std::move(greq.images[first + k]));
            }
            greq.images = std::move(rendered);
        }
    } else {
        if (!xe2::parse_completion_prompt(tok, jbody, allow_prompt_ids, greq.prompt_ids, e.message)) {
            return false;
        }
    }
    if (greq.prompt_ids.empty() && !allow_empty_prompt) {
        e.message = "Prompt encoded to 0 tokens";
        return false;
    }
    if (count_only) return xe2::parse_logit_bias(jbody, greq.sampling, e.message, tok.vocab_size());
    // Room for prompt + generation: max_seq, or the unified KV pool when it is smaller. A prompt that
    // cannot prefill is the client's input (HTTP 400 here, before any SSE header), not an engine failure.
    int context = cfg.max_seq;
    if (cfg.kv_pool_capacity_tokens) {
        const int pool = cfg.kv_pool_capacity_tokens();
        if (pool > 0 && pool < context) {
            context = pool;
            e.pool_limited = true;
        }
    }
    if ((int)greq.prompt_ids.size() >= context) {
        e.context_overflow = true;
        e.prompt_tokens = (int)greq.prompt_ids.size();
        e.context_limit = context - 1;
        e.message = e.pool_limited
            ? "Prompt length (" + std::to_string(greq.prompt_ids.size()) + " tokens) does not fit the unified KV pool (capacity " +
                  std::to_string(context) + " tokens, one must stay free to generate" +
                  (cfg.kv_pool_explain ? "; " + cfg.kv_pool_explain((int)greq.prompt_ids.size() + 1) : std::string()) +
                  "); shorten the prompt, start the server with "
                  "--kv-quant int8 or int4, lower --max-concurrent, or raise --kv-pool-mb"
            : "Prompt length (" + std::to_string(greq.prompt_ids.size()) +
                  ") exceeds server max_seq (" + std::to_string(cfg.max_seq) + ")";
        return false;
    }

    int avail = context - (int)greq.prompt_ids.size();
    int64_t max_tok64 = (cfg.default_max_tokens > 0) ? (int64_t)cfg.default_max_tokens : (int64_t)avail;
    greq.max_tokens_defaulted = true;
    if (!check_optional_number(jbody, "max_completion_tokens", e.message) ||
        !check_optional_number(jbody, "max_tokens", e.message)) return false;
    if (jbody.has("max_completion_tokens") && jbody.at("max_completion_tokens").type == JsonVal::Number) {
        max_tok64 = jbody.at("max_completion_tokens").as_int(avail);
        greq.max_tokens_defaulted = false;
    } else if (jbody.has("max_tokens") && jbody.at("max_tokens").type == JsonVal::Number) {
        max_tok64 = jbody.at("max_tokens").as_int(avail);
        greq.max_tokens_defaulted = false;
    }
    if (max_tok64 < 1) {
        e.message = "max_tokens must be >= 1";
        return false;
    }
    greq.max_tokens = (max_tok64 > (int64_t)avail) ? avail : (int)max_tok64;
    if (!parse_sampling_overrides(jbody, cfg.default_sampling, greq.sampling, e.message, tok.vocab_size(),
                                  cfg.model_card_top_k) ||
        !xe2::parse_logprobs(jbody, is_chat, greq.sampling, e.message)) return false;
    if (!parse_stop_strings(jbody, greq.stop_strings, e.message)) return false;
    greq.stop_on_eos = true;
    // Read from the final prompt ids, so chat, completions, Messages, Responses and tool continuations agree.
    p.prompt_reasoning = tok.prompt_reasoning(cfg.model_family, greq.prompt_ids,
                                              is_chat ? tok.chat_tool_choice_prefill(cfg.model_family, p.chat_opt) : "");
    const PromptReasoning prompt_reasoning = p.prompt_reasoning;
    const Tokenizer::ReasoningSplitter rsplit(cfg.model_family, prompt_reasoning);
    greq.thinking_close_id = rsplit.end_tag().empty() ? -1 : tok.token_to_id(rsplit.end_tag());
    // Tool requests: a tool call that starts before </think> (or [/THINK]) also ends the reasoning block (#48).
    {
        const ToolFormat tf = tool_format_for(cfg.model_family, tok);
        if (p.tools_enabled && rsplit.start_tag() == "<think>" && (tf == ToolFormat::Qwen || tf == ToolFormat::Glm)) {
            greq.thinking_tool_call_id = tok.token_to_id("<tool_call>");
        } else if (p.tools_enabled && rsplit.start_tag() == "[THINK]" && tf == ToolFormat::MistralV15) {
            greq.thinking_tool_call_id = tok.token_to_id("[TOOL_CALLS]");
        } else {
            greq.thinking_tool_call_id = -1;
        }
    }
    if (!request_thinking_budget(tok, cfg.model_family, prompt_reasoning, req_think_budget, cfg.thinking_budget_enforced,
                                 greq.thinking_budget, e.message, greq.thinking_tool_call_id, req_think_budget_msg)) return false;
    if (vocab_cache) {
        const bool starts_in_thinking = prompt_reasoning == PromptReasoning::Open;
        try {
            const auto format = xe2::parse_response_format(jbody);
            if (format.grammar) {
                if (p.tools_enabled || !greq.stop_strings.empty())
                    throw std::invalid_argument("structured response_format cannot be combined with tools or stop strings");
                std::call_once(vocab_cache->once, [&] {
                    vocab_cache->vocab = xe2::build_structured_vocabulary(tok);
                });
                const bool inkling = cfg.model_family == "inkling2" || cfg.model_family == "inkling2_loop";
                const int thinking_start = is_chat && inkling && p.chat_opt.enable_thinking &&
                    p.chat_opt.effort != ThinkEffort::Off ? tok.token_to_id(rsplit.start_tag()) : -1;
                // In a pre-closed reasoning prompt the close control token is impossible in the
                // continuation. Structured requests always use full-vocabulary CPU selection, so
                // this veto is exact there (including while the grammar is in its reasoning phase).
                if (prompt_reasoning == PromptReasoning::Closed)
                    greq.sampling.suppressed_token_id = greq.thinking_close_id;
                greq.structured = std::make_shared<xe2::StructuredOutput>(format, tok,
                    vocab_cache->vocab, starts_in_thinking, rsplit.end_tag(), thinking_start);
            }
        } catch (const std::invalid_argument& ex) {
            e.message = ex.what();
            return false;
        }
    }
    return true;
}

// Event callbacks for one generation. A callback returning false means the client is gone.
struct GenSink {
    std::function<bool(const std::string&)> on_reasoning;
    std::function<bool(const std::string&)> on_content;
    std::function<bool(const ParsedToolCall&)> on_tool_call;
    std::function<bool()> on_wait; // polled while the request is queued or prefilling (keep-alives)
    xe2::HttpLogprobReports* logprobs = nullptr;
};

struct GenResult {
    GenerateStats stats;
    bool client_disconnected = false;
    bool failed = false;
    std::string error;
    std::string matched_stop; // stop string that ended generation, if any
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> tool_calls;
};

// Runs generation for a prepared request: token stream -> UTF-8 decode -> reasoning split ->
// stop strings (visible text only) -> tool-call parsing -> sink events.
GenResult run_generation(const HttpServerConfig& cfg, const Tokenizer& tok, const GenerateFn& generate_fn,
                         PreparedChat& p, int cfd, const GenSink& sink, xe2::HttpMetricsRegistry& metrics) {
    GenResult r;
    const bool is_chat = p.is_chat;
    const bool tools_enabled = p.tools_enabled;
    Tokenizer::StreamDecoder sdec(tok, /*skip_special=*/false);
    Tokenizer::ReasoningSplitter rsplit(cfg.model_family, p.prompt_reasoning);
    rsplit.set_tool_call_token(p.greq.thinking_tool_call_id);
    StopStringFilter stop_filter(p.greq.stop_strings);
    std::optional<xe2::StopLogprobBuffer> stop_reports;
    if (sink.logprobs && stop_filter.active()) stop_reports.emplace(*sink.logprobs);
    const ToolFormat tool_format = tool_format_for(cfg.model_family, tok);
    ToolCallStreamParser tool_parser(p.tool_schemas, tool_format);
    if (tools_enabled) {
        const std::string tc_prefill = tok.chat_tool_choice_prefill(cfg.model_family, p.chat_opt);
        if (!tc_prefill.empty()) tool_parser.push(tc_prefill);
        if (cfg.model_family.starts_with("qwen4")) tool_parser.use_qwen_controls(tok);
    }

    auto emit_delta = [&](const ReasoningDelta& d) -> bool {
        if (d.reasoning.empty() && d.content.empty()) return true;
        r.full_reasoning += d.reasoning;
        r.full_content += d.content;
        if (!d.reasoning.empty() && sink.on_reasoning && !sink.on_reasoning(d.reasoning)) {
            r.client_disconnected = true;
            return false;
        }
        if (!d.content.empty() && sink.on_content && !sink.on_content(d.content)) {
            r.client_disconnected = true;
            return false;
        }
        return true;
    };

    const int loop_thresh = (tools_enabled && xe2::ToolLoopGuard::valid_threshold(cfg.tool_loop_guard))
        ? cfg.tool_loop_guard : 0;
    xe2::ToolLoopGuard turn_loop_guard(loop_thresh, xe2::ToolLoopGuard::Action::Finish);
    bool tool_loop_triggered = false;

    auto emit_tool_calls = [&](const std::vector<ParsedToolCall>& calls) -> bool {
        for (const auto& tc : calls) {
            if (turn_loop_guard.observe(tc.name, tc.arguments_json)) {
                tool_loop_triggered = true;
                return false;
            }
            r.tool_calls.push_back(tc);
            if (sink.on_tool_call && !sink.on_tool_call(tc)) {
                r.client_disconnected = true;
                return false;
            }
        }
        return true;
    };

    auto emit_safe_content = [&](const std::string& safe) -> bool {
        if (safe.empty()) return true;
        if (stop_reports) stop_reports->release(safe.size());
        if (!tools_enabled) {
            return emit_delta(ReasoningDelta{"", safe});
        }
        ToolParseOut out = tool_parser.push(safe);
        if (!out.content.empty() && !emit_delta(ReasoningDelta{"", out.content})) return false;
        if (!out.calls.empty() && !emit_tool_calls(out.calls)) return false;
        return true;
    };

    // P1-7: Split reasoning BEFORE stop-string filtering so stop strings only match visible content!
    auto feed_split = [&](int32_t tid, const ReasoningDelta& d) -> bool {
        if (stop_reports) stop_reports->split(d, sdec.buffered_bytes() + rsplit.buffered_bytes());
        if (!d.reasoning.empty()) {
            if (!emit_delta(ReasoningDelta{d.reasoning, ""})) return false;
        }
        if (!d.content.empty()) {
            if (tools_enabled) tool_parser.note_visible_token(tid, d.content);
            std::string safe = stop_filter.push(d.content);
            if (!safe.empty()) {
                if (!emit_safe_content(safe)) return false;
            }
        }
        return !stop_filter.stopped();
    };
    auto feed_visible = [&](int32_t tid, const std::string& text) -> bool {
        if (text.empty()) return true;
        return feed_split(tid, is_chat ? rsplit.push(tid, text) : ReasoningDelta{"", text});
    };

    int cb_tok_count = 0;
    auto peer_disconnected = [&]() -> bool {
        struct pollfd pfd{};
        pfd.fd = cfd;
        pfd.events = POLLRDHUP | POLLHUP | POLLERR;
        if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
            r.client_disconnected = true;
            return true;
        }
        return false;
    };
    // Backends poll this while a slot is queued or prefilling (before any token exists).
    p.greq.abort_probe = [&]() {
        if (sink.on_wait && !sink.on_wait()) {
            r.client_disconnected = true;
            return true;
        }
        return stop_requested() || peer_disconnected();
    };

    p.greq.on_generated_token = [&metrics] { metrics.record_live_token(); };
    try {
        r.stats = generate_fn(p.greq, [&](int32_t tid, const xe2::TokenLogprobInfo* info) -> bool {
            if (stop_requested()) return false;
            if ((++cb_tok_count & 3) == 0) {
                if (peer_disconnected()) return false;
                if (sink.on_wait && !sink.on_wait()) { r.client_disconnected = true; return false; }
            }
            std::string raw_tok = tok.decode_token_raw(tid, /*skip_special=*/false);
            const bool keep_reason = is_reasoning_tag_token(raw_tok, cfg.model_family);
            const bool keep_tool = tools_enabled && is_tool_tag_token(raw_tok, tool_format);
            if (tok.is_special_token(tid) && !keep_reason && !keep_tool) {
                return true;
            }
            if (keep_reason || keep_tool) {
                // P2-9: Flush pending UTF-8 bytes from StreamDecoder BEFORE the control tag!
                if (is_chat) {
                    std::string pre = sdec.finish();
                    if (!pre.empty() && !feed_visible(-1, pre)) return false;
                    if (stop_reports) stop_reports->record(nullptr, raw_tok);
                    if (!feed_visible(tid, raw_tok)) return false;
                }
                return true;
            }
            std::string piece = sdec.push(tid);
            if (stop_reports) stop_reports->record(info, raw_tok);
            else if (sink.logprobs) sink.logprobs->record(info, raw_tok);
            return feed_visible(tid, piece);
        });
    } catch (const std::exception& ex) {
        p.greq.abort_probe = nullptr;
        r.failed = true;
        r.error = ex.what();
        return r;
    }
    p.greq.abort_probe = nullptr;

    if (stop_filter.stopped()) r.stats.finish_reason = "stop";

    if (!r.client_disconnected && !tool_loop_triggered) {
        std::string tail = sdec.finish();
        if (!tail.empty() && !stop_filter.stopped() && !tool_loop_triggered) {
            feed_visible(-1, tail);
        }
        if (is_chat && !stop_filter.stopped() && !tool_loop_triggered) {
            feed_split(-1, rsplit.finish());
        }
        if (stop_filter.stopped()) r.stats.finish_reason = "stop";
        if (!stop_filter.stopped() && !tool_loop_triggered) {
            std::string rem = stop_filter.finish();
            if (!rem.empty()) emit_safe_content(rem);
        }
        if (tools_enabled && !r.client_disconnected && !tool_loop_triggered) {
            ToolParseOut fin = tool_parser.finish(r.stats.finish_reason == "length");
            if (!fin.content.empty()) emit_delta(ReasoningDelta{"", fin.content});
            if (!fin.calls.empty()) emit_tool_calls(fin.calls);
        }
    }
    if (tool_loop_triggered) r.stats.finish_reason = "tool_loop";
    if (stop_filter.stopped()) r.matched_stop = stop_filter.matched();
    if (r.stats.prompt_tokens <= 0) r.stats.prompt_tokens = (int)p.greq.prompt_ids.size();
    return r;
}

xe2::proto::UsageCounts usage_from(const GenerateStats& st) {
    xe2::proto::UsageCounts u;
    u.prompt_tokens = st.prompt_tokens;
    u.cached_tokens = std::max(0, std::min(st.cached_tokens, st.prompt_tokens));
    u.completion_tokens = st.completion_tokens;
    return u;
}

void log_warnings(const char* tag, const std::vector<std::string>& warnings) {
    std::set<std::string> seen;
    for (const auto& w : warnings) {
        if (seen.insert(w).second) std::fprintf(stderr, "[%s] warning: %s\n", tag, w.c_str());
    }
}

// ---- auth ------------------------------------------------------------------------------------

// Accepts `Authorization: Bearer <key>` or `x-api-key: <key>`.
bool request_authorized(const HttpRequest& req, const std::string& api_key) {
    return xe2::proto::is_authorized_headers(req.headers, api_key);
}

bool is_loopback_host(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host.rfind("127.", 0) == 0;
}

// "/v1/sessions/{id}/branches" with a non-empty id that contains no '/'.
bool is_session_branches_path(const std::string& path) {
    constexpr std::string_view head = "/v1/sessions/", tail = "/branches";
    if (path.size() <= head.size() + tail.size() || !path.starts_with(head) || !path.ends_with(tail)) return false;
    const std::string_view id = std::string_view(path).substr(head.size(), path.size() - head.size() - tail.size());
    return id.find('/') == std::string_view::npos;
}

void handle_residency(int fd, const HttpRequest& req, ModelResidency& model, const std::string& id) {
    if (!controller_authorized(req, model))
        return send_http_error(fd, 403, "Forbidden", "Local controller required", "");
    const bool probe = req.path == "/v1/residency";
    if (req.method != (probe ? "GET" : "POST"))
        return send_http_error(fd, 405, "Method Not Allowed", "Unexpected method", "");
    if (req.has_query || (!req.body.empty() && (probe || req.body != "{}")))
        return send_http_error(fd, 400, "Bad Request", "Residency accepts no parameters", "");
    const bool load = req.path == "/v1/load";
    if (!probe) {
        const int result = stop_requested() ? 503 : model.change(load);
        if (result == 409)
            return send_http_error(fd, 409, "Conflict", "Model in use or changing state", "");
        if (result != 200)
            return send_http_error(fd, 503, "Service Unavailable", "Model transition failed", "");
    }
    const char* state = probe ? model.status() : (load ? "loaded" : "sleeping");
    send_http_json(fd, 200, "OK", std::string("{\"state\":\"") + state +
                   "\",\"model\":" + json_escape(id) + "}", "");
}

std::string build_capabilities_json(const HttpServerConfig& cfg, const Tokenizer& tok, bool residency = false) {
    ChatTemplateOptions think_opt;
    think_opt.enable_thinking = true;
    think_opt.effort = ThinkEffort::High;
    const bool is_nemochonk = cfg.model_family == "nemochonk";
    const bool is_muse = cfg.model_family == "muse_glimmer" || cfg.model_family == "muse_glimmer_text";
    const bool reasoning = (default_prompt_reasoning(tok, cfg.model_family, think_opt) == PromptReasoning::Open) ||
                           ((is_nemochonk || is_muse) && tok.reasoning_block(cfg.model_family).open_id >= 0);
    const bool tools = family_supports_tools(cfg.model_family, tok);
    char idle[32];
    std::snprintf(idle, sizeof(idle), "%.0f", cfg.idle_exit_seconds > 0 ? cfg.idle_exit_seconds : 0.0);
    const bool multi_effort =
        (cfg.model_family == "qwen4_moe" || cfg.model_family == "qwen4_moe_text" ||
         cfg.model_family == "qwen4_exp" || cfg.model_family == "qwen4_exp_text" ||
         cfg.model_family == "qwen4" ||
         cfg.model_family == "deepseek_v41" || cfg.model_family == "deepseek_v41_text" ||
         cfg.model_family == "inkling2" || cfg.model_family == "inkling2_loop");
    // O11y-1 Flash: the template knows low, medium (its default) and xhigh; "high" renders as xhigh.
    const bool is_o11y = tok.is_o11y_flash_template() &&
                         (cfg.model_family == "qwen3_5" || cfg.model_family == "qwen3_5_text" || cfg.model_family == "qwen3_next");
    const bool is_glm5 = cfg.model_family == "glm5_next" || cfg.model_family == "glm5_next_text";
    const std::string efforts_json = !reasoning ? "[]"
        : (is_glm5 || is_nemochonk) ? "[\"off\",\"low\",\"high\",\"max\"]"
        : (is_o11y || is_muse) ? "[\"off\",\"low\",\"medium\",\"high\",\"xhigh\"]"
        : multi_effort ? "[\"off\",\"low\",\"high\",\"xhigh\"]"
                       : "[\"off\",\"high\"]";
    const ThinkEffort eff_def = (!reasoning || !cfg.default_thinking) ? ThinkEffort::Off : cfg.default_reasoning_effort;
    // Without an explicit --reasoning-effort: O11y renders medium, GLM renders Max, Muse Glimmer renders xhigh, NemoChonk renders High.
    const std::string eff_def_name = (is_o11y && eff_def != ThinkEffort::Off &&
                                      (!cfg.default_effort_explicit || cfg.default_effort_medium))
                                         ? std::string("medium")
                                     : (is_muse && eff_def != ThinkEffort::Off && !cfg.default_effort_explicit)
                                         ? std::string("xhigh")
                                     : (is_muse && eff_def != ThinkEffort::Off && cfg.default_effort_medium)
                                         ? std::string("medium")
                                     : (is_glm5 && eff_def == ThinkEffort::XHigh) ||
                                       (is_glm5 && eff_def != ThinkEffort::Off && !cfg.default_effort_explicit)
                                         ? std::string("max")
                                     : (is_nemochonk && eff_def == ThinkEffort::XHigh)
                                         ? std::string("max") : think_effort_name(eff_def);
    const ContextBudget cb = compute_context_budget(cfg);
    char ctbuf[24];
    std::snprintf(ctbuf, sizeof(ctbuf), "%.2f", cb.compact_threshold);
    return std::string("{\"object\":\"capabilities\"") +
           ",\"schema_version\":" + std::to_string(XE_SERVE_CAPABILITIES_SCHEMA) +
           ",\"protocols\":[\"chat\",\"completions\",\"messages\",\"responses\"]" +
           ",\"endpoints\":[\"/v1/chat/completions\",\"/v1/completions\",\"/v1/messages\",\"/v1/messages/count_tokens\","
           "\"/v1/responses\",\"/v1/models\",\"/v1/capabilities\",\"/health\",\"/metrics\",\"/tokenize\",\"/detokenize\"" +
           (residency ? ",\"/v1/residency\",\"/v1/load\",\"/v1/unload\"]" : "]") +
           ",\"model\":" + json_escape(cfg.model_id) +
           ",\"family\":" + json_escape(cfg.model_family) +
           ",\"max_seq\":" + std::to_string(cfg.max_seq) +
           ",\"effective_max_seq\":" + std::to_string(cb.effective_max_seq) +
           ",\"kv_pool_capacity_tokens\":" + (cb.kv_pool_capacity > 0 ? std::to_string(cb.kv_pool_capacity) : std::string("null")) +
           ",\"compact_threshold\":" + std::string(ctbuf) +
           ",\"compact_at_tokens\":" + (cb.compact_at_tokens > 0 ? std::to_string(cb.compact_at_tokens) : std::string("null")) +
           ",\"default_max_tokens\":" + (cfg.default_max_tokens > 0 ? std::to_string(cfg.default_max_tokens) : std::string("null")) +
           ",\"max_concurrent\":" + std::to_string(cfg.max_concurrent) +
           ",\"tools\":" + (tools ? "true" : "false") +
           ",\"reasoning\":" + (reasoning ? "true" : "false") +
           ",\"reasoning_efforts\":" + efforts_json +
           ",\"default_reasoning_effort\":" + json_escape(eff_def_name) +
           ",\"prefix_cache\":" + (cfg.prefix_cache ? "true" : "false") +
           ",\"vision\":" + (cfg.vision ? "true" : "false") +
           ",\"vision_vram_mib\":" + std::to_string(cfg.vision ? cfg.vision_vram_mib : 0) +
           ",\"loop_depth\":" + std::to_string(cfg.loop_depth > 1 ? cfg.loop_depth : 1) +
           ",\"loop\":" + (cfg.loop_depth > 1
               ? (std::string("{\"sha256\":") + json_escape(cfg.loop_sha256) +
                  ",\"zero_gates\":" + (cfg.loop_zero_gates ? "true" : "false") + "}")
               : std::string("null")) +
           ",\"drafter\":" + json_escape(cfg.drafter.empty() ? "none" : cfg.drafter) +
           ",\"auth\":" + (cfg.api_key.empty() ? "false" : "true") +
           ",\"idle_exit_seconds\":" + idle +
           ",\"version\":" + json_escape(cfg.version) +
           ",\"api_version\":\"" XE_SERVE_API_VERSION "\"" +
           ",\"responses_stability\":\"beta\"" +
           ",\"exact\":true" +      // non-streaming generations carry X-Xe-Exact
           ",\"sessions\":false" +  // POST /v1/sessions/{id}/branches answers 501 until COW branching ships
           ",\"kernel_pack\":{\"version\":\"" XE_SERVE_KERNEL_PACK_VERSION "\",\"schema\":" +
           std::to_string(XE_SERVE_KERNEL_PACK_SCHEMA) + ",\"sha256\":\"" XE_SERVE_KERNEL_PACK_SHA256 "\"}" +
           ",\"build\":{\"version\":\"" XE_SERVE_VERSION "\",\"commit\":\"" XE_SERVE_BUILD_COMMIT "\"}}";
}

} // namespace

int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn initial_generate, ModelResidency* residency) {
    check_default_thinking_budget(cfg, tok);
    struct StopReset { ~StopReset() { xe2::serve_stop.store(0, std::memory_order_relaxed); } } reset_stop;
    ::signal(SIGPIPE, SIG_IGN);
    xe2::install_serve_signals();
    if (xe2::serve_stop.load(std::memory_order_relaxed)) return 0;

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::cerr << "[http] socket() failed\n";
        return 1;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg.port);
    std::string bind_host = (cfg.host == "localhost") ? "127.0.0.1" : cfg.host;
    if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(bind_host.c_str(), nullptr, &hints, &res) == 0 && res) {
            addr.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
            ::freeaddrinfo(res);
        } else {
            if (res) ::freeaddrinfo(res);
            std::cerr << "[http] Invalid bind host IPv4 address: " << cfg.host << "\n";
            ::close(srv_fd);
            return 1;
        }
    }
    if (::bind(srv_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        std::cerr << "[http] bind(" << cfg.host << ":" << cfg.port << ") failed: " << std::strerror(errno) << "\n";
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) < 0) {
        std::cerr << "[http] listen() failed\n";
        ::close(srv_fd);
        return 1;
    }

    std::cout << "[http] Listening on http://" << cfg.host << ":" << cfg.port
              << " | model=" << cfg.model_id
              << " | family=" << cfg.model_family
              << " | max_seq=" << cfg.max_seq
              << (cfg.default_max_tokens > 0 ? (" | default_max_tokens=" + std::to_string(cfg.default_max_tokens)) : std::string())
              << " | max_concurrent=" << cfg.max_concurrent
              << " | auth=" << (cfg.api_key.empty() ? "none" : "api-key") << "\n"
              << "[http] Endpoints: GET /health, GET /metrics, GET /v1/models, GET /v1/capabilities, "
                 "POST /tokenize, POST /detokenize, POST /v1/chat/completions, POST /v1/completions, "
                 "POST /v1/messages, POST /v1/messages/count_tokens, POST /v1/responses\n"
              << std::flush;
    if (!cfg.api_key.empty()) {
        std::cout << "[http] API key required on all routes except /health (Authorization: Bearer <key> or x-api-key)\n" << std::flush;
    } else if (!is_loopback_host(cfg.host)) {
        std::cerr << "[WARNING] --host " << cfg.host << " without --api-key: anyone who can reach port "
                  << cfg.port << " can use this server. Set --api-key <key>, XE_API_KEY, or XE_SERVE_API_KEY.\n";
    }
    if (cfg.idle_exit_seconds > 0) {
        std::cout << "[http] Idle exit after " << (long long)cfg.idle_exit_seconds << " s without requests\n" << std::flush;
    }

    const int n_ctx = compute_context_budget(cfg).effective_max_seq;
    std::string meta;
    if (n_ctx > 0) meta = "\"n_ctx\":" + std::to_string(n_ctx);
    if (cfg.n_ctx_train > 0) {
        if (!meta.empty()) meta += ',';
        meta += "\"n_ctx_train\":" + std::to_string(cfg.n_ctx_train);
    }
    const std::string model_info = "{\"id\":" + json_escape(cfg.model_id) +
        ",\"object\":\"model\",\"created\":" + std::to_string(std::time(nullptr)) +
        ",\"owned_by\":\"xe-serve\",\"type\":\"model\",\"display_name\":" + json_escape(cfg.model_id) +
        (n_ctx > 0 ? ",\"max_model_len\":" + std::to_string(n_ctx) : "") +
        ",\"meta\":{" + meta +
        "},\"architecture\":{\"input_modalities\":[\"text\"" +
        (cfg.vision && cfg.vision_probe ? ",\"image\"" : "") +
        "],\"output_modalities\":[\"text\"]}}";
    const std::string models_list =
        "{\"object\":\"list\",\"data\":[" + model_info + "],\"has_more\":false}";

    StructuredVocabCache structured_vocab_cache;
    auto metrics = std::make_shared<xe2::HttpMetricsRegistry>(cfg.prefix_cache_bytes, cfg.prefix_cache_refusals,
                                                              cfg.kv_pool_exhausted, cfg.queue_wait);
    const auto& listener = cfg;
    xe2::GpuRequestGate gpu_gate;
    const auto& history_limits = cfg.response_history;
    xe2::responses::ResponseHistory response_history(history_limits);
    xe2::responses::HistoryAdmission response_admission(history_limits.in_flight_bytes);
    const size_t workers = (size_t)std::max(8, cfg.max_concurrent * 4);
    std::cout << "[responses] history=" << (history_limits.enabled() ? "on" : "off")
              << " bytes=" << history_limits.bytes << " count=" << history_limits.responses
              << " expanded_bytes=" << history_limits.expanded_bytes
              << " in_flight_bytes=" << history_limits.in_flight_bytes
              << " token_cache_bytes=" << history_limits.token_cache_bytes
              << " ttl=" << (history_limits.ttl.count() ? std::to_string(history_limits.ttl.count()) + "s" : "off")
              << " store_default=false http_workers=" << workers
              << " vision_cache_bytes=" << (cfg.vision_image_cache_stats ? cfg.vision_image_cache_bytes : 0)
              << '\n' << std::flush;
    std::mutex conn_mu;
    int active_conns = 0;
    // Last time a non-health request finished (guarded by conn_mu); drives --idle-exit.
    auto last_activity = std::chrono::steady_clock::now();

    auto handle_request = [&](int cfd, HttpRequest& req, bool keep_alive, bool& reused) {
        struct ActivityGuard {
            std::mutex& mu;
            int& count;
            std::chrono::steady_clock::time_point& last_activity;
            bool touch = true; // false for health probes: they must not keep an idle server alive
            ActivityGuard(std::mutex& m, int& c, std::chrono::steady_clock::time_point& t)
                : mu(m), count(c), last_activity(t) {
                std::lock_guard<std::mutex> lk(mu);
                ++count;
            }
            ~ActivityGuard() {
                std::lock_guard<std::mutex> lk(mu);
                if (touch) last_activity = std::chrono::steady_clock::now();
                --count;
            }
        } guard{conn_mu, active_conns, last_activity};

        bool sse_started = false;
        // Every backend failure goes through here first: the client may only see it as an event inside
        // a 200 stream, so the server has to log and count it itself.
        const auto note_failure = [&](const std::string& message) {
            metrics->record_failure();
            std::fprintf(stderr, "[http] %s %s failed: %s\n", req.method.c_str(), req.path.c_str(), message.c_str());
        };
        const auto send_server_error = [&](const std::string& message) {
            note_failure(message);
            if (sse_started) {
                // No "[DONE]": it is the success terminator, and a client that sees it after an error
                // chunk can treat a failed request as complete.
                send_str(cfd, "data: {\"error\":{\"message\":" + json_escape(message) +
                              ",\"type\":\"server_error\"}}\n\n");
            } else {
                send_http_error(cfd, 500, "Internal Server Error", message, cfg.cors_origin, "server_error");
            }
        };
        try {
            const bool control = residency && residency_route(req.path);
            if (req.method == "OPTIONS" && !control) {
                const auto requested = req.headers.find("access-control-request-headers");
                std::string resp =
                    "HTTP/1.1 204 No Content\r\n" +
                    build_cors_headers(cfg.cors_origin,
                                       requested == req.headers.end() ? std::string(kCorsDefaultHeaders)
                                                                      : cors_preflight_allow_headers(requested->second),
                                       /*preflight=*/true) +
                    "Connection: close\r\n\r\n";
                send_str(cfd, resp);
                return;
            }

            const bool is_health = is_health_path(req.path);
            if (is_health) guard.touch = false;
            if (!is_public_route(req) && !cfg.api_key.empty() && !request_authorized(req, cfg.api_key)) {
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    send_anthropic_error(cfd, 401, "invalid x-api-key", cfg.cors_origin);
                } else {
                    send_http_unauthorized(cfd, control ? "" : cfg.cors_origin);
                }
                return;
            }

            if (control) {
                if (req.path == "/v1/residency") guard.touch = false;
                handle_residency(cfd, req, *residency, cfg.model_id);
                return;
            }

            if (req.method == "GET" && req.path == "/metrics") {
                const auto images = cfg.vision_image_cache_stats
                    ? cfg.vision_image_cache_stats() : xe2::Qwen4ImageCache::Stats{};
                reused = send_http_body(cfd, 200, "OK",
                    metrics->prometheus(response_history.stats(), images,
                                        response_admission.used_bytes(), response_admission.rejected()), cfg.cors_origin,
                                        "text/plain; version=0.0.4; charset=utf-8", keep_alive) && keep_alive;
                return;
            }

            ModelResidency::Lease model(residency);
            // Tokenizer-only requests can use the listener without any device callbacks.
            const bool tokenize = req.path == "/tokenize" || req.path == "/v1/tokenize";
            const bool detokenize = req.path == "/detokenize" || req.path == "/v1/detokenize";
            if (residency && !model && !(req.method == "POST" && (tokenize || detokenize))) {
                send_http_error(cfd, 503, "Service Unavailable", "Model unavailable", cfg.cors_origin);
                return;
            }
            const auto& cfg = model ? model.config() : listener;
            const auto& generate_fn = model ? model.generate() : initial_generate;
            if (req.method == "GET" && is_health) {
                const double live_vram_gib = cfg.vram_bytes ? (double)cfg.vram_bytes() / 1073741824.0 : cfg.vram_gib;
                const double kv_pool_gib = cfg.kv_pool_vram_bytes ? (double)cfg.kv_pool_vram_bytes() / 1073741824.0 : 0.0;
                const ContextBudget cb = compute_context_budget(cfg);
                char vbuf[32], kvbuf[32];
                std::snprintf(vbuf, sizeof(vbuf), "%.2f", live_vram_gib);
                std::snprintf(kvbuf, sizeof(kvbuf), "%.2f", kv_pool_gib);
                std::string body = "{\"status\":\"ok\",\"model\":" + json_escape(cfg.model_id) +
                                   ",\"architecture\":" + json_escape(cfg.model_family) +
                                   ",\"device\":" + json_escape(cfg.device_name) +
                                   ",\"vram_gib\":" + std::string(vbuf) +
                                   ",\"vram_kv_pool_gib\":" + std::string(kvbuf) +
                                   ",\"max_seq\":" + std::to_string(cfg.max_seq) +
                                   ",\"effective_max_seq\":" + std::to_string(cb.effective_max_seq) +
                                   ",\"kv_pool_capacity_tokens\":" + (cb.kv_pool_capacity > 0 ? std::to_string(cb.kv_pool_capacity) : std::string("null")) +
                                   ",\"kv_pool_used_tokens\":" + (cb.kv_pool_used >= 0 ? std::to_string(cb.kv_pool_used) : std::string("null")) +
                                   ",\"kv_pool_free_tokens\":" + (cb.kv_pool_free >= 0 ? std::to_string(cb.kv_pool_free) : std::string("null")) +
                                   ",\"compact_at_tokens\":" + (cb.compact_at_tokens > 0 ? std::to_string(cb.compact_at_tokens) : std::string("null")) +
                                   ",\"loop_depth\":" + std::to_string(cfg.loop_depth > 1 ? cfg.loop_depth : 1) +
                                   ",\"version\":" + json_escape(cfg.version) + "}";
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/v1/models/" + cfg.model_id)) {
                const std::string& body = req.path == "/v1/models" ? models_list : model_info;
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && req.path == "/v1/capabilities") {
                reused = send_http_json(cfd, 200, "OK", build_capabilities_json(cfg, tok, residency != nullptr), cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "POST" && (tokenize || detokenize || req.path == "/v1/chat/completions" ||
                                         req.path == "/v1/completions")) {
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_http_error(cfd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }

                if (detokenize) {
                    std::string response, error;
                    if (xe2::make_detokenize_response(tok, jbody, response, error))
                        reused = send_http_json(cfd, 200, "OK", response, cfg.cors_origin, keep_alive) && keep_alive;
                    else send_http_error(cfd, 400, "Bad Request", error, cfg.cors_origin);
                    return;
                }
                const bool is_chat = (req.path == "/v1/chat/completions") || (tokenize && jbody.has("messages"));

                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, jbody, is_chat, /*count_only=*/tokenize, prep, perr,
                                            tokenize ? nullptr : &structured_vocab_cache,
                                            /*allow_prompt_ids=*/!tokenize, /*allow_empty_prompt=*/tokenize)) {
                    if (perr.context_overflow) {
                        send_openai_error(cfd, 400, perr.message, "invalid_request_error", "context_length_exceeded",
                                          cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), perr.prompt_tokens));
                    } else {
                        send_http_error(cfd, 400, "Bad Request", perr.message, cfg.cors_origin);
                    }
                    return;
                }
                if (tokenize) {
                    const ContextBudget cb = compute_context_budget(cfg);
                    reused = send_http_json(cfd, 200, "OK",
                                            xe2::tokenize_result(prep.greq.prompt_ids, cb.effective_max_seq, cb.compact_at_tokens),
                                            cfg.cors_origin, keep_alive) && keep_alive;
                    return;
                }
                const bool stream = prep.stream;

                if (auto it=req.headers.find("x-xe-session"); it!=req.headers.end() && it->second.size()==64 &&
                    it->second.find_first_not_of("0123456789abcdef")==std::string::npos && !req.headers.contains("origin"))
                    prep.greq.b8_session=it->second;
                std::string req_id = make_request_id(is_chat ? "chatcmpl" : "cmpl");
                long long created = (long long)std::time(nullptr);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), (int)prep.greq.prompt_ids.size())))
                        return;
                    sse_started = true;
                }

                if (stream && is_chat) {
                    std::string init_chunk =
                        "data: {\"id\":" + json_escape(req_id) +
                        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":" + json_escape(cfg.model_id) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, init_chunk)) return;
                }

                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval);
                if (!lease) {
                    // Send the streaming headers before waiting for a model slot so
                    // the idle timer can cover both that wait and model prefill.
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                const auto send_sse_frame = [&](const std::string& frame) {
                    return heartbeat.write([&] { return send_str(cfd, frame); });
                };

                xe2::HttpLogprobReports token_reports;
                auto chat_chunk = [&](const std::string& delta_obj) -> bool {
                    const auto logprobs_field = token_reports.deliver(tok, true, true);
                    return send_sse_frame("data: {\"id\":" + json_escape(req_id) +
                                          ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                          ",\"model\":" + json_escape(cfg.model_id) +
                                          ",\"choices\":[{\"index\":0,\"delta\":" + delta_obj + ",\"finish_reason\":null" + logprobs_field + "}]}\n\n");
                };
                auto text_chunk = [&](const std::string& txt) -> bool {
                    const auto logprobs_field = token_reports.deliver(tok, false, true);
                    return send_sse_frame("data: {\"id\":" + json_escape(req_id) +
                                          ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                                          ",\"model\":" + json_escape(cfg.model_id) +
                                          ",\"choices\":[{\"index\":0,\"text\":" + json_escape(txt) + ",\"finish_reason\":null" + logprobs_field + "}]}\n\n");
                };
                GenSink sink;
                if (prep.greq.sampling.reports_logprobs()) sink.logprobs = &token_reports;
                if (stream) {
                    sink.on_reasoning = [&](const std::string& st) -> bool {
                        return is_chat ? chat_chunk("{\"reasoning_content\":" + json_escape(st) + "}") : text_chunk(st);
                    };
                    sink.on_content = [&](const std::string& st) -> bool {
                        return is_chat ? chat_chunk("{\"content\":" + json_escape(st) + "}") : text_chunk(st);
                    };
                    sink.on_tool_call = [&](const ParsedToolCall& tc) -> bool {
                        return chat_chunk("{\"tool_calls\":[" + format_tool_call_json(tc, /*include_index=*/true) + "]}");
                    };
                } else {
                    sink.on_reasoning = [&](const std::string&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                    sink.on_content = [&](const std::string&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                    sink.on_tool_call = [&](const ParsedToolCall&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                }

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink, *metrics);
                heartbeat.stop();
                if (gen.failed) {
                    send_server_error(gen.error);
                    return;
                }
                metrics->record(gen.stats);
                prep.greq.on_start = {};
                metric_request.reset();
                GenerateStats& stats = gen.stats;
                const bool client_disconnected = gen.client_disconnected;
                const std::string& full_reasoning = gen.full_reasoning;
                const std::string& full_content = gen.full_content;
                const std::vector<ParsedToolCall>& all_tool_calls = gen.tool_calls;

                if (is_chat && !all_tool_calls.empty() && stats.finish_reason == "stop") {
                    stats.finish_reason = "tool_calls";
                }

                if (stream) {
                    if (!client_disconnected && !xe2::peer_disconnected(cfd)) {
                        std::string fin_chunk;
                        if (is_chat) {
                            fin_chunk = "data: {\"id\":" + json_escape(req_id) +
                                        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                        ",\"model\":" + json_escape(cfg.model_id) +
                                        ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + json_escape(stats.finish_reason) + "}]}\n\n";
                        } else {
                            fin_chunk = "data: {\"id\":" + json_escape(req_id) +
                                        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                                        ",\"model\":" + json_escape(cfg.model_id) +
                                        ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" + json_escape(stats.finish_reason) + "}]}\n\n";
                        }
                        send_str(cfd, fin_chunk);
                        if (prep.include_usage) {
                            std::string uch =
                                "data: {\"id\":" + json_escape(req_id) +
                                ",\"object\":" + json_escape(is_chat ? "chat.completion.chunk" : "text_completion") +
                                ",\"created\":" + std::to_string(created) +
                                ",\"model\":" + json_escape(cfg.model_id) +
                                ",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) +
                                "}},\"timings\":" + build_timings_json(stats) + "}\n\n";
                            send_str(cfd, uch);
                        }
                        send_str(cfd, "data: [DONE]\n\n");
                    }
                } else {
                    const std::string logprobs_field = prep.greq.sampling.reports_logprobs()
                        ? token_reports.response_field(tok, is_chat) : "";
                    std::string body;
                    if (is_chat) {
                        std::string content_json = (!all_tool_calls.empty() && full_content.empty())
                                                       ? "null"
                                                       : json_escape(full_content);
                        std::string msg = "{\"role\":\"assistant\",\"content\":" + content_json;
                        if (!all_tool_calls.empty()) {
                            msg += ",\"tool_calls\":[";
                            for (size_t i = 0; i < all_tool_calls.size(); ++i) {
                                if (i) msg += ",";
                                msg += format_tool_call_json(all_tool_calls[i], /*include_index=*/false);
                            }
                            msg += "]";
                        }
                        if (!full_reasoning.empty()) {
                            msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
                        }
                        msg += "}";
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"message\":" + msg +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + logprobs_field + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) + "}}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    } else {
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"text\":" + json_escape(full_content) +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + logprobs_field + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) + "}}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    }
                    reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive,
                                            build_generation_headers(cfg, stats, prep.greq.sampling)) && keep_alive;
                }
                return;
            }

            if (req.method == "POST" && (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens")) {
                const bool count_only = (req.path == "/v1/messages/count_tokens");
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_anthropic_error(cfd, 400, std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }
                JsonVal chat_body;
                std::string terr;
                std::vector<std::string> warnings;
                if (!xe2::anthropic::translate_request(jbody, chat_body, terr, warnings, /*require_max_tokens=*/!count_only, cfg.vision)) {
                    send_anthropic_error(cfd, 400, terr, cfg.cors_origin);
                    return;
                }
                if (!count_only) log_warnings("messages", warnings);
                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, chat_body, /*is_chat=*/true, count_only, prep, perr)) {
                    const std::string ctx_hdrs = perr.context_overflow
                        ? build_context_headers(compute_context_budget(cfg), perr.prompt_tokens)
                        : std::string();
                    const std::string msg = perr.context_overflow
                        ? (perr.pool_limited
                               ? xe2::anthropic::prompt_too_long_message(perr.prompt_tokens, perr.context_limit) +
                                     " (" + perr.message + ")"
                               : xe2::anthropic::prompt_too_long_message(perr.prompt_tokens, perr.context_limit))
                        : perr.message;
                    send_anthropic_error(cfd, 400, msg, cfg.cors_origin, ctx_hdrs);
                    return;
                }
                if (count_only) {
                    const ContextBudget cb = compute_context_budget(cfg);
                    const int n_in = (int)prep.greq.prompt_ids.size();
                    const int rem = (cb.effective_max_seq > n_in) ? (cb.effective_max_seq - n_in) : 0;
                    const bool fits = (cb.effective_max_seq <= 0) || (n_in < cb.effective_max_seq);
                    const bool compact_rec = (cb.compact_at_tokens > 0 && n_in >= cb.compact_at_tokens);
                    std::string body = "{\"input_tokens\":" + std::to_string(n_in) +
                                       ",\"effective_max_seq\":" + std::to_string(cb.effective_max_seq) +
                                       ",\"remaining_tokens\":" + std::to_string(rem) +
                                       ",\"fits\":" + (fits ? "true" : "false") +
                                       ",\"compact_at_tokens\":" +
                                       (cb.compact_at_tokens > 0 ? std::to_string(cb.compact_at_tokens) : std::string("null")) +
                                       ",\"compact_recommended\":" + (compact_rec ? "true" : "false") + "}";
                    reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                    return;
                }
                const bool stream = prep.stream;
                xe2::anthropic::MessageAssembler asm_msg(xe2::proto::make_id("msg_"), cfg.model_id);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), (int)prep.greq.prompt_ids.size())))
                        return;
                    sse_started = true;
                    if (!send_str(cfd, asm_msg.start((int)prep.greq.prompt_ids.size()))) return;
                }
                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval,
                                                xe2::anthropic::MessageAssembler::ping_event());
                if (!lease) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                auto send_ev = [&](const std::string& ev) -> bool {
                    if (!stream || ev.empty()) return true;
                    return heartbeat.write([&] { return send_str(cfd, ev); });
                };
                GenSink sink;
                sink.on_reasoning = [&](const std::string& st) { return send_ev(asm_msg.thinking(st)); };
                sink.on_content = [&](const std::string& st) { return send_ev(asm_msg.text(st)); };
                sink.on_tool_call = [&](const ParsedToolCall& tc) {
                    return send_ev(asm_msg.tool_use(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
                };

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink, *metrics);
                heartbeat.stop();
                if (gen.failed) {
                    note_failure(gen.error);
                    if (stream) send_str(cfd, xe2::anthropic::MessageAssembler::error_event("api_error", gen.error));
                    else send_anthropic_error(cfd, 500, gen.error, cfg.cors_origin);
                    return;
                }
                metrics->record(gen.stats);
                prep.greq.on_start = {};
                metric_request.reset();
                if (gen.client_disconnected) return;
                const xe2::proto::UsageCounts usage = usage_from(gen.stats);
                const std::string stop_reason = xe2::anthropic::stop_reason_for(
                    gen.stats.finish_reason, asm_msg.tool_call_count() > 0, !gen.matched_stop.empty());
                const std::string stop_seq = (stop_reason == "stop_sequence") ? gen.matched_stop : std::string();
                if (stream) {
                    send_str(cfd, asm_msg.finish(stop_reason, stop_seq, usage));
                } else {
                    reused = send_http_json(cfd, 200, "OK", asm_msg.message_json(stop_reason, stop_seq, usage),
                                            cfg.cors_origin, keep_alive, build_generation_headers(cfg, gen.stats, prep.greq.sampling)) && keep_alive;
                }
                return;
            }

            if (req.method == "POST" && req.path == "/v1/responses") {
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse_document(req.body, false, JsonParser::Order::Arguments);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_openai_error(cfd, 400, std::string("Invalid JSON: ") + e.what(), "invalid_request_error", "", cfg.cors_origin);
                    return;
                }
                std::string{}.swap(req.body);
                // Keep the reservation until history and prepared input are destroyed.
                std::optional<xe2::responses::HistoryAdmission::Lease> history_lease;
                xe2::responses::ResponseHistory::Request history;
                using HistoryError = xe2::responses::ResponseHistory::Error;
                switch (response_history.resolve(jbody, history)) {
                    case HistoryError::None:
                        break;
                    case HistoryError::UnknownResponse:
                        send_openai_error(cfd, 404, "Previous response is no longer available.",
                                          "invalid_request_error", "previous_response_not_found", cfg.cors_origin);
                        return;
                    case HistoryError::TooLarge:
                        send_openai_error(cfd, 413, "Expanded Responses input exceeds the server's memory limit.",
                                          "invalid_request_error", "request_too_large", cfg.cors_origin);
                        return;
                    case HistoryError::InvalidInput:
                        send_openai_error(cfd, 400, "Invalid input, store, or previous_response_id.",
                                          "invalid_request_error", "", cfg.cors_origin);
                        return;
                }
                if (history.workspace_bytes) {
                    history_lease.emplace(response_admission, history.workspace_bytes);
                    if (!*history_lease) {
                        send_openai_error(cfd, 503, "Responses history preparation budget is busy.",
                                          "server_error", "response_history_busy", cfg.cors_origin);
                        return;
                    }
                }
                JsonVal chat_body;
                std::string terr;
                std::vector<std::string> warnings;
                std::set<std::string> custom_tools;
                if (!xe2::responses::translate_request(jbody, chat_body, terr, warnings, custom_tools,
                                                       cfg.vision, history.input_segments())) {
                    send_openai_error(cfd, 400, terr, "invalid_request_error", "", cfg.cors_origin);
                    return;
                }
                if (jbody.has("logit_bias")) chat_body.obj["logit_bias"] = std::move(jbody.obj.at("logit_bias"));
                jbody = {};
                if (!history.store) {
                    history.previous.reset();
                    std::vector<JsonVal>{}.swap(history.items);
                }
                log_warnings("responses", warnings);
                Tokenizer::ChatEncoding capture;
                Tokenizer::ChatReuse reuse;
                if (history.prior_tokens) reuse.previous = &history.prior_tokens->encoding;
                if (history.store && history_limits.token_cache_bytes) {
                    reuse.capture = &capture;
                    reuse.capture_limit = history_limits.token_cache_bytes;
                }
                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, chat_body, /*is_chat=*/true, /*count_only=*/false, prep, perr,
                                            &structured_vocab_cache, /*allow_prompt_ids=*/true,
                                            /*allow_empty_prompt=*/false,
                                            (reuse.previous || reuse.capture) ? &reuse : nullptr)) {
                    if (perr.context_overflow) {
                        send_openai_error(cfd, 400,
                                          perr.pool_limited ? perr.message
                                                            : xe2::responses::context_exceeded_message(perr.prompt_tokens, perr.context_limit),
                                          "invalid_request_error", "context_length_exceeded", cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), perr.prompt_tokens));
                    } else {
                        send_openai_error(cfd, 400, perr.message, "invalid_request_error", "", cfg.cors_origin);
                    }
                    return;
                }
                if (reuse.previous || reuse.capture)
                    response_history.stage_tokens(history, std::move(capture), reuse.reused_tokens);
                chat_body = {};
                const bool stream = prep.stream;
                xe2::responses::ResponseAssembler asm_resp(random_response_id(), cfg.model_id,
                                                           (long long)std::time(nullptr), custom_tools);
                asm_resp.history(history.previous_id, history.store);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin,
                                          build_context_headers(compute_context_budget(cfg), (int)prep.greq.prompt_ids.size())))
                        return;
                    sse_started = true;
                    if (!send_str(cfd, asm_resp.begin())) return;
                }
                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval);
                if (!lease) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                auto send_ev = [&](const std::string& ev) -> bool {
                    if (!stream || ev.empty()) return true;
                    return heartbeat.write([&] { return send_str(cfd, ev); });
                };
                GenSink sink;
                sink.on_reasoning = [&](const std::string& st) { return send_ev(asm_resp.reasoning(st)); };
                sink.on_content = [&](const std::string& st) { return send_ev(asm_resp.text(st)); };
                sink.on_tool_call = [&](const ParsedToolCall& tc) {
                    return send_ev(asm_resp.tool_call(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
                };

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink, *metrics);
                heartbeat.stop();
                if (gen.failed) {
                    note_failure(gen.error);
                    if (stream) send_str(cfd, asm_resp.failed(gen.error));
                    else send_openai_error(cfd, 500, gen.error, "server_error", "", cfg.cors_origin);
                    return;
                }
                metrics->record(gen.stats);
                prep.greq.on_start = {};
                metric_request.reset();
                if (gen.client_disconnected) return;
                xe2::proto::UsageCounts usage = usage_from(gen.stats);
                if (!gen.full_reasoning.empty()) {
                    usage.reasoning_tokens = std::min(usage.completion_tokens,
                        (int)tok.encode(gen.full_reasoning, /*add_bos=*/false, /*allow_special=*/false).size());
                }
                std::string inc_reason;
                if (gen.stats.finish_reason == "length") inc_reason = "max_output_tokens";
                else if (gen.stats.finish_reason == "tool_loop" || gen.stats.finish_reason == "repetition" ||
                         gen.stats.finish_reason == "timeout") inc_reason = gen.stats.finish_reason;
                const bool incomplete = !inc_reason.empty();
                const std::string timings = build_timings_json(gen.stats);
                const std::string final_items = asm_resp.finish_items();
                asm_resp.stored(response_history.remember(asm_resp.id(), std::move(history), asm_resp.output_items()));
                if (stream) {
                    send_str(cfd, final_items + asm_resp.finish(usage, incomplete, timings, inc_reason));
                } else {
                    const std::string json = asm_resp.response_json(
                        incomplete ? "incomplete" : "completed", &usage, incomplete, timings, inc_reason);
                    reused = send_http_json(cfd, 200, "OK", json,
                                            cfg.cors_origin, keep_alive,
                                            build_generation_headers(cfg, gen.stats, prep.greq.sampling)) && keep_alive;
                }
                return;
            }

            // Reserved v1 route for copy-on-write session branching. Fails closed until the engine has
            // a COW KV pool; /v1/capabilities reports "sessions":false meanwhile.
            if (req.method == "POST" && is_session_branches_path(req.path)) {
                send_openai_error(cfd, 501, "Session branching is not available in this build",
                                  "not_implemented_error", "branches_unavailable", cfg.cors_origin);
                return;
            }

            send_http_error(cfd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, cfg.cors_origin);
        } catch (const std::exception& e) {
            try { send_server_error(e.what()); } catch (...) {}
        } catch (...) {
            try { send_server_error("Unhandled internal error"); } catch (...) {}
        }
    };

    auto handle_client = [&](int cfd) {
        xe2::run_http_connection(cfd, stop_requested,
            [&](int fd, HttpRequest& req, std::string& ra) {
                return read_http_request(fd, req, ra, cfg.max_body_bytes, cfg.api_key,
                                           ReadLimits{cfg.header_timeout_seconds, cfg.request_timeout_seconds}, residency);
            },
            handle_request, [&](int rc) {
            if (rc == 413) send_http_error(cfd, 413, "Payload Too Large", "Request exceeds size limit", cfg.cors_origin);
            else if (rc == 408) send_http_error(cfd, 408, "Request Timeout", "Timed out while reading the request", cfg.cors_origin);
            else send_http_error(cfd, 400, "Bad Request", "Malformed HTTP request", cfg.cors_origin);
        }, cfg.keep_alive_idle_seconds);
    };

    std::unique_ptr<xe2::HttpWorkerPool> pool;
    try {
        pool = std::make_unique<xe2::HttpWorkerPool>(workers, workers, handle_client);
    } catch (const std::exception& e) {
        ::close(srv_fd);
        std::cerr << "[http] Cannot start worker pool: " << e.what() << '\n';
        return 1;
    }

    auto next_history_expiry = xe2::responses::ResponseHistory::Clock::now();
    while (!stop_requested()) {
        if (history_limits.enabled() && history_limits.ttl.count()) {
            const auto now = xe2::responses::ResponseHistory::Clock::now();
            if (now >= next_history_expiry) {
                response_history.stats(now);
                next_history_expiry = now + std::chrono::seconds(1);
            }
        }
        if (cfg.idle_exit_seconds > 0) {
            std::lock_guard<std::mutex> lk(conn_mu);
            const double idle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_activity).count();
            if (active_conns == 0 && idle_s >= cfg.idle_exit_seconds) {
                std::cout << "[http] No requests for " << (long long)idle_s << " s: exiting (--idle-exit)\n" << std::flush;
                break;
            }
        }
        pollfd pfd{srv_fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(srv_fd, (sockaddr*)&caddr, &clen);
        if (cfd < 0) continue;
        if (stop_requested()) {
            ::close(cfd);
            continue;
        }

        if (!pool->enqueue(cfd)) {
            timeval write_timeout{0, 200000};
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &write_timeout, sizeof(write_timeout));
            send_http_error(cfd, 429, "Too Many Requests", "Server concurrency limit reached",
                            cfg.cors_origin, "rate_limit_error");
            ::close(cfd);
        }
    }

    ::close(srv_fd);
    gpu_gate.shutdown();
    pool->stop();
    std::cout << "\n[http] Shutdown complete.\n" << std::flush;
    return 0;
}
