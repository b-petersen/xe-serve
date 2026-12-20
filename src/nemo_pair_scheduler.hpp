// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "http_server.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

// One synchronous device owner. HTTP callers retain all callback and prompt
// references; the worker sees only a one-row mailbox per request. Position
// zero MUST reset that physical slot in Decode, including recurrent state.
class NemoPairScheduler {
public:
    using Decode = std::function<void(const std::vector<int32_t>&, const std::vector<int>&,
                                      const std::vector<int>&, std::vector<int>&)>;
    static constexpr size_t max_pending = 8;
    struct Metrics {
        uint64_t dispatches = 0, decode_pairs = 0, prefill_pairs = 0, mixed_pairs = 0;
        uint64_t decode_rows = 0, prefill_rows = 0, cancelled = 0, rejected = 0, failures = 0;
        size_t queued = 0, active = 0;
        bool stopped = false;
    };

private:
    using Clock = std::chrono::steady_clock;
    struct Job {
        int slot = -1, position = 0, token = -1, result = -1;
        bool prefill = true, ready = false;
    };
    using Ptr = std::shared_ptr<Job>;
    struct State {
        const int vocab, capacity;
        const std::set<int> eos;
        Decode decode;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Ptr> pending;
        std::array<Ptr, 2> slots{};
        Metrics counts;
        std::exception_ptr failure;

        State(int v, int c, const std::set<int>& e, Decode d)
            : vocab(v), capacity(c), eos(e), decode(std::move(d)) {
            if (v < 1 || c < 2 || !decode) throw std::invalid_argument("invalid Nemo pair configuration");
        }
        void check() const {
            if (failure) std::rethrow_exception(failure);
            if (counts.stopped) throw std::runtime_error("Nemo pair scheduler stopped");
        }
        // Called under mu. Reuse is safe even during a cancelled dispatch:
        // only this worker can start the next device call, and it checks identity.
        void admit() {
            for (int i = 0; i < 2 && !pending.empty() && !counts.stopped; ++i) {
                if (slots[i]) continue;
                slots[i] = pending.front();
                pending.pop_front();
                slots[i]->slot = i;
            }
            cv.notify_all();
        }
        void release(const Ptr& job, bool cancelled) {
            std::lock_guard lock(mu);
            if (cancelled) ++counts.cancelled;
            if (job->slot < 0) std::erase(pending, job);
            else slots[job->slot].reset();
            admit();
        }
        bool ready(int i) const { return slots[i] && slots[i]->ready; }
        void run() noexcept {
            try {
                std::vector<int32_t> tokens;
                std::vector<int> ids, positions, next;
                std::unique_lock lock(mu);
                for (;;) {
                    cv.wait(lock, [&] { return counts.stopped || ready(0) || ready(1); });
                    // Allow the other HTTP thread to acknowledge its last row,
                    // without indefinitely blocking on a slow streaming client.
                    if (slots[0] && slots[1] && !(ready(0) && ready(1))) {
                        cv.wait_for(lock, std::chrono::milliseconds(1), [&] {
                            return counts.stopped || !slots[0] || !slots[1] || (ready(0) && ready(1));
                        });
                    }
                    if (counts.stopped) return;
                    auto batch = slots;
                    tokens.clear(); ids.clear(); positions.clear();
                    size_t prompts = 0;
                    for (int i = 0; i < 2; ++i) {
                        if (!ready(i)) continue;
                        auto& j = *batch[i];
                        ids.push_back(i);
                        positions.push_back(j.position);
                        tokens.push_back(j.token);
                        prompts += j.prefill;
                        j.ready = false;
                    }
                    if (ids.empty()) continue;
                    next.assign(ids.size(), -1);
                    lock.unlock();
                    decode(tokens, ids, positions, next);
                    if (next.size() != ids.size() || std::any_of(next.begin(), next.end(),
                            [&](int t) { return t < 0 || t >= vocab; }))
                        throw std::runtime_error("invalid Nemo pair decode result");
                    lock.lock();
                    ++counts.dispatches;
                    counts.prefill_rows += prompts;
                    counts.decode_rows += ids.size() - prompts;
                    if (ids.size() == 2) {
                        if (!prompts) ++counts.decode_pairs;
                        else if (prompts == 2) ++counts.prefill_pairs;
                        else ++counts.mixed_pairs;
                    }
                    if (counts.stopped) return;
                    for (size_t row = 0; row < ids.size(); ++row) {
                        int i = ids[row];
                        if (slots[i] == batch[i]) batch[i]->result = next[row];
                    }
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard lock(mu);
                failure = std::current_exception();
                ++counts.failures;
                counts.stopped = true;
                cv.notify_all();
            }
        }
    };
    const std::shared_ptr<State> state_;
    std::mutex join_mu_;
    std::thread worker_;

public:
    NemoPairScheduler(int vocab, int capacity, const std::set<int>& eos, Decode decode)
        : state_(std::make_shared<State>(vocab, capacity, eos, std::move(decode))),
          worker_([s = state_] { s->run(); }) {}
    ~NemoPairScheduler() { shutdown(); }

    // From the owner, never from Decode. The device must outlive shutdown.
    void shutdown() {
        std::lock_guard join(join_mu_);
        {
            std::lock_guard lock(state_->mu);
            state_->counts.stopped = true;
            state_->cv.notify_all();
        }
        if (worker_.joinable()) worker_.join();
    }
    Metrics metrics() const {
        std::lock_guard lock(state_->mu);
        auto m = state_->counts;
        m.queued = state_->pending.size();
        for (auto& slot : state_->slots) if (slot) ++m.active;
        return m;
    }

    GenerateStats submit(const GenerateRequest& req, TokenCallback cb) {
        auto s = state_;
        const auto& p = req.sampling;
        if (!cb || req.structured || !req.images.empty() || req.thinking_budget.enabled() ||
            p.temperature != 0 || p.has_penalties() || p.reports_logprobs() || p.suppressed_token_id >= 0 ||
            p.repetition_guard || p.max_generation_seconds != 0)
            throw std::invalid_argument("Nemo pair requires unconstrained greedy text generation");
        if (req.prompt_ids.empty() || req.prompt_ids.size() >= size_t(s->capacity) || req.max_tokens <= 0 ||
            std::any_of(req.prompt_ids.begin(), req.prompt_ids.end(), [&](int t) { return t < 0 || t >= s->vocab; }))
            throw std::invalid_argument("invalid Nemo pair prompt or token budget");
        GenerateStats stats;
        stats.prompt_tokens = int(req.prompt_ids.size());
        const int limit = std::min(req.max_tokens, s->capacity - stats.prompt_tokens);
        auto job = std::make_shared<Job>();
        {
            std::lock_guard lock(s->mu);
            s->check();
            if (s->pending.size() >= max_pending) {
                ++s->counts.rejected;
                throw std::runtime_error("Nemo pair queue full");
            }
            s->pending.push_back(job);
            s->admit();
        }
        struct Lease {
            State& state;
            Ptr job;
            bool cancelled = true;
            ~Lease() { state.release(job, cancelled); }
        } lease{*s, job};
        auto aborted = [&] { return req.abort_probe && req.abort_probe(); };
        auto wait = [&](auto predicate) {
            for (;;) {
                std::unique_lock lock(s->mu);
                s->cv.wait_for(lock, std::chrono::milliseconds(10), [&] { return s->counts.stopped || predicate(); });
                s->check();
                const bool ready = predicate();
                lock.unlock();
                if (aborted()) return false;
                if (ready) return true;
            }
        };
        if (!wait([&] { return job->slot >= 0; })) return stats;
        if (req.on_start) req.on_start();
        auto start = Clock::now(), first = start;
        int token = -1;
        for (int pos = 0; ; ++pos) {
            if (aborted()) return stats;
            const bool prefill = pos < stats.prompt_tokens;
            {
                std::lock_guard lock(s->mu);
                s->check();
                job->position = pos;
                job->prefill = prefill;
                job->token = prefill ? req.prompt_ids[pos] : token;
                job->result = -1;
                job->ready = true;
                s->cv.notify_all();
            }
            if (!wait([&] { return job->result >= 0; })) return stats;
            token = job->result; // No further worker writes until the next ready signal.
            auto now = Clock::now();
            if (prefill) {
                ++stats.prefill_tokens;
                stats.prefill_ms = std::chrono::duration<double, std::milli>(now - start).count();
                if (stats.prefill_tokens < stats.prompt_tokens) continue;
                first = now;
            } else stats.decode_ms = std::chrono::duration<double, std::milli>(now - first).count();
            ++stats.completion_tokens;
            if (req.on_generated_token) req.on_generated_token();
            if (req.stop_on_eos && s->eos.count(token)) break;
            if (!cb(token, nullptr)) return stats;
            if (stats.completion_tokens == limit) {
                stats.finish_reason = "length";
                break;
            }
        }
        lease.cancelled = false;
        return stats;
    }
};
} // namespace xe2
