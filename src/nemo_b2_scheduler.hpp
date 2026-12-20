// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdio>
#include <cstdlib>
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
// zero MUST reset that physical slot in Step, including recurrent state.
class NemoB2Scheduler {
public:
    using V = std::vector<int>;
    using VV = std::vector<V>;
    // Synchronous Step(slots, positions, inputs, depths, outputs, drafted, accepted).
    // Up to width independent rows (four allows depth 0..1). Consume a contiguous prompt chunk (depth 0)
    // or one committed decode token (depth 0..3). Fill each empty output row
    // with the accepted prefix then one bonus/correction, and set BOTH counts.
    // Commit inputs[i].size() + accepted[i] tokens per row, never rejected drafts.
    // Do not retain references. An exception or invalid row stops all requests.
    using Step = std::function<void(const V&, const V&, const VV&, const V&, VV&, V&, V&)>;
    static constexpr size_t max_pending = 8;
    struct Metrics {
        uint64_t quads = 0, decode_quads = 0, spec_quads = 0;
        uint64_t dispatches = 0, decode_pairs = 0, prefill_pairs = 0, mixed_pairs = 0;
        uint64_t decode_rows = 0, prefill_rows = 0, cancelled = 0, rejected = 0, failures = 0;
        uint64_t drafted = 0, accepted = 0, unequal_pairs = 0, spec_pairs = 0;
        size_t queued = 0, active = 0;
        bool stopped = false;
        // Successful adaptive dispatches, including prefill. On permits but
        // never forces drafts. Index by admitted occupancy (1..4).
        uint64_t policy_on = 0, policy_off = 0, policy_switches = 0;
        std::array<uint64_t, 5> policy_by_active{};
    };

private:
    using Clock = std::chrono::steady_clock;
    struct Job {
        int slot = -1, position = 0, depth = 0, drafted = 0, accepted = 0;
        V input, result;
        std::string key;
        V history;
        int mask=0, cached=0, pages=1;
        bool publish=false, committed_eos=false;
        int original=0;
        bool batched = false;
        bool prefill = true, ready = false;
    };
    using Ptr = std::shared_ptr<Job>;
    struct State {
        const int vocab, capacity, depth, chunk, width, adaptive_max_active;
        const std::set<int> eos;
        Step step;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Ptr> pending;
        std::array<Ptr, 4> slots{};
        Metrics counts;
        bool flex=false;
        std::array<Ptr,4> idle{}; // each entry owns its last committed prefix only
        std::exception_ptr failure;

        State(int v, int c, const std::set<int>& e, int depth_, int chunk_, Step fn, int width_, int threshold, bool elastic)
            : vocab(v), capacity(c), depth(depth_), chunk(chunk_), width(width_),
              adaptive_max_active(threshold), eos(e), step(std::move(fn)) {
            flex=elastic;
            if(flex && (width!=4 || c!=131072 || chunk!=128)) throw std::invalid_argument("B8 shape");
            if (v < 1 || c < 2 || !step || depth < 0 || depth > 3 || chunk < 1 || chunk > 512 ||
                (width != 2 && width != 4) || (width == 4 && depth > 1) ||
                threshold < 0 || threshold > 4 || (threshold && (width != 4 || depth != 1)) ||
                (!eos.empty() && (*eos.begin() < 0 || *eos.rbegin() >= vocab)))
                throw std::invalid_argument("invalid Nemo B2 configuration");
        }
        void check() const {
            if (failure) std::rethrow_exception(failure);
            if (counts.stopped) throw std::runtime_error("Nemo B2 scheduler stopped");
        }
        // Called under mu. Reuse is safe even during a cancelled dispatch:
        // only this worker can start the next device call, and it checks identity.
        void admit() {
            if(flex){
                while(!pending.empty() && !counts.stopped){
                    auto j=pending.front(); int used=0;
                    for(auto& live:slots) if(live) used|=live->mask;
                    int pick=-1,best=-1;
                    for(int i=0;i<4;i+=j->pages){
                        int mask=((1<<j->pages)-1)<<i;
                        if(mask&used)continue;
                        auto old=idle[i];
                        bool hit=old && !j->key.empty() && old->key==j->key && old->history.size()<j->history.size() &&
                            std::equal(old->history.begin(),old->history.end(),j->history.begin());
                        int rank=hit?100:10;
                        for(auto& entry:idle)if(entry && (entry->mask&mask))--rank;
                        if(rank>best){best=rank;pick=i;}
                    }
                    if(pick<0)break;
                    j->slot=pick; j->mask=((1<<j->pages)-1)<<pick;
                    if(best>50) j->cached=int(idle[pick]->history.size());
                    int matched=0, retained=0, prev=-1, base=0, evicted=0;
                    for(int i=0;i<4;++i) if(auto old=idle[i]) {
                        if(old->key==j->key){
                            prev=i; base=old->original; retained=int(old->history.size());
                            matched=int(std::mismatch(old->history.begin(),old->history.end(),j->history.begin(),j->history.end()).first-old->history.begin());
                        } else if(old->mask&j->mask) ++evicted;
                    }
                    const char* why=j->key.empty()?"unkeyed":j->cached?"exact":prev<0?"absent":prev!=pick?"relocated":matched<base?"input_changed":matched<retained?"output_changed":"no_extension";
                    std::fprintf(stderr,"[B10] admit slot=%d prev=%d input=%d base=%d retained=%d matched=%d cached=%d evicted=%d reason=%s\n",pick,prev,j->original,base,retained,matched,j->cached,evicted,why);
                    for(auto& old:idle)if(old && ((old->mask&j->mask)||old->key==j->key))old.reset();
                    slots[pick]=j;pending.pop_front();
                    std::fprintf(stderr,"[B8] slot=%d pages=%d cached=%d\n",pick,j->pages,j->cached);
                }
                cv.notify_all();return;
            }
            for (int i = 0; i < width && !pending.empty() && !counts.stopped; ++i) {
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
            else {
                if(flex)std::fprintf(stderr,"[B10] release slot=%d cancel=%d aligned=%d size=%zu accepted=%d\n",job->slot,int(cancelled),int(job->publish),job->history.size(),job->accepted);
                if(flex && !cancelled && job->publish && !job->key.empty()){if(!job->committed_eos) job->history.pop_back();idle[job->slot]=job;}
                slots[job->slot].reset();
            }
            admit();
        }
        bool ready(int i) const { return slots[i] && slots[i]->ready; }
        void run() noexcept {
            try {
                V ids, positions, depths, drafted, accepted;
                VV inputs, outputs;
                bool previous_policy_on = false;
                std::unique_lock lock(mu);
                for (;;) {
                    cv.wait(lock, [&] {
                        return counts.stopped || std::any_of(slots.begin(), slots.end(),
                            [](const Ptr& j) { return j && j->ready; });
                    });
                    // Give all admitted callers one shared grace period, not one per slot.
                    cv.wait_for(lock, std::chrono::milliseconds(1), [&] {
                        return counts.stopped || std::all_of(slots.begin(), slots.end(),
                            [](const Ptr& j) { return !j || j->ready; });
                    });
                    if (counts.stopped) return;
                    auto batch = slots;
                    inputs.clear(); depths.clear(); ids.clear(); positions.clear();
                    size_t prompts = 0;
                    for (int i = 0; i < width; ++i) {
                        if (!ready(i)) continue;
                        auto& j = *batch[i];
                        ids.push_back(i);
                        positions.push_back(j.position);
                        inputs.push_back(std::move(j.input));
                        depths.push_back(j.depth);
                        prompts += j.prefill;
                        j.ready = false;
                    }
                    if (ids.empty()) continue;
                    // Count all admitted slots, even prefill and callers between rows.
                    const int active = adaptive_max_active ? std::count_if(batch.begin(), batch.end(),
                        [](const Ptr& j) { return bool(j); }) : 0;
                    const bool policy_on = active <= adaptive_max_active;
                    if (!policy_on) std::fill(depths.begin(), depths.end(), 0);
                    outputs.assign(ids.size(), V{});
                    drafted.assign(ids.size(), -1);
                    accepted.assign(ids.size(), -1);
                    lock.unlock();
                    step(ids, positions, inputs, depths, outputs, drafted, accepted);
                    if (outputs.size() != ids.size() || drafted.size() != ids.size() || accepted.size() != ids.size())
                        throw std::runtime_error("invalid Nemo B2 result shape");
                    for (size_t r = 0; r < ids.size(); ++r) {
                        if (accepted[r] < 0 || accepted[r] > drafted[r] || drafted[r] > depths[r] ||
                            outputs[r].size() != size_t(accepted[r] + 1) ||
                            std::any_of(outputs[r].begin(), outputs[r].end(), [&](int t) { return t < 0 || t >= vocab; }))
                            throw std::runtime_error("invalid Nemo B2 step result");
                    }
                    lock.lock();
                    if (adaptive_max_active) {
                        if (counts.dispatches && previous_policy_on != policy_on) ++counts.policy_switches;
                        previous_policy_on = policy_on;
                        if (policy_on) ++counts.policy_on;
                        else ++counts.policy_off;
                        ++counts.policy_by_active[active];
                    }
                    ++counts.dispatches;
                    counts.prefill_rows += prompts;
                    counts.decode_rows += ids.size() - prompts;
                    const bool paired = ids.size() == 2 && drafted[0] && drafted[1];
                    const bool quad = ids.size() == 4 && std::all_of(drafted.begin(), drafted.end(),
                        [](int k) { return k > 0; });
                    counts.spec_quads += quad;
                    counts.spec_pairs += paired;
                    if (ids.size() == 4) {
                        ++counts.quads;
                        if (!prompts) ++counts.decode_quads;
                    }
                    if (ids.size() == 2) {
                        if (!prompts && accepted[0] != accepted[1]) ++counts.unequal_pairs;
                        if (!prompts) ++counts.decode_pairs;
                        else if (prompts == 2) ++counts.prefill_pairs;
                        else ++counts.mixed_pairs;
                    }
                    for (size_t row = 0; row < ids.size(); ++row) {
                        int i = ids[row];
                        counts.drafted += drafted[row];
                        counts.accepted += accepted[row];
                        if (counts.stopped || slots[i] != batch[i]) continue;
                        auto& j = *batch[i];
                        j.result = std::move(outputs[row]);
                        j.batched = paired || quad;
                        j.drafted = drafted[row];
                        j.accepted = accepted[row];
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
    NemoB2Scheduler(int vocab, int capacity, const std::set<int>& eos, int depth, int chunk, Step step,
                    int width = 2, int adaptive_max_active = 0, bool flex=false)
        : state_(std::make_shared<State>(vocab, capacity, eos, depth, chunk, std::move(step), width, adaptive_max_active, flex)),
          worker_([s = state_] { s->run(); }) {}
    ~NemoB2Scheduler() { shutdown(); }

    // From the owner, never from Step. The device must outlive shutdown.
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
        auto budget = req.thinking_budget;
        struct BudgetAudit {
            const ThinkingBudget& current;
            ~BudgetAudit() {
                if (current.enabled() && std::getenv("XE_B4_AUDIT"))
                    std::fprintf(stderr,"[budget] cap=%d used=%d forced=%d\n",current.budget(),current.thinking_tokens(),int(current.forced()));
            }
        } audit{budget};
        if (!cb || req.structured || !req.images.empty() ||
            p.temperature != 0 || p.has_penalties() || p.reports_logprobs() || p.suppressed_token_id >= 0 ||
            p.repetition_guard || p.max_generation_seconds != 0)
            throw std::invalid_argument("Nemo B2 requires unconstrained greedy text generation");
        if (req.prompt_ids.empty() || req.prompt_ids.size() >= size_t(s->capacity) || req.max_tokens <= 0 ||
            std::any_of(req.prompt_ids.begin(), req.prompt_ids.end(), [&](int t) { return t < 0 || t >= s->vocab; }))
            throw std::invalid_argument("invalid Nemo B2 prompt or token budget");
        GenerateStats stats;
        stats.prompt_tokens = int(req.prompt_ids.size());
        const int limit = std::min(req.max_tokens, s->capacity - stats.prompt_tokens);
        auto job = std::make_shared<Job>();
        if(s->flex){
            if(req.max_tokens>limit) throw std::invalid_argument("B8 request exceeds 128K including answer");
            job->pages=stats.prompt_tokens+limit>65536?2:1;
            job->key=req.b8_session; job->original=int(req.prompt_ids.size());
            job->history.assign(req.prompt_ids.begin(),req.prompt_ids.end());
        }
        {
            std::lock_guard lock(s->mu);
            s->check();
            if (s->pending.size() >= max_pending) {
                ++s->counts.rejected;
                throw std::runtime_error("Nemo B2 queue full");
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
        stats.cached_tokens=job->cached;
        if(s->flex && !job->key.empty()) stats.prefix_result=job->cached?PrefixCacheResult::Live:PrefixCacheResult::Miss;
        int last_chunk=0;
        for (int pos = job->cached; ;) {
            if (aborted()) return stats;
            const bool prefill = pos < stats.prompt_tokens;
            int n = prefill ? std::min(s->chunk, stats.prompt_tokens - pos) : 1;
            {
                std::lock_guard lock(s->mu);
                s->check();
                if(s->flex && prefill){
                    int active=0; bool interactive=!s->pending.empty();
                    for(auto& other:s->slots)if(other){++active;if(other!=job && !other->prefill)interactive=true;}
                    int chunk=interactive?64:(active==1?256:128);
                    if(chunk!=last_chunk)std::fprintf(stderr,"[B8] prefill=%d active=%d\n",chunk,active);
                    last_chunk=chunk;n=std::min(chunk,stats.prompt_tokens-pos);
                }
                job->position = pos;
                job->prefill = prefill;
                job->depth = prefill ? 0 : std::min(s->depth, limit - stats.completion_tokens - 1);
                // Step commits accepted drafts before returning. At most one
                // thinking token can be spent per draft, even across reopens.
                // Keep the first possible forced token in the uncommitted
                // bonus row; serialize the wrap-up and resume after closure.
                if (!budget.settled()) {
                    const int remaining = std::max(0, budget.budget() - budget.thinking_tokens());
                    job->depth = std::min(job->depth, remaining);
                }
                if (prefill) job->input.assign(req.prompt_ids.begin()+pos, req.prompt_ids.begin()+pos+n);
                else job->input.assign(1, token);
                job->result.clear();
                job->ready = true;
                s->cv.notify_all();
            }
            if (!wait([&] { return !job->result.empty(); })) return stats;
            pos += n + job->accepted; // No further worker writes until the next ready signal.
            auto now = Clock::now();
            if (prefill) {
                stats.prefill_tokens += n;
                stats.prefill_ms = std::chrono::duration<double, std::milli>(now - start).count();
                if (stats.prefill_tokens+stats.cached_tokens < stats.prompt_tokens) continue;
                first = now;
            } else stats.decode_ms = std::chrono::duration<double, std::milli>(now - first).count();
            stats.spec_rounds += job->drafted > 0;
            stats.spec_drafted += job->drafted;
            stats.spec_accepted += job->accepted;
            stats.spec_batched_steps += job->batched;
            for (int next : job->result) {
                if (aborted()) return stats;
                {
                    std::lock_guard lock(s->mu);
                    s->check();
                }
                token = budget.apply_step(next);
                if (token < 0 || token >= s->vocab)
                    throw std::invalid_argument("invalid Nemo B2 thinking budget token");
                if(s->flex && !job->key.empty()){
                    job->history.push_back(token);
                    // Only committed tokens can be reused. Never publish half a speculative step.
                    job->publish=(pos==int(job->history.size())-1);
                }
                ++stats.completion_tokens;
                if (req.on_generated_token) req.on_generated_token();
                if (req.stop_on_eos && s->eos.count(token)) {
                    // At depth one an accepted EOS is already in KV. Do not
                    // include its unsampled bonus, or remove the committed EOS.
                    if (s->flex && !job->key.empty() && token==next && job->accepted==1 &&
                        pos==int(job->history.size()) && job->result.size()==2) {
                        job->committed_eos=true;
                        job->publish=true;
                    }
                    lease.cancelled = false;
                    return stats;
                }
                if (!cb(token, nullptr)) return stats;
                if (stats.completion_tokens == limit) {
                    stats.finish_reason = "length";
                    lease.cancelled = false;
                    return stats;
                }
            }
        }
    }
};
} // namespace xe2