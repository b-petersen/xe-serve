// SPDX-License-Identifier: Apache-2.0
#include "nemo_pair_scheduler.hpp"
#include <atomic>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <future>
#include <iostream>

using Scheduler = xe2::NemoPairScheduler;
using namespace std::chrono_literals;

static GenerateRequest request(std::vector<int32_t> prompt, int n) {
    GenerateRequest r;
    r.prompt_ids = std::move(prompt);
    r.max_tokens = n;
    return r;
}

static void arrivals() {
    std::promise<void> entered, release, admitted;
    auto gate = release.get_future();
    std::vector<int> history[2], a, b;
    int calls = 0;
    Scheduler s(100, 32, {99}, [&](const auto& tokens, const auto& slots, const auto& positions, auto& next) {
        if (!calls++) { entered.set_value(); gate.wait(); }
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& h = history[slots[i]];
            if (!positions[i]) h.clear();
            assert(int(h.size()) == positions[i]);
            h.push_back(tokens[i]);
            next.at(i) = tokens[i] + 1;
        }
    });
    auto first = std::async(std::launch::async, [&] {
        return s.submit(request({1,3,5}, 5), [&](int t, auto*) { a.push_back(t); return true; });
    });
    entered.get_future().wait();
    auto second = std::async(std::launch::async, [&] {
        auto r = request({10,15,20}, 4);
        const auto caller = std::this_thread::get_id();
        r.on_start = [&] { admitted.set_value(); };
        return s.submit(r, [&](int t, auto*) { assert(caller == std::this_thread::get_id()); b.push_back(t); return true; });
    });
    admitted.get_future().wait();
    release.set_value();
    auto x = first.get(), y = second.get();
    assert(x.prefill_tokens == 3 && x.decode_tokens() == 4 && x.finish_reason == "length");
    assert(y.prefill_tokens == 3 && y.decode_tokens() == 3);
    assert((a == std::vector<int>{6,7,8,9,10}));
    assert((b == std::vector<int>{21,22,23,24}));
    assert((history[0] == std::vector<int>{1,3,5,6,7,8,9}));
    assert((history[1] == std::vector<int>{10,15,20,21,22,23}));
    auto m = s.metrics();
    assert(m.decode_pairs && m.prefill_pairs && m.dispatches == unsigned(calls));
    assert(m.prefill_rows == 6 && m.decode_rows == 7);
    assert(m.dispatches + m.decode_pairs + m.prefill_pairs + m.mixed_pairs == 13);
}

template<class F> static void must_fail(F f) {
    try { f(); } catch (const std::exception&) { return; }
    assert(false);
}

static bool accept(int32_t, const xe2::TokenLogprobInfo*) { return true; }

static void limits_and_stops() {
    std::vector<int> positions, seen;
    Scheduler s(20, 5, {9}, [&](const auto& t, const auto&, const auto& pos, auto& out) {
        positions.push_back(pos.at(0));
        out.at(0) = t.at(0) + 1;
    });
    int generated = 0;
    auto r = request({7}, 4);
    r.on_generated_token = [&] { ++generated; };
    auto collect = [&](int t, auto*) { seen.push_back(t); return true; };
    auto stats = s.submit(r, collect);
    assert(stats.completion_tokens == 2 && generated == 2 && stats.finish_reason == "stop");
    assert((seen == std::vector<int>{8}));
    r.stop_on_eos = false;
    stats = s.submit(r, [&](int t, auto*) { return t != 9; });
    assert(stats.completion_tokens == 2 && generated == 4);
    stats = s.submit(request({3,4,5,6}, 1000), accept);
    assert(stats.completion_tokens == 1 && stats.finish_reason == "length");
    assert((positions == std::vector<int>{0,1,0,1,0,1,2,3}));
    for (auto bad : {request({},1), request({20},1), request({-1},1), request({1,2,3,4,5},1), request({1},0)})
        must_fail([&] { s.submit(bad, accept); });
    r.sampling.temperature = 1;
    must_fail([&] { s.submit(r, accept); });
    r.sampling.temperature = 0;
    r.sampling.suppressed_token_id = 8;
    must_fail([&] { s.submit(r, accept); });
    assert(positions.size() == 8);
    must_fail([&] { s.submit(request({1}, 1), [](int, auto*) -> bool { throw std::runtime_error("socket"); }); });
    stats = s.submit(request({2}, 1), accept);
    assert(stats.completion_tokens == 1 && !s.metrics().active);
}

static void recycle_in_flight() {
    std::promise<void> entered, release, admitted;
    auto gate = release.get_future();
    std::atomic<bool> cancel{false};
    std::vector<int> seen;
    Scheduler s(100, 16, {}, [&](const auto& t, const auto& ids, const auto& pos, auto& out) {
        assert(ids.at(0) == 0);
        if (t[0] == 1) { entered.set_value(); gate.wait(); }
        if (t[0] == 50) assert(pos[0] == 0);
        out[0] = t[0] + 1;
    });
    auto old = std::async(std::launch::async, [&] {
        auto r = request({1,2}, 2);
        r.abort_probe = [&] { return cancel.load(); };
        return s.submit(r, [](int, auto*) { assert(false); return false; });
    });
    entered.get_future().wait();
    cancel = true;
    assert(old.wait_for(2s) == std::future_status::ready);
    auto cancelled = old.get();
    assert(cancelled.completion_tokens == 0);
    auto replacement = std::async(std::launch::async, [&] {
        auto r = request({50}, 2);
        r.on_start = [&] { admitted.set_value(); };
        return s.submit(r, [&](int t, auto*) { seen.push_back(t); return true; });
    });
    admitted.get_future().wait();
    release.set_value();
    replacement.get();
    assert((seen == std::vector<int>{51,52}));
    assert(s.metrics().cancelled == 1);
}

static void queue_and_shutdown() {
    std::promise<void> entered, release;
    auto gate = release.get_future();
    Scheduler s(20, 8, {}, [&](const auto&, const auto&, const auto&, auto& out) {
        entered.set_value(); gate.wait(); out.at(0) = 3;
    });
    std::atomic<bool> cancel{false};
    auto start = [&](bool can_cancel) {
        return std::async(std::launch::async, [&, can_cancel] {
            auto r = request({1}, 1);
            r.abort_probe = [&] { return can_cancel && cancel.load(); };
            return s.submit(r, [](int, auto*) { assert(false); return false; });
        });
    };
    std::vector<std::future<GenerateStats>> jobs;
    jobs.push_back(start(false));
    entered.get_future().wait();
    jobs.push_back(start(false));
    while (s.metrics().active < 2) std::this_thread::yield();
    auto queued = start(true);
    for (size_t i = 1; i < Scheduler::max_pending; ++i) jobs.push_back(start(false));
    while (s.metrics().queued != Scheduler::max_pending) std::this_thread::yield();
    must_fail([&] { s.submit(request({2}, 1), accept); });
    cancel = true;
    auto stats = queued.get();
    assert(!stats.prefill_tokens && s.metrics().rejected == 1);
    auto stop = std::async(std::launch::async, [&] { s.shutdown(); });
    for (auto& job : jobs) must_fail([&] { job.get(); });
    release.set_value();
    stop.get();
    assert(!s.metrics().active && !s.metrics().queued && s.metrics().stopped);
    must_fail([&] { s.submit(request({1}, 1), accept); });
}

static void fail_closed() {
    for (int mode : {0,1,2,3}) {
        Scheduler s(10, 8, {}, [mode](const auto&, const auto&, const auto&, auto& out) {
            if (!mode) throw std::runtime_error("device");
            if (mode == 1) out.clear();
            if (mode == 2) out[0] = 10;
            // Mode 3 deliberately leaves an unwritten row.
        });
        for (int i = 0; i < 2; ++i) must_fail([&] { s.submit(request({1}, 1), accept); });
        assert(s.metrics().failures == 1 && s.metrics().stopped);
    }
}

int main() {
    arrivals();
    limits_and_stops();
    recycle_in_flight();
    queue_and_shutdown();
    fail_closed();
    std::cout << "nemo pair scheduler: PASS\n";
}
