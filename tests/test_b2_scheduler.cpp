// SPDX-License-Identifier: Apache-2.0
#include "nemo_b2_scheduler.hpp"
#include <atomic>
#include <barrier>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <future>
#include <iostream>

using Scheduler = xe2::NemoB2Scheduler;
using namespace std::chrono_literals;

static GenerateRequest request(std::vector<int32_t> prompt, int n) {
    GenerateRequest r;
    r.prompt_ids = std::move(prompt);
    r.max_tokens = n;
    return r;
}

using V = std::vector<int>;
using VV = std::vector<V>;

static void segments() {
    V pos, depths, seen;
    VV inputs;
    Scheduler s(100, 12, {99}, 3, 2, [&](const V& slots, const V& p, const VV& in,
                                         const V& d, VV& out, V& drafted, V& accepted) {
        assert(slots == V{0});
        pos.push_back(p.at(0)); depths.push_back(d.at(0)); inputs.push_back(in.at(0));
        drafted.at(0) = d[0];
        accepted.at(0) = d[0] == 3 ? 2 : d[0];
        for (int k = 1; k <= accepted[0]+1; ++k) out.at(0).push_back(in[0].back()+k);
    });
    auto x = s.submit(request({1,2,3,4,5}, 100), [&](int t, auto*) { seen.push_back(t); return true; });
    assert(pos == V({0,2,4,5,8}));
    assert(inputs == VV({{1,2},{3,4},{5},{6},{9}}));
    assert(depths == V({0,0,0,3,2}));
    assert(seen == V({6,7,8,9,10,11,12}));
    assert(x.completion_tokens == 7 && x.prefill_tokens == 5 && x.finish_reason == "length");
    assert(x.spec_rounds == 2 && x.spec_drafted == 5 && x.spec_accepted == 4 && !x.spec_batched_steps);
    assert(s.metrics().dispatches == 5 && s.metrics().drafted == 5 && s.metrics().accepted == 4);
}

static void pairs() {
    std::barrier start(2);
    V history[2];
    unsigned both = 0, unequal = 0;
    Scheduler s(200, 64, {}, 3, 2, [&](const V& ids, const V& pos, const VV& in,
                                       const V& d, VV& out, V& drafted, V& accepted) {
        for (size_t i = 0; i < ids.size(); ++i) {
            auto& h = history[ids[i]];
            if (!pos[i]) h.clear();
            assert(int(h.size()) == pos[i]);
            for (int t : in[i]) {
                assert(h.empty() || t == h.back()+1);
                h.push_back(t);
            }
            drafted[i] = std::min(d[i], 2);
            accepted[i] = h.front() == 1 ? drafted[i] : 0;
            for (int j = 0; j < accepted[i]; ++j) {
                out[i].push_back(h.back()+1);
                h.push_back(out[i].back());
            }
            out[i].push_back(h.back()+1);
        }
        if (ids.size() == 2) {
            both += drafted[0] && drafted[1];
            if (pos[0] >= (history[0].front()==1 ? 2 : 6) && pos[1] >= (history[1].front()==1 ? 2 : 6))
                unequal += accepted[0] != accepted[1];
        }
    });
    auto launch = [&](V prompt) {
        return std::async(std::launch::async, [&, prompt] {
            auto r = request(prompt, 24);
            r.on_start = [&] { start.arrive_and_wait(); };
            int last = prompt.back();
            auto caller = std::this_thread::get_id();
            auto x = s.submit(r, [&](int t, auto*) {
                assert(caller == std::this_thread::get_id() && t == last+1);
                last = t;
                return true;
            });
            assert(last == prompt.back()+24);
            return x;
        });
    };
    auto f = launch({1,2}), g = launch({90,91,92,93,94,95});
    auto x = f.get(), y = g.get();
    auto m = s.metrics();
    assert(m.prefill_pairs && m.mixed_pairs && m.decode_pairs && both && unequal);
    assert(m.spec_pairs == both && m.unequal_pairs == unequal);
    assert(x.spec_batched_steps == int(both) && y.spec_batched_steps == int(both));
    assert(x.spec_accepted && !y.spec_accepted && m.accepted == unsigned(x.spec_accepted));
    assert(m.drafted == unsigned(x.spec_drafted + y.spec_drafted));
}

template<class F> static void must_fail(F f) {
    try { f(); } catch (const std::exception&) { return; }
    assert(false);
}

static bool accept(int32_t, const xe2::TokenLogprobInfo*) { return true; }

static void limits_and_stops() {
    std::vector<int> positions, seen;
    Scheduler s(20, 5, {9}, 0, 1, [&](const V&, const V& pos, const VV& t, const V&, VV& out, V& d, V& a) {
        positions.push_back(pos.at(0));
        out.at(0) = {t.at(0).back() + 1}; d[0] = a[0] = 0;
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
    Scheduler s(100, 16, {}, 3, 1, [&](const V& ids, const V& pos, const VV& in, const V&, VV& out, V& d, V& a) {
        assert(ids.at(0) == 0);
        const V& t = in.at(0);
        if (t[0] == 1) { entered.set_value(); gate.wait(); }
        if (t[0] == 50) assert(pos[0] == 0);
        out[0] = {t[0] + 1}; d[0] = a[0] = 0;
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
    Scheduler s(20, 8, {}, 1, 1, [&](const V& ids, const V&, const VV&, const V&, VV& out, V& d, V& a) {
        entered.set_value(); gate.wait();
        for (size_t i = 0; i < ids.size(); ++i) { out[i] = {3}; d[i] = a[i] = 0; }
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

static void bursts() {
    Scheduler::Step step = [](const V&, const V&, const VV& in, const V& depth, VV& out, V& d, V& a) {
        d[0] = a[0] = depth[0];
        for (int i = 1; i <= depth[0]+1; ++i) out[0].push_back(in[0].back()+i);
    };
    Scheduler s(20, 10, {4}, 3, 128, step);
    auto r = request({1}, 5);
    int generated = 0;
    r.on_generated_token = [&] { ++generated; };
    V seen;
    auto collect = [&](int t, auto*) { seen.push_back(t); return true; };
    auto x = s.submit(r, collect);
    assert(x.completion_tokens == 3 && generated == 3 && seen == V({2,3}));
    r.stop_on_eos = false;
    seen.clear();
    r.abort_probe = [&] { return seen.size() == 2; };
    x = s.submit(r, collect);
    assert(x.completion_tokens == 2 && generated == 5 && seen == V({2,3}));
    assert(s.metrics().cancelled == 1 && s.metrics().accepted == 6 && s.metrics().dispatches == 4);
    must_fail([&] { Scheduler bad(20,10,{20},1,1,step); });
    must_fail([&] { Scheduler bad(20,10,{-1},1,1,step); });
    for (int k : {-1,4}) must_fail([&] { Scheduler bad(20,10,{},k,1,step); });
    for (int n : {0,513}) must_fail([&] { Scheduler bad(20,10,{},0,n,step); });
}

static void fail_closed() {
    for (int mode = 0; mode < 10; ++mode) {
        Scheduler s(10, 8, {}, 3, 2, [mode](const V&, const V&, const VV&, const V&, VV& out, V& d, V& a) {
            out[0] = {2}; d[0] = a[0] = 0;
            switch (mode) {
                case 0: throw std::runtime_error("device");
                case 1: out.clear(); break;
                case 2: out[0] = {10}; break;
                case 3: out[0].clear(); break;
                case 4: d.clear(); break;
                case 5: a.clear(); break;
                case 6: d[0] = 1; break;
                case 7: a[0] = -1; break;
                case 8: a[0] = 1; out[0].push_back(3); break;
                case 9: out[0].push_back(3); break;
            }
        });
        for (int i = 0; i < 2; ++i) must_fail([&] { s.submit(request({1}, 1), accept); });
        assert(s.metrics().failures == 1 && s.metrics().stopped);
    }
}

int main() {
    bursts();
    limits_and_stops();
    recycle_in_flight();
    queue_and_shutdown();
    fail_closed();
    pairs();
    segments();
    std::cout << "B2 scheduler OK\n";
}
