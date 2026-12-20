// SPDX-License-Identifier: Apache-2.0
#include "nemo_b2_scheduler.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <barrier>
#include <future>
#include <iostream>

using Scheduler = xe2::NemoB2Scheduler;
using V = Scheduler::V;
using VV = Scheduler::VV;

// Accept every requested draft. The committed history must always equal the
// prompt plus streamed output except for the final (uncommitted) bonus.
static void budget() {
    V history, depths, seen;
    Scheduler s(100, 64, {}, 3, 2, [&](const V&, const V& pos, const VV& in,
                                     const V& d, VV& out, V& drafted, V& accepted) {
        assert(pos[0] == int(history.size()));
        history.insert(history.end(), in[0].begin(), in[0].end());
        depths.push_back(d[0]);
        drafted[0] = accepted[0] = d[0];
        for (int i = 0; i <= d[0]; ++i) {
            out[0].push_back(history.back() + 1);
            if (i < d[0]) history.push_back(out[0].back());
        }
    });
    GenerateRequest r;
    r.prompt_ids = {1,2,3};
    r.max_tokens = 8;
    r.thinking_budget = xe2::ThinkingBudget(2, true, 10, 20, -1, {30,31});
    auto stats = s.submit(r, [&](int id, auto*) { seen.push_back(id); return true; });
    assert(seen == V({4,5,30,31,20,21,22,23}));
    assert(history == V({1,2,3,4,5,30,31,20,21,22}));
    assert(depths == V({0,0,1,0,0,2}));
    assert(stats.completion_tokens == 8 && stats.spec_accepted == 3);
    assert(!r.thinking_budget.forced() && !r.thinking_budget.thinking_tokens());

    auto check = [&](xe2::ThinkingBudget b, V expected) {
        history.clear(); depths.clear(); seen.clear();
        r.max_tokens = int(expected.size());
        r.thinking_budget = b;
        s.submit(r, [&](int id, auto*) { seen.push_back(id); return true; });
        assert(seen == expected);
        V committed = {1,2,3};
        committed.insert(committed.end(), expected.begin(), expected.end()-1);
        assert(history == committed);
    };
    check({0, true, 10, 20}, {20,21,22,23}); // force first prefill prediction
    check({2, false, 5, 20}, {4,5,6,7,20,21}); // opens in an accepted draft
    check({3, true, 10, 5, -1, {30}}, {4,5,6,7,8,9}); // natural close
    check({1, true, 10, 20, -1, {30,31}}, {4,30}); // length during wrap-up
    check({1, true, xe2::ReasoningBlock{21,0,20,true}}, {4,20,21,20,21,20});
    check({}, {4,5,6,7,8,9});
    assert(depths == V({0,0,3,0}));

}

static void quads() {
    std::barrier start(4);
    int full = 0;
    auto step = [&](const V& ids, const V&, const VV& in, const V& d, VV& out, V& drafted, V& accepted) {
        if (d == V({1,1,1,1})) ++full;
        for (size_t i = 0; i < ids.size(); ++i) {
            assert(d[i] == 0 || d[i] == 1);
            drafted[i] = accepted[i] = d[i];
            out[i].push_back(in[i].back()+1);
            if (d[i]) out[i].push_back(in[i].back()+2);
        }
    };
    for (int depth : {2,3}) {
        try { Scheduler bad(100, 64, {}, depth, 2, step, 4); assert(false); }
        catch (const std::invalid_argument&) {}
    }
    Scheduler s(100, 64, {}, 1, 2, step, 4);
    std::future<void> clients[4];
    for (int i = 0; i < 4; ++i) clients[i] = std::async(std::launch::async, [&,i] {
        GenerateRequest r;
        r.prompt_ids = {i};
        r.max_tokens = 32;
        r.on_start = [&] { start.arrive_and_wait(); };
        int expected = i;
        auto stats = s.submit(r, [&](int id, auto*) { assert(id == ++expected); return true; });
        assert(expected == i + 32 && stats.spec_accepted == 15);
    });
    for (auto& client : clients) client.get();
    assert(full > 0 && s.metrics().decode_quads >= unsigned(full));
    assert(s.metrics().spec_quads == unsigned(full));
}

int main() {
    quads();
    budget();
    std::cout << "B4 scheduler OK\n";
}
