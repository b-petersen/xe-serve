// SPDX-License-Identifier: Apache-2.0
#include "nemo_b2_scheduler.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <future>

using Scheduler = xe2::NemoB2Scheduler;
using V = Scheduler::V;
using VV = Scheduler::VV;

static void configuration() {
    auto step = [](const V&, const V&, const VV&, const V&, VV&, V&, V&) {};
    auto valid = [&](int width, int depth, int threshold) {
        try { Scheduler s(100, 64, {}, depth, 1, step, width, threshold); }
        catch (const std::invalid_argument&) { return false; }
        return true;
    };
    assert(!valid(4, 1, -1) && !valid(4, 1, 5));
    assert(!valid(2, 1, 1) && !valid(4, 0, 1));
    assert(valid(2, 3, 0) && valid(4, 0, 0));
    for (int n = 1; n <= 4; ++n) assert(valid(4, 1, n));
}

// Hold peers at admission, before their first prompt row is ready. The
// continuing stream is the only ready row even at occupancy four.
static void crossings(int threshold) {
    V depths, slots, positions;
    Scheduler s(100, 64, {}, 1, 1, [&](const V& ids, const V& pos, const VV& in,
                                      const V& d, VV& out, V& drafted, V& accepted) {
        assert(ids.size() == 1);
        slots.push_back(ids[0]);
        positions.push_back(pos[0]);
        depths.push_back(d[0]);
        drafted[0] = d[0];
        accepted[0] = 0;
        out[0] = {in[0][0] + 1};
    }, 4, threshold);
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::vector<std::future<void>> peers;
    GenerateRequest r;
    r.prompt_ids = {1};
    r.max_tokens = 7;
    int emitted = 0;
    auto stats = s.submit(r, [&](int token, auto*) {
        ++emitted;
        assert(token == emitted + 1);
        if (emitted >= 2 && emitted <= 4) {
            std::promise<void> admitted;
            auto ready = admitted.get_future();
            peers.push_back(std::async(std::launch::async, [&, signal = std::move(admitted)]() mutable {
                GenerateRequest peer = r;
                bool cancel = false;
                peer.on_start = [&] { signal.set_value(); gate.wait(); cancel = true; };
                peer.abort_probe = [&] { return cancel; };
                auto result = s.submit(peer, [](int, auto*) { assert(false); return false; });
                assert(result.completion_tokens == 0);
            }));
            ready.get();
            assert(s.metrics().active == size_t(emitted));
        } else if (emitted == 5) {
            release.set_value();
            for (auto& peer : peers) peer.get();
            assert(s.metrics().active == 1);
        } else if (emitted == 6) {
            GenerateRequest replacement = r;
            replacement.prompt_ids = {40};
            replacement.max_tokens = 3;
            V seen;
            s.submit(replacement, [&](int id, auto*) { seen.push_back(id); return true; });
            assert(seen == V({41,42,43}));
        }
        return true;
    });
    assert(stats.completion_tokens == 7);
    auto allowed = [&](int n) -> int { return !threshold || n <= threshold; };
    assert(slots == V({0,0,0,0,0,0,1,1,1,0}));
    assert(positions == V({0,1,2,3,4,5,0,1,2,6}));
    assert(depths == V({0,1,allowed(2),allowed(3),allowed(4),1,0,allowed(2),0,0}));
    auto m = s.metrics();
    assert(m.cancelled == 3 && !m.active && !m.queued && !m.failures);
    assert(m.dispatches == 10);
    const std::array<uint64_t, 5> occupancy{0,4,4,1,1};
    uint64_t on = 0;
    for (int n = 0; n <= 4; ++n) {
        assert(m.policy_by_active[n] == (threshold ? occupancy[n] : 0));
        if (n <= threshold) on += occupancy[n];
    }
    assert(m.policy_on == on && m.policy_off == (threshold ? m.dispatches - on : 0));
    const uint64_t switches[] = {0,4,2,2,0};
    assert(m.policy_switches == switches[threshold]);
}

int main() {
    configuration();
    for (int n = 0; n <= 4; ++n) crossings(n);
}
