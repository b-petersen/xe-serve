// SPDX-License-Identifier: Apache-2.0
// Host only; link nemochonk_model.cpp with function sections and --gc-sections.
#include "nemo_b2_scheduler.hpp"
#include "nemochonk_model.hpp"
#include <barrier>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <future>
using namespace xe2;
using S = NemoB2Scheduler;
using V = S::V;
using VV = S::VV;

template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}

static void scheduling() {
    std::barrier gate(4);
    V owners(4, -1), cursors(4);
    unsigned quads = 0, decodes = 0;
    S::Step step = [&](const V& slots, const V& pos, const VV& in, const V& depth,
                       VV& out, V& drafted, V& accepted) {
        if (slots.size() == 4) {
            assert(slots == V({0,1,2,3}));
            ++quads;
            if (pos == V(4,512) || pos == V(4,513)) ++decodes;
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            int slot = slots[i];
            assert(depth[i] == 0);
            if (!pos[i]) {
                owners.at(slot) = in[i].front();
                cursors[slot] = 0;
                assert(in[i] == V(512, owners[slot]));
            } else {
                assert(in[i] == V{owners.at(slot)});
            }
            assert(pos[i] == cursors[slot]);
            cursors[slot] += int(in[i].size());
            out[i] = {owners[slot]};
            drafted[i] = accepted[i] = 0;
        }
    };
    reject([&]{ S bad(64,600,{},2,512,step,4); });
    reject([&]{ S bad(64,600,{},0,512,step,3); });
    reject([&]{ S bad(64,600,{},0,513,step); });
    S pair(64,600,{},1,512,step);
    S sched(64,600,{},0,512,step,4);
    for (int round : {0,1}) {
        std::vector<std::future<void>> jobs;
        for (int id = 1+4*round; id <= 4+4*round; ++id) {
            jobs.push_back(std::async(std::launch::async, [&, id] {
                GenerateRequest req;
                req.prompt_ids.assign(512,id);
                req.max_tokens = 3;
                req.on_start = [&]{ gate.arrive_and_wait(); };
                auto stats = sched.submit(req, [&](int tok, auto*) {
                    assert(tok == id);
                    gate.arrive_and_wait();
                    return true;
                });
                assert(stats.completion_tokens == 3 && stats.prefill_tokens == 512);
            }));
        }
        for (auto& job : jobs) job.get();
    }
    // A partial dispatch after recycling must not inflate either quad counter.
    GenerateRequest solo;
    solo.prompt_ids.assign(512, 23);
    solo.max_tokens = 2;
    const auto before = sched.metrics();
    sched.submit(solo, [](int tok, auto*) { assert(tok == 23); return true; });
    auto m = sched.metrics();
    assert(m.dispatches == before.dispatches + 2 && m.quads == before.quads);
    assert(m.quads == quads && m.decode_quads == decodes && decodes > 0);
    assert(!m.active && !m.queued && !m.drafted && !m.failures);
}
static void planning() {
    NemoChonkPipelineOptions opt;
    assert(opt.pair_width == 2);
    opt.tp = 2;
    opt.pair_mode = true;
    opt.pair_width = 4;
    opt.model.rollback = true;
    opt.model.mtp_disable = false;
    detail::validate_nc_pair_options(opt);
    opt.model.rollback = false;
    opt.model.mtp_disable = true;
    detail::validate_nc_pair_options(opt);
    opt.pair_width = 3;
    reject([&]{ detail::validate_nc_pair_options(opt); });
    detail::NcPairPositions state{{1,2,3,4}};
    auto plan = [&](V slots, V pos, VV inputs, V depths, bool mtp = false, int width = 4) {
        return detail::nc_b2_plan(state, slots, pos, inputs, depths, 64, 516, mtp, width);
    };
    auto rows = plan({3,1,2,0},{4,2,3,1},VV(4,V(512,7)),V(4));
    assert(rows.size() == 4 && rows[0].slot == 3 && rows[3].input == 512);
    assert(!detail::nc_b3_pair("1",rows));
    auto next = state.advance({6,7},{3,2},{0,3},64,516,4);
    assert(next.expected[3] == 1 && next.expected[2] == 4 && next.expected[1] == 2);
    reject([&]{ plan({3,1,3},{4,2,0},{{1},{2},{3}},V(3)); });
    reject([&]{ plan({4},{0},{{1}},{0}); });
    reject([&]{ plan({3},{3},{{1}},{0}); });
    reject([&]{ plan({3},{4},{{1}},{0},false,2); });
    reject([&]{ plan({1},{2},{{1}},{1}); });
    assert(plan({1},{2},{{1}},{1},true)[0].depth == 1);
    reject([&]{ plan({1},{2},{{1}},{2},true); });
    reject([&]{ plan({0},{0},{V(513,1)},{0}); });
    auto pair = plan({0,1},{1,2},{V(512,1),{2}},{0,1},true,2);
    assert(pair[0].input == 512 && pair[1].depth == 1);
}
int main() { planning(); scheduling(); }
