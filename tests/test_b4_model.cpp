// SPDX-License-Identifier: Apache-2.0
// CPU only: link nemochonk_model.cpp with function sections and --gc-sections.
#include "nemochonk_model.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdlib>
#include <stdexcept>
using namespace xe2;
using namespace xe2::detail;
using V = std::vector<int>;
using VV = std::vector<V>;

template<class F> void reject(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    assert(false);
}

int main() {
    NemoChonkPipelineOptions opt;
    opt.tp = 2;
    opt.pair_mode = true;
    opt.pair_width = 4;
    opt.model.rollback = true;
    validate_nc_pair_options(opt);
    opt.model.rollback = false;
    reject([&]{ validate_nc_pair_options(opt); });
    NcPairPositions state{{8, 9, 2, 4}};
    auto plan = [&](V depth, int limit = 32) {
        return nc_b2_plan(state, {3, 0, 2, 1}, {4, 8, 2, 9}, {{10},{11},{12},{13}},
                          depth, 64, limit, true, 4);
    };
    auto rows = plan(V(4, 1));
    assert(rows[0].slot == 3 && rows[2].depth == 1);
    reject([&]{ plan({1, 1, 2, 1}); });
    reject([&]{ plan({0, 0, 0, 3}, 10); }); // validate before clamping
    assert(plan(V(4, 1), 10)[3].depth == 0);
    assert(setenv("XE_B3_DRAFT_PAIR", "1", 1) == 0);
    const char* flag = std::getenv("XE_B3_DRAFT_PAIR");
    assert(nc_b3_pair(flag, rows));
    assert(!nc_b3_pair("0", rows) && !nc_b3_pair("10", rows));
    assert(!nc_b3_pair(flag, plan(V(4, 1), 10)));
    assert(!nc_b3_pair(flag, plan({1,0,1,1})));
    assert(!nc_b3_pair(flag, {rows[0], rows[1], rows[2], rows[0]}));
    auto partial = nc_b2_plan(state, {2,3,0}, {2,4,8}, {{7},{8},{9}}, {1,1,1}, 64, 32, true, 4);
    assert(nc_b3_pair(flag, partial));
    V short_batch{7,8,9};
    nc_b3_pack(partial, short_batch, {10,11,12});
    assert(short_batch == V({7,10,8,11,9,12}));

    V packed{10,11,12,13};
    reject([&]{ nc_b3_pack(rows, packed, {1,2}); });
    nc_b3_pack(rows, packed, {20,21,22,23});
    assert(packed == V({10,20,11,21,12,22,13,23}));
    // All independent accept/reject combinations, including ring wraparound.
    for (int mask = 0; mask < 16; ++mask) {
        VV history(4);
        V predictions(8);
        auto next = state;
        for (int i = 0; i < 4; ++i) {
            auto& seg = rows[i];
            assert(seg.row == 2*i && seg.drafts == 1);
            const int s = seg.slot, take = (mask >> s) & 1;
            seg.ring = s + 1;
            predictions[2*i] = take ? 20+i : 30+i;
            predictions[2*i+1] = 40+i;
            V out;
            int accepted = seg.resolve(packed, predictions, 2*i, out);
            assert(accepted == take && out == (take ? V{20+i,40+i} : V{30+i}));
            assert(seg.committed_ring(accepted) == (s + 2 + take) % 5);
            history[s].assign(seg.pos, s);
            seg.commit(history[s], packed, accepted);
            next.expected[s] = int(history[s].size());
        }
        V pos(next.expected, next.expected + 4);
        auto follow = nc_b2_plan(next, {0,1,2,3}, pos, VV(4,V{1}), V(4,1), 64, 32, true, 4);
        for (int i = 0; i < 4; ++i) {
            const int s = rows[i].slot, take = (mask >> s) & 1;
            assert(pos[s] == state.expected[s] + 1 + take);
            assert(history[s].back() == (take ? 20 : 10) + i);
            assert(follow[s].draft_hidden_row(state.expected[s], 1 + take, pos[s] - 1) == take);
        }
    }
}
