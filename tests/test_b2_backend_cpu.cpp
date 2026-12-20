// SPDX-License-Identifier: Apache-2.0
// Host only; link model with -ffunction-sections -Wl,--gc-sections.
#include "nemochonk_model.hpp"
#include <cassert>
#include <stdexcept>
#include <type_traits>
using namespace xe2;
using V = std::vector<int>;
using VV = std::vector<V>;
using Step = void (NemoChonkPipeline::*)(const V&, const V&, const VV&, const V&, VV&, V&, V&);
static_assert(std::is_same_v<Step, decltype(&NemoChonkPipeline::b2_step)>);

template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}
int main() {
    NemoChonkPipelineOptions opt;
    opt.pair_mode = true;
    opt.tp = 2;
    opt.model.rollback = true;
    detail::validate_nc_pair_options(opt);
    detail::NcPairPositions pos{{7, 3}};
    auto plan = [&](V s, V p, VV x, V k, bool mtp = true) {
        return detail::nc_b2_plan(pos, s, p, x, k, 32, 131, mtp);
    };
    auto rows = plan({1,0}, {3,7}, {V(128,5), {2}}, {0,3});
    assert(rows.size()==2 && rows[0].input==128 && rows[1].depth==3);
    auto& verify = rows[1];
    verify.row=128; verify.ring=4; verify.drafts=3;
    V packed(128,5);
    packed.insert(packed.end(),{2,11,12,13});
    for (int k=0; k<=3; ++k) {
        V predictions{6,11,12,13,14};
        predictions[k+1]=29;
        V output;
        assert(verify.resolve(packed,predictions,1,output)==k);
        assert(output.size()==size_t(k+1) && output.back()==29);
        assert(verify.committed_ring(k)==k);
        V history(7,3);
        verify.commit(history,packed,k);
        assert(history.size()==size_t(8+k) && history[7]==2 && history.back()==packed[128+k]);
        auto reset=plan({0},{0},{{5}},{0});
        reset[0].commit(history,packed,0);
        assert(history==V{5});
        assert(rows[0].resolve(packed,predictions,0,output)==0 && output==V{6});
        assert(rows[0].committed_ring(0)==0);
    }
    assert(plan({0},{0},{{2}},{3})[0].depth==0);
    pos.expected[0]=129;
    assert(plan({0},{129},{{2}},{3})[0].depth==1);
    reject([&]{plan({1},{3},{V(513,1)},{0});});
    reject([&]{plan({1},{3},{{1,2}},{1});});
    reject([&]{plan({1},{3},{{1,32}},{0});});
    reject([&]{plan({1},{3},{{}},{0});});
    reject([&]{plan({1},{3},{{1}},{4});});
    reject([&]{plan({1},{3},{{1}},{1},false);});
    reject([&]{plan({1},{3},{{1}},{});});
    reject([&]{plan({1,1},{3,3},{{1},{2}},{0,0});});
    reject([&]{plan({0},{129},{{1,2,3}},{0});});
    reject([&]{plan({1},{4},{{1}},{1});});
}
