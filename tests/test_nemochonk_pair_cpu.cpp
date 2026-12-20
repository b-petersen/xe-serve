// SPDX-License-Identifier: Apache-2.0
// Host-only: link nemochonk_model.cpp with -ffunction-sections -Wl,--gc-sections.
#include "nemochonk_model.hpp"
#include <cassert>
#include <stdexcept>
#include <type_traits>

using namespace xe2;
using Decode = void (NemoChonkPipeline::*)(const std::vector<int32_t>&, const std::vector<int>&,
                                         const std::vector<int>&, std::vector<int>&);
static_assert(std::is_same_v<Decode, decltype(&NemoChonkPipeline::decode_pair)>);

template<class F> void rejected(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}

int main() {
    NemoChonkPipelineOptions opt;
    assert(!opt.pair_mode);
    opt.pair_mode = true;
    rejected([&]{ detail::validate_nc_pair_options(opt); });
    opt.tp = 2;
    rejected([&]{ detail::validate_nc_pair_options(opt); });
    opt.model.mtp_disable = true;
    detail::validate_nc_pair_options(opt);
    for (int i = 0; i < 5; ++i) {
        auto bad = opt;
        if (i == 0) bad.model.rollback = true;
        if (i == 1) bad.ep = 2;
        if (i == 2) bad.pp = 2;
        if (i == 3) bad.model.expert_vram_slots = 1;
        if (i == 4) bad.devices = {1, 1};
        rejected([&]{ detail::validate_nc_pair_options(bad); });
    }
    detail::NcPairPositions state{};
    auto step = [&](std::vector<int32_t> t, std::vector<int> s, std::vector<int> p) {
        state = state.advance(t, s, p, 16, 4);
    };
    rejected([&]{ step({}, {}, {}); });
    rejected([&]{ step({1,2,3}, {0,1,0}, {0,0,0}); });
    rejected([&]{ step({1,2}, {1,1}, {0,0}); });
    rejected([&]{ step({1}, {}, {0}); });
    rejected([&]{ step({1}, {0}, {}); });
    rejected([&]{ step({1}, {2}, {0}); });
    rejected([&]{ step({1}, {-1}, {0}); });
    rejected([&]{ step({16}, {0}, {0}); });
    rejected([&]{ step({-1}, {0}, {0}); });
    rejected([&]{ step({1}, {0}, {1}); });
    step({3}, {1}, {0});
    step({4,5}, {1,0}, {1,0});
    rejected([&]{ step({4,5}, {0,1}, {1,3}); });
    step({6,7}, {0,1}, {1,2});
    step({8,9}, {1,0}, {3,0}); // recycle 0, preserve 1
    rejected([&]{ step({1}, {1}, {4}); });
    rejected([&]{ step({1}, {0}, {2}); });
    step({10,15}, {0,1}, {1,0});
}
