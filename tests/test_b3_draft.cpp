// SPDX-License-Identifier: Apache-2.0
// CPU only: link nemochonk_model.cpp with -ffunction-sections -Wl,--gc-sections.
#include "nemochonk_model.hpp"
#include <cassert>
#include <stdexcept>
#include <limits>
using namespace xe2::detail;
using V = std::vector<int>;
int main() {
    NcPairPositions state{{9, 4}};
    auto plan = [&](int a, int b, int limit = 16) {
        return nc_b2_plan(state, {1, 0}, {4, 9}, {{2}, {7}}, {a, b}, 10, limit, true);
    };
    auto rows = plan(1, 1);
    assert(nc_b3_pair("1", rows));
    assert(!nc_b3_pair(nullptr, rows) && !nc_b3_pair("0", rows));
    assert(!nc_b3_pair("10", rows) && !nc_b3_pair("true", rows));
    assert(!nc_b3_pair("1", plan(1, 0)) && !nc_b3_pair("1", plan(2, 1)));
    assert(!nc_b3_pair("1", plan(1, 1, 10))); // no room for second draft
    assert(!nc_b3_pair("1", {rows[0]}) && !nc_b3_pair("1", {rows[0], rows[0]}));

    // Reversed slots, unequal committed lengths after rejection/acceptance.
    assert(rows[0].draft_hidden_row(3, 1, 3) == 0);
    assert(rows[1].draft_hidden_row(7, 2, 8) == 1);
    auto rejects = [](auto f) {
        try { f(); } catch (const std::exception&) { return true; }
        return false;
    };
    assert(rejects([&]{ rows[1].draft_hidden_row(7, 3, 8); }));
    assert(rejects([&]{ rows[1].draft_hidden_row(7, 2, 7); }));
    assert(rejects([&]{ rows[0].draft_hidden_row(4, 0, 3); }));
    V ids[2] = {{2, 1}, {6, 9}};
    std::vector<float> scores[2] = {{1, 3}, {2, 3}};
    V merged(2);
    nc_pair_merge(ids, scores, 10, merged);
    assert(merged == V({6, 1})); // second row ties go to rank zero
    V packed{2, 7};
    nc_b3_pack(rows, packed, merged);
    assert(packed == V({2, 6, 7, 1}));
    assert(rows[0].row == 0 && rows[1].row == 2 && rows[0].drafts == 1 && rows[1].drafts == 1);
    V out;
    assert(rows[0].resolve(packed, {6, 8, 4, 3}, 0, out) == 1 && out == V({6, 8}));
    assert(rows[1].resolve(packed, {6, 8, 4, 3}, 2, out) == 0 && out == V({4}));
    ids[1][1] = 4;
    assert(rejects([&]{ nc_pair_merge(ids, scores, 10, merged); }));
    ids[1][1] = 9;
    scores[0][0] = std::numeric_limits<float>::quiet_NaN();
    assert(rejects([&]{ nc_pair_merge(ids, scores, 10, merged); }));
    scores[1].clear();
    assert(rejects([&]{ nc_pair_merge(ids, scores, 10, merged); }));
}
