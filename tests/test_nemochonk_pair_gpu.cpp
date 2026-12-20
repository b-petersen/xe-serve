// SPDX-License-Identifier: Apache-2.0
// Opt-in two-device parity check: <model_dir> <kernel_dir> [steps].
// Use steps > dsa_topk to exercise a sparse row alongside a shorter dense row.
#include "nemochonk_model.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) return 2;
    const int n = argc == 4 ? std::stoi(argv[3]) : 32;
    if (n < 8 || n > 131072) return 2;
    setenv("XE_TP_NO_P2P", "1", 1);
    setenv("XE_NC_GRAPH_REPLAY", "0", 1);
    xe2::NemoChonkPipelineOptions opt;
    opt.model.kernel_dir = argv[2];
    opt.tp = 2;
    opt.model.mtp_disable = true;
    opt.model.max_seq_len = n;
    auto token = [](int stream, int pos) { return 11 + (stream * 47 + pos * 13) % 997; };
    std::vector<int> reference[3], out;
    const int lengths[] = {n, n / 2, n - n / 2};
    {
        xe2::NemoChonkPipeline serial(argv[1], opt);
        // Legacy sequential DSA does not reuse shared top-k. Only compare
        // through the dense range when the checkpoint uses sharing.
        int limit = n;
        for (const auto& b : serial.config().blocks)
            if (!b.is_gdp && !b.has_indexer) limit = std::min(n, serial.config().dsa_topk);
        for (int s = 0; s < 3; ++s) {
            serial.reset();
            for (int p = 0; p < std::min(limit, lengths[s]); ++p) {
                serial.forward_argmax_rows({token(s,p)}, p, out);
                reference[s].push_back(out.at(0));
            }
        }
    }
    opt.pair_mode = true;
    xe2::NemoChonkPipeline pair(argv[1], opt);
    for (int s = 0; s < 3; ++s) {
        for (int p = 0; p < lengths[s]; ++p) {
            pair.decode_pair({token(s,p)}, {1}, {p}, out);
            if (p >= (int)reference[s].size()) reference[s].push_back(out.at(0));
            else if (out.at(0) != reference[s][p]) throw std::runtime_error("single-slot parity failure");
        }
    }
    for (int i = 0; i < n; ++i) {
        const int s = i < lengths[1] ? 1 : 2;
        const int p = s == 1 ? i : i - lengths[1];
        const int a = i & 1;
        const int32_t x = token(0,i), y = token(s,p);
        pair.decode_pair({a ? y : x, a ? x : y}, {a,1-a}, {a ? p : i, a ? i : p}, out);
        if (out.size() != 2 || out[a] != reference[0][i] || out[1-a] != reference[s][p])
            throw std::runtime_error("packed parity failure at step " + std::to_string(i));
    }
}
