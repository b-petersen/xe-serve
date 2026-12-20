// SPDX-License-Identifier: Apache-2.0
// MODEL_DIR KERNEL_DIR TRACE [chunk=128] [steps=all]. TRACE: two lines of
// whitespace-separated decimal IDs: prompt, then recorded continuation.
// Compile with -DB3_CPU_TEST to run host-only checks without linking the engine.
#include "nemochonk_model.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using Tokens = std::vector<int>;
struct Score {
    int selected, first, second;
    float high, low;
};

// Scan the concatenated shards in global ID order. Keep the actual GPU
// decision separate: ties or reduction bugs need not agree with this scan.
Score score(const std::vector<float>& row, int selected) {
    if (row.size() < 2 || selected < 0 || selected >= (int)row.size())
        throw std::runtime_error("invalid argmax or row");
    int a = -1, b = -1;
    for (int i = 0; i < (int)row.size(); ++i) {
        if (!std::isfinite(row[i])) throw std::runtime_error("nonfinite logit");
        if (a < 0 || row[i] > row[a]) { b = a; a = i; }
        else if (b < 0 || row[i] > row[b]) b = i;
    }
    return {selected, a, b, row[a], row[b]};
}

struct Trace { Tokens prompt, teacher; };
using Results = std::vector<Score>;

Trace parse(std::istream& in, int vocab) {
    Trace t;
    std::string line;
    for (Tokens* ids : {&t.prompt, &t.teacher}) {
        if (!std::getline(in, line)) throw std::runtime_error("missing token line");
        std::istringstream tokens(line);
        while (tokens >> std::ws && !tokens.eof()) {
            int id;
            if (!(tokens >> id) || id < 0 || id >= vocab)
                throw std::runtime_error("invalid token");
            ids->push_back(id);
        }
        if (ids->empty()) throw std::runtime_error("empty token line");
    }
    if (!(in >> std::ws).eof()) throw std::runtime_error("extra trace data");
    return t;
}

// The last prompt row predicts output 1. Never feed a prediction back.
template<class Step>
Results replay(const Trace& t, int chunk, Step step) {
    Results out;
    int pos = 0;
    while (pos < (int)t.prompt.size()) {
        int end = std::min(pos + chunk, (int)t.prompt.size());
        auto value = step(pos, Tokens(t.prompt.begin()+pos, t.prompt.begin()+end));
        if (end == (int)t.prompt.size()) out.push_back(value);
        pos = end;
    }
    for (size_t i = 1; i < t.teacher.size(); ++i)
        out.push_back(step(pos++, Tokens{t.teacher[i-1]}));
    return out;
}

struct Diff { int first_score = 0, first_id = 0, changes = 0; };
Diff compare(const Results& a, const Results& b) {
    if (a.size() != b.size()) throw std::logic_error("unaligned runs");
    Diff d;
    for (int i = 0; i < (int)a.size(); ++i) {
        auto x = a[i], y = b[i];
        if (!d.first_score && (x.first != y.first || x.second != y.second ||
                               x.high != y.high || x.low != y.low)) d.first_score = i+1;
        if (x.selected != y.selected) {
            if (!d.first_id) d.first_id = i+1;
            ++d.changes;
        }
    }
    return d;
}

// Keep packed shape and positions fixed while varying only neighbor IDs.
std::vector<Tokens> pack(const Tokens& x, int vocab, int shift, int slot) {
    if (!shift) return {x};
    std::vector<Tokens> inputs{x,x};
    for (int& id : inputs[1-slot]) id = (id + shift) % vocab;
    return inputs;
}

#ifdef B3_CPU_TEST
int main() {
    // Full TP2 row: both winners in rank 1, then tie across ranks.
    auto a = score({-4,-5,9,8}, 2);
    assert(a.first == 2 && a.second == 3 && a.high == 9 && a.low == 8);
    auto b = score({9,-5,9,8}, 2);
    assert(b.selected == 2 && b.first == 0 && b.second == 2);
    std::istringstream in("1 2 3\n4 5 6\n");
    auto trace = parse(in, 10);
    auto swapped = pack({1,2}, 10, 1, 1);
    assert(swapped[1] == Tokens({1,2}) && swapped[0] == Tokens({2,3}));
    assert(pack({9}, 10, 2, 0)[1] == Tokens({1}));
    assert(pack({3}, 10, 0, 0).size() == 1);
    Tokens seen;
    auto result = replay(trace, 2, [&](int pos, const Tokens& x) {
        assert(pos == (int)seen.size());
        seen.insert(seen.end(), x.begin(), x.end());
        return a; // deliberately not the teacher
    });
    assert(seen == Tokens({1,2,3,4,5}) && result.size() == 3);
    auto other = result;
    other[1].low -= 1;
    other[2].selected = 0;
    auto diff = compare(result, other);
    assert(diff.first_score == 2 && diff.first_id == 3);
    assert(compare(result, result).first_score == 0);
    for (auto bad : {"1\n", "1\n10\n", "1\n2x", "1\n2\n3"}) {
        std::istringstream invalid(bad);
        try { parse(invalid, 10); assert(false); } catch (const std::runtime_error&) {}
    }
}
#else
using Pipeline = xe2::NemoChonkPipeline;

void report(const char* name, const Results& x, const char* ref, const Results& y) {
    auto d = compare(y, x);
    std::cout << "{\"type\":\"diff\",\"run\":\"" << name << "\",\"ref\":\"" << ref
              << "\",\"first_top2\":" << d.first_score << ",\"first_selected\":" << d.first_id
              << ",\"selected_changes\":" << d.changes << "}\n" << std::flush;
}

Results measure(Pipeline& model, const Trace& trace, const char* name, int chunk,
                bool pair, int shift = 0, int slot = 0) {
    model.reset();
    std::vector<float> row;
    auto result = replay(trace, chunk, [&](int pos, const Tokens& x) {
        int selected;
        if (!pair) {
            selected = model.forward(x, pos);
        } else {
            auto inputs = pack(x, model.config().vocab_size, shift, slot);
            std::vector<Tokens> outputs;
            Tokens drafted, accepted;
            model.b2_step(shift ? Tokens{0,1} : Tokens{0}, Tokens(inputs.size(), pos),
                          inputs, Tokens(inputs.size(), 0), outputs, drafted, accepted);
            selected = outputs.at(slot).at(0);
        }
        // Depth zero emits exactly one compacted prediction row per segment,
        // not one per prompt token. Here packed order equals slot order.
        model.read_last_logits_row(slot, row);
        return score(row, selected);
    });
    int first = 0;
    for (int i = 0; i < (int)result.size(); ++i) {
        auto s = result[i];
        if (!first && s.selected != trace.teacher[i]) first = i+1;
        std::cout << "{\"type\":\"score\",\"run\":\"" << name << "\",\"chunk\":" << chunk
                  << ",\"slot\":" << slot << ",\"shift\":" << shift << ",\"output\":" << i+1
                  << ",\"context\":" << trace.prompt.size()+i << ",\"teacher\":" << trace.teacher[i]
                  << ",\"selected\":" << s.selected << ",\"id1\":" << s.first << ",\"logit1\":" << s.high
                  << ",\"id2\":" << s.second << ",\"logit2\":" << s.low
                  << ",\"margin\":" << double(s.high)-s.low << "}\n";
    }
    std::cout << "{\"type\":\"trace\",\"run\":\"" << name << "\",\"first_teacher_diff\":" << first
              << "}\n" << std::flush;
    return result;
}

int number(const char* text, int limit) {
    size_t n;
    int value = std::stoi(text, &n);
    if (text[n] || value < 1 || value > limit) throw std::invalid_argument("invalid chunk or steps");
    return value;
}

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 6)
        throw std::invalid_argument("usage: test_b3_diag MODEL_DIR KERNEL_DIR TRACE [chunk=128] [steps=all]");
    int chunk = argc >= 5 ? number(argv[4], 128) : 128;
    int alt = chunk == 64 ? 128 : 64;
    std::ifstream file(argv[3]);
    if (!file) throw std::runtime_error("cannot open trace");
    auto cfg = xe2::NemoChonkConfig::from_file(std::string(argv[1])+"/params.json");
    auto t = parse(file, cfg.vocab_size);
    if (argc == 6) t.teacher.resize(number(argv[5], t.teacher.size()));
    if (t.prompt.size()+t.teacher.size() > 131072) throw std::runtime_error("trace too long");
    if (setenv("XE_TP_NO_P2P", "1", 1) || setenv("XE_NC_GRAPH_REPLAY", "0", 1))
        throw std::runtime_error("cannot force eager host relay");
    xe2::NemoChonkPipelineOptions opt;
    opt.tp = 2;
    opt.model.kernel_dir = argv[2];
    opt.model.mtp_disable = true;
    opt.model.max_seq_len = t.prompt.size()+t.teacher.size();
    std::cout << std::setprecision(9);
    Results serial;
    {
        Pipeline m(argv[1], opt);
        serial = measure(m,t,"serial",chunk,false);
        report("repeat",measure(m,t,"repeat",chunk,false),"serial",serial);
        report("serial_alt",measure(m,t,"serial_alt",alt,false),"serial",serial);
        auto full = measure(m,t,"full",1024,false);
        report("full_repeat",measure(m,t,"full_repeat",1024,false),"full",full);
        report("full_third",measure(m,t,"full_third",1024,false),"full",full);
        if (setenv("XE_NC_SCALAR_GDP", "1", 1)) return 2;
        auto scalar = measure(m,t,"scalar",1024,false);
        report("scalar",scalar,"full",full);
        report("scalar_repeat",measure(m,t,"scalar_repeat",1024,false),"scalar",scalar);
        report("scalar_third",measure(m,t,"scalar_third",1024,false),"scalar",scalar);
        if (unsetenv("XE_NC_SCALAR_GDP")) return 2;
    }
    opt.pair_mode = true;
    opt.pair_diagnostic_logits = true;
    Pipeline m(argv[1], opt);
    auto alone = measure(m,t,"alone",chunk,true);
    report("alone",alone,"serial",serial);
    report("alone_alt",measure(m,t,"alone_alt",alt,true),"alone",alone);
    auto paired = measure(m,t,"paired",chunk,true,1);
    report("paired",paired,"alone",alone);
    report("paired",paired,"serial",serial);
    report("paired_repeat",measure(m,t,"paired_repeat",chunk,true,1),"paired",paired);
    report("neighbor",measure(m,t,"neighbor",chunk,true,2),"paired",paired);
    report("swapped",measure(m,t,"swapped",chunk,true,1,1),"paired",paired);
    report("paired_alt",measure(m,t,"paired_alt",alt,true,1),"paired",paired);
} catch (const std::exception& e) {
    std::cerr << "B3: " << e.what() << '\n';
    return 1;
}
#endif
