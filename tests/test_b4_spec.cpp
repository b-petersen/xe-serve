// SPDX-License-Identifier: Apache-2.0
// test_b4_spec MODEL_DIR KERNEL_DIR TRACE [chunk=128] [steps=all] > spec.jsonl
// TRACE: decimal prompt IDs on line one, recorded continuation IDs on line two.
// CPU: compile with -DB4_CPU_TEST -ffunction-sections -fdata-sections and
// src/nemochonk_model.cpp -Wl,--gc-sections; pass TRACE as the sole argument.
#include "nemochonk_model.hpp"
#include <algorithm>
#include <utility>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using Tokens = std::vector<int>;
using Force = xe2::detail::NcB2Teacher;
struct Trace { Tokens prompt, teacher; };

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

struct Batch {
    std::vector<Tokens> outputs;
    Tokens drafted, accepted;
};
struct Row {
    std::vector<float> logits;
    int selected, draft;
    bool committed, bonus, solo, catchup;
};
using Results = std::vector<Row>;

// Read all target rows before any catch-up overwrites the packed logits.
// Reverse the cyclic order to swap neighbors without changing the target.
template<class Step, class Read>
Results replay(const Trace& t, int chunk, int depth, int vocab, int shift, int slot,
               Step step, Read read) {
    Results rows;
    const Tokens all{0,1,2,3};
    auto neighbor = [&](int s, int id){ return (id + ((s-slot)*shift+4)%4) % vocab; };
    auto submit = [&](Tokens slots, int pos, const Tokens& x, int k, int next, bool capture) {
        std::vector<Tokens> inputs(slots.size(), x);
        std::vector<Force> force;
        for (size_t i = 0; i < slots.size(); ++i) {
            for (auto& id : inputs[i]) id = neighbor(slots[i], id);
            if (k) force.push_back({neighbor(slots[i], next)});
        }
        auto b = step(slots, pos, inputs, k, force);
        if (b.accepted.size() != slots.size() || b.outputs.size() != slots.size() ||
            b.drafted.size() != slots.size()) throw std::logic_error("invalid batch size");
        int offset = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            int draft = k ? force[i].draft : -1;
            int keep = b.accepted.at(i);
            const auto& out = b.outputs.at(i);
            if (b.drafted.at(i) != k || (k && draft < 0) || out.empty())
                throw std::logic_error("invalid draft");
            if (keep != int(k && draft == force[i].token && draft == out.front()) ||
                out.size() != size_t(1 + keep)) throw std::logic_error("invalid commit");
            if (capture && slots[i] == slot) {
                for (int j = 0; j <= keep && rows.size() < t.teacher.size(); ++j)
                    rows.push_back({read(offset+j), out[j], j ? -1 : draft,
                                    !j && keep, j != 0, slots.size() == 1, slots.size() < all.size()});
            }
            offset += 1 + b.drafted[i]; // rejected drafts still occupy a logit row
        }
        return b.accepted;
    };
    int pos = 0;
    while (pos < (int)t.prompt.size()) {
        int end = std::min(pos + chunk, (int)t.prompt.size());
        submit(all, pos, Tokens(t.prompt.begin()+pos, t.prompt.begin()+end),
               0, 0, end == (int)t.prompt.size());
        pos = end;
    }
    for (int i = 1; i < (int)t.teacher.size();) {
        auto keep = submit(all, pos, {t.teacher[i-1]}, depth, t.teacher[i], true);
        int advance = 1 + *std::max_element(keep.begin(), keep.end());
        if (advance == 2 && i+1 < (int)t.teacher.size()) {
            Tokens behind;
            for (int s : all) if (!keep[s]) behind.push_back(s);
            if (!behind.empty()) submit(behind, pos+1, {t.teacher[i]}, 0, 0, true);
        }
        i += advance;
        pos += advance;
    }
    if (rows.size() != t.teacher.size()) throw std::logic_error("unaligned output");
    return rows;
}

struct Diff { int logit = 0, selected = 0, changes = 0; double max_abs = 0; };
Diff compare(const Results& a, const Results& b) {
    Diff d;
    if (a.size() != b.size()) throw std::logic_error("unaligned runs");
    for (int i = 0; i < (int)a.size(); ++i) {
        if (a[i].selected != b[i].selected) {
            if (!d.selected) d.selected = i+1;
            ++d.changes;
        }
        auto& x = a[i].logits;
        auto& y = b[i].logits;
        if (x.size() != y.size()) throw std::logic_error("vocabulary mismatch");
        for (size_t v = 0; v < x.size(); ++v) {
            if (!d.logit && x[v] != y[v]) d.logit = i+1;
            d.max_abs = std::max(d.max_abs, std::abs(double(x[v])-y[v]));
        }
    }
    return d;
}

// Level Zero prints device banners via printf. Reserve the original stdout
// for JSONL before constructing the model and route engine output to stderr.
struct JsonLines {
    FILE* file = fdopen(dup(STDOUT_FILENO), "w");
    std::ostringstream out;
    JsonLines() {
        if (!file || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
            throw std::runtime_error("cannot isolate JSON output");
        out << std::setprecision(9);
    }
    void emit() {
        if (std::fputs(out.str().c_str(), file) < 0 || std::fflush(file))
            throw std::runtime_error("cannot write JSON output");
        out.str("");
    }
    ~JsonLines() { std::fclose(file); }
};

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

// Output indices are 1-based; first_*=0 means no difference, draft=-1
// means no proposal. accepted counts greedy matches before teacher veto.
void report(JsonLines& json, const std::string& name, const Trace& trace, const Results& result,
            int chunk, int depth, int shift, int slot) {
    int first = 0, drafted = 0, accepted = 0, committed = 0;
    for (int i = 0; i < (int)result.size(); ++i) {
        const auto& row = result[i];
        auto s = score(row.logits, row.selected);
        bool match = row.draft == row.selected;
        drafted += row.draft >= 0;
        accepted += match;
        committed += row.committed;
        if (!first && s.selected != trace.teacher[i]) first = i+1;
        json.out << "{\"type\":\"score\",\"run\":\"" << name << "\",\"chunk\":" << chunk
                  << ",\"slot\":" << slot << ",\"shift\":" << shift << ",\"output\":" << i+1
                  << ",\"context\":" << trace.prompt.size()+i << ",\"teacher\":" << trace.teacher[i]
                  << ",\"selected\":" << s.selected << ",\"id1\":" << s.first << ",\"logit1\":" << s.high
                  << ",\"id2\":" << s.second << ",\"logit2\":" << s.low
                  << ",\"margin\":" << double(s.high)-s.low << ",\"depth\":" << depth
                  << ",\"teacher_logit\":" << row.logits.at(trace.teacher[i])
                  << ",\"draft\":" << row.draft << ",\"accepted\":" << match
                  << ",\"committed\":" << row.committed << ",\"bonus\":" << row.bonus
                  << ",\"solo_catchup\":" << row.solo << ",\"catchup\":" << row.catchup
                  << ",\"rollback\":" << (row.draft >= 0 && !row.committed) << "}\n";
    }
    json.out << "{\"type\":\"trace\",\"run\":\"" << name << "\",\"first_teacher_diff\":" << first
              << ",\"drafted\":" << drafted << ",\"accepted\":" << accepted
              << ",\"committed\":" << committed << ",\"teacher_veto\":" << accepted-committed
              << ",\"rollback\":" << drafted-committed << "}\n";
    json.emit();
}

Diff diff(JsonLines& json, const std::string& name, const Results& x, const std::string& ref, const Results& y) {
    auto d = compare(y, x);
    json.out << "{\"type\":\"diff\",\"run\":\"" << name << "\",\"ref\":\"" << ref
              << "\",\"first_logit\":" << d.logit << ",\"max_abs\":" << d.max_abs
              << ",\"first_selected\":" << d.selected << ",\"selected_changes\":" << d.changes
              << "}\n";
    json.emit();
    return d;
}

// Compare each slot to its own depth-zero control and to slot zero.
// Release each slot’s full-vocabulary runs before moving to the next slot.
template<class Measure>
void matrix(JsonLines& json, Measure measure) {
    using Pair = std::pair<Results, Results>;
    auto pair = [&](std::string suffix, int shift, int slot, const Pair* ref, std::string base) {
        Pair runs{measure("off"+suffix, 0, shift, slot), measure("on"+suffix, 1, shift, slot)};
        diff(json, "on"+suffix, runs.second, "off"+suffix, runs.first);
        if (ref) {
            diff(json, "off"+suffix, runs.first, "off"+base, ref->first);
            diff(json, "on"+suffix, runs.second, "on"+base, ref->second);
        }
        return runs;
    };
    auto zero = pair("", 1, 0, nullptr, "");
    pair("_repeat", 1, 0, &zero, "");
    pair("_neighbor", -1, 0, &zero, "");
    for (int slot = 1; slot < 4; ++slot) {
        std::string suffix = "_slot" + std::to_string(slot);
        auto current = pair(suffix, 1, slot, &zero, "");
        pair(suffix+"_neighbor", -1, slot, &current, suffix);
    }
}

#ifdef B4_CPU_TEST
int main(int argc, char** argv) {
    JsonLines json;
    std::printf("fixture runtime banner\n");
    assert(argc == 2);
    std::ifstream file(argv[1]);
    auto trace = parse(file, 1000000);
    assert(trace.prompt.size() == 1024 && trace.teacher.size() == 1024);
    xe2::detail::NcB2Segment seg{1, 2, 1, 1, 2, 4, 1};
    Tokens packed{0,1,2,3}, out, history{0,1};
    Force teacher{4};
    // Natural acceptance must not commit a draft different from the teacher.
    assert(seg.resolve(packed, {0,1,3,7}, 2, out, &teacher) == 0);
    assert(out == Tokens{3} && teacher.draft == 3);
    seg.commit(history, packed, 0);
    assert(history == Tokens({0,1,2}) && seg.committed_ring(0) == 0);
    teacher.token = 3;
    assert(seg.resolve(packed, {0,1,4,7}, 2, out, &teacher) == 0);
    assert(seg.resolve(packed, {0,1,3,7}, 2, out, &teacher) == 1);
    assert(out == Tokens({3,7}) && seg.committed_ring(1) == 1);
    seg.commit(history, packed, 1);
    assert(history == Tokens({0,1,2,3}));
    // One, two, then three commits; all reject, then all commit.
    Trace tiny{{1,2,3},{4,5,6,7,8,9,10,11,12,13}};
    auto measure = [&](const std::string& name, int k, int shift, int target) {
        Tokens seen[4];
        auto rows = replay(tiny, 2, k, 32, shift, target, [&](Tokens slots, int pos,
                const std::vector<Tokens>& inputs, int depth, std::vector<Force>& force) {
            Batch b;
            if (!k || depth || pos < 3) assert(slots == Tokens({0,1,2,3}));
            else if (pos == 4) assert(slots == Tokens({0,1,2}));
            else if (pos == 6) assert(slots == Tokens({0,2}));
            else assert(pos == 8 && slots == Tokens({2}));
            for (size_t i = 0; i < slots.size(); ++i) {
                int s = slots[i];
                assert(pos == (int)seen[s].size());
                seen[s].insert(seen[s].end(), inputs[i].begin(), inputs[i].end());
                bool keep = depth && ((pos == 3 && s == 3) || (pos == 5 && s%2) ||
                                      (pos == 7 && s != 2) || pos == 10);
                if (depth) force[i].draft = keep ? force[i].token : 0;
                if (keep) seen[s].push_back(force[i].token);
                b.drafted.push_back(depth);
                b.accepted.push_back(keep);
                b.outputs.push_back(keep ? Tokens{force[i].token,0} : Tokens{0});
            }
            return b;
        }, [](int index){ std::vector<float> x(32); x[0] = float(index); return x; });
        for (int s = 0; s < 4; ++s) {
            assert(seen[s].size() == 12);
            for (int i = 0; i < 12; ++i)
                assert(seen[s][i] == i+1+((s-target)*shift+4)%4);
        }
        assert(rows.size() == 10 && rows[0].logits[0] == target);
        report(json, name, tiny, rows, 2, k, shift, target);
        if (!k) {
            for (auto& row : rows) assert(row.draft == -1 && row.logits[0] == target);
            return rows;
        }
        assert(rows[2].catchup == (target != 3));
        for (int i : {1,3,5,7,8}) assert(rows[i].logits[0] == 2*target);
        assert(rows[2].bonus == (target == 3));
        assert(rows[4].bonus == bool(target%2));
        assert(rows[6].solo == (target == 2));
        assert(rows[4].logits[0] == (target%2 ? 2*target+1 : target/2));
        assert(rows[7].draft == rows[7].selected && !rows[7].committed);
        assert(rows[9].bonus && rows[9].logits[0] == 2*target+1);
        auto other = rows;
        other[2].logits[2] = -1;
        other[4].selected = 1;
        auto delta = compare(rows, other);
        assert(delta.logit == 3 && delta.selected == 5 && delta.max_abs == 1);
        return rows;
    };
    matrix(json, measure);
}
#else
int number(const char* text, int limit) {
    size_t n;
    int value = std::stoi(text, &n);
    if (text[n] || value < 1 || value > limit) throw std::invalid_argument("invalid chunk or steps");
    return value;
}

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 6)
        throw std::invalid_argument("usage: test_b4_spec MODEL_DIR KERNEL_DIR TRACE [chunk=128] [steps=all]");
    int chunk = argc >= 5 ? number(argv[4], 512) : 128;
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
    opt.model.mtp_disable = false;
    opt.model.rollback = true;
    opt.model.max_seq_len = t.prompt.size()+t.teacher.size();
    JsonLines json;
    if (setenv("XE_B3_DRAFT_PAIR", "1", 1)) throw std::runtime_error("cannot enable paired draft");
    opt.pair_mode = true;
    opt.pair_width = 4;
    opt.pair_diagnostic_logits = true;
    xe2::NemoChonkPipeline model(argv[1], opt);
    if (!model.has_mtp()) throw std::runtime_error("missing MTP");
    auto measure = [&](std::string name, int depth, int shift, int slot) {
        model.reset();
        auto rows = replay(t, chunk, depth, cfg.vocab_size, shift, slot,
            [&](const Tokens& slots, int pos, const std::vector<Tokens>& inputs,
                int k, std::vector<Force>& force) {
                Batch b;
                model.b2_step_forced(slots, Tokens(slots.size(), pos), inputs, Tokens(slots.size(), k),
                              b.outputs, b.drafted, b.accepted, k ? &force : nullptr);
                return b;
            }, [&](int offset) {
                std::vector<float> row;
                model.read_last_logits_row(offset, row);
                return row;
            });
        report(json, name, t, rows, chunk, depth, shift, slot);
        return rows;
    };
    auto mode=[](int m){
        setenv("XE_B3_DRAFT_PAIR",m==0?"0":"1",1);
        setenv("XE_B43_LINEAR",m==2||m==4?"1":"0",1);
        setenv("XE_B43_MOE",m==3||m==4?"1":"0",1);
        setenv("XE_B43_SPLIT",m==5?"1":"0",1);
    };
    setenv("XE_B43_TRACE","1",1);
    mode(1);
    auto ref=measure("base",0,1,0);
    int best=-1;
    for(int m:{1,0,2,3,4,5}) {
        mode(m);
        std::string name="arm"+std::to_string(m);
        auto test=measure(name,1,1,0);
        auto delta=diff(json,name,test,"base",ref);
        if(best<0 && !delta.changes && !delta.logit && m!=0) best=m;
    }
    if(best<0)throw std::runtime_error("no exact candidate");
    std::fprintf(stderr,"[chosen] mode=%d\n",best);
    setenv("XE_B43_TRACE","0",1);mode(best);
    matrix(json, measure);
} catch (const std::exception& e) {
    std::cerr << "B4 spec: " << e.what() << '\n';
    return 1;
}
#endif