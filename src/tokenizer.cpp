// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "tokenizer.hpp"
#include "gemma_tool_format.hpp"
#include "json_mini.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace {

// UTF-8 decoding helper: advances idx, returns Unicode codepoint (or 0xFFFD on bad byte)
inline uint32_t utf8_next(std::string_view s, size_t& idx) {
    unsigned char b0 = (unsigned char)s[idx];
    if (b0 < 0x80) { ++idx; return b0; }
    if ((b0 & 0xE0) == 0xC0 && idx + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1F) << 6) | ((unsigned char)s[idx + 1] & 0x3F);
        idx += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && idx + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0F) << 12)
                    | (((unsigned char)s[idx + 1] & 0x3F) << 6)
                    | ((unsigned char)s[idx + 2] & 0x3F);
        idx += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && idx + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07) << 18)
                    | (((unsigned char)s[idx + 1] & 0x3F) << 12)
                    | (((unsigned char)s[idx + 2] & 0x3F) << 6)
                    | ((unsigned char)s[idx + 3] & 0x3F);
        idx += 4;
        return cp;
    }
    ++idx;
    return 0xFFFD;
}

inline size_t utf8_char_len(unsigned char b0) {
    if (b0 < 0x80) return 1;
    if ((b0 & 0xE0) == 0xC0) return 2;
    if ((b0 & 0xF0) == 0xE0) return 3;
    if ((b0 & 0xF8) == 0xF0) return 4;
    return 1;
}

inline bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'
        || cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A)
        || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

struct UnicodeNumberRange { uint32_t lo, hi; };
static constexpr UnicodeNumberRange kUnicodeNumberRanges[] = {
    {0x30, 0x39},
    {0xB2, 0xB3},
    {0xB9, 0xB9},
    {0xBC, 0xBE},
    {0x660, 0x669},
    {0x6F0, 0x6F9},
    {0x7C0, 0x7C9},
    {0x966, 0x96F},
    {0x9E6, 0x9EF},
    {0x9F4, 0x9F9},
    {0xA66, 0xA6F},
    {0xAE6, 0xAEF},
    {0xB66, 0xB6F},
    {0xB72, 0xB77},
    {0xBE6, 0xBF2},
    {0xC66, 0xC6F},
    {0xC78, 0xC7E},
    {0xCE6, 0xCEF},
    {0xD58, 0xD5E},
    {0xD66, 0xD78},
    {0xDE6, 0xDEF},
    {0xE50, 0xE59},
    {0xED0, 0xED9},
    {0xF20, 0xF33},
    {0x1040, 0x1049},
    {0x1090, 0x1099},
    {0x1369, 0x137C},
    {0x16EE, 0x16F0},
    {0x17E0, 0x17E9},
    {0x17F0, 0x17F9},
    {0x1810, 0x1819},
    {0x1946, 0x194F},
    {0x19D0, 0x19DA},
    {0x1A80, 0x1A89},
    {0x1A90, 0x1A99},
    {0x1B50, 0x1B59},
    {0x1BB0, 0x1BB9},
    {0x1C40, 0x1C49},
    {0x1C50, 0x1C59},
    {0x2070, 0x2070},
    {0x2074, 0x2079},
    {0x2080, 0x2089},
    {0x2150, 0x2182},
    {0x2185, 0x2189},
    {0x2460, 0x249B},
    {0x24EA, 0x24FF},
    {0x2776, 0x2793},
    {0x2CFD, 0x2CFD},
    {0x3007, 0x3007},
    {0x3021, 0x3029},
    {0x3038, 0x303A},
    {0x3192, 0x3195},
    {0x3220, 0x3229},
    {0x3248, 0x324F},
    {0x3251, 0x325F},
    {0x3280, 0x3289},
    {0x32B1, 0x32BF},
    {0xA620, 0xA629},
    {0xA6E6, 0xA6EF},
    {0xA830, 0xA835},
    {0xA8D0, 0xA8D9},
    {0xA900, 0xA909},
    {0xA9D0, 0xA9D9},
    {0xA9F0, 0xA9F9},
    {0xAA50, 0xAA59},
    {0xABF0, 0xABF9},
    {0xFF10, 0xFF19},
    {0x10107, 0x10133},
    {0x10140, 0x10178},
    {0x1018A, 0x1018B},
    {0x102E1, 0x102FB},
    {0x10320, 0x10323},
    {0x10341, 0x10341},
    {0x1034A, 0x1034A},
    {0x103D1, 0x103D5},
    {0x104A0, 0x104A9},
    {0x10858, 0x1085F},
    {0x10879, 0x1087F},
    {0x108A7, 0x108AF},
    {0x108FB, 0x108FF},
    {0x10916, 0x1091B},
    {0x109BC, 0x109BD},
    {0x109C0, 0x109CF},
    {0x109D2, 0x109FF},
    {0x10A40, 0x10A48},
    {0x10A7D, 0x10A7E},
    {0x10A9D, 0x10A9F},
    {0x10AEB, 0x10AEF},
    {0x10B58, 0x10B5F},
    {0x10B78, 0x10B7F},
    {0x10BA9, 0x10BAF},
    {0x10CFA, 0x10CFF},
    {0x10D30, 0x10D39},
    {0x10D40, 0x10D49},
    {0x10E60, 0x10E7E},
    {0x10F1D, 0x10F26},
    {0x10F51, 0x10F54},
    {0x10FC5, 0x10FCB},
    {0x11052, 0x1106F},
    {0x110F0, 0x110F9},
    {0x11136, 0x1113F},
    {0x111D0, 0x111D9},
    {0x111E1, 0x111F4},
    {0x112F0, 0x112F9},
    {0x11450, 0x11459},
    {0x114D0, 0x114D9},
    {0x11650, 0x11659},
    {0x116C0, 0x116C9},
    {0x116D0, 0x116E3},
    {0x11730, 0x1173B},
    {0x118E0, 0x118F2},
    {0x11950, 0x11959},
    {0x11BF0, 0x11BF9},
    {0x11C50, 0x11C6C},
    {0x11D50, 0x11D59},
    {0x11DA0, 0x11DA9},
    {0x11F50, 0x11F59},
    {0x11FC0, 0x11FD4},
    {0x12400, 0x1246E},
    {0x16130, 0x16139},
    {0x16A60, 0x16A69},
    {0x16AC0, 0x16AC9},
    {0x16B50, 0x16B59},
    {0x16B5B, 0x16B61},
    {0x16D70, 0x16D79},
    {0x16E80, 0x16E96},
    {0x1CCF0, 0x1CCF9},
    {0x1D2C0, 0x1D2D3},
    {0x1D2E0, 0x1D2F3},
    {0x1D360, 0x1D378},
    {0x1D7CE, 0x1D7FF},
    {0x1E140, 0x1E149},
    {0x1E2F0, 0x1E2F9},
    {0x1E4F0, 0x1E4F9},
    {0x1E5F1, 0x1E5FA},
    {0x1E8C7, 0x1E8CF},
    {0x1E950, 0x1E959},
    {0x1EC71, 0x1ECAB},
    {0x1ECAD, 0x1ECAF},
    {0x1ECB1, 0x1ECB4},
    {0x1ED01, 0x1ED2D},
    {0x1ED2F, 0x1ED3D},
    {0x1F100, 0x1F10C},
    {0x1FBF0, 0x1FBF9}
};

inline bool is_unicode_number(uint32_t cp) {
    size_t lo = 0, hi = sizeof(kUnicodeNumberRanges) / sizeof(kUnicodeNumberRanges[0]);
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const auto r = kUnicodeNumberRanges[mid];
        if (cp < r.lo) hi = mid;
        else if (cp > r.hi) lo = mid + 1;
        else return true;
    }
    return false;
}

inline bool is_unicode_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F)
        || (cp >= 0x1AB0 && cp <= 0x1AFF)
        || (cp >= 0x1DC0 && cp <= 0x1DFF)
        || (cp >= 0x20D0 && cp <= 0x20FF)
        || (cp >= 0xFE20 && cp <= 0xFE2F);
}

inline bool is_unicode_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return true;
    if (cp >= 0x0391 && cp <= 0x03AB) return true; // Greek upper
    if (cp >= 0x0400 && cp <= 0x042F) return true; // Cyrillic upper
    return false;
}

inline bool is_unicode_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp == 0x00DF || (cp >= 0x00E0 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return true;
    if (cp >= 0x03B1 && cp <= 0x03CB) return true; // Greek lower
    if (cp >= 0x0430 && cp <= 0x045F) return true; // Cyrillic lower
    return false;
}

inline bool is_unicode_letter(uint32_t cp) {
    if (is_unicode_upper(cp) || is_unicode_lower(cp)) return true;
    if (cp >= 0x0100 && cp <= 0x024F) return true; // Latin Extended
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek/Cyrillic ext
    if (cp >= 0x0590 && cp <= 0x06FF) return true; // Hebrew/Arabic
    if (cp >= 0x0900 && cp <= 0x0D7F) return true; // Indic
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Latin Extended Additional
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana/Katakana
    if (cp >= 0x3400 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true; // CJK Ext
    return false;
}

// Fast streaming JSON reader specifically for tokenizer.json so we don't allocate
// a massive JsonVal tree for 262K vocab + 515K merges.
class FastJsonScanner {
public:
    FastJsonScanner(const char* s, size_t n) : s_(s), n_(n), p_(0) {}

    void skip_ws() {
        while (p_ < n_ && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    char peek() { skip_ws(); return p_ < n_ ? s_[p_] : '\0'; }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("tokenizer.json expected ") + c);
        ++p_;
    }

    static uint32_t hex4(const char* ptr) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = ptr[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json bad hex");
        }
        return v;
    }

    std::string read_string() {
        expect('"');
        std::string out;
        while (p_ < n_ && s_[p_] != '"') {
            if (s_[p_] == '\\') {
                ++p_;
                if (p_ >= n_) throw std::runtime_error("tokenizer.json unterminated escape");
                char c = s_[p_++];
                switch (c) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > n_) throw std::runtime_error("tokenizer.json bad \\u");
                        uint32_t cp = hex4(s_ + p_);
                        p_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= n_ && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            uint32_t lo = hex4(s_ + p_ + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                p_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        json_append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(c); break;
                }
            } else {
                const char* start = s_ + p_;
                while (p_ < n_ && s_[p_] != '"' && s_[p_] != '\\') ++p_;
                out.append(start, (s_ + p_) - start);
            }
        }
        expect('"');
        return out;
    }

    int64_t read_int() {
        skip_ws();
        size_t start = p_;
        if (p_ < n_ && s_[p_] == '-') ++p_;
        while (p_ < n_ && std::isdigit((unsigned char)s_[p_])) ++p_;
        if (p_ == start) throw std::runtime_error("tokenizer.json expected int");
        return std::strtoll(std::string(s_ + start, p_ - start).c_str(), nullptr, 10);
    }

    bool read_bool() {
        skip_ws();
        if (p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) { p_ += 4; return true; }
        if (p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) { p_ += 5; return false; }
        throw std::runtime_error("tokenizer.json expected bool");
    }

    // Returns raw JSON slice [start, end) of next value (for small sections like pre_tokenizer/decoder)
    std::string read_raw_value() {
        skip_ws();
        size_t start = p_;
        skip_value();
        return std::string(s_ + start, p_ - start);
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            ++p_;
            while (p_ < n_ && s_[p_] != '"') {
                if (s_[p_] == '\\') p_ += 2;
                else ++p_;
            }
            if (p_ < n_) ++p_;
            return;
        }
        if (c == '{' || c == '[') {
            char open = c, close = (c == '{') ? '}' : ']';
            int depth = 1;
            ++p_;
            while (p_ < n_ && depth > 0) {
                char ch = s_[p_++];
                if (ch == '"') {
                    while (p_ < n_ && s_[p_] != '"') {
                        if (s_[p_] == '\\') p_ += 2;
                        else ++p_;
                    }
                    if (p_ < n_) ++p_;
                } else if (ch == open) ++depth;
                else if (ch == close) --depth;
            }
            return;
        }
        while (p_ < n_ && s_[p_] != ',' && s_[p_] != '}' && s_[p_] != ']' && !std::isspace((unsigned char)s_[p_])) ++p_;
    }

private:
    const char* s_;
    size_t n_, p_;
};

// Match English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d) at s[pos]
size_t match_contraction(std::string_view s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    char c1 = (char)std::tolower((unsigned char)s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        char c2 = (char)std::tolower((unsigned char)s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Qwen2 regex pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string_view> pretokenize_qwen2(std::string_view s) {
    std::vector<std::string_view> out;
    out.reserve(s.size() / 4 + 8);
    size_t i = 0, n = s.size();
    while (i < n) {
        // 1. Contraction
        if (size_t clen = match_contraction(s, i)) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }
        size_t p = i;
        uint32_t cp = utf8_next(s, p);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter(cp) || is_unicode_mark(cp)) {
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_unicode_letter(ncp) || is_unicode_mark(ncp)) p = np;
                else break;
            }
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !is_unicode_number(cp) && p < n) {
            size_t np = p;
            uint32_t ncp = utf8_next(s, np);
            if (is_unicode_letter(ncp) || is_unicode_mark(ncp)) {
                p = np;
                while (p < n) {
                    size_t np2 = p;
                    uint32_t ncp2 = utf8_next(s, np2);
                    if (is_unicode_letter(ncp2) || is_unicode_mark(ncp2)) p = np2;
                    else break;
                }
                out.push_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // 3. \p{N} (single digit)
        if (is_unicode_number(cp)) {
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        auto is_punct_other = [](uint32_t c) {
            return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_mark(c) && !is_unicode_number(c);
        };
        if (is_punct_other(cp) || (cp == ' ' && p < n && [&]() {
            size_t tmp = p;
            return is_punct_other(utf8_next(s, tmp));
        }())) {
            if (cp == ' ') utf8_next(s, p);
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_punct_other(ncp)) p = np;
                else break;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n')) ++p;
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp)) {
            // Collect maximal whitespace run
            size_t ws_end = p;
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (ws_end < n) {
                size_t np = ws_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_space(ncp)) break;
                ws_end = np;
                if (ncp == '\r' || ncp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end > 0) {
                // \s*[\r\n]+
                out.push_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            // No newline in whitespace run. If followed by non-space and >1 space char,
            // \s+(?!\S) leaves the LAST space char for the next token!
            if (ws_end < n && ws_end > p) {
                // Find start of last space char in [i, ws_end)
                size_t prev = i, cur = i;
                while (cur < ws_end) {
                    prev = cur;
                    utf8_next(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        // Fallback single codepoint
        out.push_back(s.substr(i, p - i));
        i = p;
    }
    return out;
}



// GPT-2 / GLM regex pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string_view> pretokenize_gpt2(std::string_view s) {
    std::vector<std::string_view> out;
    out.reserve(s.size() / 4 + 8);
    size_t i = 0, n = s.size();
    while (i < n) {
        // 1. Contraction
        if (size_t clen = match_contraction(s, i)) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }
        size_t p = i;
        uint32_t cp = utf8_next(s, p);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter(cp)) {
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_unicode_letter(ncp)) p = np;
                else break;
            }
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !is_unicode_number(cp) && p < n) {
            size_t np = p;
            uint32_t ncp = utf8_next(s, np);
            if (is_unicode_letter(ncp)) {
                p = np;
                while (p < n) {
                    size_t np2 = p;
                    uint32_t ncp2 = utf8_next(s, np2);
                    if (is_unicode_letter(ncp2)) p = np2;
                    else break;
                }
                out.push_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // 3. \p{N}{1,3}
        if (is_unicode_number(cp)) {
            int cnt = 1;
            while (cnt < 3 && p < n) {
                size_t np = p;
                if (!is_unicode_number(utf8_next(s, np))) break;
                p = np;
                ++cnt;
            }
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        auto is_punct_other = [](uint32_t c) {
            return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_number(c);
        };
        if (is_punct_other(cp) || (cp == ' ' && p < n && [&]() {
            size_t tmp = p;
            return is_punct_other(utf8_next(s, tmp));
        }())) {
            if (cp == ' ') utf8_next(s, p);
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_punct_other(ncp)) p = np;
                else break;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n')) ++p;
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp)) {
            // Collect maximal whitespace run
            size_t ws_end = p;
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (ws_end < n) {
                size_t np = ws_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_space(ncp)) break;
                ws_end = np;
                if (ncp == '\r' || ncp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end > 0) {
                // \s*[\r\n]+
                out.push_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            // No newline in whitespace run. If followed by non-space and >1 space char,
            // \s+(?!\S) leaves the LAST space char for the next token!
            if (ws_end < n && ws_end > p) {
                // Find start of last space char in [i, ws_end)
                size_t prev = i, cur = i;
                while (cur < ws_end) {
                    prev = cur;
                    utf8_next(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        // Fallback single codepoint
        out.push_back(s.substr(i, p - i));
        i = p;
    }
    return out;
}


// DeepSeek-V3/V4 pre-tokenizer: a Sequence of three isolating splits (tokenizer.json "pre_tokenizer"):
//   1. \p{N}{1,3}
//   2. [一-龥぀-ゟ゠-ヿ]+
//   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]*
//      | \s*[\r\n]+ | \s+(?!\S) | \s+
// "Isolated" keeps the unmatched gaps as pieces. \p{P} and \p{S} are approximated as "visible and not a letter,
// mark, number or space" (no Unicode tables here); tests/test_dsv41_tokenizer.py checks it against the HF tokenizer.
namespace {
inline bool ds_is_ps(uint32_t c) {
    return c >= 0x20 && !(c >= 0x7F && c <= 0x9F) && !is_unicode_space(c) && !is_unicode_letter(c) &&
           !is_unicode_mark(c) && !is_unicode_number(c);
}
inline bool ds_is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF);
}
inline bool ds_is_ascii_punct(uint32_t c) {
    return c < 0x80 && std::ispunct((int)c);
}
inline bool ds_is_ascii_alpha(uint32_t c) { return c < 0x80 && std::isalpha((int)c); }

template <typename M>
void ds_isolate(std::string_view s, M m, std::vector<std::string_view>& out) {
    size_t i = 0, gap = 0;
    while (i < s.size()) {
        const size_t len = m(s, i);
        if (len) {
            if (gap < i) out.push_back(s.substr(gap, i - gap));
            out.push_back(s.substr(i, len));
            i += len;
            gap = i;
        } else {
            size_t q = i;
            utf8_next(s, q);
            i = q;
        }
    }
    if (gap < s.size()) out.push_back(s.substr(gap));
}

size_t ds_match_digits(std::string_view s, size_t i) {
    size_t p = i;
    int k = 0;
    while (p < s.size() && k < 3) {
        size_t q = p;
        if (!is_unicode_number(utf8_next(s, q))) break;
        p = q;
        ++k;
    }
    return p - i;
}

size_t ds_match_cjk(std::string_view s, size_t i) {
    size_t p = i;
    while (p < s.size()) {
        size_t q = p;
        if (!ds_is_cjk(utf8_next(s, q))) break;
        p = q;
    }
    return p - i;
}

size_t ds_match_main(std::string_view s, size_t i) {
    const size_t n = s.size();
    auto peek = [&](size_t p, size_t& np) { np = p; return utf8_next(s, np); };
    size_t p1;
    const uint32_t c0 = peek(i, p1);
    if (ds_is_ascii_punct(c0) && p1 < n && ds_is_ascii_alpha((unsigned char)s[p1])) {
        size_t p = p1;
        while (p < n && ds_is_ascii_alpha((unsigned char)s[p])) ++p;
        return p - i;
    }
    auto letters_from = [&](size_t p) {
        size_t e = p;
        while (e < n) {
            size_t q;
            const uint32_t c = peek(e, q);
            if (!is_unicode_letter(c) && !is_unicode_mark(c)) break;
            e = q;
        }
        return e;
    };
    if (c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !ds_is_ps(c0)) {
        const size_t e = letters_from(p1);
        if (e > p1) return e - i;
    }
    {
        const size_t e = letters_from(i);
        if (e > i) return e - i;
    }
    {
        size_t p = i;
        if (c0 == ' ') p = p1;
        size_t e = p;
        while (e < n) {
            size_t q;
            if (!ds_is_ps(peek(e, q))) break;
            e = q;
        }
        if (e > p) {
            while (e < n && (s[e] == '\r' || s[e] == '\n')) ++e;
            return e - i;
        }
    }
    if (!is_unicode_space(c0)) return 0;
    size_t ws_end = i;
    size_t last_nl_end = 0;
    while (ws_end < n) {
        size_t q;
        const uint32_t c = peek(ws_end, q);
        if (!is_unicode_space(c)) break;
        ws_end = q;
        if (c == '\r' || c == '\n') last_nl_end = ws_end;
    }
    if (last_nl_end) return last_nl_end - i;
    if (ws_end == n) return ws_end - i;
    size_t last_start = i, p = i;
    while (p < ws_end) { last_start = p; utf8_next(s, p); }
    if (last_start > i) return last_start - i;
    return ws_end - i;
}
}  // namespace

std::vector<std::string_view> pretokenize_deepseek(std::string_view s) {
    std::vector<std::string_view> a, b, out;
    ds_isolate(s, ds_match_digits, a);
    for (const auto& x : a) ds_isolate(x, ds_match_cjk, b);
    for (const auto& x : b) ds_isolate(x, ds_match_main, out);
    return out;
}

// o200k_base regex pre-tokenizer (Inkling-2-Mini):
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string_view> pretokenize_o200k(std::string_view s) {
    std::vector<std::string_view> out;
    out.reserve(s.size() / 4 + 8);
    size_t i = 0, n = s.size();
    auto is_word_char = [&](uint32_t c) { return is_unicode_letter(c) || is_unicode_mark(c); };

    auto try_match_word = [&](size_t start) -> size_t {
        size_t p = start;
        uint32_t c0 = utf8_next(s, p);
        size_t body_start = start;
        if (!is_unicode_letter(c0) && !is_unicode_number(c0) && c0 != '\r' && c0 != '\n') {
            if (p >= n) return 0;
            size_t tp = p;
            uint32_t c1 = utf8_next(s, tp);
            if (!is_word_char(c1)) return 0;
            body_start = p;
        } else if (!is_word_char(c0)) {
            return 0;
        }
        // Alt 1: [Lu|Lo|M]*[Ll|Lo|M]+
        // Alt 2: [Lu|Lo|M]+[Ll|Lo|M]*
        // Note: in both alternatives, once we enter lower-only letters, an uppercase letter stops the token!
        size_t cur = body_start;
        bool saw_upper_or_other = false;
        bool saw_lower = false;
        while (cur < n) {
            size_t np = cur;
            uint32_t c = utf8_next(s, np);
            if (!is_word_char(c)) break;
            if (is_unicode_upper(c)) {
                if (saw_lower) break; // camelCase split!
                saw_upper_or_other = true;
            } else if (is_unicode_lower(c)) {
                saw_lower = true;
            } else {
                // Lo / Lm / M — compatible with both
                if (!saw_lower) saw_upper_or_other = true;
            }
            cur = np;
        }
        if (cur == body_start && !saw_upper_or_other && !saw_lower) return 0;
        // Optional contraction suffix
        if (size_t clen = match_contraction(s, cur)) cur += clen;
        return cur - start;
    };

    while (i < n) {
        if (size_t wlen = try_match_word(i)) {
            out.push_back(s.substr(i, wlen));
            i += wlen;
            continue;
        }
        size_t p = i;
        uint32_t cp = utf8_next(s, p);

        // \p{N}{1,3}
        if (is_unicode_number(cp)) {
            int cnt = 1;
            while (cnt < 3 && p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_number(ncp)) break;
                p = np;
                ++cnt;
            }
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        auto is_punct_other = [](uint32_t c) {
            return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_number(c);
        };
        if (is_punct_other(cp) || (cp == ' ' && p < n && [&]() {
            size_t tmp = p;
            return is_punct_other(utf8_next(s, tmp));
        }())) {
            if (cp == ' ') utf8_next(s, p);
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_punct_other(ncp)) p = np;
                else break;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // Whitespace
        if (is_unicode_space(cp)) {
            size_t ws_end = p;
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (ws_end < n) {
                size_t np = ws_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_space(ncp)) break;
                ws_end = np;
                if (ncp == '\r' || ncp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end > 0) {
                out.push_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            if (ws_end < n && ws_end > p) {
                size_t prev = i, cur = i;
                while (cur < ws_end) {
                    prev = cur;
                    utf8_next(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        out.push_back(s.substr(i, p - i));
        i = p;
    }
    return out;
}

// Base64 decoder for Tekken token_bytes entries.
bool tekken_base64_decode(std::string_view in, std::string& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4 + 2);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        int8_t v = kDec[c];
        if (v == -2) break; // '=' padding
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char)((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

// Tekken v15 (Mistral 5 / NemoChonk) pre-tokenizer:
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
// | \p{N}{1,2}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string_view> pretokenize_tekken_v15(std::string_view s) {
    std::vector<std::string_view> out;
    out.reserve(s.size() / 4 + 8);
    size_t i = 0, n = s.size();
    auto is_word_char = [](uint32_t c) { return is_unicode_letter(c) || is_unicode_mark(c); };

    auto try_match_word = [&](size_t start) -> size_t {
        size_t p = start;
        uint32_t c0 = utf8_next(s, p);
        size_t body_start = start;
        if (!is_unicode_letter(c0) && !is_unicode_number(c0) && c0 != '\r' && c0 != '\n') {
            if (p >= n) return 0;
            size_t tp = p;
            uint32_t c1 = utf8_next(s, tp);
            if (!is_word_char(c1)) return 0;
            body_start = p;
        } else if (!is_word_char(c0)) {
            return 0;
        }
        size_t cur = body_start;
        bool saw_upper_or_other = false;
        bool saw_lower = false;
        while (cur < n) {
            size_t np = cur;
            uint32_t c = utf8_next(s, np);
            if (!is_word_char(c)) break;
            if (is_unicode_upper(c)) {
                if (saw_lower) break;
                saw_upper_or_other = true;
            } else if (is_unicode_lower(c)) {
                saw_lower = true;
            } else {
                if (!saw_lower) saw_upper_or_other = true;
            }
            cur = np;
        }
        if (cur == body_start && !saw_upper_or_other && !saw_lower) return 0;
        return cur - start;
    };

    while (i < n) {
        if (size_t wlen = try_match_word(i)) {
            out.push_back(s.substr(i, wlen));
            i += wlen;
            continue;
        }
        size_t p = i;
        uint32_t cp = utf8_next(s, p);

        // Right-to-left 3-digit grouping: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        if (is_unicode_number(cp)) {
            size_t run_end = p;
            size_t total_digits = 1;
            while (run_end < n) {
                size_t np = run_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_number(ncp)) break;
                run_end = np;
                ++total_digits;
            }
            size_t take = total_digits % 3;
            if (take == 0) take = 3;
            size_t end = p;
            for (size_t k = 1; k < take; ++k) utf8_next(s, end);
            out.push_back(s.substr(i, end - i));
            i = end;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        auto is_punct_other = [](uint32_t c) {
            return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_number(c);
        };
        if (is_punct_other(cp) || (cp == ' ' && p < n && [&]() {
            size_t tmp = p;
            return is_punct_other(utf8_next(s, tmp));
        }())) {
            if (cp == ' ') utf8_next(s, p);
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_punct_other(ncp)) p = np;
                else break;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp)) {
            size_t ws_end = p;
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (ws_end < n) {
                size_t np = ws_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_space(ncp)) break;
                ws_end = np;
                if (ncp == '\r' || ncp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end > 0) {
                out.push_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            if (ws_end < n && ws_end > p) {
                size_t prev = i, cur = i;
                while (cur < ws_end) {
                    prev = cur;
                    utf8_next(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        out.push_back(s.substr(i, p - i));
        i = p;
    }
    return out;
}

// Python str.strip() semantics (the reference templates trim with it): Unicode whitespace, not just ASCII.
inline bool is_py_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline std::string py_strip(const std::string& s) {
    size_t i = 0, end = 0, k = 0;
    while (k < s.size()) {
        size_t j = k;
        uint32_t cp = utf8_next(s, j);
        if (!is_py_space(cp)) end = j;
        k = j;
    }
    while (i < end) {
        size_t j = i;
        uint32_t cp = utf8_next(s, j);
        if (!is_py_space(cp)) break;
        i = j;
    }
    return s.substr(i, end - i);
}

} // namespace

void Tokenizer::init_byte_level_tables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    cp_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        std::string u;
        json_append_utf8(u, cp);
        byte_to_utf8_[b] = std::move(u);
        cp_to_byte_[cp] = (uint8_t)b;
    }
}

bool Tokenizer::load(const std::string& model_dir) {
    init_byte_level_tables();
    gemma4_native_thinking_ = false;
    is_o11y_flash_ = false;
    o11y_template_unknown_sha256_.clear();
    {
        // The O11y-1 Flash renderer is a C++ copy of one template revision: select it by the template's SHA-256.
        // A template that carries the O11y markers but another hash is refused at render time (fail-closed) instead
        // of rendered with a possibly different format; other qwen3_5 templates are unaffected.
        std::string tmpl;
        std::ifstream jf(model_dir + "/chat_template.jinja", std::ios::binary);
        if (jf) {
            tmpl.assign(std::istreambuf_iterator<char>(jf), std::istreambuf_iterator<char>());
        } else if (std::ifstream tf{model_dir + "/tokenizer_config.json", std::ios::binary}) {
            JsonVal tc;
            const std::string text{std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>()};
            if (JsonParser::try_parse_strict(text, tc) && tc.has("chat_template") &&
                tc.at("chat_template").type == JsonVal::String) {
                tmpl = tc.at("chat_template").str;
            }
        }
        const bool marked = tmpl.find("O11y-1 Flash") != std::string::npos ||
                            tmpl.find("PromQL, LogQL or TraceQL") != std::string::npos;
        if (marked) {
            const std::string got = xe2::sha256_hex(xe2::sha256_bytes(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(tmpl.data()), tmpl.size())));
            if (got == kO11yFlashChatTemplateSha256) is_o11y_flash_ = true;
            else o11y_template_unknown_sha256_ = got;
        }
    }
    std::ifstream config_file(model_dir + "/config.json");
    if (config_file) {
        JsonVal config;
        const std::string text{std::istreambuf_iterator<char>(config_file), std::istreambuf_iterator<char>()};
        if (JsonParser::try_parse_strict(text, config)) {
            const auto& text_config = config.has("text_config") ? config.at("text_config") : config;
            gemma4_native_thinking_ = text_config.has("model_type") && text_config.at("model_type").as_str() == "gemma4_text" &&
                                      text_config.has("hidden_size_per_layer_input") &&
                                      text_config.at("hidden_size_per_layer_input").as_int(0) > 0;
        }
    }
    std::string path = model_dir + "/tokenizer.json";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        path = model_dir + "/tokenizer-compat/tokenizer.json";
        f.open(path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::string tekken_path = model_dir + "/tekken.json";
            std::ifstream tf(tekken_path, std::ios::binary);
            if (tf) return load_tekken(tekken_path);
            return false;
        }
    }
    size_t fsz = (size_t)f.tellg();
    f.seekg(0);
    std::string buf(fsz, '\0');
    if (!f.read(buf.data(), (std::streamsize)fsz)) return false;

    std::string normalizer_raw, pretok_raw, decoder_raw;
    std::vector<std::pair<std::string, std::string>> raw_merges;
    int32_t max_id = -1;

    vocab_.clear();
    merges_.clear();
    special_ids_.clear();
    added_tokens_.clear();
    for (auto& v : added_by_first_byte_) v.clear();

    FastJsonScanner sc(buf.data(), buf.size());
    sc.expect('{');
    while (sc.peek() != '}') {
        std::string key = sc.read_string();
        sc.expect(':');
        if (key == "normalizer") {
            normalizer_raw = sc.read_raw_value();
        } else if (key == "pre_tokenizer") {
            pretok_raw = sc.read_raw_value();
        } else if (key == "decoder") {
            decoder_raw = sc.read_raw_value();
        } else if (key == "added_tokens") {
            sc.expect('[');
            while (sc.peek() != ']') {
                sc.expect('{');
                AddedToken at;
                while (sc.peek() != '}') {
                    std::string ak = sc.read_string();
                    sc.expect(':');
                    if (ak == "id") at.id = (int32_t)sc.read_int();
                    else if (ak == "content") at.content = sc.read_string();
                    else if (ak == "special") at.special = sc.read_bool();
                    else if (ak == "lstrip") at.lstrip = sc.read_bool();
                    else if (ak == "rstrip") at.rstrip = sc.read_bool();
                    else sc.skip_value();
                    if (sc.peek() == ',') sc.expect(',');
                }
                sc.expect('}');
                if (at.id >= 0 && !at.content.empty()) {
                    max_id = std::max(max_id, at.id);
                    if (at.special) special_ids_.insert(at.id);
                    added_tokens_.push_back(std::move(at));
                }
                if (sc.peek() == ',') sc.expect(',');
            }
            sc.expect(']');
        } else if (key == "model") {
            sc.expect('{');
            while (sc.peek() != '}') {
                std::string mk = sc.read_string();
                sc.expect(':');
                if (mk == "byte_fallback") {
                    if (sc.peek() == 't' || sc.peek() == 'f') byte_fallback_ = sc.read_bool();
                    else sc.skip_value();
                } else if (mk == "vocab") {
                    vocab_.reserve(262144);
                    sc.expect('{');
                    while (sc.peek() != '}') {
                        std::string tok = sc.read_string();
                        sc.expect(':');
                        int32_t id = (int32_t)sc.read_int();
                        max_id = std::max(max_id, id);
                        vocab_.emplace(std::move(tok), id);
                        if (sc.peek() == ',') sc.expect(',');
                    }
                    sc.expect('}');
                } else if (mk == "merges") {
                    raw_merges.reserve(524288);
                    sc.expect('[');
                    while (sc.peek() != ']') {
                        if (sc.peek() == '[') {
                            sc.expect('[');
                            std::string a = sc.read_string();
                            sc.expect(',');
                            std::string b = sc.read_string();
                            sc.expect(']');
                            raw_merges.emplace_back(std::move(a), std::move(b));
                        } else if (sc.peek() == '"') {
                            std::string pair = sc.read_string();
                            size_t sp = pair.find(' ');
                            if (sp != std::string::npos) {
                                raw_merges.emplace_back(pair.substr(0, sp), pair.substr(sp + 1));
                            }
                        } else {
                            sc.skip_value();
                        }
                        if (sc.peek() == ',') sc.expect(',');
                    }
                    sc.expect(']');
                } else {
                    sc.skip_value();
                }
                if (sc.peek() == ',') sc.expect(',');
            }
            sc.expect('}');
        } else {
            sc.skip_value();
        }
        if (sc.peek() == ',') sc.expect(',');
    }

    if (max_id < 0 || vocab_.empty()) return false;
    id_to_token_.assign((size_t)max_id + 1, "");
    for (const auto& kv : vocab_) {
        if (kv.second >= 0 && (size_t)kv.second < id_to_token_.size()) {
            id_to_token_[(size_t)kv.second] = kv.first;
        }
    }
    for (const auto& at : added_tokens_) {
        if (at.id >= 0 && (size_t)at.id < id_to_token_.size()) {
            id_to_token_[(size_t)at.id] = at.content;
        }
        vocab_[at.content] = at.id;
    }

    // Build merge rank + pre-resolved merged_id table keyed by (id_a << 32) | id_b.
    // Also detect whether any valid merge crosses into a '▁' (U+2581) boundary from a non-'▁' token;
    // when none does, splitting MetaspaceFirst/ReplaceSpace segments before '▁' is mathematically exact.
    merges_.clear();
    merges_.reserve(raw_merges.size() * 2);
    static constexpr std::string_view kMetaSv("\xE2\x96\x81", 3);
    auto is_all_meta = [](std::string_view s) {
        if (s.empty() || (s.size() % 3) != 0) return false;
        for (size_t i = 0; i < s.size(); i += 3) {
            if (s.compare(i, 3, kMetaSv) != 0) return false;
        }
        return true;
    };
    bool has_cross_meta_merge = false;
    std::string merged_tmp;
    for (uint32_t rank = 0; rank < (uint32_t)raw_merges.size(); ++rank) {
        const auto& a = raw_merges[rank].first;
        const auto& b = raw_merges[rank].second;
        auto ita = vocab_.find(a);
        auto itb = vocab_.find(b);
        if (ita != vocab_.end() && itb != vocab_.end()) {
            merged_tmp.clear();
            merged_tmp.reserve(a.size() + b.size());
            merged_tmp.append(a);
            merged_tmp.append(b);
            auto mit = vocab_.find(merged_tmp);
            if (mit != vocab_.end()) {
                uint64_t k = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
                if (merges_.emplace(k, MergeEntry{rank, mit->second}).second) {
                    if (!has_cross_meta_merge && b.size() >= 3 && b.compare(0, 3, kMetaSv) == 0 && !is_all_meta(a)) {
                        has_cross_meta_merge = true;
                    }
                }
            }
        }
    }
    can_split_before_metaspace_ = !has_cross_meta_merge;

    // Precompute O(1) single-character / byte-level / byte-fallback token ID LUTs.
    ascii_char_id_.fill(-1);
    for (int c = 0; c < 128; ++c) {
        std::string s(1, (char)c);
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ascii_char_id_[(size_t)c] = it->second;
    }
    byte_level_id_.fill(-1);
    byte_fallback_id_.fill(-1);
    for (int b = 0; b < 256; ++b) {
        auto it = vocab_.find(byte_to_utf8_[(size_t)b]);
        if (it != vocab_.end()) byte_level_id_[(size_t)b] = it->second;
        char hex[8];
        std::snprintf(hex, sizeof(hex), "<0x%02X>", b);
        auto bit = vocab_.find(hex);
        if (bit != vocab_.end()) byte_fallback_id_[(size_t)b] = bit->second;
    }

    // Sort added_tokens longest-first and index by first byte
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    for (size_t i = 0; i < added_tokens_.size(); ++i) {
        unsigned char b0 = (unsigned char)added_tokens_[i].content[0];
        added_by_first_byte_[b0].push_back(i);
    }

    // Auto-detect tokenization mode from normalizer / pre_tokenizer / decoder
    if (pretok_raw.find("\"Metaspace\"") != std::string::npos) {
        mode_ = Mode::MetaspaceFirst;
    } else if (normalizer_raw.find("\\u2581") != std::string::npos || normalizer_raw.find("\xE2\x96\x81") != std::string::npos) {
        mode_ = Mode::ReplaceSpace;
    } else if (pretok_raw.find("][A-Za-z]+") != std::string::npos && pretok_raw.find("\\p{N}{1,3}") != std::string::npos) {
        mode_ = Mode::ByteLevelDeepseek;
    } else if (pretok_raw.find("p{Lu}") != std::string::npos) {
        mode_ = Mode::ByteLevelO200k;
    } else if (pretok_raw.find("\\p{N}{1,3}") != std::string::npos) {
        mode_ = Mode::ByteLevelGpt2;
    } else {
        mode_ = Mode::ByteLevelQwen2;
    }
    strip_leading_space_ = (decoder_raw.find("\"Strip\"") != std::string::npos);

    // Optional bos_id lookup
    for (const char* cand : {"<bos>", "<s>", "<|begin_of_text|>"}) {
        auto it = vocab_.find(cand);
        if (it != vocab_.end()) { bos_id_ = it->second; break; }
    }

    loaded_ = true;
    return true;
}

bool Tokenizer::load_tekken(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const size_t fsz = (size_t)f.tellg();
    f.seekg(0);
    std::string buf(fsz, '\0');
    if (!f.read(buf.data(), (std::streamsize)fsz)) return false;

    vocab_.clear();
    merges_.clear();
    special_ids_.clear();
    added_tokens_.clear();
    for (auto& v : added_by_first_byte_) v.clear();
    tekken_rank_.clear();
    tekken_byte_id_.fill(-1);
    tekken_num_special_ = 0;
    tekken_default_effort_.clear();
    tekken_effort_values_.clear();
    tekken_has_model_settings_ = false;

    int32_t default_vocab_size = 0;
    int32_t default_num_special = 0;
    std::string version_str;
    struct RawVocab { int32_t rank; std::string raw_bytes; };
    std::vector<RawVocab> raw_vocab;
    raw_vocab.reserve(262144);
    struct RawSpecial { int32_t rank; std::string token_str; bool is_control; };
    std::vector<RawSpecial> raw_specials;
    raw_specials.reserve(1024);

    FastJsonScanner sc(buf.data(), buf.size());
    sc.expect('{');
    while (sc.peek() != '}') {
        std::string key = sc.read_string();
        sc.expect(':');
        if (key == "config") {
            sc.expect('{');
            while (sc.peek() != '}') {
                std::string ck = sc.read_string();
                sc.expect(':');
                if (ck == "default_vocab_size") default_vocab_size = (int32_t)sc.read_int();
                else if (ck == "default_num_special_tokens") default_num_special = (int32_t)sc.read_int();
                else if (ck == "version") version_str = sc.read_string();
                else sc.skip_value();
                if (sc.peek() == ',') sc.expect(',');
            }
            sc.expect('}');
        } else if (key == "model_settings_builder") {
            std::string raw_msb = sc.read_raw_value();
            JsonVal jmsb;
            if (JsonParser::try_parse_strict(raw_msb, jmsb) && jmsb.type == JsonVal::Object) {
                tekken_has_model_settings_ = true;
                if (jmsb.has("reasoning_effort") && jmsb.at("reasoning_effort").type == JsonVal::Object) {
                    const auto& re = jmsb.at("reasoning_effort");
                    if (re.has("default") && re.at("default").type == JsonVal::String) {
                        tekken_default_effort_ = re.at("default").str;
                    }
                    if (re.has("values") && re.at("values").type == JsonVal::Array) {
                        for (const auto& v : re.at("values").arr) {
                            if (v.type == JsonVal::String) tekken_effort_values_.push_back(v.str);
                        }
                    }
                }
            }
        } else if (key == "special_tokens") {
            if (sc.peek() == '[') {
                sc.expect('[');
                while (sc.peek() != ']') {
                    sc.expect('{');
                    RawSpecial rs{-1, "", true};
                    while (sc.peek() != '}') {
                        std::string sk = sc.read_string();
                        sc.expect(':');
                        if (sk == "rank") rs.rank = (int32_t)sc.read_int();
                        else if (sk == "token_str") rs.token_str = sc.read_string();
                        else if (sk == "is_control") rs.is_control = sc.read_bool();
                        else sc.skip_value();
                        if (sc.peek() == ',') sc.expect(',');
                    }
                    sc.expect('}');
                    if (rs.rank >= 0 && !rs.token_str.empty()) raw_specials.push_back(std::move(rs));
                    if (sc.peek() == ',') sc.expect(',');
                }
                sc.expect(']');
            } else {
                sc.skip_value();
            }
        } else if (key == "vocab") {
            sc.expect('[');
            std::string decoded;
            while (sc.peek() != ']') {
                sc.expect('{');
                int32_t rank = -1;
                std::string b64;
                while (sc.peek() != '}') {
                    std::string vk = sc.read_string();
                    sc.expect(':');
                    if (vk == "rank") rank = (int32_t)sc.read_int();
                    else if (vk == "token_bytes") b64 = sc.read_string();
                    else sc.skip_value();
                    if (sc.peek() == ',') sc.expect(',');
                }
                sc.expect('}');
                if (rank >= 0 && tekken_base64_decode(b64, decoded)) {
                    raw_vocab.push_back({rank, decoded});
                }
                if (sc.peek() == ',') sc.expect(',');
            }
            sc.expect(']');
        } else {
            sc.skip_value();
        }
        if (sc.peek() == ',') sc.expect(',');
    }

    if (default_num_special <= 0 || default_vocab_size <= default_num_special) return false;
    const int32_t inner_vocab_size = default_vocab_size - default_num_special;
    tekken_num_special_ = default_num_special;
    id_to_token_.assign((size_t)default_vocab_size, "");

    for (const auto& rs : raw_specials) {
        if (rs.rank >= 0 && rs.rank < default_num_special) {
            id_to_token_[(size_t)rs.rank] = rs.token_str;
            vocab_[rs.token_str] = rs.rank;
            special_ids_.insert(rs.rank);
            added_tokens_.push_back({rs.rank, rs.token_str, /*special=*/true, false, false});
        }
    }
    // Fill any unspecified special slots with <SPECIAL_N> as Tekkenizer does.
    for (int32_t i = 0; i < default_num_special; ++i) {
        if (id_to_token_[(size_t)i].empty()) {
            std::string name = "<SPECIAL_" + std::to_string(i) + ">";
            id_to_token_[(size_t)i] = name;
            vocab_[name] = i;
            special_ids_.insert(i);
            added_tokens_.push_back({i, std::move(name), true, false, false});
        }
    }

    tekken_rank_.reserve((size_t)inner_vocab_size * 2);
    for (const auto& rv : raw_vocab) {
        if (rv.rank < 0 || rv.rank >= inner_vocab_size) continue;
        const int32_t id = rv.rank + default_num_special;
        id_to_token_[(size_t)id] = rv.raw_bytes;
        tekken_rank_.emplace(rv.raw_bytes, (uint32_t)rv.rank);
        if (rv.raw_bytes.size() == 1 && rv.rank < 256) {
            tekken_byte_id_[(unsigned char)rv.raw_bytes[0]] = id;
        }
    }
    if (tekken_rank_.empty()) return false;

    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    for (size_t i = 0; i < added_tokens_.size(); ++i) {
        if (!added_tokens_[i].content.empty()) {
            added_by_first_byte_[(unsigned char)added_tokens_[i].content[0]].push_back(i);
        }
    }

    mode_ = Mode::TekkenV15;
    strip_leading_space_ = false;
    byte_fallback_ = false;
    bos_id_ = token_to_id("<s>");
    loaded_ = true;
    return true;
}

bool Tokenizer::is_special_token(int32_t id) const {
    return special_ids_.count(id) > 0;
}

int32_t Tokenizer::token_to_id(const std::string& tok) const {
    auto it = vocab_.find(tok);
    return it != vocab_.end() ? it->second : -1;
}

struct Tokenizer::BpeWorkspace {
    struct Node {
        int32_t id;
        int prev;
        int next;
        bool alive;
    };
    struct Cand {
        uint32_t rank;
        int pos;
        int32_t id_a;
        int32_t id_b;
        int32_t merged_id;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return pos > o.pos;
        }
    };
    static constexpr size_t kMaxCachedPieces = 16384;

    std::vector<Node> nodes;
    std::vector<Cand> heap;
    std::string key_tmp;
    // Non-relocating chunked arena for piece_cache string_view keys so cached pieces remain valid
    // across buffer clears/reallocations and multi-pass encode_spans_joined() calls.
    static constexpr size_t kKeyBlockBytes = 16384;
    std::vector<std::unique_ptr<char[]>> key_blocks;
    size_t key_block_off = kKeyBlockBytes;
    std::unordered_map<std::string_view, std::pair<uint32_t, uint32_t>> piece_cache;
    std::vector<int32_t> cached_ids;

    std::string_view intern_key(std::string_view s) {
        if (s.empty()) return {};
        if (s.size() > kKeyBlockBytes) {
            auto blk = std::make_unique<char[]>(s.size());
            std::memcpy(blk.get(), s.data(), s.size());
            std::string_view sv(blk.get(), s.size());
            key_blocks.push_back(std::move(blk));
            return sv;
        }
        if (key_blocks.empty() || key_block_off + s.size() > kKeyBlockBytes) {
            key_blocks.push_back(std::make_unique<char[]>(kKeyBlockBytes));
            key_block_off = 0;
        }
        char* dst = key_blocks.back().get() + key_block_off;
        std::memcpy(dst, s.data(), s.size());
        key_block_off += s.size();
        return std::string_view(dst, s.size());
    }
};

void Tokenizer::run_bpe_nodes(BpeWorkspace& ws, std::vector<int32_t>& out) const {
    auto& nodes = ws.nodes;
    if (nodes.empty()) return;
    nodes.back().next = -1;
    if (nodes.size() == 1) {
        out.push_back(nodes[0].id);
        return;
    }

    auto& heap = ws.heap;
    heap.clear();
    auto cmp = std::greater<BpeWorkspace::Cand>{};

    auto push_pair = [&](int a) {
        int b = nodes[a].next;
        if (b < 0) return;
        uint64_t k = ((uint64_t)(uint32_t)nodes[a].id << 32) | (uint32_t)nodes[b].id;
        auto it = merges_.find(k);
        if (it != merges_.end()) {
            heap.push_back({it->second.rank, a, nodes[a].id, nodes[b].id, it->second.merged_id});
            std::push_heap(heap.begin(), heap.end(), cmp);
        }
    };

    const int n_nodes = (int)nodes.size();
    for (int i = 0; i < n_nodes - 1; ++i) push_pair(i);

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        BpeWorkspace::Cand c = heap.back();
        heap.pop_back();
        int a = c.pos;
        if (!nodes[a].alive || nodes[a].id != c.id_a) continue;
        int b = nodes[a].next;
        if (b < 0 || !nodes[b].alive || nodes[b].id != c.id_b) continue;

        nodes[a].id = c.merged_id;
        int nxt = nodes[b].next;
        nodes[a].next = nxt;
        if (nxt >= 0) nodes[nxt].prev = a;
        nodes[b].alive = false;

        if (nodes[a].prev >= 0) push_pair(nodes[a].prev);
        if (nodes[a].next >= 0) push_pair(a);
    }

    for (int i = 0; i >= 0; i = nodes[i].next) {
        if (nodes[i].alive) out.push_back(nodes[i].id);
    }
}

void Tokenizer::bpe_encode_piece(std::string_view piece, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    ws.nodes.clear();
    if (ws.nodes.capacity() < piece.size()) ws.nodes.reserve(piece.size());

    size_t idx = 0;
    while (idx < piece.size()) {
        size_t start = idx;
        unsigned char b0 = (unsigned char)piece[idx];
        int32_t cid = -1;
        if (b0 < 0x80) {
            ++idx;
            cid = ascii_char_id_[b0];
        } else {
            utf8_next(piece, idx);
            ws.key_tmp.assign(piece.data() + start, idx - start);
            auto it = vocab_.find(ws.key_tmp);
            if (it != vocab_.end()) cid = it->second;
        }
        if (cid >= 0) {
            int pos = (int)ws.nodes.size();
            ws.nodes.push_back({cid, pos - 1, pos + 1, true});
        } else if (byte_fallback_) {
            for (size_t b = start; b < idx; ++b) {
                int32_t bid = byte_fallback_id_[(unsigned char)piece[b]];
                if (bid < 0) bid = 0;
                int pos = (int)ws.nodes.size();
                ws.nodes.push_back({bid, pos - 1, pos + 1, true});
            }
        }
    }
    run_bpe_nodes(ws, out);
}

void Tokenizer::bpe_encode_bytelevel_piece(std::string_view raw_piece, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    if (raw_piece.empty()) return;
    ws.nodes.clear();
    if (ws.nodes.capacity() < raw_piece.size()) ws.nodes.reserve(raw_piece.size());
    for (unsigned char b : raw_piece) {
        int32_t cid = byte_level_id_[b];
        if (cid >= 0) {
            int pos = (int)ws.nodes.size();
            ws.nodes.push_back({cid, pos - 1, pos + 1, true});
        } else if (byte_fallback_) {
            int32_t bid = byte_fallback_id_[b];
            if (bid < 0) bid = 0;
            int pos = (int)ws.nodes.size();
            ws.nodes.push_back({bid, pos - 1, pos + 1, true});
        }
    }
    run_bpe_nodes(ws, out);
}

void Tokenizer::bpe_encode_tekken_piece(std::string_view raw_piece, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    if (raw_piece.empty()) return;
    // Fast path: whole piece is in mergeable_ranks (handles >90% of English/code pieces in O(1)).
    ws.key_tmp.assign(raw_piece.data(), raw_piece.size());
    auto full_it = tekken_rank_.find(ws.key_tmp);
    if (full_it != tekken_rank_.end()) {
        out.push_back((int32_t)full_it->second + tekken_num_special_);
        return;
    }
    if (raw_piece.size() == 1) {
        int32_t bid = tekken_byte_id_[(unsigned char)raw_piece[0]];
        if (bid >= 0) out.push_back(bid);
        return;
    }

    // Exact tiktoken byte_pair_merge: merge adjacent byte spans with lowest rank (leftmost tie-break).
    const size_t n = raw_piece.size();
    struct Part { size_t start; uint32_t rank; };
    std::vector<Part> parts(n + 1);
    constexpr uint32_t kNoMerge = UINT32_MAX;
    for (size_t i = 0; i <= n; ++i) parts[i] = {i, kNoMerge};

    auto pair_rank = [&](size_t idx) -> uint32_t {
        if (idx + 2 >= parts.size()) return kNoMerge;
        ws.key_tmp.assign(raw_piece.data() + parts[idx].start, parts[idx + 2].start - parts[idx].start);
        auto it = tekken_rank_.find(ws.key_tmp);
        return it != tekken_rank_.end() ? it->second : kNoMerge;
    };
    for (size_t i = 0; i + 2 <= n; ++i) parts[i].rank = pair_rank(i);

    while (parts.size() > 2) {
        uint32_t min_rank = kNoMerge;
        size_t min_idx = 0;
        const size_t limit = parts.size() - 2;
        for (size_t i = 0; i < limit; ++i) {
            if (parts[i].rank < min_rank) {
                min_rank = parts[i].rank;
                min_idx = i;
            }
        }
        if (min_rank == kNoMerge) break;
        parts.erase(parts.begin() + (ptrdiff_t)(min_idx + 1));
        if (min_idx > 0) parts[min_idx - 1].rank = pair_rank(min_idx - 1);
        parts[min_idx].rank = pair_rank(min_idx);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        ws.key_tmp.assign(raw_piece.data() + parts[i].start, parts[i + 1].start - parts[i].start);
        auto it = tekken_rank_.find(ws.key_tmp);
        if (it != tekken_rank_.end()) {
            out.push_back((int32_t)it->second + tekken_num_special_);
        } else {
            for (size_t j = parts[i].start; j < parts[i + 1].start; ++j) {
                int32_t bid = tekken_byte_id_[(unsigned char)raw_piece[j]];
                if (bid >= 0) out.push_back(bid);
            }
        }
    }
}

void Tokenizer::encode_segment_tekken(std::string_view seg, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    auto pieces = pretokenize_tekken_v15(seg);
    for (std::string_view pc : pieces) {
        if (pc.empty()) continue;
        if (pc.size() <= 64) {
            auto it = ws.piece_cache.find(pc);
            if (it != ws.piece_cache.end()) {
                const auto [off, len] = it->second;
                out.insert(out.end(), ws.cached_ids.begin() + off, ws.cached_ids.begin() + off + len);
                continue;
            }
            const size_t before = out.size();
            bpe_encode_tekken_piece(pc, ws, out);
            if (ws.piece_cache.size() < BpeWorkspace::kMaxCachedPieces) {
                const uint32_t off = (uint32_t)ws.cached_ids.size();
                const uint32_t len = (uint32_t)(out.size() - before);
                ws.cached_ids.insert(ws.cached_ids.end(), out.begin() + (ptrdiff_t)before, out.end());
                ws.piece_cache.emplace(ws.intern_key(pc), std::pair<uint32_t, uint32_t>{off, len});
            }
        } else {
            bpe_encode_tekken_piece(pc, ws, out);
        }
    }
}

void Tokenizer::encode_segment_bytelevel(std::string_view seg, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    auto pieces = (mode_ == Mode::ByteLevelO200k) ? pretokenize_o200k(seg)
                : (mode_ == Mode::ByteLevelDeepseek) ? pretokenize_deepseek(seg)
                : (mode_ == Mode::ByteLevelGpt2) ? pretokenize_gpt2(seg) : pretokenize_qwen2(seg);
    for (std::string_view pc : pieces) {
        if (pc.empty()) continue;
        if (pc.size() <= 64) {
            auto it = ws.piece_cache.find(pc);
            if (it != ws.piece_cache.end()) {
                const auto [off, len] = it->second;
                out.insert(out.end(), ws.cached_ids.begin() + off, ws.cached_ids.begin() + off + len);
                continue;
            }
            const size_t before = out.size();
            bpe_encode_bytelevel_piece(pc, ws, out);
            if (ws.piece_cache.size() < BpeWorkspace::kMaxCachedPieces) {
                const uint32_t off = (uint32_t)ws.cached_ids.size();
                const uint32_t len = (uint32_t)(out.size() - before);
                ws.cached_ids.insert(ws.cached_ids.end(), out.begin() + (ptrdiff_t)before, out.end());
                ws.piece_cache.emplace(ws.intern_key(pc), std::pair<uint32_t, uint32_t>{off, len});
            }
        } else {
            bpe_encode_bytelevel_piece(pc, ws, out);
        }
    }
}

void Tokenizer::encode_segment_metaspace(std::string_view seg, bool prepend_space, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    static constexpr std::string_view kMeta("\xE2\x96\x81", 3); // U+2581 '▁'
    std::string norm;
    norm.reserve(seg.size() + 16);
    if (prepend_space && !(seg.size() >= 3 && seg.compare(0, 3, kMeta) == 0) && seg[0] != ' ') {
        norm.append(kMeta);
    }
    for (char c : seg) {
        if (c == ' ') norm.append(kMeta);
        else norm.push_back(c);
    }
    if (!can_split_before_metaspace_ || norm.size() <= 128) {
        bpe_encode_piece(norm, ws, out);
        return;
    }
    // Safe word-boundary split before '▁' when preceded by a non-'▁' byte (verified exact at load()).
    std::unordered_map<std::string_view, std::pair<uint32_t, uint32_t>> local_cache;
    std::vector<int32_t> local_ids;
    size_t start = 0;
    const size_t n = norm.size();
    bool prev_is_meta = false;
    auto emit_chunk = [&](std::string_view chunk) {
        if (chunk.empty()) return;
        if (chunk.size() <= 64) {
            auto it = local_cache.find(chunk);
            if (it != local_cache.end()) {
                const auto [off, len] = it->second;
                out.insert(out.end(), local_ids.begin() + off, local_ids.begin() + off + len);
                return;
            }
            const size_t before = out.size();
            bpe_encode_piece(chunk, ws, out);
            if (local_cache.size() < BpeWorkspace::kMaxCachedPieces) {
                const uint32_t off = (uint32_t)local_ids.size();
                const uint32_t len = (uint32_t)(out.size() - before);
                local_ids.insert(local_ids.end(), out.begin() + (ptrdiff_t)before, out.end());
                local_cache.emplace(chunk, std::pair<uint32_t, uint32_t>{off, len});
            }
        } else {
            bpe_encode_piece(chunk, ws, out);
        }
    };
    for (size_t i = 0; i < n;) {
        const bool is_meta = (i + 3 <= n && norm[i] == kMeta[0] && norm[i + 1] == kMeta[1] && norm[i + 2] == kMeta[2]);
        if (is_meta) {
            if (i > start && !prev_is_meta) {
                emit_chunk(std::string_view(norm.data() + start, i - start));
                start = i;
            }
            prev_is_meta = true;
            i += 3;
        } else {
            prev_is_meta = false;
            i += utf8_char_len((unsigned char)norm[i]);
            if (i > n) i = n;
        }
    }
    emit_chunk(std::string_view(norm.data() + start, n - start));
}

void Tokenizer::encode_into(std::string_view text, bool add_bos, bool allow_special, BpeWorkspace& ws, std::vector<int32_t>& out,
                            const std::vector<uint8_t>* scaffold_mask) const {
    if (!loaded_) return;
    if (add_bos && bos_id_ >= 0) out.push_back(bos_id_);

    size_t pos = 0;
    size_t seg_start = 0;
    size_t n = text.size();

    auto flush_seg = [&](size_t from, size_t to) {
        if (from >= to) return;
        std::string_view seg = text.substr(from, to - from);
        if (mode_ == Mode::TekkenV15) {
            encode_segment_tekken(seg, ws, out);
        } else if (mode_ == Mode::ByteLevelQwen2 || mode_ == Mode::ByteLevelGpt2 || mode_ == Mode::ByteLevelO200k || mode_ == Mode::ByteLevelDeepseek) {
            encode_segment_bytelevel(seg, ws, out);
        } else if (mode_ == Mode::MetaspaceFirst) {
            encode_segment_metaspace(seg, /*prepend_space=*/(from == 0), ws, out);
        } else {
            // ReplaceSpace (Gemma-4): replace ' ' -> '▁', no prepend
            encode_segment_metaspace(seg, /*prepend_space=*/false, ws, out);
        }
    };

    if (!allow_special) {
        flush_seg(0, n);
        return;
    }
    while (pos < n) {
        unsigned char b0 = (unsigned char)text[pos];
        const auto& cands = added_by_first_byte_[b0];
        int matched_idx = -1;
        for (size_t idx : cands) {
            const auto& at = added_tokens_[idx];
            if (pos + at.content.size() <= n &&
                std::memcmp(text.data() + pos, at.content.data(), at.content.size()) == 0 &&
                (!scaffold_mask || std::all_of(scaffold_mask->begin() + (ptrdiff_t)pos,
                                               scaffold_mask->begin() + (ptrdiff_t)(pos + at.content.size()),
                                               [](uint8_t m) { return m != 0; }))) {
                matched_idx = (int)idx;
                break;
            }
        }
        if (matched_idx >= 0) {
            const auto& at = added_tokens_[(size_t)matched_idx];
            size_t seg_end = pos;
            if (at.lstrip) {
                while (seg_end > seg_start && std::isspace((unsigned char)text[seg_end - 1])) --seg_end;
            }
            flush_seg(seg_start, seg_end);
            out.push_back(at.id);
            pos += at.content.size();
            if (at.rstrip) {
                while (pos < n && std::isspace((unsigned char)text[pos])) ++pos;
            }
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    flush_seg(seg_start, n);
}

void Tokenizer::encode_spans_joined(const std::vector<ChatSpan>& spans, BpeWorkspace& ws, std::vector<int32_t>& out) const {
    std::string text;
    std::vector<uint8_t> mask;
    auto flush = [&] {
        encode_into(text, /*add_bos=*/false, /*allow_special=*/true, ws, out, &mask);
        text.clear();
        mask.clear();
    };
    for (const auto& s : spans) {
        if (s.direct_count > 0 && s.direct_token >= 0) {
            flush();
            out.insert(out.end(), (size_t)s.direct_count, s.direct_token);
            continue;
        }
        text += s.text;
        mask.insert(mask.end(), s.text.size(), s.scaffold ? 1 : 0);
    }
    flush();
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos, bool allow_special) const {
    std::vector<int32_t> out;
    if (!loaded_) return out;
    out.reserve(text.size() / 3 + 8);
    BpeWorkspace ws;
    encode_into(text, add_bos, allow_special, ws, out);
    return out;
}

std::string Tokenizer::decode_token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || (size_t)id >= id_to_token_.size()) return "";
    if (skip_special && special_ids_.count(id) > 0) return "";
    const std::string& tok = id_to_token_[(size_t)id];
    if (tok.empty()) return "";
    // Special tokens (when skip_special==false) emit verbatim
    if (special_ids_.count(id) > 0) return tok;
    if (mode_ == Mode::TekkenV15) return tok;

    if (mode_ == Mode::ByteLevelQwen2 || mode_ == Mode::ByteLevelGpt2 || mode_ == Mode::ByteLevelO200k || mode_ == Mode::ByteLevelDeepseek) {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            size_t start = i;
            uint32_t cp = utf8_next(tok, i);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                out.push_back((char)it->second);
            } else {
                out.append(tok, start, i - start);
            }
        }
        return out;
    }

    // Metaspace / ReplaceSpace with optional <0xNN> byte_fallback
    if (byte_fallback_ && tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        auto hex1 = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        int hi = hex1(tok[3]), lo = hex1(tok[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, (char)((hi << 4) | lo));
        }
    }
    static const std::string kMeta = "\xE2\x96\x81";
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        if (i + 3 <= tok.size() && std::memcmp(tok.data() + i, kMeta.data(), 3) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(tok[i++]);
        }
    }
    return out;
}

std::string Tokenizer::decode_token_raw(int32_t id, bool skip_special) const {
    return decode_token_bytes(id, skip_special);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token_bytes(id, skip_special);
    if (strip_leading_space_ && !out.empty() && out[0] == ' ') out.erase(0, 1);
    return out;
}

std::string Tokenizer::StreamDecoder::push(int32_t id) {
    std::string chunk = tok_.decode_token_bytes(id, skip_special_);
    if (chunk.empty()) return "";
    pending_bytes_ += chunk;
    if (strip_initial_space_ && !first_emitted_ && tok_.strip_leading_space_ && !pending_bytes_.empty() && pending_bytes_[0] == ' ') {
        pending_bytes_.erase(0, 1);
    }
    if (pending_bytes_.empty()) return "";

    static const char kRepl[4] = "\xEF\xBF\xBD"; // U+FFFD
    std::string ready;
    size_t i = 0;
    size_t n = pending_bytes_.size();
    while (i < n) {
        unsigned char b0 = (unsigned char)pending_bytes_[i];
        if (b0 < 0x80) {
            ready.push_back((char)b0);
            ++i;
            continue;
        }
        size_t need = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) need = 2;
        else if (b0 >= 0xE0 && b0 <= 0xEF) need = 3;
        else if (b0 >= 0xF0 && b0 <= 0xF4) need = 4;
        else {
            // Invalid lead byte (0x80..0xC1, 0xF5..0xFF)
            ready.append(kRepl, 3);
            ++i;
            continue;
        }
        if (i + need > n) {
            // Check already-present continuation bytes before holding
            bool bad = false;
            for (size_t k = 1; i + k < n; ++k) {
                if (((unsigned char)pending_bytes_[i + k] & 0xC0) != 0x80) { bad = true; break; }
            }
            if (bad) {
                ready.append(kRepl, 3);
                ++i;
                continue;
            }
            break; // genuinely incomplete trailing multi-byte sequence — hold!
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if (((unsigned char)pending_bytes_[i + k] & 0xC0) != 0x80) { ok = false; break; }
        }
        if (ok) {
            unsigned char b1 = (unsigned char)pending_bytes_[i + 1];
            if (need == 3 && ((b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 >= 0xA0))) ok = false; // overlong / surrogate
            if (need == 4 && ((b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 >= 0x90))) ok = false; // overlong / >U+10FFFF
        }
        if (ok) {
            ready.append(pending_bytes_, i, need);
            i += need;
        } else {
            ready.append(kRepl, 3);
            ++i;
        }
    }
    pending_bytes_.erase(0, i);
    if (!ready.empty()) first_emitted_ = true;
    return ready;
}

std::string Tokenizer::StreamDecoder::finish() {
    if (pending_bytes_.empty()) return "";
    // Any remaining bytes are a truncated multi-byte UTF-8 sequence -> emit single U+FFFD
    pending_bytes_.clear();
    return std::string("\xEF\xBF\xBD", 3);
}

// Fixed first system sentence of the Qwen3.5 / Qwen3-Next template while thinking is enabled.
static const char* kQwen35XHighSentence =
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer.";

static const char* kO11yLowSentence =
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration.";

static const char* kO11yFlashInstructions =
    "Whenever a step needs a total, count, average, peak or ratio over a time window, "
    "compute it in a PromQL, LogQL or TraceQL query rather than adding values by hand, "
    "counting returned log lines or reading it off range-query samples.\n\n"
    "The following rules apply only when creating or editing a Grafana dashboard: change only what was asked: "
    "keep the dashboard's schema, time range and refresh, even to fit new data, and its existing panels and variables. "
    "Every panel object sets its own datasource, matching its queries, not only inside its targets. "
    "Create new dashboards as classic dashboard JSON: every panel has gridPos; templating.list holds only the variables "
    "asked for, as label_values(metric, label) queries, and panel queries use the requested filters rather than new "
    "variables; annotations.list entries have enable: true. Dashboard annotation queries select the requested events' "
    "raw log lines, without line_format or dashboard variables, using = or =~ rather than == for string filters. "
    "In dashboards, write variable references with braces, ${name} or ${name:regex}; $name:regex is invalid. "
    "Before saving a dashboard, run each new panel, variable and annotation query and fix any that fail or return no data, "
    "and when a save is rejected, fix the field named in the error before continuing.";

static std::string json_respace_o11y(const std::string& v) {
    std::string out;
    out.reserve(v.size() + 8);
    bool in_str = false, esc = false;
    for (char c : v) {
        if (in_str) {
            out.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            out.push_back(c);
            in_str = true;
        } else if (c == ',' || c == ':') {
            out.push_back(c);
            out.push_back(' ');
        } else if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            out.push_back(c);
        }
    }
    return out;
}

// The template's json_unescape macro (string-`arguments` branch): only the escapes for backslash, quote, n, t, r and
// slash are decoded, in this replace order; unicode (backslash-u), b and f escapes stay literal.
static std::string o11y_json_unescape(std::string x) {
    auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
        std::string out;
        out.reserve(str.size());
        size_t pos = 0;
        for (size_t hit; (hit = str.find(from, pos)) != std::string::npos; pos = hit + from.size()) {
            out.append(str, pos, hit - pos);
            out += to;
        }
        out.append(str, pos, std::string::npos);
        str.swap(out);
    };
    replace_all(x, "\\\\", "@@JSON_BACKSLASH@@");
    replace_all(x, "\\\"", "\"");
    replace_all(x, "\\n", "\n");
    replace_all(x, "\\t", "\t");
    replace_all(x, "\\r", "\r");
    replace_all(x, "\\/", "/");
    replace_all(x, "@@JSON_BACKSLASH@@", "\\");
    return x;
}

// string_branch: `arguments` arrived as a JSON string, rendered like the template's render_json_string_arguments
// (keys and string values through json_unescape). Otherwise the arguments were an object (the template's mapping
// branch), whose string values are emitted decoded.
static std::string render_o11y_json_arguments(const std::string& raw, const std::string& fn_name, bool string_branch) {
    const std::string s = py_strip(raw);
    if (s.empty()) return "";
    if (s.front() != '{' || s.back() != '}') {
        throw std::invalid_argument("Tool call arguments for function \"" + fn_name + "\" must be a JSON object.");
    }
    JsonVal check_obj;
    if (!JsonParser::try_parse_strict(s, check_obj) || check_obj.type != JsonVal::Object) {
        throw std::invalid_argument("Tool call arguments for function \"" + fn_name + "\" are not valid JSON.");
    }
    const std::string text = s.substr(1, s.size() - 2) + ",";
    std::string out;
    bool in_str = false, esc = false;
    int depth = 0;
    size_t start = 0;
    bool have_key = false;
    std::string key_raw;
    for (size_t idx = 0; idx < text.size(); ++idx) {
        const char c = text[idx];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            in_str = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
        } else if (depth == 0 && c == ':' && !have_key) {
            key_raw = py_strip(text.substr(start, idx - start));
            have_key = true;
            start = idx + 1;
        } else if (depth == 0 && c == ',') {
            if (have_key) {
                JsonVal kj;
                if (!JsonParser::try_parse_strict(key_raw, kj) || kj.type != JsonVal::String) {
                    throw std::invalid_argument("Tool call arguments for function \"" + fn_name + "\" are not valid JSON.");
                }
                const std::string v = py_strip(text.substr(start, idx - start));
                out += "<parameter=" + (string_branch ? o11y_json_unescape(key_raw.substr(1, key_raw.size() - 2)) : kj.str) + ">\n";
                if (!v.empty() && v.front() == '"') {
                    JsonVal vj;
                    if (!JsonParser::try_parse_strict(v, vj) || vj.type != JsonVal::String) {
                        throw std::invalid_argument("Tool call arguments for function \"" + fn_name + "\" are not valid JSON.");
                    }
                    out += string_branch ? o11y_json_unescape(v.substr(1, v.size() - 2)) : vj.str;
                } else if (!v.empty() && (v.front() == '{' || v.front() == '[')) {
                    out += json_respace_o11y(v);
                } else {
                    out += v;
                }
                out += "\n</parameter>\n";
            } else if (!py_strip(text.substr(start, idx - start)).empty()) {
                throw std::invalid_argument("Tool call arguments for function \"" + fn_name + "\" are not valid JSON.");
            }
            have_key = false;
            start = idx + 1;
        }
    }
    return out;
}

bool Tokenizer::is_supported_role(const std::string& role) {
    return role == "system" || role == "user" || role == "assistant" || role == "tool" || role == "developer";
}

bool Tokenizer::supports_tool_calling(const std::string& model_family) const {
    if (model_family == "inkling2_loop" || model_family == "inkling2") return false;
    return model_family == "gemma4" || model_family == "deepseek_v41" || model_family == "deepseek_v41_text" ||
           model_family == "glm5_next" || model_family == "glm5_next_text" ||
           model_family == "nemotron_h" || model_family == "nemotron_h_cascade3" ||
           model_family == "nemochonk" || model_family == "nemochonk_text" || model_family == "mistral5" || model_family == "mistral_large5" ||
           model_family == "muse_glimmer" || model_family == "muse_glimmer_text" ||
           model_family == "qwen4_moe" || model_family == "qwen4_moe_text" || model_family == "qwen4_exp" || model_family == "qwen4_exp_text" ||
           model_family == "qwen4" || model_family == "qwen3_5" || model_family == "qwen3_5_text" ||
           model_family == "qwen3_next" || token_to_id("<|im_start|>") >= 0;
}

void Tokenizer::build_chat_spans(const std::string& model_family, const std::vector<ChatMessage>& messages,
                                 const ChatTemplateOptions& opt, std::vector<ChatSpan>& spans) const {
    std::vector<const ChatMessage*> image_msgs;
    render_chat_spans(model_family, messages, opt, spans, image_msgs);
    // The vision encoder pairs images with <|image_pad|> runs by count; an image the template dropped
    // would surface later as an M-RoPE alignment failure, after the image was already decoded.
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        const bool has_image = std::ranges::any_of(m.parts, [](const ChatContentPart& p) {
            return p.kind == ChatContentPart::Kind::Image;
        });
        if (has_image && std::ranges::find(image_msgs, &m) == image_msgs.end()) {
            throw std::invalid_argument("messages[" + std::to_string(i) + "]: image content is not supported in '" +
                                        m.role + "' messages for model family '" + model_family + "'");
        }
    }
}

namespace {

const std::string kDsml = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";

// DeepSeek-V4.1 template macro qualified_name(name, ns): "ns::name" splits into its namespace, which must agree with
// an explicit one. `ns` is null when absent.
std::string ds_qualified_name(std::string name, const JsonVal* ns) {
    bool has_ns = false;
    std::string nsn;
    if (ns && ns->type == JsonVal::Object && ns->has("name") && ns->at("name").type == JsonVal::String) ns = &ns->at("name");
    if (ns && ns->type == JsonVal::String) {
        has_ns = true;
        nsn = ns->str;
    }
    const size_t sep = name.find("::");
    if (sep != std::string::npos) {
        if (has_ns && nsn != name.substr(0, sep))
            throw std::invalid_argument("Conflicting tool namespaces: " + nsn + " != " + name.substr(0, sep));
        has_ns = true;
        nsn = name.substr(0, sep);
        name = name.substr(sep + 2);
    }
    if (name.find("::") != std::string::npos) throw std::invalid_argument("Tool name must not contain '::': " + name);
    if (has_ns && nsn.find("::") != std::string::npos)
        throw std::invalid_argument("Tool namespace must not contain '::': " + nsn);
    return has_ns ? nsn + "::" + name : name;
}

// One entry of the template's "### Available Tool Schemas" (macro render_tools): the function object without its
// "namespace" key, with the qualified name, as `tojson` writes it.
std::string ds_tool_schema(const std::string& tool_json) {
    JsonVal tool;
    if (!JsonParser::try_parse_strict(tool_json, tool, false, JsonParser::Order::All) || tool.type != JsonVal::Object)
        throw std::invalid_argument("deepseek_v41 chat template: a tool is not a JSON object");
    const JsonVal& fn = tool.has("function") ? tool.at("function") : tool;
    if (fn.type != JsonVal::Object || !fn.has("name") || fn.at("name").type != JsonVal::String)
        throw std::invalid_argument("deepseek_v41 chat template: a tool has no function name");
    const JsonVal* ns = nullptr;
    if (tool.has("namespace") && tool.at("namespace").type != JsonVal::Null) ns = &tool.at("namespace");
    else if (fn.has("namespace")) ns = &fn.at("namespace");
    if (ns && ns->type == JsonVal::Null) ns = nullptr;
    JsonVal schema = fn;
    schema.obj.erase("namespace");
    std::erase(schema.key_order, std::string("namespace"));
    schema.obj["name"].type = JsonVal::String;
    schema.obj["name"].str = ds_qualified_name(fn.at("name").str, ns);
    if (ns && ns->type == JsonVal::Object && ns->has("description") && ns->at("description").type == JsonVal::String &&
        !ns->at("description").str.empty()) {
        const std::string fn_desc = fn.has("description") && fn.at("description").type == JsonVal::String
                                        ? fn.at("description").str : std::string();
        if (!schema.has("description")) schema.key_order.push_back("description");
        JsonVal d;
        d.type = JsonVal::String;
        d.str = ns->at("description").str + "\n" + fn_desc;
        schema.obj["description"] = std::move(d);
    }
    return json_stringify_py_ordered(schema);
}

template <class Sp, class Dt>
void render_deepseek_v41(const std::vector<ChatMessage>& messages, const ChatTemplateOptions& opt,
                                    bool thinking, Sp&& sp, Dt&& dt) {
    // DeepSeek-V4.1 (1017 & 1214) chat_template.jinja, tool calling included. Steps follow the template.
    const std::string budget =
        (opt.effort_numeric >= 1 && opt.effort_numeric <= 100) ? std::to_string(opt.effort_numeric)
        : (opt.effort == ThinkEffort::Low)                     ? std::string("50")
        : (opt.effort == ThinkEffort::XHigh)                   ? std::string("100")
                                                               : std::string("75");
    struct Block {
        bool tool_result = false;
        std::string text;        // text, or the tool result
        std::string tool_use_id; // tool results: the tool_call_id
    };
    struct Turn {
        std::string role;                 // system | user | assistant
        const ChatMessage* msg = nullptr; // system / assistant source message (null: the empty system turn for tools)
        std::vector<Block> blocks;        // user turns
        bool tools = false;               // system turn carrying the request's tools
    };
    // 1. Tool results and consecutive user messages merge into one user turn of content blocks.
    std::vector<Turn> turns;
    for (const auto& m : messages) {
        if (m.role == "user" || m.role == "tool") {
            Block b{m.role == "tool", m.content, m.tool_call_id};
            if (!turns.empty() && turns.back().role == "user") turns.back().blocks.push_back(std::move(b));
            else turns.push_back(Turn{"user", nullptr, {std::move(b)}, false});
        } else if (m.role == "system" || m.role == "developer" || m.role == "assistant") {
            turns.push_back(Turn{m.role == "assistant" ? "assistant" : "system", &m, {}, false});
        } else {
            throw std::invalid_argument("deepseek_v41 chat template: unsupported role '" + m.role + "'");
        }
    }
    // Top-level tools attach to a leading system message, or to a new empty one.
    const bool has_tools = !opt.tools_json.empty();
    if (has_tools) {
        if (!turns.empty() && turns[0].role == "system") turns[0].tools = true;
        else turns.insert(turns.begin(), Turn{"system", nullptr, {}, true});
    }
    // 2. Tool results follow the tool_calls order of the latest assistant message that made calls (a result whose id
    //    matches none sorts as index 0); other blocks keep their slots.
    std::vector<std::string> call_ids;
    for (auto& t : turns) {
        if (t.role == "assistant" && !t.msg->tool_calls.empty()) {
            call_ids.clear();
            for (const auto& tc : t.msg->tool_calls) call_ids.push_back(tc.id);
        } else if (t.role == "user") {
            std::vector<std::pair<size_t, size_t>> order; // (call index, block index)
            for (size_t k = 0; k < t.blocks.size(); ++k) {
                if (!t.blocks[k].tool_result) continue;
                size_t idx = 0;
                for (size_t j = 0; j < call_ids.size(); ++j)
                    if (!call_ids[j].empty() && call_ids[j] == t.blocks[k].tool_use_id) idx = j;
                order.emplace_back(idx, k);
            }
            if (order.size() > 1) {
                auto sorted = order;
                std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                std::vector<Block> reordered = t.blocks;
                for (size_t r = 0; r < order.size(); ++r) reordered[order[r].second] = t.blocks[sorted[r].second];
                t.blocks = std::move(reordered);
            }
        }
    }
    // 3. A mid-conversation system message starts a turn, a user turn holding only tool results does not. Tools
    //    anywhere keep the reasoning of every assistant turn (drop_thinking off).
    int last_user = -1;
    for (size_t i = 0; i < turns.size(); ++i) {
        const Turn& t = turns[i];
        bool starts = t.role == "system" && i > 0;
        if (t.role == "user")
            starts = t.blocks.empty() || std::ranges::any_of(t.blocks, [](const Block& b) { return !b.tool_result; });
        if (starts) last_user = (int)i;
    }
    const bool effective_drop = !has_tools;

    sp("<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
    for (size_t i = 0; i < turns.size(); ++i) {
        const Turn& t = turns[i];
        if (i == 0) {
            if (thinking || t.role == "system") sp("<\xEF\xBD\x9CSystem\xEF\xBD\x9C>");
            if (thinking) sp("Reasoning Effort: " + budget + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }
        if (t.role == "system") {
            if (i > 0) sp("<\xEF\xBD\x9CSystem\xEF\xBD\x9C>");
            if (t.msg) dt(t.msg->content);
            if (t.tools) {
                sp("\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke "
                   "tools by writing a \"<" + kDsml + " calls>\" block like the following:\n\n<" + kDsml + " calls>\n<" +
                   kDsml + " invoke name=\"$TOOL_NAME\">\n<" + kDsml + " parameter name=\"$PARAMETER_NAME\" "
                   "string=\"true|false\">$PARAMETER_VALUE</" + kDsml + " parameter>\n...\n</" + kDsml + " invoke>\n<" +
                   kDsml + " invoke name=\"$TOOL_NAME2\">\n...\n</" + kDsml + " invoke>\n</" + kDsml + " calls>\n\n"
                   "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, "
                   "booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf "
                   "thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
                   "<think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after "
                   "</think> with tool calls or final response.\n\n### Available Tool Schemas\n\n");
                for (size_t k = 0; k < opt.tools_json.size(); ++k) {
                    if (k) sp("\n");
                    dt(ds_tool_schema(opt.tools_json[k]));
                }
                sp("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
            }
        } else if (t.role == "user") {
            sp("<\xEF\xBD\x9CUser\xEF\xBD\x9C>");
            for (size_t k = 0; k < t.blocks.size(); ++k) {
                if (k) sp("\n\n");
                if (t.blocks[k].tool_result) sp("<tool_result>");
                dt(t.blocks[k].text);
                if (t.blocks[k].tool_result) sp("</tool_result>");
            }
        } else {
            const ChatMessage& m = *t.msg;
            if (thinking && (!effective_drop || (int)i > last_user)) {
                dt(m.reasoning);
                sp("</think>");
            }
            dt(m.content);
            if (!m.tool_calls.empty()) {
                sp("\n\n<" + kDsml + " calls>\n");
                for (size_t c = 0; c < m.tool_calls.size(); ++c) {
                    const ChatToolCall& tc = m.tool_calls[c];
                    JsonVal parsed;
                    if (!JsonParser::try_parse_strict(tc.arguments_json, parsed, false, JsonParser::Order::All))
                        throw std::invalid_argument("deepseek_v41 chat template: tool call arguments are not JSON");
                    JsonVal args;
                    if (parsed.type == JsonVal::Object) {
                        args = std::move(parsed);
                    } else { // the template wraps a non-mapping value as {"arguments": value}
                        args.type = JsonVal::Object;
                        args.key_order.push_back("arguments");
                        args.obj["arguments"] = std::move(parsed);
                    }
                    if (c) sp("\n");
                    sp("<" + kDsml + " invoke name=\"");
                    dt(ds_qualified_name(tc.name, nullptr));
                    sp("\">\n");
                    std::vector<const std::string*> keys;
                    for (const auto& k : args.key_order)
                        if (args.obj.count(k) && std::ranges::find_if(keys, [&](const std::string* x) { return *x == k; }) == keys.end())
                            keys.push_back(&args.obj.find(k)->first);
                    for (const auto& kv : args.obj)
                        if (std::ranges::find(args.key_order, kv.first) == args.key_order.end()) keys.push_back(&kv.first);
                    for (size_t k = 0; k < keys.size(); ++k) {
                        const JsonVal& v = args.obj.at(*keys[k]);
                        const bool is_str = v.type == JsonVal::String;
                        if (k) sp("\n");
                        sp("<" + kDsml + " parameter name=\"");
                        dt(*keys[k]);
                        sp(is_str ? "\" string=\"true\">" : "\" string=\"false\">");
                        dt(is_str ? v.str : json_stringify_py_ordered(v));
                        sp("</" + kDsml + " parameter>");
                    }
                    sp("\n</" + kDsml + " invoke>");
                }
                sp("\n</" + kDsml + " calls>");
            }
            sp("<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
        }
        const bool last = i + 1 == turns.size();
        if ((last || turns[i + 1].role == "assistant") && (t.role == "user" || (t.role == "system" && i > 0)) &&
            (opt.add_generation_prompt || !last))
            sp(std::string("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") +
               (thinking && (!effective_drop || (int)i >= last_user) ? "<think>" : "</think>"));
    }
    // tool_choice "required" / a named function with thinking off: the reply opens the calls block, as the
    // template writes an assistant turn whose content is empty (chat_tool_choice_prefill without the "\n\n").
    if (opt.add_generation_prompt && !thinking && has_tools &&
        (opt.tool_choice_mode == "required" || (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()))) {
        sp("\n\n<" + kDsml + " calls>\n<" + kDsml + " invoke name=\"");
        if (opt.tool_choice_mode == "function") {
            dt(opt.tool_choice_name);
            sp("\">\n");
        }
    }
}

// Muse Glimmer (muse_chat_template.jinja) helpers: exact escaping, ATEM formatting, and tool-schema rendering.
std::string muse_replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (true) {
        const size_t hit = s.find(from, pos);
        if (hit == std::string::npos) break;
        out.append(s, pos, hit - pos);
        out.append(to);
        pos = hit + from.size();
    }
    out.append(s, pos, std::string::npos);
    return out;
}

std::string muse_esc(const std::string& v) {
    std::string s = muse_replace_all(v, "<|", "< |");
    s = muse_replace_all(s, "<image>", "< image>");
    s = muse_replace_all(s, "<video>", "< video>");
    return s;
}

std::string muse_esc_header(const std::string& v) {
    std::string s = muse_esc(v);
    s = muse_replace_all(s, "\r", " ");
    s = muse_replace_all(s, "\n", " ");
    return s;
}

std::string muse_esc_attr(const std::string& v) {
    std::string s = muse_esc_header(v);
    s = muse_replace_all(s, "&", "&amp;");
    s = muse_replace_all(s, "\"", "&quot;");
    s = muse_replace_all(s, "'", "&#39;");
    s = muse_replace_all(s, "<", "&lt;");
    s = muse_replace_all(s, ">", "&gt;");
    return s;
}

std::string muse_ascii_lower(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return out;
}

std::string muse_fn_line(const std::string& name, const JsonVal& fn, bool deferred) {
    std::string desc = (fn.has("description") && fn.at("description").type == JsonVal::String)
                           ? fn.at("description").str : std::string();
    if (deferred) {
        desc = desc + " [deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + muse_esc(json_escape(name)) +
               ", \"description\": " + muse_esc(json_escape(desc)) +
               ", \"defer_loading\": true}";
    }
    std::string p_str;
    if (!fn.has("parameters") || fn.at("parameters").type == JsonVal::Null ||
        (fn.at("parameters").type == JsonVal::Object && fn.at("parameters").obj.empty())) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (fn.at("parameters").type == JsonVal::Object && !fn.at("parameters").has("additionalProperties")) {
        std::string pj = json_stringify_py_ordered(fn.at("parameters"));
        if (!pj.empty() && pj.back() == '}') pj.pop_back();
        p_str = pj + ", \"additionalProperties\": false}";
    } else {
        p_str = json_stringify_py_ordered(fn.at("parameters"));
    }
    return "\n{\"name\": " + muse_esc(json_escape(name)) +
           ", \"description\": " + muse_esc(json_escape(desc)) +
           ", \"parameters\": " + muse_esc(p_str) + "}";
}

std::string muse_render_tool_defs(const std::vector<std::string>& tools_json) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
           "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
           "...\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta, fns;
    bool loose = false;
    for (const auto& tj : tools_json) {
        JsonVal tool;
        if (!JsonParser::try_parse_strict(tj, tool, false, JsonParser::Order::All) || tool.type != JsonVal::Object) {
            throw std::invalid_argument("muse_glimmer chat template: a tool is not a JSON object");
        }
        if (tool.has("type") && tool.at("type").type == JsonVal::String && tool.at("type").str == "namespace") {
            const bool ns_deferred = tool.has("defer_loading") && tool.at("defer_loading").type == JsonVal::Bool &&
                                     tool.at("defer_loading").b;
            std::string ns_desc = (tool.has("description") && tool.at("description").type == JsonVal::String)
                                      ? tool.at("description").str : std::string();
            const std::string ns_name = (tool.has("name") && tool.at("name").type == JsonVal::String)
                                            ? tool.at("name").str : std::string();
            const bool has_members = tool.has("tools") && tool.at("tools").type == JsonVal::Array;
            bool flag_t = false, flag_f = false;
            if (has_members) {
                for (const auto& m : tool.at("tools").arr) {
                    const JsonVal& mfn = (m.has("function") && m.at("function").type == JsonVal::Object)
                                             ? m.at("function") : m;
                    const bool explicit_false = mfn.has("defer_loading") &&
                                                mfn.at("defer_loading").type == JsonVal::Bool &&
                                                !mfn.at("defer_loading").b;
                    flag_t = flag_t || !explicit_false;
                    flag_f = flag_f || explicit_false;
                }
            }
            if (ns_deferred) {
                ns_desc = (ns_desc.empty() ? std::string() : ns_desc + " ") +
                          "[deferred: use tool_search to discover functions]";
            }
            meta += "\n{\"name\": " + muse_esc(json_escape(ns_name)) +
                    ", \"description\": " + muse_esc(json_escape(ns_desc)) +
                    (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            if (has_members) {
                for (const auto& m : tool.at("tools").arr) {
                    const JsonVal& mfn = (m.has("function") && m.at("function").type == JsonVal::Object)
                                             ? m.at("function") : m;
                    const std::string mname = (mfn.has("name") && mfn.at("name").type == JsonVal::String)
                                                  ? mfn.at("name").str : std::string();
                    const bool explicit_false = mfn.has("defer_loading") &&
                                                mfn.at("defer_loading").type == JsonVal::Bool &&
                                                !mfn.at("defer_loading").b;
                    const bool explicit_true = mfn.has("defer_loading") &&
                                               mfn.at("defer_loading").type == JsonVal::Bool &&
                                               mfn.at("defer_loading").b;
                    const bool eager = flag_t && flag_f && explicit_false;
                    if (!ns_deferred || eager) {
                        fns += muse_fn_line(ns_name + "." + mname, mfn, ns_deferred ? !eager : explicit_true);
                    }
                }
            }
        } else {
            const JsonVal& fn = (tool.has("function") && tool.at("function").type == JsonVal::Object)
                                    ? tool.at("function") : tool;
            if (!fn.has("name") || fn.at("name").type != JsonVal::String || fn.at("name").str.empty()) {
                throw std::invalid_argument("muse_glimmer chat template: a tool has no function name");
            }
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            const bool deferred = fn.has("defer_loading") && fn.at("defer_loading").type == JsonVal::Bool &&
                                  fn.at("defer_loading").b;
            fns += muse_fn_line(fn.at("name").str, fn, deferred);
        }
    }

    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return py_strip(out);
}

std::string muse_render_valid_recipients(const std::vector<std::string>& tools_json) {
    std::string out = "Use the appropriate recipient for each message:\n\n";
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (!tools_json.empty()) {
        std::string first_loose;
        std::vector<std::string> names;
        for (const auto& tj : tools_json) {
            JsonVal tool;
            if (!JsonParser::try_parse_strict(tj, tool, false, JsonParser::Order::All) || tool.type != JsonVal::Object) {
                throw std::invalid_argument("muse_glimmer chat template: a tool is not a JSON object");
            }
            if (tool.has("type") && tool.at("type").type == JsonVal::String && tool.at("type").str == "namespace") {
                const std::string ns_name = (tool.has("name") && tool.at("name").type == JsonVal::String)
                                                ? tool.at("name").str : std::string();
                names.push_back(ns_name + ".*");
            } else if (first_loose.empty()) {
                const JsonVal& fn = (tool.has("function") && tool.at("function").type == JsonVal::Object)
                                        ? tool.at("function") : tool;
                if (fn.has("name") && fn.at("name").type == JsonVal::String) {
                    first_loose = fn.at("name").str;
                    names.push_back("[func_name] (e.g., " + first_loose + ")");
                }
            }
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const auto& n : names) {
            recipients.push_back("\"" + muse_esc_header(n) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return py_strip(out);
}

std::string muse_render_atem(const ChatToolCall& tc) {
    if (tc.name.empty()) {
        throw std::invalid_argument("muse_glimmer chat template: tool call is missing a function name");
    }
    JsonVal args;
    const std::string raw = tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json;
    if (!JsonParser::try_parse_strict(raw, args, false, JsonParser::Order::All) || args.type != JsonVal::Object) {
        throw std::invalid_argument("muse_glimmer chat template: tool_call.function.arguments must be a JSON object");
    }
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + muse_esc_attr(tc.name) + "\">\n";
    std::vector<const std::string*> keys;
    for (const auto& k : args.key_order) {
        if (args.obj.count(k) &&
            std::ranges::find_if(keys, [&](const std::string* x) { return *x == k; }) == keys.end()) {
            keys.push_back(&args.obj.find(k)->first);
        }
    }
    for (const auto& kv : args.obj) {
        if (std::ranges::find(args.key_order, kv.first) == args.key_order.end()) {
            keys.push_back(&kv.first);
        }
    }
    for (const std::string* k : keys) {
        const JsonVal& v = args.obj.at(*k);
        out += "<atem:parameter name=\"" + muse_esc_attr(*k) + "\">";
        if (v.type == JsonVal::Bool) {
            out += v.b ? "true" : "false";
        } else if (v.type == JsonVal::Null) {
            out += "null";
        } else if (v.type == JsonVal::Object || v.type == JsonVal::Array) {
            out += muse_esc(json_stringify_py_ordered(v));
        } else if (v.type == JsonVal::String) {
            out += muse_esc(v.str);
        } else {
            out += muse_esc(json_number_py(v));
        }
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

} // namespace


// GLM-5.3 (glm5_next) chat_template.jinja helpers. The schema block unwraps OpenAI's {"type","function"}
// envelope, drops defer_loading/strict and writes the function object with Python/Jinja `tojson` spacing.
inline std::string glm_tool_schema(const std::string& tool_json, bool& defer_loading) {
    defer_loading = false;
    JsonVal tool;
    if (!JsonParser::try_parse_strict(tool_json, tool, false, JsonParser::Order::All) || tool.type != JsonVal::Object)
        throw std::invalid_argument("glm5_next chat template: a tool is not a JSON object");
    const JsonVal& fn = tool.has("function") && tool.at("function").type == JsonVal::Object ? tool.at("function") : tool;
    if (!fn.has("name") || fn.at("name").type != JsonVal::String || fn.at("name").str.empty())
        throw std::invalid_argument("glm5_next chat template: a tool has no function name");
    if (fn.has("defer_loading") && fn.at("defer_loading").type == JsonVal::Bool && fn.at("defer_loading").b) {
        defer_loading = true;
        return "";
    }
    JsonVal schema = fn;
    schema.obj.erase("defer_loading");
    schema.obj.erase("strict");
    std::erase(schema.key_order, std::string("defer_loading"));
    std::erase(schema.key_order, std::string("strict"));
    return json_stringify_py_ordered(schema);
}

inline std::string glm_visible_text(const ChatMessage& m) {
    if (m.parts.empty()) return m.content;
    if (std::ranges::any_of(m.parts, [](const ChatContentPart& p) { return p.kind == ChatContentPart::Kind::Image; }))
        throw std::invalid_argument("glm5_next image content is not supported by this text engine path");
    std::string out;
    for (const auto& p : m.parts)
        if (p.kind == ChatContentPart::Kind::Text) out += p.text;
    return out;
}

template <class Sp, class Dt>
void render_glm_tool_call(const ChatToolCall& tc, Sp&& sp, Dt&& dt) {
    if (tc.name.empty()) throw std::invalid_argument("glm5_next chat template: tool call is missing a function name");
    JsonVal args;
    if (!JsonParser::try_parse_strict(tc.arguments_json.empty() ? "{}" : tc.arguments_json, args, false,
                                      JsonParser::Order::All) ||
        args.type != JsonVal::Object)
        throw std::invalid_argument("glm5_next chat template: tool call arguments are not a JSON object");
    std::vector<const std::string*> keys;
    for (const auto& k : args.key_order)
        if (args.obj.count(k) &&
            std::ranges::find_if(keys, [&](const std::string* x) { return *x == k; }) == keys.end())
            keys.push_back(&args.obj.find(k)->first);
    for (const auto& kv : args.obj)
        if (std::ranges::find(args.key_order, kv.first) == args.key_order.end()) keys.push_back(&kv.first);
    sp("<tool_call>");
    dt(tc.name);
    for (const std::string* key : keys) {
        const JsonVal& v = args.obj.at(*key);
        sp("<arg_key>");
        dt(*key);
        sp("</arg_key><arg_value>");
        dt((v.type == JsonVal::String) ? v.str : json_stringify_py_ordered(v));
        sp("</arg_value>");
    }
    sp("</tool_call>");
}

void Tokenizer::render_chat_spans(const std::string& model_family, const std::vector<ChatMessage>& messages,
                                  const ChatTemplateOptions& opt, std::vector<ChatSpan>& spans,
                                  std::vector<const ChatMessage*>& image_msgs) const {
    const bool thinking = opt.enable_thinking && opt.effort != ThinkEffort::Off;
    const bool add_gen = opt.add_generation_prompt;
    spans.clear();
    // sp(): template-owned text, control tokens allowed. dt(): request text, control tokens disabled.
    auto sp = [&](std::string s) { if (!s.empty()) spans.push_back({std::move(s), true, -1, 0}); };
    auto dt = [&](const std::string& s) { if (!s.empty()) spans.push_back({s, false, -1, 0}); };
    auto emit_qwen4_content = [&](const ChatMessage& msg) {
        if (msg.parts.empty()) {
            dt(msg.content);
            return;
        }
        image_msgs.push_back(&msg);
        const int32_t vs_id = token_to_id("<|vision_start|>");
        const int32_t im_id = token_to_id("<|image_pad|>");
        const int32_t ve_id = token_to_id("<|vision_end|>");
        for (const auto& part : msg.parts) {
            if (part.kind == ChatContentPart::Kind::Text) {
                dt(part.text);
            } else if (part.kind == ChatContentPart::Kind::Image) {
                if (vs_id >= 0 && im_id >= 0 && ve_id >= 0) {
                    spans.push_back({"<|vision_start|>", true, vs_id, 1});
                    if (part.num_image_tokens > 0) {
                        spans.push_back({"<|image_pad|>", true, im_id, part.num_image_tokens});
                    }
                    spans.push_back({"<|vision_end|>", true, ve_id, 1});
                } else {
                    sp("<|vision_start|>");
                    for (int k = 0; k < part.num_image_tokens; ++k) sp("<|image_pad|>");
                    sp("<|vision_end|>");
                }
            }
        }
    };

    if (!supports_tool_calling(model_family) && (!opt.tools_json.empty() ||
        std::ranges::any_of(messages, [](const auto& m) { return m.role == "tool" || !m.tool_calls.empty(); }))) {
        throw std::invalid_argument("tool calling is unavailable for model family '" + model_family + "'");
    }
    if (model_family == "inkling2_loop" || model_family == "inkling2") {
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") {
                sp("<|message_system|><|content_text|>");
                dt(m.content);
                sp("<|end_message|>");
            }
        }
        const char* effort = !thinking ? "0.0" : opt.effort == ThinkEffort::Low ? "0.3" :
                             opt.effort == ThinkEffort::XHigh ? "1.0" : "0.9";
        sp(std::string("<|message_system|><|content_text|>Thinking effort level: ") + effort + "<|end_message|>");
        for (const auto& m : messages) {
            if (m.role == "user") {
                sp("<|message_user|><|content_text|>");
                dt(m.content);
                sp("<|end_message|>");
            } else if (m.role == "assistant") {
                sp("<|message_model|><|content_text|>");
                dt(m.content);
                sp("<|end_message|>");
            }
        }
        return;
    }

    if (model_family == "gemma4") {
        const auto tags = token_to_id("<|tool_call>") < 0 && token_to_id("<|call>") >= 0
            ? xe2::GemmaToolTags{"<|call>", "<call|>", "<|response>", "<response|>"}
            : xe2::GemmaToolTags{};
        xe2::render_gemma_chat(messages, opt, tags, thinking, sp, dt, gemma4_native_thinking_);
        return;
    }

    if (model_family == "glm5_next" || model_family == "glm5_next_text") {
        // zai-org/GLM-5.3-Flash chat_template.jinja. Roles are adjacent control tokens (no newline separators);
        // reasoning is kept unless preserve_thinking=false clears everything before the last user turn.
        sp("[gMASK]<sop>");
        const char* effort_word = (!opt.enable_thinking || opt.effort == ThinkEffort::Off) ? "Low"
                                  : !opt.effort_explicit                                   ? "Max"
                                  : (opt.effort == ThinkEffort::Low)                       ? "Low"
                                  : (opt.effort == ThinkEffort::High && !opt.is_medium_effort) ? "High"
                                                                                               : "Max";
        sp("<|system|>");
        dt(std::string("Reasoning Effort: ") + effort_word);
        if (!opt.tools_json.empty()) {
            sp("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const auto& tj : opt.tools_json) {
                bool defer = false;
                const std::string schema = glm_tool_schema(tj, defer);
                if (!defer) dt(schema + "\n");
            }
            sp("</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
               "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
               "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>");
        }

        int last_user = -1;
        for (size_t i = 0; i < messages.size(); ++i)
            if (messages[i].role == "user") last_user = (int)i;
        std::vector<bool> tool_done(messages.size(), false);
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "user") {
                sp("<|user|>");
                dt(glm_visible_text(m));
            } else if (m.role == "system" || m.role == "developer") {
                sp("<|system|>");
                dt(glm_visible_text(m));
            } else if (m.role == "assistant") {
                sp("<|assistant|>");
                std::string content = glm_visible_text(m);
                std::string reasoning = m.reasoning;
                bool reasoning_defined = !m.reasoning.empty();
                if (!reasoning_defined) {
                    const size_t close = content.find("</think>");
                    if (close != std::string::npos) {
                        const size_t open = content.rfind("<think>", close);
                        reasoning = open == std::string::npos ? content.substr(0, close)
                                                              : content.substr(open + 7, close - (open + 7));
                        content = content.substr(close + 8);
                        reasoning_defined = true;
                    }
                }
                if ((opt.preserve_thinking || (int)i > last_user) && reasoning_defined) {
                    sp("<think>");
                    dt(reasoning);
                    sp("</think>");
                } else {
                    sp("<think></think>");
                }
                const std::string trimmed = py_strip(content);
                if (!trimmed.empty()) dt(trimmed);
                for (const auto& tc : m.tool_calls) render_glm_tool_call(tc, sp, dt);
            } else if (m.role == "tool") {
                if (tool_done[i]) continue;
                size_t end = i;
                while (end < messages.size() && messages[end].role == "tool") ++end;
                std::vector<size_t> order;
                for (size_t j = i; j < end; ++j) {
                    order.push_back(j);
                    tool_done[j] = true;
                }
                bool can_sort = false;
                std::vector<std::string> call_ids;
                if (i > 0 && messages[i - 1].role == "assistant" && !messages[i - 1].tool_calls.empty()) {
                    can_sort = true;
                    for (const auto& tc : messages[i - 1].tool_calls) {
                        if (tc.id.empty() || std::ranges::find(call_ids, tc.id) != call_ids.end()) can_sort = false;
                        else call_ids.push_back(tc.id);
                    }
                    std::unordered_set<std::string> seen_results;
                    for (size_t j : order) {
                        const std::string& id = messages[j].tool_call_id;
                        if (id.empty() || !seen_results.insert(id).second ||
                            std::ranges::find(call_ids, id) == call_ids.end()) {
                            can_sort = false;
                            break;
                        }
                    }
                }
                if (can_sort) {
                    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        const auto pa = std::ranges::find(call_ids, messages[a].tool_call_id) - call_ids.begin();
                        const auto pb = std::ranges::find(call_ids, messages[b].tool_call_id) - call_ids.begin();
                        return pa < pb;
                    });
                }
                sp("<|observation|>");
                for (size_t j : order) {
                    sp("<tool_response>");
                    dt(glm_visible_text(messages[j]));
                    sp("</tool_response>");
                }
            } else {
                throw std::invalid_argument("glm5_next chat template: unsupported role '" + m.role + "'");
            }
        }
        if (add_gen) {
            sp("<|assistant|><think>");
            const bool forced = !opt.tools_json.empty() &&
                                (opt.tool_choice_mode == "required" ||
                                 (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()));
            if (!thinking || forced) {
                sp("</think>");
                if (forced) {
                    sp("<tool_call>");
                    if (opt.tool_choice_mode == "function") dt(opt.tool_choice_name);
                }
            }
        }
        return;
    }

    auto append_tool_choice_note = [&](std::string& dst) {
        if (opt.tool_choice_mode == "required") {
            dst += "\n\nYou MUST call at least one of the provided functions in your response.";
        } else if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            dst += "\n\nYou MUST call the function named \"" + opt.tool_choice_name + "\" in your response.";
        }
    };

    if (model_family == "qwen4_moe" || model_family == "qwen4_moe_text" || model_family == "qwen4_exp" || model_family == "qwen4_exp_text" || model_family == "qwen4") {
        // Matches Qwen/Qwen4-35B-A3B chat_template.jinja & encoding_qwen4.py byte-for-byte
        const char* effort_word = !thinking ? "off"
                               : (opt.effort == ThinkEffort::Low)   ? "low"
                               : (opt.effort == ThinkEffort::XHigh) ? "xhigh"
                                                                    : "high";
        sp("<|im_start|>system\n");
        dt(std::string("Reasoning effort is set to ") + effort_word + ".");
        if (!opt.tools_json.empty()) {
            sp("\n\n");
            sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const auto& tj : opt.tools_json) {
                dt(tj);
                sp("\n");
            }
            sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            sp("<tool_call>\n");
            dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
            sp("</tool_call>");
            std::string choice_note;
            append_tool_choice_note(choice_note);
            dt(choice_note);
        }
        sp("<|im_end|>\n");

        // Reorder consecutive role=="tool" runs to match the preceding assistant.tool_calls[].id
        // order when every explicit tool_call_id resolves (matches chat_template.jinja lines 127-174).
        std::vector<const ChatMessage*> ordered;
        ordered.reserve(messages.size());
        std::vector<std::string> last_call_ids;
        struct PendingTool { int pos; const ChatMessage* msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;
        auto flush_pending = [&]() {
            if (pending.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const PendingTool& a, const PendingTool& b) { return a.pos < b.pos; });
            }
            for (const auto& item : pending) ordered.push_back(item.msg);
            pending.clear();
            unresolved = false;
        };
        for (const auto& m : messages) {
            if (m.role != "tool") {
                flush_pending();
                if (m.role == "assistant") {
                    last_call_ids.clear();
                    for (const auto& tc : m.tool_calls) {
                        if (!tc.id.empty()) last_call_ids.push_back(tc.id);
                    }
                }
                ordered.push_back(&m);
            } else {
                int match_pos = -1;
                if (!m.tool_call_id.empty()) {
                    for (size_t ci = 0; ci < last_call_ids.size(); ++ci) {
                        if (last_call_ids[ci] == m.tool_call_id) {
                            match_pos = (int)ci;
                            break;
                        }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({match_pos, &m});
            }
        }
        flush_pending();

        int last_user = -1;
        if (!opt.preserve_thinking) {
            for (size_t i = 0; i < ordered.size(); ++i) {
                if (ordered[i]->role == "user") last_user = (int)i;
            }
        }
        for (size_t i = 0; i < ordered.size(); ++i) {
            const auto& m = *ordered[i];
            if (m.role == "assistant") {
                // Assistant turn is "<think>{reasoning}</think>{content}{tool_calls}"; prior-turn
                // reasoning is dropped only with preserve_thinking=false (kept from last user turn on).
                sp("<|im_start|>assistant\n<think>");
                if (opt.preserve_thinking || (int)i >= last_user) dt(py_strip(m.reasoning));
                sp("</think>");
                dt(py_strip(m.content));
                for (const auto& tc : m.tool_calls) {
                    sp("<tool_call>\n");
                    std::string body = "<function=" + tc.name + ">\n";
                    JsonVal args;
                    if (!tc.arguments_json.empty() &&
                        JsonParser::try_parse_strict(tc.arguments_json, args, false, JsonParser::Order::All) &&
                        args.type == JsonVal::Object) {
                        // Walk the parameters in the order of the received string (args.key_order), like the
                        // reference template's `arguments | items`; std::map alone would sort them.
                        for (const auto& key : args.key_order) {
                            const JsonVal& val = args.obj.at(key);
                            body += "<parameter=" + key + ">\n";
                            body += (val.type == JsonVal::String) ? val.str : json_stringify_py(val);
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    dt(body);
                    sp("</tool_call>");
                }
            } else if (m.role == "tool") {
                sp("<|im_start|>tool\n");
                emit_qwen4_content(m);
                sp("\n");
            } else {
                std::string role = (m.role == "developer") ? "system" : m.role;
                sp("<|im_start|>" + role + "\n");
                emit_qwen4_content(m);
            }
            sp("<|im_end|>\n");
        }
        if (add_gen) {
            sp("<|im_start|>assistant\n<think>");
            if (!thinking) {
                sp("</think>");
                if (!opt.tools_json.empty()) {
                    if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                        sp("<tool_call>\n");
                        dt("<function=" + opt.tool_choice_name + ">\n");
                    } else if (opt.tool_choice_mode == "required") {
                        sp("<tool_call>\n");
                    }
                }
            }
        }
        return;
    }

    auto emit_chatml_tools_block = [&](bool need_leading_gap) {
        if (opt.tools_json.empty()) return;
        std::string block = need_leading_gap ? "\n\n" : "";
        block += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& tj : opt.tools_json) {
            block += tj;
            block.push_back('\n');
        }
        block += "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n";
        dt(block);
        const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
        if (has_tc_tok) {
            sp("<tool_call>");
            dt("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n");
            sp("</tool_call>");
        } else {
            dt("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
        std::string choice_note;
        append_tool_choice_note(choice_note);
        dt(choice_note);
    };

    auto emit_chatml_assistant_calls = [&](const ChatMessage& m) {
        const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
        bool first_call = true;
        for (const auto& tc : m.tool_calls) {
            if (!m.content.empty() || !first_call) dt("\n");
            first_call = false;
            std::string json_call = "{\"name\":" + json_escape(tc.name) +
                                    ",\"arguments\":" + (tc.arguments_json.empty() ? "{}" : tc.arguments_json) + "}";
            if (has_tc_tok) {
                sp("<tool_call>");
                dt("\n" + json_call + "\n");
                sp("</tool_call>");
            } else {
                dt("<tool_call>\n" + json_call + "\n</tool_call>");
            }
        }
    };

    auto emit_chatml_tool_turn = [&](const ChatMessage& m) {
        const bool has_tr_tok = (token_to_id("<tool_response>") >= 0 && token_to_id("</tool_response>") >= 0);
        sp("<|im_start|>user\n");
        if (has_tr_tok) {
            sp("<tool_response>");
            dt("\n" + m.content + "\n");
            sp("</tool_response>");
        } else {
            dt("<tool_response>\n" + m.content + "\n</tool_response>");
        }
        sp("<|im_end|>\n");
    };

    if (model_family == "qwen3_5" || model_family == "qwen3_5_text" || model_family == "qwen3_next") {
        if (!o11y_template_unknown_sha256_.empty()) {
            throw std::invalid_argument("O11y-1 Flash chat template with SHA-256 " + o11y_template_unknown_sha256_ +
                                        " is not the supported revision " + kO11yFlashChatTemplateSha256 +
                                        "; refusing to render a possibly different prompt format (fail-closed)");
        }
        if (is_o11y_flash_) {
            // grafanalabs/o11y-1-flash chat_template.jinja (selected by the template's SHA-256). Token-level parity with
            // the template rendered by transformers is pinned in tests/test_qwen3_i8_and_o11y_cpu.cpp:
            //   - Qwen3.8 XML <function=...><parameter=...> tool preamble & calls
            //   - Leading system/developer messages trimmed & merged with '\n'
            //   - Default reasoning_effort="medium" (""), "low"/"minimal" -> kO11yLowSentence,
            //     explicit "high"/"max"/"xhigh"/"ultra" -> kQwen35XHighSentence
            //   - Two mandatory O11y-1 Flash instruction paragraphs appended at end of system turn when thinking=true
            //   - Grouped consecutive role=="tool" turns inside <tool_response>...</tool_response>
            //   - Assistant <think>\n{reasoning}\n</think>\n\n{content} preservation wrt last_query_index
            if (messages.empty()) {
                throw std::invalid_argument("No messages provided.");
            }
            auto preview_trimmed = [](const ChatMessage& msg) -> std::string {
                if (msg.parts.empty()) return py_strip(msg.content);
                std::string raw;
                for (const auto& part : msg.parts) {
                    if (part.kind == ChatContentPart::Kind::Text) raw += part.text;
                    else if (part.kind == ChatContentPart::Kind::Image) raw += "<|vision_start|><|image_pad|><|vision_end|>";
                }
                return py_strip(raw);
            };
            auto emit_o11y_trimmed = [&](const ChatMessage& msg, const std::string& trailing_plain, bool emit_trailing_when_empty) -> bool {
                if (msg.parts.empty()) {
                    const std::string t = py_strip(msg.content);
                    if (!t.empty()) {
                        dt(t + trailing_plain);
                        return true;
                    }
                    if (emit_trailing_when_empty && !trailing_plain.empty()) sp(trailing_plain);
                    return false;
                }
                image_msgs.push_back(&msg);
                const int32_t vs_id = token_to_id("<|vision_start|>");
                const int32_t im_id = token_to_id("<|image_pad|>");
                const int32_t ve_id = token_to_id("<|vision_end|>");
                // Trim leading py_space across initial text parts and trailing py_space across final text parts.
                std::vector<ChatContentPart> parts = msg.parts;
                for (size_t pi = 0; pi < parts.size(); ++pi) {
                    if (parts[pi].kind == ChatContentPart::Kind::Image) break;
                    size_t i0 = 0;
                    while (i0 < parts[pi].text.size()) {
                        size_t j = i0;
                        if (!is_py_space(utf8_next(parts[pi].text, j))) break;
                        i0 = j;
                    }
                    parts[pi].text.erase(0, i0);
                    if (!parts[pi].text.empty()) break;
                }
                for (size_t pi = parts.size(); pi-- > 0;) {
                    if (parts[pi].kind == ChatContentPart::Kind::Image) break;
                    size_t end = 0, k = 0;
                    while (k < parts[pi].text.size()) {
                        size_t j = k;
                        if (!is_py_space(utf8_next(parts[pi].text, j))) end = j;
                        k = j;
                    }
                    parts[pi].text.erase(end);
                    if (!parts[pi].text.empty()) break;
                }
                int last_nonempty = -1;
                for (size_t pi = 0; pi < parts.size(); ++pi) {
                    if (parts[pi].kind == ChatContentPart::Kind::Image || !parts[pi].text.empty()) {
                        last_nonempty = (int)pi;
                    }
                }
                if (last_nonempty < 0) {
                    if (emit_trailing_when_empty && !trailing_plain.empty()) sp(trailing_plain);
                    return false;
                }
                for (int pi = 0; pi <= last_nonempty; ++pi) {
                    const auto& part = parts[(size_t)pi];
                    const bool is_last = (pi == last_nonempty);
                    if (part.kind == ChatContentPart::Kind::Text) {
                        if (!part.text.empty() || (is_last && !trailing_plain.empty())) {
                            dt(part.text + (is_last ? trailing_plain : std::string()));
                        }
                    } else if (part.kind == ChatContentPart::Kind::Image) {
                        if (vs_id >= 0 && im_id >= 0 && ve_id >= 0) {
                            spans.push_back({"<|vision_start|>", true, vs_id, 1});
                            if (part.num_image_tokens > 0) {
                                spans.push_back({"<|image_pad|>", true, im_id, part.num_image_tokens});
                            }
                            spans.push_back({"<|vision_end|>", true, ve_id, 1});
                        } else {
                            sp("<|vision_start|>");
                            for (int k = 0; k < part.num_image_tokens; ++k) sp("<|image_pad|>");
                            sp("<|vision_end|>");
                        }
                        if (is_last && !trailing_plain.empty()) sp(trailing_plain);
                    }
                }
                return true;
            };

            size_t num_sys = 0;
            std::string merged_system;
            for (size_t i = 0; i < messages.size(); ++i) {
                if (num_sys == i && (messages[i].role == "system" || messages[i].role == "developer")) {
                    const bool has_img = std::ranges::any_of(messages[i].parts, [](const ChatContentPart& p) {
                        return p.kind == ChatContentPart::Kind::Image;
                    });
                    if (has_img) throw std::invalid_argument("System message cannot contain images.");
                    const std::string sys_c = preview_trimmed(messages[i]);
                    if (!sys_c.empty()) {
                        if (!merged_system.empty()) merged_system.push_back('\n');
                        merged_system += sys_c;
                    }
                    ++num_sys;
                }
            }

            std::string reasoning_instructions;
            std::string o11y_instructions_block;
            if (thinking) {
                o11y_instructions_block = kO11yFlashInstructions;
                if (opt.effort == ThinkEffort::Low) {
                    reasoning_instructions = kO11yLowSentence;
                } else if (opt.effort == ThinkEffort::XHigh ||
                           (opt.effort == ThinkEffort::High && opt.effort_explicit && !opt.is_medium_effort)) {
                    reasoning_instructions = kQwen35XHighSentence;
                }
                // Default (unspecified effort or explicit "medium") -> reasoning_instructions stays empty.
            }

            if (!opt.tools_json.empty()) {
                sp("<|im_start|>system\n");
                if (!reasoning_instructions.empty()) {
                    sp(reasoning_instructions + "\n\n");
                }
                sp("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
                for (const auto& tj : opt.tools_json) {
                    dt(tj + "\n");
                }
                std::string choice_note;
                append_tool_choice_note(choice_note);  // "\n\nYou MUST ..." or empty; carries the client's function name
                const std::string note_body = choice_note.empty() ? std::string() : choice_note.substr(2);
                std::string after_tools =
                    "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
                    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
                    "<tool_call></tool_call> XML tags\n"
                    "- Required parameters MUST be specified\n"
                    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                    "</IMPORTANT>";
                const bool more_after = !merged_system.empty() || !o11y_instructions_block.empty();
                if (!note_body.empty()) {
                    sp(after_tools + "\n\n");
                    dt(note_body + (more_after ? "\n\n" : ""));
                } else {
                    sp(after_tools + (more_after ? "\n\n" : ""));
                }
                if (!merged_system.empty()) {
                    if (!o11y_instructions_block.empty()) {
                        dt(merged_system + "\n\n");
                        sp(o11y_instructions_block);
                    } else {
                        dt(merged_system);
                    }
                } else if (!o11y_instructions_block.empty()) {
                    sp(o11y_instructions_block);
                }
                sp("<|im_end|>\n");
            } else {
                const bool has_ri = !reasoning_instructions.empty();
                const bool has_ms = !merged_system.empty();
                const bool has_oi = !o11y_instructions_block.empty();
                if (has_ri || has_ms || has_oi) {
                    sp("<|im_start|>system\n");
                    if (has_ri) {
                        sp(reasoning_instructions + ((has_ms || has_oi) ? "\n\n" : ""));
                    }
                    if (has_ms) {
                        dt(merged_system + (has_oi ? "\n\n" : ""));
                    }
                    if (has_oi) {
                        sp(o11y_instructions_block);
                    }
                    sp("<|im_end|>\n");
                }
            }

            int last_query_index = (int)messages.size() - 1;
            for (size_t rev = messages.size(); rev-- > 0;) {
                if (messages[rev].role == "user") {
                    const std::string c = preview_trimmed(messages[rev]);
                    const bool is_tr = c.size() >= 31 &&
                                       c.compare(0, 15, "<tool_response>") == 0 &&
                                       c.compare(c.size() - 16, 16, "</tool_response>") == 0;
                    if (!is_tr) {
                        last_query_index = (int)rev;
                        break;
                    }
                }
            }

            for (size_t i = num_sys; i < messages.size(); ++i) {
                const auto& m = messages[i];
                if (m.role == "system" || m.role == "developer") {
                    throw std::invalid_argument("System message must be at the beginning.");
                } else if (m.role == "user") {
                    sp("<|im_start|>user\n");
                    emit_o11y_trimmed(m, "", false);
                    sp("<|im_end|>\n");
                } else if (m.role == "assistant") {
                    if (opt.preserve_thinking || (int)i > last_query_index) {
                        const std::string r = py_strip(m.reasoning);
                        if (r.empty()) {
                            // One span: "\n\n" must stay a single token, as when the whole prompt is tokenized at once.
                            sp("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                        } else {
                            sp("<|im_start|>assistant\n<think>\n");
                            dt(r + "\n");
                            sp("</think>\n\n");
                        }
                    } else {
                        sp("<|im_start|>assistant\n");
                    }
                    emit_o11y_trimmed(m, m.tool_calls.empty() ? "" : "\n\n", false);
                    for (size_t tci = 0; tci < m.tool_calls.size(); ++tci) {
                        const auto& tc = m.tool_calls[tci];
                        if (tc.name.empty()) {
                            throw std::invalid_argument("Tool call is missing a function name.");
                        }
                        sp(tci == 0 ? "<tool_call>\n" : "\n<tool_call>\n");
                        std::string body = "<function=" + tc.name + ">\n";
                        body += tc.arguments_raw.empty() ? render_o11y_json_arguments(tc.arguments_json, tc.name, false)
                                                         : render_o11y_json_arguments(tc.arguments_raw, tc.name, true);
                        body += "</function>\n";
                        dt(body);
                        sp("</tool_call>");
                    }
                    sp("<|im_end|>\n");
                } else if (m.role == "tool") {
                    std::string lead = "\n";
                    if (i > 0 && messages[i - 1].role != "tool") {
                        sp("<|im_start|>user");
                    } else if (!spans.empty() && spans.back().scaffold && spans.back().direct_token < 0 &&
                               !spans.back().text.empty() && spans.back().text.back() == '\n') {
                        // A leading tool turn has no user header (the template's loop.previtem is undefined), so its
                        // "\n" follows the system turn's "<|im_end|>\n": move that "\n" into this span to keep the
                        // pair one token, as when the whole prompt is tokenized at once.
                        spans.back().text.pop_back();
                        lead = "\n\n";
                    }
                    if (preview_trimmed(m).empty()) {
                        sp(lead + "<tool_response>\n\n</tool_response>");  // one span, see the assistant branch
                    } else {
                        sp(lead + "<tool_response>\n");
                        emit_o11y_trimmed(m, "\n", true);
                        sp("</tool_response>");
                    }
                    if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                        sp("<|im_end|>\n");
                    }
                } else {
                    throw std::invalid_argument("Unexpected message role.");
                }
            }

            if (add_gen) {
                sp("<|im_start|>assistant\n");
                sp(thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
                if (!thinking && !opt.tools_json.empty()) {
                    if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                        sp("<tool_call>\n");
                        dt("<function=" + opt.tool_choice_name + ">\n");
                    } else if (opt.tool_choice_mode == "required") {
                        sp("<tool_call>\n");
                    }
                }
            }
            return;
        }
        std::vector<const ChatMessage*> sys;
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") sys.push_back(&m);
        }
        bool any_sys_text = false;
        for (const auto* m : sys) any_sys_text = any_sys_text || !m->content.empty();
        const bool fixed = thinking;
        const bool has_tools = !opt.tools_json.empty();
        if (fixed || any_sys_text || has_tools) {
            sp("<|im_start|>system\n");
            if (fixed) sp(kQwen35XHighSentence);
            if (fixed && any_sys_text) sp("\n\n");
            bool joined_nonempty = false;
            for (const auto* m : sys) {
                if (joined_nonempty) sp("\n\n");
                dt(m->content);
                joined_nonempty = joined_nonempty || !m->content.empty();
            }
            if (has_tools) emit_chatml_tools_block(fixed || joined_nonempty);
            sp("<|im_end|>\n");
        }
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "tool") {
                emit_chatml_tool_turn(m);
                continue;
            }
            sp("<|im_start|>" + m.role + "\n");
            dt(m.content);
            if (m.role == "assistant" && !m.tool_calls.empty()) emit_chatml_assistant_calls(m);
            sp("<|im_end|>\n");
        }
        if (add_gen) {
            sp("<|im_start|>assistant\n");
            sp(thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
            if (!thinking && !opt.tools_json.empty()) {
                const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
                if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                    dt("{\"name\": " + json_escape(opt.tool_choice_name) + ", \"arguments\": ");
                } else if (opt.tool_choice_mode == "required") {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                }
            }
        }
        return;
    }

    if (model_family == "deepseek_v41" || model_family == "deepseek_v41_text") {
        render_deepseek_v41(messages, opt, thinking, sp, dt);
        return;
    }

    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") {
        // Exact implementation of official muse_chat_template.jinja + MuseGlimmerProcessor.replace_image_token.
        const int32_t img_start_id = token_to_id("<|image_start|>");
        const int32_t img_end_id = token_to_id("<|image_end|>");
        const int32_t patch_id = token_to_id("<|patch|>");
        auto emit_muse_content = [&](const ChatMessage& msg, bool apply_effort_replace) -> bool {
            if (msg.parts.empty()) {
                std::string s = muse_esc(msg.content);
                if (apply_effort_replace) {
                    s = muse_replace_all(s, "Reasoning effort", "Reasoning strength");
                    s = muse_replace_all(s, "Reasoning Effort", "Reasoning Strength");
                    s = muse_replace_all(s, "reasoning effort", "reasoning strength");
                    s = muse_replace_all(s, "REASONING EFFORT", "REASONING STRENGTH");
                }
                if (!s.empty()) {
                    dt(s);
                    return true;
                }
                return false;
            }
            image_msgs.push_back(&msg);
            bool any = false;
            for (const auto& part : msg.parts) {
                if (part.kind == ChatContentPart::Kind::Image) {
                    if (part.num_image_tokens > 0 && img_start_id >= 0 && img_end_id >= 0) {
                        spans.push_back({"<|image_start|>", true, img_start_id, 1});
                        if (patch_id >= 0) {
                            spans.push_back({"<|patch|>", true, patch_id, part.num_image_tokens});
                        } else {
                            for (int k = 0; k < part.num_image_tokens; ++k) sp("<|patch|>");
                        }
                        spans.push_back({"<|image_end|>", true, img_end_id, 1});
                    } else if (part.num_image_tokens > 1) {
                        sp("<|image_start|>");
                        if (patch_id >= 0) {
                            spans.push_back({"<|patch|>", true, patch_id, part.num_image_tokens});
                        } else {
                            for (int k = 0; k < part.num_image_tokens; ++k) sp("<|patch|>");
                        }
                        sp("<|image_end|>");
                    } else {
                        // Text-only Jinja parity placeholder (num_image_tokens <= 0, or minimal text-only tokenizer
                        // without <|image_start|>/<|image_end|>): emit a single <|patch|> token.
                        if (patch_id >= 0) {
                            spans.push_back({"<|patch|>", true, patch_id, 1});
                        } else {
                            sp("<|patch|>");
                        }
                    }
                    any = true;
                } else if (part.kind == ChatContentPart::Kind::Text) {
                    std::string s = muse_esc(part.text);
                    if (apply_effort_replace) {
                        s = muse_replace_all(s, "Reasoning effort", "Reasoning strength");
                        s = muse_replace_all(s, "Reasoning Effort", "Reasoning Strength");
                        s = muse_replace_all(s, "reasoning effort", "reasoning strength");
                        s = muse_replace_all(s, "REASONING EFFORT", "REASONING STRENGTH");
                    }
                    if (!s.empty()) {
                        dt(s);
                        any = true;
                    }
                }
            }
            return any;
        };
        auto render_muse_plain_text = [&](const ChatMessage& msg) -> std::string {
            if (msg.parts.empty()) return muse_esc(msg.content);
            std::string out;
            for (const auto& part : msg.parts) {
                if (part.kind == ChatContentPart::Kind::Image) out += "<|patch|>";
                else if (part.kind == ChatContentPart::Kind::Text) out += muse_esc(part.text);
            }
            return out;
        };

        sp("<|begin_of_text|>");
        size_t rest_start = 0;
        std::string instructions_text;
        const ChatMessage* lead_sys = nullptr;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            lead_sys = &messages[0];
            instructions_text = render_muse_plain_text(*lead_sys);
            instructions_text = muse_replace_all(instructions_text, "Reasoning effort", "Reasoning strength");
            instructions_text = muse_replace_all(instructions_text, "Reasoning Effort", "Reasoning Strength");
            instructions_text = muse_replace_all(instructions_text, "reasoning effort", "reasoning strength");
            instructions_text = muse_replace_all(instructions_text, "REASONING EFFORT", "REASONING STRENGTH");
            rest_start = 1;
        }

        sp("<|start|>system<|message|>");
        sp("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
        if (!opt.current_date.empty()) {
            sp("\n\nCurrent date: " + opt.current_date + ".");
        }
        if (lead_sys && !instructions_text.empty()) {
            sp("\n\n");
            emit_muse_content(*lead_sys, /*apply_effort_replace=*/true);
        }
        if (!opt.tools_json.empty()) {
            sp("\n\n");
            dt(muse_render_tool_defs(opt.tools_json));
        }
        if (muse_ascii_lower(instructions_text).find("reasoning strength:") == std::string::npos) {
            sp("\n\nReasoning strength: " + std::to_string(muse_glimmer_reasoning_strength(opt)) + ".");
        }
        sp("\n\n");
        dt(muse_render_valid_recipients(opt.tools_json));
        sp("<|eot|>");

        for (size_t i = rest_start; i < messages.size(); ++i) {
            const auto& m = messages[i];
            const std::string end_token =
                (i + 1 < messages.size() && messages[i + 1].role == m.role) ? "<|eom|>" : "<|eot|>";
            if (m.role == "system" || m.role == "developer") {
                sp("<|start|>" + m.role + "<|message|>");
                emit_muse_content(m, false);
                sp("<|eot|>");
            } else if (m.role == "user") {
                sp("<|start|>user<|message|>");
                emit_muse_content(m, false);
                sp("<|eot|>");
            } else if (m.role == "tool") {
                std::string tname = m.name;
                if (tname.empty()) {
                    tname = m.tool_call_id;
                    if (!m.tool_call_id.empty()) {
                        for (const auto& prev : messages) {
                            for (const auto& tc : prev.tool_calls) {
                                if (!tc.id.empty() && tc.id == m.tool_call_id) {
                                    tname = tc.name;
                                }
                            }
                        }
                    }
                }
                if (tname.empty()) {
                    throw std::invalid_argument("muse_glimmer chat template: tool message has no name and no matching tool_call_id");
                }
                sp("<|start|>tool ");
                dt(muse_esc_header(tname));
                sp("<|message|><tool_output name=\"");
                dt(muse_esc_attr(tname));
                sp("\">\n");
                emit_muse_content(m, false);
                sp("\n</tool_output><|eot|>");
            } else if (m.role == "assistant") {
                if (!m.reasoning.empty()) {
                    sp("<|start|>assistant to=self<|message|>");
                    dt(muse_esc(m.reasoning));
                    sp("<|eom|>");
                }
                const bool has_body = !render_muse_plain_text(m).empty();
                if (!m.tool_calls.empty()) {
                    if (has_body) {
                        sp("<|start|>assistant to=commentary<|message|>");
                        emit_muse_content(m, false);
                        sp("<|eom|>");
                    }
                    for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                        const auto& tc = m.tool_calls[k];
                        sp("<|start|>assistant to=");
                        dt(muse_esc_header(tc.name));
                        sp("<|message|>");
                        dt(muse_render_atem(tc));
                        sp((k + 1 == m.tool_calls.size()) ? end_token : "<|eom|>");
                    }
                } else if (has_body || m.reasoning.empty()) {
                    sp("<|start|>assistant to=user<|message|>");
                    emit_muse_content(m, false);
                    sp("<|eot|>");
                }
            } else {
                throw std::invalid_argument("muse_glimmer chat template: unsupported role '" + m.role + "'");
            }
        }

        if (add_gen) {
            sp("<|start|>assistant");
            if (!opt.tools_json.empty() && opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                sp(" to=");
                dt(muse_esc_header(opt.tool_choice_name));
                sp("<|message|><atem:function_calls>\n<atem:invoke name=\"");
                dt(muse_esc_attr(opt.tool_choice_name));
                sp("\">\n");
            } else if (!thinking && opt.tools_json.empty() && opt.tool_choice_mode != "required") {
                sp(" to=user<|message|>");
            }
        }
        return;
    }

    if (model_family == "nemochonk" || model_family == "nemochonk_text" ||
        model_family == "mistral5" || model_family == "mistral_large5") {
        // Official Mistral InstructTokenizerV15 format (mistral-common):
        //   <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
        //   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
        //   [INST]...[/INST][THINK]...[/THINK]content[TOOL_CALLS]name[ARGS]{...}</s>
        //   [TOOL_RESULTS]...[/TOOL_RESULTS]...
        sp("<s>");
        bool first_user_seen = false;
        auto emit_tools_and_settings = [&]() {
            if (!opt.tools_json.empty() && opt.tool_choice_mode != "none") {
                sp("[AVAILABLE_TOOLS]");
                std::string tools_arr = "[";
                for (size_t ti = 0; ti < opt.tools_json.size(); ++ti) {
                    if (ti > 0) tools_arr += ", ";
                    tools_arr += opt.tools_json[ti];
                }
                tools_arr += "]";
                dt(tools_arr);
                sp("[/AVAILABLE_TOOLS]");
            }
            if (token_to_id("[MODEL_SETTINGS]") >= 0 && token_to_id("[/MODEL_SETTINGS]") >= 0) {
                std::string eff;
                if (!thinking || opt.effort == ThinkEffort::Off) {
                    bool has_none = std::ranges::find(tekken_effort_values_, "none") != tekken_effort_values_.end();
                    eff = has_none ? "none" : "low";
                } else if (opt.effort == ThinkEffort::Low) {
                    eff = "low";
                } else if (opt.effort == ThinkEffort::XHigh) {
                    eff = "max";
                } else {
                    eff = !tekken_default_effort_.empty() ? tekken_default_effort_ : "high";
                }
                sp("[MODEL_SETTINGS]");
                dt("{\"reasoning_effort\": \"" + eff + "\"}");
                sp("[/MODEL_SETTINGS]");
            }
        };

        for (size_t mi = 0; mi < messages.size(); ++mi) {
            const auto& m = messages[mi];
            if (m.role == "system" || m.role == "developer") {
                sp("[SYSTEM_PROMPT]");
                dt(m.content);
                sp("[/SYSTEM_PROMPT]");
            } else if (m.role == "user") {
                if (!first_user_seen) {
                    first_user_seen = true;
                    emit_tools_and_settings();
                }
                sp("[INST]");
                dt(m.content);
                sp("[/INST]");
            } else if (m.role == "assistant") {
                // B8 only: replay the same no-thinking scaffold used at generation.
                const char* flex = std::getenv("XE_NEMO_B8");
                if (flex && std::string_view(flex)=="1" && m.reasoning.empty() &&
                    (!thinking || opt.effort==ThinkEffort::Off) && token_to_id("[THINK]")>=0 && token_to_id("[/THINK]")>=0) {
                    sp("[THINK]");sp("[/THINK]");
                }
                if (!m.reasoning.empty()) {
                    sp("[THINK]");
                    dt(m.reasoning);
                    sp("[/THINK]");
                }
                if (!m.content.empty()) dt(m.content);
                for (const auto& tc : m.tool_calls) {
                    if (tc.name.empty()) {
                        throw std::invalid_argument("nemochonk chat template: tool call is missing a function name");
                    }
                    sp("[TOOL_CALLS]");
                    dt(tc.name);
                    sp("[ARGS]");
                    std::string args_str = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
                    JsonVal jargs;
                    if (JsonParser::try_parse_strict(args_str, jargs, false, JsonParser::Order::All)) {
                        args_str = json_stringify_py(jargs);
                    }
                    dt(args_str);
                }
                sp("</s>");
            } else if (m.role == "tool") {
                sp("[TOOL_RESULTS]");
                dt(m.content);
                sp("[/TOOL_RESULTS]");
            } else {
                throw std::invalid_argument("nemochonk chat template: unsupported role '" + m.role + "'");
            }
        }
        if (add_gen && !opt.tools_json.empty() && opt.tool_choice_mode != "none") {
            if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                sp("[TOOL_CALLS]");
                dt(opt.tool_choice_name);
                sp("[ARGS]");
                return;
            } else if (opt.tool_choice_mode == "required") {
                sp("[TOOL_CALLS]");
                return;
            }
        }
        if (add_gen && (!thinking || opt.effort == ThinkEffort::Off) &&
            token_to_id("[THINK]") >= 0 && token_to_id("[/THINK]") >= 0) {
            sp("[THINK]");
            sp("[/THINK]");
        }
        return;
    }

    if (model_family == "nemotron_h" || model_family == "nemotron_h_cascade3") {
        // NemotronH chat_template.jinja (SHA-256 checked by nemotron_h_check_chat_template):
        //   - Nano ("nemotron_h"): truncate_history_thinking=True, tool turns as user, opens "<think>\n"
        //   - Cascade-3 ("nemotron_h_cascade3"): truncate_history_thinking=False, tool turns as tool, opens "<think>"
        // Both share the exact XML <tools>/<function>/<parameter> + <tool_call>/<tool_response> contract.
        const bool is_cascade3 = (model_family == "nemotron_h_cascade3");
        const bool truncate_history_thinking = !is_cascade3;
        auto trim = [](const std::string& x) {
            const char* ws = " \t\n\r\f\v";
            const size_t b0 = x.find_first_not_of(ws);
            if (b0 == std::string::npos) return std::string();
            return x.substr(b0, x.find_last_not_of(ws) - b0 + 1);
        };
        auto ordered_keys = [](const JsonVal& obj) {
            std::vector<std::string> keys;
            std::unordered_set<std::string_view> seen;
            for (const auto& k : obj.key_order) {
                if (obj.obj.count(k) && seen.insert(k).second) keys.push_back(k);
            }
            for (const auto& kv : obj.obj) {
                if (seen.insert(kv.first).second) keys.push_back(kv.first);
            }
            return keys;
        };
        auto scalar_to_py_str = [](const JsonVal& v) -> std::string {
            switch (v.type) {
                case JsonVal::String: return v.str;
                case JsonVal::Bool:   return v.b ? "True" : "False";
                case JsonVal::Null:   return "None";
                case JsonVal::Number: return json_number_py(v);
                default:              return json_stringify_py_ordered(v);
            }
        };
        auto val_to_xml_str = [&](const JsonVal& v) -> std::string {
            if (v.type == JsonVal::Object || v.type == JsonVal::Array) return json_stringify_py_ordered(v);
            return scalar_to_py_str(v);
        };
        auto render_extra_keys = [&](const JsonVal& obj, std::initializer_list<const char*> handled) -> std::string {
            if (obj.type != JsonVal::Object) return "";
            std::string out;
            for (const auto& k : ordered_keys(obj)) {
                bool skip = false;
                for (const char* h : handled) {
                    if (k == h) { skip = true; break; }
                }
                if (skip) continue;
                out += "\n<" + k + ">" + val_to_xml_str(obj.obj.at(k)) + "</" + k + ">";
            }
            return out;
        };
        // Assistant text: the reasoning tags are tokenizer added tokens, matched in the text as the template's
        // tokenizer does; everything between them is request data.
        auto emit_assistant = [&](const std::string& x) {
            size_t i = 0;
            while (i < x.size()) {
                const size_t a0 = x.find("<think>", i), a1 = x.find("</think>", i);
                const size_t at = std::min(a0, a1);
                if (at == std::string::npos) { dt(x.substr(i)); break; }
                dt(x.substr(i, at - i));
                sp(at == a1 ? "</think>" : "<think>");
                i = at + (at == a1 ? 8 : 7);
            }
        };
        size_t first = 0;
        std::string system_message;
        if (!messages.empty() && messages[0].role == "system") {
            system_message = messages[0].content;
            first = 1;
        }
        const bool has_tools = !opt.tools_json.empty() && opt.tool_choice_mode != "none";
        sp("<|im_start|>system\n");
        if (!system_message.empty()) dt(system_message);
        if (has_tools) {
            if (!system_message.empty()) dt("\n\n");
            dt("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for (const auto& tj : opt.tools_json) {
                JsonVal jtool;
                if (!JsonParser::try_parse_strict(tj, jtool, false, JsonParser::Order::All) || jtool.type != JsonVal::Object) {
                    throw std::invalid_argument(model_family + " chat template: tool must be a JSON object");
                }
                const JsonVal& tool = (jtool.has("function") && jtool.at("function").type == JsonVal::Object)
                                          ? jtool.at("function")
                                          : jtool;
                if (!tool.has("name") || tool.at("name").type != JsonVal::String || tool.at("name").str.empty()) {
                    throw std::invalid_argument(model_family + " chat template: tool is missing a function name");
                }
                std::string fn_xml = "\n<function>\n<name>" + tool.at("name").str + "</name>";
                if (tool.has("description")) {
                    fn_xml += "\n<description>" + trim(scalar_to_py_str(tool.at("description"))) + "</description>";
                }
                fn_xml += "\n<parameters>";
                if (tool.has("parameters") && tool.at("parameters").type == JsonVal::Object) {
                    const JsonVal& params = tool.at("parameters");
                    if (params.has("properties") && params.at("properties").type == JsonVal::Object) {
                        const JsonVal& props = params.at("properties");
                        for (const auto& pname : ordered_keys(props)) {
                            const JsonVal& pf = props.obj.at(pname);
                            fn_xml += "\n<parameter>\n<name>" + pname + "</name>";
                            if (pf.type == JsonVal::Object) {
                                if (pf.has("type")) {
                                    fn_xml += "\n<type>" + scalar_to_py_str(pf.at("type")) + "</type>";
                                }
                                if (pf.has("description")) {
                                    fn_xml += "\n<description>" + trim(scalar_to_py_str(pf.at("description"))) + "</description>";
                                }
                                if (pf.has("enum")) {
                                    fn_xml += "\n<enum>" + json_stringify_py_ordered(pf.at("enum")) + "</enum>";
                                }
                                fn_xml += render_extra_keys(pf, {"name", "type", "description", "enum"});
                            }
                            fn_xml += "\n</parameter>";
                        }
                    }
                    fn_xml += render_extra_keys(params, {"type", "properties", "required"});
                    if (params.has("required")) {
                        fn_xml += "\n<required>" + json_stringify_py_ordered(params.at("required")) + "</required>";
                    }
                }
                fn_xml += "\n</parameters>";
                fn_xml += render_extra_keys(tool, {"type", "name", "description", "parameters"});
                fn_xml += "\n</function>";
                dt(fn_xml);
            }
            dt("\n</tools>");
            sp("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n"
               "<function=example_function_name>\n"
               "<parameter=example_parameter_1>\n"
               "value_1\n"
               "</parameter>\n"
               "<parameter=example_parameter_2>\n"
               "This is the value for the second parameter\n"
               "that can span\n"
               "multiple lines\n"
               "</parameter>\n"
               "</function>\n"
               "</tool_call>\n\n"
               "<IMPORTANT>\n"
               "Reminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>");
        }
        sp("<|im_end|>\n");
        size_t last_user = std::string::npos;
        for (size_t i = first; i < messages.size(); ++i) if (messages[i].role == "user") last_user = i;
        for (size_t i = first; i < messages.size(); ++i) {
            const ChatMessage& m = messages[i];
            if (m.role == "assistant") {
                std::string content;
                if (!trim(m.reasoning).empty()) {
                    content = is_cascade3
                                  ? ("<think>" + trim(m.reasoning) + "</think>" + trim(m.content))
                                  : ("<think>\n" + m.reasoning + "</think>" + m.content);
                } else {
                    content = m.content;
                    if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                        content = "<think></think>" + content;
                    }
                }
                const bool before_last_user = (last_user != std::string::npos && i < last_user);
                const bool do_truncate = truncate_history_thinking && before_last_user;
                if (!m.tool_calls.empty()) {
                    sp("<|im_start|>assistant\n");
                    const std::string trimmed = trim(content);
                    if (!trimmed.empty()) {
                        if (!do_truncate) {
                            emit_assistant(trimmed);
                            sp("\n");
                        } else {
                            std::string c = content;
                            const size_t close = c.rfind("</think>");
                            if (close != std::string::npos) {
                                c = c.substr(close + 8);
                            } else {
                                const size_t open = c.find("<think>");
                                if (open != std::string::npos) c = c.substr(0, open);
                            }
                            emit_assistant("<think></think>" + trim(c));
                            sp("\n");
                        }
                    } else {
                        sp("<think></think>");
                    }
                    for (const auto& tc : m.tool_calls) {
                        if (tc.name.empty()) {
                            throw std::invalid_argument(model_family + " chat template: tool call is missing a function name");
                        }
                        sp("<tool_call>\n");
                        std::string call_body = "<function=" + tc.name + ">\n";
                        if (!tc.arguments_json.empty()) {
                            JsonVal args;
                            if (!JsonParser::try_parse_strict(tc.arguments_json, args, false, JsonParser::Order::All) ||
                                args.type != JsonVal::Object) {
                                throw std::invalid_argument(model_family + " chat template: tool call arguments must be a JSON object");
                            }
                            for (const auto& key : ordered_keys(args)) {
                                call_body += "<parameter=" + key + ">\n";
                                call_body += val_to_xml_str(args.obj.at(key));
                                call_body += "\n</parameter>\n";
                            }
                        }
                        call_body += "</function>\n";
                        dt(call_body);
                        sp("</tool_call>\n");
                    }
                    sp("<|im_end|>\n");
                } else {
                    if (do_truncate) {
                        const size_t open = content.find("<think>"), close = content.rfind("</think>");
                        if (open != std::string::npos && close != std::string::npos) {
                            content = "<think></think>" + content.substr(close + 8);
                        }
                    }
                    sp("<|im_start|>assistant\n");
                    emit_assistant(trim(content));
                    sp("<|im_end|>\n");
                }
            } else if (m.role == "tool") {
                if (i > first && messages[i - 1].role != "tool") {
                    sp(is_cascade3 ? "<|im_start|>tool\n" : "<|im_start|>user\n");
                }
                sp("<tool_response>\n");
                dt(m.content);
                sp("\n</tool_response>\n");
                if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                    sp("<|im_end|>\n");
                }
            } else {
                sp("<|im_start|>" + m.role + "\n");
                dt(m.content);
                sp("<|im_end|>\n");
            }
        }
        if (add_gen) {
            if (thinking) {
                sp(is_cascade3 ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think>\n");
            } else {
                sp("<|im_start|>assistant\n<think></think>");
                if (has_tools) {
                    if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                        sp("<tool_call>\n");
                        dt("<function=" + opt.tool_choice_name + ">\n");
                    } else if (opt.tool_choice_mode == "required") {
                        sp("<tool_call>\n");
                    }
                }
            }
        }
        return;
    }

    // Generic Llama / Qwen2 / Qwen3 / Nanbeige / Mistral
    if (token_to_id("<|im_start|>") >= 0) {
        bool has_sys = false;
        for (const auto& m : messages) if (m.role == "system" || m.role == "developer") has_sys = true;
        if (!has_sys) {
            if (token_to_id("直聘") >= 0 || !opt.tools_json.empty()) {
                sp("<|im_start|>system\n");
                bool has_prefix = false;
                if (token_to_id("直聘") >= 0) {
                    dt("你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。");
                    has_prefix = true;
                }
                emit_chatml_tools_block(has_prefix);
                sp("<|im_end|>\n");
            }
        }
        bool tools_injected = !has_sys;
        for (const auto& m : messages) {
            if (m.role == "tool") {
                emit_chatml_tool_turn(m);
                continue;
            }
            std::string role = (m.role == "developer") ? "system" : m.role;
            sp("<|im_start|>" + role + "\n");
            dt(m.content);
            if (role == "system" && !tools_injected && !opt.tools_json.empty()) {
                emit_chatml_tools_block(!m.content.empty());
                tools_injected = true;
            }
            if (m.role == "assistant" && !m.tool_calls.empty()) emit_chatml_assistant_calls(m);
            sp("<|im_end|>\n");
        }
        if (add_gen) {
            sp("<|im_start|>assistant\n");
            const bool opens_think = (token_to_id("<think>") >= 0) && thinking;
            if (token_to_id("<think>") >= 0) {
                if (thinking) sp("<think>\n");
                else if (model_family == "qwen3") sp("<think>\n\n</think>\n\n");
            }
            if (!opens_think && !opt.tools_json.empty()) {
                const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
                if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                    dt("{\"name\": " + json_escape(opt.tool_choice_name) + ", \"arguments\": ");
                } else if (opt.tool_choice_mode == "required") {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                }
            }
        }
        return;
    }

    if (token_to_id("<|start_header_id|>") >= 0) {
        sp("<|begin_of_text|>");
        for (const auto& m : messages) {
            sp("<|start_header_id|>" + m.role + "<|end_header_id|>\n\n");
            dt(m.content);
            sp("<|eot_id|>");
        }
        if (add_gen) sp("<|start_header_id|>assistant<|end_header_id|>\n\n");
        return;
    }

    // Plain fallback: no control tokens in the template, so role and content share one data span
    // (identical tokenization to the old flat render, control tokens still disabled).
    for (const auto& m : messages) {
        dt(m.role + ": " + m.content);
        sp("\n");
    }
    if (add_gen) sp("assistant: ");
}

PromptReasoning Tokenizer::prompt_reasoning(const std::string& model_family, const std::vector<int32_t>& ids,
                                            const std::string& tool_choice_prefill) const {
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") {
        const int32_t start_id = token_to_id("<|start|>");
        const int32_t eom_id = token_to_id("<|eom|>");
        const int32_t eot_id = token_to_id("<|eot|>");
        if (start_id < 0) return PromptReasoning::None;
        ptrdiff_t last_start = -1;
        for (size_t i = ids.size(); i-- > 0;) {
            if (ids[i] == start_id) { last_start = (ptrdiff_t)i; break; }
        }
        if (last_start < 0) return PromptReasoning::None;
        for (size_t i = (size_t)last_start + 1; i < ids.size(); ++i) {
            if (ids[i] == eom_id || ids[i] == eot_id) return PromptReasoning::None;
        }
        const std::string tail = decode(std::vector<int32_t>(ids.begin() + last_start, ids.end()), /*skip_special=*/false);
        if (tail == "<|start|>assistant") return PromptReasoning::None;
        if (tail.starts_with("<|start|>assistant to=self<|message|>")) return PromptReasoning::Open;
        if (tail.starts_with("<|start|>assistant to=") && tail.find("<|message|>") != std::string::npos) {
            return PromptReasoning::Closed;
        }
        return PromptReasoning::None;
    }
    const xe2::ReasoningBlock b = reasoning_block(model_family);
    if (b.open_id < 0 || b.close_id < 0) return PromptReasoning::None;
    const auto last = [&](int id) {
        for (size_t i = ids.size(); i-- > 0;)
            if (ids[i] == id) return (ptrdiff_t)i;
        return (ptrdiff_t)-1;
    };
    const ptrdiff_t open = last(b.open_id), close = last(b.close_id);
    if (open < 0) return PromptReasoning::None;
    // Text after the open token, up to `to`. Gemma-4's open tag goes on with a "thought\n" header in plain tokens.
    const auto after_open = [&](ptrdiff_t to) {
        return decode(std::vector<int32_t>(ids.begin() + open + 1, ids.begin() + to), /*skip_special=*/false);
    };
    std::string header;
    if (b.open_tail > 0) {
        const ReasoningSplitter tags(model_family, PromptReasoning::None);
        header = tags.start_tag().substr(decode_token_raw(b.open_id, false).size());
    }
    if (open > close) {
        // Every header token holds at least one byte, so header.size() tokens cover the header.
        const ptrdiff_t to = std::min((ptrdiff_t)ids.size(), open + 1 + (ptrdiff_t)header.size());
        return after_open(to).compare(0, header.size(), header) == 0 ? PromptReasoning::Open : PromptReasoning::Unknown;
    }
    // The last block is closed. It is the prompt's own empty block (thinking off) only when nothing but the header and
    // whitespace sits inside it and nothing but whitespace and the template's tool-choice prefill follows it. Anything
    // else after it (an answer, a tool call, another turn) makes it an earlier turn's block.
    static constexpr const char* kWs = " \t\r\n";
    const std::string inside = after_open(close);
    if (inside.compare(0, header.size(), header) != 0 || inside.find_first_not_of(kWs, header.size()) != std::string::npos)
        return PromptReasoning::None;
    const std::string after = decode(std::vector<int32_t>(ids.begin() + close + 1, ids.end()), /*skip_special=*/false);
    const size_t start = std::min(after.size(), after.find_first_not_of(kWs));
    return after.compare(start, std::string::npos, tool_choice_prefill) == 0 ? PromptReasoning::Closed
                                                                            : PromptReasoning::None;
}

xe2::ReasoningBlock Tokenizer::reasoning_block(const std::string& model_family) const {
    const ReasoningSplitter tags(model_family, PromptReasoning::None);
    xe2::ReasoningBlock b;
    b.close_id = token_to_id(tags.end_tag());
    if (model_family == "gemma4") {
        // "<|channel>thought\n": the control token, then the channel name the model writes after it. The model
        // may open a new thought block after one closed (ReasoningSplitter::push_gemma4).
        static const std::string kOpen = "<|channel>";
        b.open_id = token_to_id(kOpen);
        b.open_tail = (int)encode(tags.start_tag().substr(kOpen.size()), /*add_bos=*/false, /*allow_special=*/false).size();
        b.reopens = true;
    } else if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") {
        // "<|start|>assistant to=self<|message|>...<|eom|>": multiple to=self blocks can appear in a turn.
        static const std::string kOpen = "<|start|>";
        b.open_id = token_to_id(kOpen);
        b.open_tail = (int)encode(tags.start_tag().substr(kOpen.size()), /*add_bos=*/false, /*allow_special=*/true).size();
        b.reopens = true;
    } else {
        b.open_id = token_to_id(tags.start_tag());
    }
    return b;
}

std::string Tokenizer::chat_tool_choice_prefill(const std::string& model_family, const ChatTemplateOptions& opt) const {
    if (!opt.add_generation_prompt || opt.tools_json.empty()) return "";
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") {
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            return "<atem:function_calls>\n<atem:invoke name=\"" + muse_esc_attr(opt.tool_choice_name) + "\">\n";
        }
        return "";
    }
    if (model_family == "nemochonk" || model_family == "nemochonk_text" ||
        model_family == "mistral5" || model_family == "mistral_large5") {
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty())
            return "[TOOL_CALLS]" + opt.tool_choice_name + "[ARGS]";
        if (opt.tool_choice_mode == "required") return "[TOOL_CALLS]";
        return "";
    }
    if (model_family == "glm5_next" || model_family == "glm5_next_text") {
        // GLM's official template always opens <think>; for a forced tool choice xe-serve closes that empty block in
        // the scaffold and this prefill is the already-open call. Required leaves the function name to the model.
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty())
            return "<tool_call>" + opt.tool_choice_name;
        if (opt.tool_choice_mode == "required") return "<tool_call>";
        return "";
    }
    // With thinking on the template opens a reasoning block (render_chat_spans), which the model closes before any call.
    if (opt.enable_thinking && opt.effort != ThinkEffort::Off && (model_family == "gemma4" || token_to_id("<think>") >= 0))
        return "";
    if (model_family == "deepseek_v41" || model_family == "deepseek_v41_text") {
        // render_deepseek_v41 writes "\n\n" before this, as the template does before an assistant turn's calls block.
        const std::string open = "<" + kDsml + " calls>\n<" + kDsml + " invoke name=\"";
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) return open + opt.tool_choice_name + "\">\n";
        if (opt.tool_choice_mode == "required") return open;
        return "";
    }
    if (model_family == "gemma4" && (opt.tool_choice_mode == "required" || opt.tool_choice_mode == "function")) {
        if (opt.enable_thinking && opt.effort != ThinkEffort::Off) return "";
        const bool legacy = token_to_id("<|tool_call>") < 0 && token_to_id("<|call>") >= 0;
        std::string prefix = legacy ? "<|call>call:" : "<|tool_call>call:";
        if (opt.tool_choice_mode == "function") prefix += opt.tool_choice_name + "{";
        return prefix;
    }
    if (model_family == "qwen4_moe" || model_family == "qwen4_moe_text" || model_family == "qwen4_exp" || model_family == "qwen4_exp_text" || model_family == "qwen4" ||
        model_family == "nemotron_h" || model_family == "nemotron_h_cascade3" ||
        (is_o11y_flash_ && (model_family == "qwen3_5" || model_family == "qwen3_5_text" || model_family == "qwen3_next"))) {
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            return "<tool_call>\n<function=" + opt.tool_choice_name + ">\n";
        }
        if (opt.tool_choice_mode == "required") {
            return "<tool_call>\n";
        }
        return "";
    }
    if (model_family == "qwen3_5" || model_family == "qwen3_5_text" || model_family == "qwen3_next" ||
        token_to_id("<|im_start|>") >= 0) {
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            return "<tool_call>\n{\"name\": " + json_escape(opt.tool_choice_name) + ", \"arguments\": ";
        }
        if (opt.tool_choice_mode == "required") {
            return "<tool_call>\n";
        }
    }
    return "";
}

std::vector<size_t> Tokenizer::chat_image_message_order(const std::string& model_family,
                                                        const std::vector<ChatMessage>& messages,
                                                        const ChatTemplateOptions& opt) const {
    std::vector<ChatSpan> spans;
    std::vector<const ChatMessage*> image_msgs;
    render_chat_spans(model_family, messages, opt, spans, image_msgs);
    std::vector<size_t> order;
    for (const ChatMessage* m : image_msgs) {
        if (std::ranges::any_of(m->parts, [](const ChatContentPart& p) { return p.kind == ChatContentPart::Kind::Image; })) {
            order.push_back((size_t)(m - messages.data()));
        }
    }
    return order;
}

std::string Tokenizer::apply_chat_template(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking) const {
    ChatTemplateOptions opt;
    opt.add_generation_prompt = add_generation_prompt;
    opt.enable_thinking = enable_thinking;
    opt.effort = enable_thinking ? ThinkEffort::High : ThinkEffort::Off;
    return apply_chat_template(model_family, messages, opt);
}

std::string Tokenizer::apply_chat_template(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& opt) const {
    std::vector<ChatSpan> spans;
    build_chat_spans(model_family, messages, opt, spans);
    std::string out;
    for (const auto& s : spans) {
        if (s.direct_count > 1) {
            for (int k = 0; k < s.direct_count; ++k) out += s.text;
        } else {
            out += s.text;
        }
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode_chat(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking) const {
    ChatTemplateOptions opt;
    opt.add_generation_prompt = add_generation_prompt;
    opt.enable_thinking = enable_thinking;
    opt.effort = enable_thinking ? ThinkEffort::High : ThinkEffort::Off;
    return encode_chat(model_family, messages, opt);
}

std::vector<int32_t> Tokenizer::encode_chat(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& opt, ChatReuse* reuse) const {
    return encode_chat_with_prefix(model_family, messages, opt, 0, nullptr, reuse);
}

std::vector<int32_t> Tokenizer::encode_chat_with_prefix(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& opt,
    size_t prefix_msg_count,
    int* out_prefix_tokens, ChatReuse* reuse) const {
    if (out_prefix_tokens) *out_prefix_tokens = 0;
    if (reuse) reuse->reused_tokens = 0;
    // Span-wise anti-injection encoding for every family: template scaffolding may use control
    // tokens, request text (content and reasoning) is always encoded as plain text.
    std::vector<ChatSpan> spans;
    build_chat_spans(model_family, messages, opt, spans);

    bool prefix_matches_spans = false;
    std::vector<ChatSpan> head_spans;
    if (out_prefix_tokens && prefix_msg_count > 0 && prefix_msg_count < messages.size()) {
        ChatTemplateOptions head_opt = opt;
        head_opt.add_generation_prompt = false;
        build_chat_spans(model_family,
                         std::vector<ChatMessage>(messages.begin(), messages.begin() + (ptrdiff_t)prefix_msg_count),
                         head_opt, head_spans);
        if (!head_spans.empty() && head_spans.size() <= spans.size()) {
            prefix_matches_spans = true;
            for (size_t i = 0; i < head_spans.size(); ++i) {
                if (head_spans[i].scaffold != spans[i].scaffold ||
                    head_spans[i].direct_token != spans[i].direct_token ||
                    head_spans[i].direct_count != spans[i].direct_count ||
                    head_spans[i].text != spans[i].text) {
                    prefix_matches_spans = false;
                    break;
                }
            }
        }
    }

    size_t approx_bytes = 0;
    for (const auto& s : spans) approx_bytes += s.text.size() + (size_t)std::max(0, s.direct_count) * 4;
    std::vector<int32_t> out;
    out.reserve(approx_bytes / 3 + 16);
    BpeWorkspace ws;
    if (model_family == "deepseek_v41" || model_family == "deepseek_v41_text" ||
        model_family == "muse_glimmer" || model_family == "muse_glimmer_text" ||
        model_family == "nemotron_h" || model_family == "nemotron_h_cascade3") {
        // The template is tokenized as one string: text on both sides of a span edge (a parameter value and the
        // "</" after it) can form one pre-token, so spans are joined; control tokens still come only from scaffold.
        encode_spans_joined(spans, ws, out);
        if (out_prefix_tokens && !head_spans.empty()) {
            std::vector<int32_t> head;
            encode_spans_joined(head_spans, ws, head);
            if (!head.empty() && head.size() < out.size() &&
                std::memcmp(head.data(), out.data(), head.size() * sizeof(int32_t)) == 0) {
                *out_prefix_tokens = (int)head.size();
            }
        }
        return out;
    }
    int matched_prefix_len = 0;
    std::vector<size_t> ends;
    const auto* previous = reuse ? reuse->previous : nullptr;
    auto* capture = reuse ? reuse->capture : nullptr;
    size_t i = 0;
    if (capture) ends.reserve(spans.size());
    if (previous && previous->owner_ == this) {
        // Each span is encoded independently. Never cross a changed boundary
        // or compare just the text: scaffold and plain input have different rules.
        while (i < spans.size() && i < previous->spans_.size() && spans[i] == previous->spans_[i]) ++i;
        if (i) {
            out.insert(out.end(), previous->ids_.begin(), previous->ids_.begin() + previous->ends_[i - 1]);
            if (prefix_matches_spans && head_spans.size() <= i)
                matched_prefix_len = (int)previous->ends_[head_spans.size() - 1];
            if (capture) ends.insert(ends.end(), previous->ends_.begin(), previous->ends_.begin() + i);
        }
    }
    if (reuse) reuse->reused_tokens = out.size();
    for (; i < spans.size(); ++i) {
        const auto& s = spans[i];
        if (s.direct_count > 0 && s.direct_token >= 0) {
            out.insert(out.end(), (size_t)s.direct_count, s.direct_token);
        } else {
            encode_into(s.text, /*add_bos=*/false, /*allow_special=*/s.scaffold, ws, out);
        }
        if (capture) ends.push_back(out.size());
        if (prefix_matches_spans && i + 1 == head_spans.size()) {
            matched_prefix_len = (int)out.size();
        }
    }

    if (out_prefix_tokens && prefix_msg_count > 0 && prefix_msg_count < messages.size()) {
        if (prefix_matches_spans) {
            if (matched_prefix_len > 0 && (size_t)matched_prefix_len < out.size()) {
                *out_prefix_tokens = matched_prefix_len;
            }
        } else if (!head_spans.empty()) {
            std::vector<int32_t> head;
            for (const auto& s : head_spans) {
                if (s.direct_count > 0 && s.direct_token >= 0) {
                    head.insert(head.end(), (size_t)s.direct_count, s.direct_token);
                } else {
                    encode_into(s.text, /*add_bos=*/false, /*allow_special=*/s.scaffold, ws, head);
                }
            }
            if (!head.empty() && head.size() < out.size() &&
                std::memcmp(head.data(), out.data(), head.size() * sizeof(int32_t)) == 0) {
                *out_prefix_tokens = (int)head.size();
            }
        }
    }
    if (capture && out.size() <= reuse->capture_limit / sizeof(int32_t)) {
        capture->ids_ = out;
        capture->spans_ = std::move(spans);
        capture->ends_ = std::move(ends);
        capture->owner_ = this;
    }
    return out;
}

Tokenizer::ReasoningSplitter::ReasoningSplitter(const std::string& model_family, PromptReasoning prompt)
    : family_(model_family), in_thinking_(prompt == PromptReasoning::Open), hold_block_(prompt == PromptReasoning::Closed) {
    if (family_ == "gemma4") {
        start_tag_ = "<|channel>thought\n";
        end_tag_ = "<channel|>";
    } else if (family_ == "inkling2_loop" || family_ == "inkling2") {
        start_tag_ = "<|content_thinking|>";
        end_tag_ = "<|content_text|>";
    } else if (family_ == "nemochonk" || family_ == "nemochonk_text" ||
               family_ == "mistral5" || family_ == "mistral_large5") {
        start_tag_ = "[THINK]";
        end_tag_ = "[/THINK]";
    } else if (family_ == "muse_glimmer" || family_ == "muse_glimmer_text") {
        start_tag_ = "<|start|>assistant to=self<|message|>";
        end_tag_ = "<|eom|>";
        if (prompt == PromptReasoning::Open) {
            muse_state_ = MuseState::BodySelf;
            in_thinking_ = true;
        } else if (prompt == PromptReasoning::Closed) {
            muse_state_ = MuseState::BodyContent;
            in_thinking_ = false;
        } else {
            muse_state_ = MuseState::Header;
            in_thinking_ = false;
        }
    } else {
        start_tag_ = "<think>";
        end_tag_ = "</think>";
    }
}

namespace {

// Longest suffix of `text` that is also a prefix of `tag`. Partial control tags must stay buffered
// until the next decoded piece so neither half can leak into user-visible content.
size_t partial_tag_suffix(const std::string& text, const std::string& tag) {
    for (size_t k = std::min(text.size(), tag.size() - 1); k > 0; --k) {
        if (text.compare(text.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

} // namespace

// Gemma-4 thought channels are structural control tokens, not literal text. Unlike the Qwen/DeepSeek
// <think> contract, a later <|channel>thought block is a new reasoning block even after one has closed,
// and orphaned <channel|> markers (including empty repeated blocks) must never reach content.
ReasoningDelta Tokenizer::ReasoningSplitter::push_gemma4(int32_t id, const std::string& piece) {
    ReasoningDelta d;
    if (piece.empty()) return d;

    if (in_thinking_ && tool_call_id_ >= 0 && id == tool_call_id_) {
        std::string reasoning = std::move(hold_);
        hold_.clear();
        if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos)
            d.reasoning = std::move(reasoning);
        d.content = piece;
        in_thinking_ = false;
        ended_by_tool_call_ = true;
        trim_nl_after_end_ = false;
        return d;
    }

    hold_ += piece;
    if (trim_nl_after_end_) {
        const size_t nz = hold_.find_first_not_of("\r\n");
        if (nz == std::string::npos) {
            hold_.clear();
            return d;
        }
        hold_.erase(0, nz);
        trim_nl_after_end_ = false;
    }

    for (;;) {
        if (!in_thinking_) {
            const size_t start = hold_.find(start_tag_);
            const size_t end = hold_.find(end_tag_);
            const size_t tag = std::min(start, end);
            const bool is_start = (start == tag);
            if (tag == std::string::npos) {
                const size_t keep = std::max(partial_tag_suffix(hold_, start_tag_), partial_tag_suffix(hold_, end_tag_));
                if (hold_.size() > keep) {
                    d.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            }
            if (tag > 0) {
                d.content += hold_.substr(0, tag);
                hold_.erase(0, tag);
            }
            if (is_start) {
                hold_.erase(0, start_tag_.size());
                in_thinking_ = true;
                continue;
            }
            // An unmatched close marker is structural noise (commonly an empty repeated block), not text.
            hold_.erase(0, end_tag_.size());
            continue;
        }

        const size_t end = hold_.find(end_tag_);
        if (end == std::string::npos) {
            if (!hold_block_) {
                const size_t keep = partial_tag_suffix(hold_, end_tag_);
                if (hold_.size() > keep) {
                    d.reasoning += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
            }
            break;
        }
        const std::string reasoning = hold_.substr(0, end);
        if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos)
            d.reasoning += reasoning;
        hold_.erase(0, end + end_tag_.size());
        in_thinking_ = false;
        const size_t nz = hold_.find_first_not_of("\r\n");
        if (nz == std::string::npos) {
            hold_.clear();
            trim_nl_after_end_ = true;
        } else {
            hold_.erase(0, nz);
        }
    }
    return d;
}

// Muse Glimmer sub-message router: parses assistant turns structured as
//   [optional <|start|>assistant] to=<recipient><|message|><body><|eom|>/<|eot|>
// Routing:
//   - to=self        -> d.reasoning
//   - to=commentary  -> d.content
//   - to=user        -> d.content
//   - to=<tool_name> -> d.content (carries <atem:function_calls> for downstream ATEM parser)
ReasoningDelta Tokenizer::ReasoningSplitter::push_muse_glimmer(int32_t /*id*/, const std::string& piece) {
    static const std::string kMsg = "<|message|>";
    static const std::string kEom = "<|eom|>";
    static const std::string kEot = "<|eot|>";
    static const std::string kStart = "<|start|>";

    ReasoningDelta d;
    if (piece.empty()) return d;
    hold_ += piece;

    for (;;) {
        if (muse_state_ == MuseState::Header) {
            // Strip leading whitespace / repeated end markers between sub-messages.
            size_t skip = 0;
            while (skip < hold_.size()) {
                if (hold_[skip] == ' ' || hold_[skip] == '\t' || hold_[skip] == '\r' || hold_[skip] == '\n') {
                    ++skip;
                } else if (hold_.compare(skip, kEom.size(), kEom) == 0) {
                    skip += kEom.size();
                } else if (hold_.compare(skip, kEot.size(), kEot) == 0) {
                    skip += kEot.size();
                } else {
                    break;
                }
            }
            if (skip > 0) hold_.erase(0, skip);
            if (hold_.empty()) break;

            const size_t msg_pos = hold_.find(kMsg);
            if (msg_pos == std::string::npos) {
                // Keep waiting while hold_ looks like a plausible header prefix (<= 256 bytes).
                if (hold_.size() <= 256) break;
                // Fallback for non-protocol plain text: emit as content.
                d.content += hold_;
                hold_.clear();
                muse_state_ = MuseState::BodyContent;
                in_thinking_ = false;
                break;
            }
            std::string hdr = hold_.substr(0, msg_pos);
            hold_.erase(0, msg_pos + kMsg.size());

            // Parse recipient after "to=" in header (e.g. "to=self", "<|start|>assistant to=user").
            std::string recipient = "user";
            const size_t to_pos = hdr.rfind("to=");
            if (to_pos != std::string::npos) {
                recipient = py_strip(hdr.substr(to_pos + 3));
            }
            if (recipient == "self") {
                muse_state_ = MuseState::BodySelf;
                in_thinking_ = true;
            } else {
                muse_state_ = MuseState::BodyContent;
                in_thinking_ = false;
            }
            continue;
        }

        // BodySelf or BodyContent: scan for earliest structural delimiter (<|eom|>, <|eot|>, <|start|>).
        const size_t p_eom = hold_.find(kEom);
        const size_t p_eot = hold_.find(kEot);
        const size_t p_start = hold_.find(kStart);
        const size_t cut = std::min({p_eom, p_eot, p_start});
        if (cut == std::string::npos) {
            const size_t keep = std::max({partial_tag_suffix(hold_, kEom),
                                          partial_tag_suffix(hold_, kEot),
                                          partial_tag_suffix(hold_, kStart)});
            if (hold_.size() > keep) {
                const size_t emit_n = hold_.size() - keep;
                if (muse_state_ == MuseState::BodySelf) d.reasoning.append(hold_, 0, emit_n);
                else d.content.append(hold_, 0, emit_n);
                hold_.erase(0, emit_n);
            }
            break;
        }
        if (cut > 0) {
            if (muse_state_ == MuseState::BodySelf) d.reasoning.append(hold_, 0, cut);
            else d.content.append(hold_, 0, cut);
        }
        if (cut == p_eom) {
            hold_.erase(0, cut + kEom.size());
        } else if (cut == p_eot) {
            hold_.erase(0, cut + kEot.size());
        } else {
            // Keep <|start|> in hold_ for Header parsing.
            hold_.erase(0, cut);
        }
        muse_state_ = MuseState::Header;
        in_thinking_ = false;
    }
    return d;
}

ReasoningDelta Tokenizer::ReasoningSplitter::push(int32_t id, const std::string& piece) {
    if (family_ == "gemma4") return push_gemma4(id, piece);
    if (family_ == "muse_glimmer" || family_ == "muse_glimmer_text") return push_muse_glimmer(id, piece);
    ReasoningDelta d;
    if (piece.empty()) return d;
    if (seen_end_) {
        // The block already ended at a tool call; a close tag the model still emits is not content.
        if (ended_by_tool_call_ && piece == end_tag_) return d;
        if (trim_nl_after_end_) {
            size_t nz = 0;
            while (nz < piece.size() && (piece[nz] == '\n' || piece[nz] == '\r')) ++nz;
            if (nz < piece.size()) {
                trim_nl_after_end_ = false;
                d.content = piece.substr(nz);
            }
        } else {
            d.content = piece;
        }
        return d;
    }
    if (in_thinking_ && tool_call_id_ >= 0 && id == tool_call_id_) {
        // A tool call that starts inside the reasoning block ends it (#48). The token itself is content,
        // so the tool-call parser downstream receives the call instead of it staying in reasoning_content.
        std::string reasoning = std::move(hold_);
        hold_.clear();
        // A held block that was blank ("<think>\n\n") carries no reasoning.
        if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos)
            d.reasoning = std::move(reasoning);
        d.content = piece;
        in_thinking_ = false;
        seen_end_ = true;
        ended_by_tool_call_ = true;
        return d;
    }
    const bool was_thinking = in_thinking_;
    const size_t prev_size = hold_.size();
    hold_ += piece;

    if (!in_thinking_) {
        size_t pos = hold_.find(start_tag_);
        if (pos != std::string::npos) {
            d.content += hold_.substr(0, pos);
            hold_.erase(0, pos + start_tag_.size());
            in_thinking_ = true;
        } else {
            // Check if hold_ ends with a prefix of start_tag_
            size_t keep = 0;
            for (size_t k = std::min(hold_.size(), start_tag_.size() - 1); k > 0; --k) {
                if (hold_.compare(hold_.size() - k, k, start_tag_, 0, k) == 0) { keep = k; break; }
            }
            if (hold_.size() > keep) {
                d.content += hold_.substr(0, hold_.size() - keep);
                hold_.erase(0, hold_.size() - keep);
            }
            return d;
        }
    }

    if (in_thinking_) {
        // Only the new piece, plus a partial tag just before it, can complete the end tag.
        const size_t from = (was_thinking && prev_size >= end_tag_.size()) ? prev_size - end_tag_.size() + 1 : 0;
        size_t pos = hold_.find(end_tag_, from);
        if (pos != std::string::npos) {
            std::string reasoning = hold_.substr(0, pos);
            // A held block that closed empty ("<think>\n\n</think>") carries no reasoning.
            if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos) d.reasoning += reasoning;
            std::string after = hold_.substr(pos + end_tag_.size());
            size_t nz = 0;
            while (nz < after.size() && (after[nz] == '\n' || after[nz] == '\r')) ++nz;
            std::string rem = after.substr(nz);
            d.content += rem;
            hold_.clear();
            in_thinking_ = false;
            seen_end_ = true;
            trim_nl_after_end_ = rem.empty();
        } else if (!hold_block_) {
            size_t keep = 0;
            for (size_t k = std::min(hold_.size(), end_tag_.size() - 1); k > 0; --k) {
                if (hold_.compare(hold_.size() - k, k, end_tag_, 0, k) == 0) { keep = k; break; }
            }
            if (hold_.size() > keep) {
                d.reasoning += hold_.substr(0, hold_.size() - keep);
                hold_.erase(0, hold_.size() - keep);
            }
        }
    }
    return d;
}

ReasoningDelta Tokenizer::ReasoningSplitter::finish() {
    ReasoningDelta d;
    if (!hold_.empty()) {
        if (family_ == "muse_glimmer" || family_ == "muse_glimmer_text") {
            if (muse_state_ == MuseState::BodySelf) {
                d.reasoning = std::move(hold_);
            } else if (muse_state_ == MuseState::BodyContent) {
                d.content = std::move(hold_);
            } else {
                const std::string trimmed = py_strip(hold_);
                const bool looks_header = trimmed.empty() ||
                                          trimmed.starts_with("<|start|>") ||
                                          trimmed.starts_with("<|eom|>") ||
                                          trimmed.starts_with("<|eot|>") ||
                                          trimmed.starts_with("to=") ||
                                          trimmed == "assistant";
                if (!looks_header) d.content = std::move(hold_);
            }
            hold_.clear();
            return d;
        }
        if (in_thinking_ && !hold_block_) {
            d.reasoning = std::move(hold_);
        } else if (in_thinking_) {
            // The model opened a block after the prompt closed reasoning and never closed it: with
            // reasoning off, this text is the answer.
            const size_t nz = hold_.find_first_not_of("\r\n");
            if (nz != std::string::npos) d.content = hold_.substr(nz);
        } else {
            d.content = std::move(hold_);
        }
        hold_.clear();
    }
    return d;
}

namespace xe2 {
namespace {

std::string atem_unescape_attr(std::string s) {
    // Inverse of muse_esc_attr (decode &gt;, &lt;, &#39;, &quot;, &amp;).
    auto repl = [](std::string& str, std::string_view from, std::string_view to) {
        std::string out;
        out.reserve(str.size());
        size_t pos = 0;
        for (size_t hit; (hit = str.find(from, pos)) != std::string::npos; pos = hit + from.size()) {
            out.append(str, pos, hit - pos);
            out.append(to);
        }
        out.append(str, pos, std::string::npos);
        str.swap(out);
    };
    repl(s, "&gt;", ">");
    repl(s, "&lt;", "<");
    repl(s, "&#39;", "'");
    repl(s, "&quot;", "\"");
    repl(s, "&amp;", "&");
    return s;
}

std::string atem_ascii_trim(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

bool atem_is_all_ws(std::string_view sv) {
    for (char c : sv) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

bool atem_extract_name_attr(std::string_view tag, std::string& out_name) {
    const size_t pos = tag.find("name=\"");
    if (pos == std::string_view::npos) return false;
    const size_t vstart = pos + 6;
    const size_t vend = tag.find('"', vstart);
    if (vend == std::string_view::npos) return false;
    out_name = atem_unescape_attr(std::string(tag.substr(vstart, vend - vstart)));
    return !out_name.empty();
}

JsonVal atem_coerce_value(const std::string& raw, const std::string& declared_type) {
    JsonVal str_val;
    str_val.type = JsonVal::String;
    str_val.str = raw;

    // Template contract: "Note that spaces for string values are not stripped."
    if (declared_type == "string") return str_val;

    const std::string trimmed = atem_ascii_trim(raw);
    if (trimmed.empty()) return str_val;

    if (!declared_type.empty()) {
        if (declared_type == "boolean") {
            if (trimmed == "true" || trimmed == "True" || trimmed == "TRUE") {
                JsonVal v; v.type = JsonVal::Bool; v.b = true; return v;
            }
            if (trimmed == "false" || trimmed == "False" || trimmed == "FALSE") {
                JsonVal v; v.type = JsonVal::Bool; v.b = false; return v;
            }
            return str_val;
        }
        if (declared_type == "null" && (trimmed == "null" || trimmed == "None")) {
            return JsonVal{};
        }
        JsonVal parsed;
        if (JsonParser::try_parse_strict(trimmed, parsed, false, JsonParser::Order::All)) {
            if ((declared_type == "integer" || declared_type == "number") && parsed.type == JsonVal::Number) return parsed;
            if (declared_type == "array" && parsed.type == JsonVal::Array) return parsed;
            if (declared_type == "object" && parsed.type == JsonVal::Object) return parsed;
            if (declared_type == "null" && parsed.type == JsonVal::Null) return parsed;
        }
        return str_val;
    }

    // Untyped parameter: exact JSON scalars (without stripping spaces around strings) & JSON objects/arrays.
    if (raw == "true") { JsonVal v; v.type = JsonVal::Bool; v.b = true; return v; }
    if (raw == "false") { JsonVal v; v.type = JsonVal::Bool; v.b = false; return v; }
    if (raw == "null") return JsonVal{};
    const char c0 = trimmed[0];
    if (c0 == '{' || c0 == '[') {
        JsonVal parsed;
        if (JsonParser::try_parse_strict(trimmed, parsed, false, JsonParser::Order::All) &&
            (parsed.type == JsonVal::Object || parsed.type == JsonVal::Array)) {
            return parsed;
        }
    }
    if (!raw.empty() && raw == trimmed && (c0 == '-' || (c0 >= '0' && c0 <= '9'))) {
        JsonVal parsed;
        if (JsonParser::try_parse_strict(raw, parsed, false, JsonParser::Order::All) &&
            parsed.type == JsonVal::Number) {
            return parsed;
        }
    }
    return str_val;
}

} // namespace

bool parse_muse_atem_block(std::string_view block_inner,
                           const MuseAtemSchemaMap* schemas,
                           std::vector<MuseAtemToolCall>& out_calls) {
    static constexpr std::string_view kInvOpen = "<atem:invoke";
    static constexpr std::string_view kInvClose = "</atem:invoke>";
    static constexpr std::string_view kParamOpen = "<atem:parameter";
    static constexpr std::string_view kParamClose = "</atem:parameter>";

    std::vector<MuseAtemToolCall> parsed;
    size_t cur = 0;
    while (true) {
        const size_t inv_pos = block_inner.find(kInvOpen, cur);
        if (inv_pos == std::string_view::npos) break;
        const size_t inv_gt = block_inner.find('>', inv_pos + kInvOpen.size());
        if (inv_gt == std::string_view::npos) return false;
        std::string fn_name;
        if (!atem_extract_name_attr(block_inner.substr(inv_pos, inv_gt - inv_pos + 1), fn_name)) {
            return false;
        }
        const size_t inv_end = block_inner.find(kInvClose, inv_gt + 1);
        if (inv_end == std::string_view::npos) return false;
        const std::string_view inv_body = block_inner.substr(inv_gt + 1, inv_end - (inv_gt + 1));

        const std::unordered_map<std::string, std::string>* param_types = nullptr;
        if (schemas) {
            auto sit = schemas->find(fn_name);
            if (sit == schemas->end()) {
                // Muse Glimmer occasionally emits Harmony/ATEM namespace-qualified names
                // like "functions.read", "tools.edit", "default.bash", or duplicated
                // "read.read" / "bash.bash" even when tools are declared unqualified.
                // Normalize ONLY when the exact name is undeclared and the stripped leaf
                // matches an explicitly declared tool in `schemas`.
                const size_t dot = fn_name.find('.');
                if (dot != std::string::npos && dot > 0 && dot + 1 < fn_name.size() &&
                    fn_name.find('.', dot + 1) == std::string::npos) {
                    const std::string_view ns(fn_name.data(), dot);
                    const std::string leaf = fn_name.substr(dot + 1);
                    const bool known_ns = (ns == "functions" || ns == "tools" || ns == "default" || ns == leaf);
                    if (known_ns) {
                        auto lit = schemas->find(leaf);
                        if (lit != schemas->end()) {
                            fn_name = leaf;
                            sit = lit;
                        }
                    }
                }
            }
            if (sit != schemas->end()) param_types = &sit->second;
        }

        JsonVal args;
        args.type = JsonVal::Object;
        size_t pcur = 0;
        while (true) {
            const size_t p_pos = inv_body.find(kParamOpen, pcur);
            if (p_pos == std::string_view::npos) break;
            const size_t p_gt = inv_body.find('>', p_pos + kParamOpen.size());
            if (p_gt == std::string_view::npos) return false;
            std::string pname;
            if (!atem_extract_name_attr(inv_body.substr(p_pos, p_gt - p_pos + 1), pname)) {
                return false;
            }
            const size_t p_end = inv_body.find(kParamClose, p_gt + 1);
            if (p_end == std::string_view::npos) return false;
            const std::string raw_val(inv_body.substr(p_gt + 1, p_end - (p_gt + 1)));
            std::string declared;
            if (param_types) {
                auto pit = param_types->find(pname);
                if (pit != param_types->end()) declared = pit->second;
            }
            if (!args.obj.count(pname)) args.key_order.push_back(pname);
            args.obj[pname] = atem_coerce_value(raw_val, declared);
            pcur = p_end + kParamClose.size();
        }

        MuseAtemToolCall tc;
        tc.name = std::move(fn_name);
        tc.arguments_json = json_stringify_ordered(args);
        parsed.push_back(std::move(tc));
        cur = inv_end + kInvClose.size();
    }
    if (parsed.empty()) return false;
    for (auto& tc : parsed) out_calls.push_back(std::move(tc));
    return true;
}

MuseAtemParseOut parse_muse_atem_text(std::string_view text, const MuseAtemSchemaMap* schemas) {
    MuseAtemStreamParser parser(schemas);
    MuseAtemParseOut out = parser.push(std::string(text));
    MuseAtemParseOut fin = parser.finish(false);
    out.content += fin.content;
    for (auto& c : fin.calls) out.calls.push_back(std::move(c));
    return out;
}

MuseAtemParseOut MuseAtemStreamParser::push(const std::string& text) {
    static const std::string kOpen = "<atem:function_calls>";
    static const std::string kClose = "</atem:function_calls>";
    MuseAtemParseOut out;
    if (text.empty()) return out;
    hold_ += text;

    for (;;) {
        if (!in_block_) {
            const size_t pos = hold_.find(kOpen);
            if (pos != std::string::npos) {
                const std::string pre = hold_.substr(0, pos);
                if (!pre.empty() && !(next_index_ > 0 && atem_is_all_ws(pre))) {
                    out.content += pre;
                }
                hold_.erase(0, pos + kOpen.size());
                in_block_ = true;
                continue;
            }
            if (next_index_ > 0 && atem_is_all_ws(hold_)) break;
            const size_t keep = partial_tag_suffix(hold_, kOpen);
            if (hold_.size() > keep) {
                out.content.append(hold_, 0, hold_.size() - keep);
                hold_.erase(0, hold_.size() - keep);
            }
            break;
        } else {
            const size_t pos = hold_.find(kClose);
            if (pos == std::string::npos) break;
            const std::string body = hold_.substr(0, pos);
            hold_.erase(0, pos + kClose.size());
            in_block_ = false;
            std::vector<MuseAtemToolCall> block_calls;
            if (parse_muse_atem_block(body, schemas_, block_calls)) {
                for (auto& tc : block_calls) {
                    tc.index = next_index_++;
                    out.calls.push_back(std::move(tc));
                }
            } else {
                out.content += kOpen + body + kClose;
            }
        }
    }
    return out;
}

MuseAtemParseOut MuseAtemStreamParser::finish(bool /*length_limited*/) {
    static const std::string kOpen = "<atem:function_calls>";
    MuseAtemParseOut out;
    if (in_block_) {
        std::vector<MuseAtemToolCall> block_calls;
        if (hold_.find("</atem:invoke>") != std::string::npos &&
            parse_muse_atem_block(hold_, schemas_, block_calls)) {
            for (auto& tc : block_calls) {
                tc.index = next_index_++;
                out.calls.push_back(std::move(tc));
            }
        } else {
            out.content += kOpen + hold_;
        }
        hold_.clear();
        in_block_ = false;
    } else if (!hold_.empty()) {
        if (!(next_index_ > 0 && atem_is_all_ws(hold_))) {
            out.content += hold_;
        }
        hold_.clear();
    }
    return out;
}

} // namespace xe2
