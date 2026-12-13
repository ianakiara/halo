#ifndef HBPE_ASCII_INL_H
#define HBPE_ASCII_INL_H

#include "hbpe_internal.h"

static inline size_t hbpe_match_contraction(const uint8_t *s, size_t j, size_t len) {
    if (j + 1 >= len || s[j] != '\'') return j;
    uint8_t raw1 = s[j + 1];
    if (raw1 == 0xC5U && j + 2 < len && s[j + 2] == 0xBFU) return j + 3;
    uint8_t c1 = raw1 | 0x20U;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return j + 2;
    if (j + 2 < len) {
        uint8_t c2 = s[j + 2] | 0x20U;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return j + 3;
    }
    return j;
}

#ifndef HBPE_SKIP_MISTRAL_ASCII
static inline size_t hbpe_scan_ascii_lower(const uint8_t *s, size_t j, size_t len) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (len - j >= 8U) {
        uint64_t w;
        memcpy(&w, s + j, 8U);
        uint64_t lo = w & 0x7F7F7F7F7F7F7F7FULL;
        uint64_t ge_a = (lo + 0x1F1F1F1F1F1F1F1FULL) & HBPE_SWAR_HI;
        uint64_t gt_z = (lo + 0x0505050505050505ULL) & HBPE_SWAR_HI;
        uint64_t not_lower = (~ge_a | gt_z | w) & HBPE_SWAR_HI;
        if (not_lower != 0ULL) return j + (size_t)(hbpe_ctz64(not_lower) >> 3);
        j += 8U;
    }
#endif
    while (j < len && hbpe_ascii_is_lower(s[j])) j++;
    return j;
}
#endif

#ifndef HBPE_SKIP_CL100K_ASCII
static inline size_t hbpe_scan_ascii_alpha(const uint8_t *s, size_t j, size_t len) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (len - j >= 8U) {
        uint64_t w;
        memcpy(&w, s + j, 8U);
        uint64_t wl = w | 0x2020202020202020ULL;
        uint64_t lo = wl & 0x7F7F7F7F7F7F7F7FULL;
        uint64_t ge_a = (lo + 0x1F1F1F1F1F1F1F1FULL) & HBPE_SWAR_HI;
        uint64_t gt_z = (lo + 0x0505050505050505ULL) & HBPE_SWAR_HI;
        uint64_t not_alpha = (~ge_a | gt_z | wl) & HBPE_SWAR_HI;
        if (not_alpha != 0ULL) return j + (size_t)(hbpe_ctz64(not_alpha) >> 3);
        j += 8U;
    }
#endif
    while (j < len && hbpe_ascii_is_alpha(s[j])) j++;
    return j;
}
#endif

#ifndef HBPE_SKIP_MISTRAL_ASCII
/* Returns end > i on pure-ASCII match; returns 0 only when utf8_guard != 0 and a non-ASCII byte is hit. */
static inline size_t hbpe_next_piece_mistral_ascii_core(
    const uint8_t *s, size_t i, size_t len, int is_o200k, int utf8_guard
) {
    uint8_t c = s[i];
    if (utf8_guard && c >= 0x80U) return 0;
    if (c == ' ') {
        if (i + 1 < len) {
            uint8_t c1 = s[i + 1];
            if (hbpe_ascii_is_lower(c1)) {
                size_t j = hbpe_scan_ascii_lower(s, i + 2, len);
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                return is_o200k ? hbpe_match_contraction(s, j, len) : j;
            }
            if (hbpe_ascii_is_upper(c1)) {
                size_t j = i + 2;
                while (j < len && hbpe_ascii_is_upper(s[j])) j++;
                j = hbpe_scan_ascii_lower(s, j, len);
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                return is_o200k ? hbpe_match_contraction(s, j, len) : j;
            }
            if (hbpe_ascii_is_punct(c1)) {
                size_t j = i + 2;
                while (j < len && hbpe_ascii_is_punct(s[j])) j++;
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
                return j;
            }
            if (utf8_guard && c1 >= 0x80U) return 0;
        }
        size_t w = i + 1;
        while (w < len && hbpe_ascii_is_ws(s[w])) w++;
        if (utf8_guard && w < len && s[w] >= 0x80U) return 0;
        for (size_t k = w; k > i; k--) {
            if (hbpe_ascii_is_rn(s[k - 1])) return k;
        }
        if (w == len) return w;
        return (w - i > 1) ? (w - 1) : (i + 1);
    }
    if (hbpe_ascii_is_alpha(c)) {
        size_t j = i;
        while (j < len && hbpe_ascii_is_upper(s[j])) j++;
        j = hbpe_scan_ascii_lower(s, j, len);
        if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
        return is_o200k ? hbpe_match_contraction(s, j, len) : j;
    }
    if (hbpe_ascii_is_digit(c)) {
        if (!is_o200k) return i + 1;
        size_t j = i + 1;
        for (int k = 1; k < 3 && j < len; k++) {
            if (utf8_guard && s[j] >= 0x80U) return 0;
            if (!hbpe_ascii_is_digit(s[j])) break;
            j++;
        }
        return j;
    }
    if (!hbpe_ascii_is_rn(c)) {
        if (i + 1 < len) {
            uint8_t c1 = s[i + 1];
            if (utf8_guard && c1 >= 0x80U) return 0;
            if (hbpe_ascii_is_alpha(c1)) {
                size_t j = i + 1;
                while (j < len && hbpe_ascii_is_upper(s[j])) j++;
                j = hbpe_scan_ascii_lower(s, j, len);
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                return is_o200k ? hbpe_match_contraction(s, j, len) : j;
            }
        }
        if (hbpe_ascii_is_punct(c)) {
            size_t j = i + 1;
            while (j < len && hbpe_ascii_is_punct(s[j])) j++;
            if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
            while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
            return j;
        }
    }
    size_t w = i + 1;
    while (w < len && hbpe_ascii_is_ws(s[w])) w++;
    if (utf8_guard && w < len && s[w] >= 0x80U) return 0;
    for (size_t k = w; k > i; k--) {
        if (hbpe_ascii_is_rn(s[k - 1])) return k;
    }
    if (w == len) return w;
    return (w - i > 1) ? (w - 1) : (i + 1);
}
#endif

#ifndef HBPE_SKIP_CL100K_ASCII
static inline size_t hbpe_next_piece_cl100k_ascii_core(const uint8_t *s, size_t i, size_t len, int utf8_guard) {
    uint8_t c = s[i];
    if (utf8_guard && c >= 0x80U) return 0;
    if (c == '\'') {
        size_t m = hbpe_match_contraction(s, i, len);
        if (m > i) return m;
    }
    if (c == ' ') {
        if (i + 1 < len) {
            uint8_t c1 = s[i + 1];
            if (hbpe_ascii_is_alpha(c1)) {
                size_t j = hbpe_scan_ascii_alpha(s, i + 2, len);
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                return j;
            }
            if (hbpe_ascii_is_punct(c1)) {
                size_t j = i + 2;
                while (j < len && hbpe_ascii_is_punct(s[j])) j++;
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                while (j < len && hbpe_ascii_is_rn(s[j])) j++;
                return j;
            }
            if (utf8_guard && c1 >= 0x80U) return 0;
        }
        size_t w = i + 1;
        while (w < len && hbpe_ascii_is_ws(s[w])) w++;
        if (utf8_guard && w < len && s[w] >= 0x80U) return 0;
        for (size_t k = w; k > i; k--) {
            if (hbpe_ascii_is_rn(s[k - 1])) return k;
        }
        if (w == len) return w;
        return (w - i > 1) ? (w - 1) : (i + 1);
    }
    if (hbpe_ascii_is_alpha(c)) {
        size_t j = hbpe_scan_ascii_alpha(s, i + 1, len);
        if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
        return j;
    }
    if (hbpe_ascii_is_digit(c)) return i + 1;
    if (!hbpe_ascii_is_rn(c)) {
        if (i + 1 < len) {
            uint8_t c1 = s[i + 1];
            if (utf8_guard && c1 >= 0x80U) return 0;
            if (hbpe_ascii_is_alpha(c1)) {
                size_t j = hbpe_scan_ascii_alpha(s, i + 2, len);
                if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
                return j;
            }
        }
        if (hbpe_ascii_is_punct(c)) {
            size_t j = i + 1;
            while (j < len && hbpe_ascii_is_punct(s[j])) j++;
            if (utf8_guard && j < len && s[j] >= 0x80U) return 0;
            while (j < len && hbpe_ascii_is_rn(s[j])) j++;
            return j;
        }
    }
    size_t w = i + 1;
    while (w < len && hbpe_ascii_is_ws(s[w])) w++;
    if (utf8_guard && w < len && s[w] >= 0x80U) return 0;
    for (size_t k = w; k > i; k--) {
        if (hbpe_ascii_is_rn(s[k - 1])) return k;
    }
    if (w == len) return w;
    return (w - i > 1) ? (w - 1) : (i + 1);
}
#endif

#endif /* HBPE_ASCII_INL_H */
