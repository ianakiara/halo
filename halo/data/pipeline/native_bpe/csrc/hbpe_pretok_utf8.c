#include "hbpe_ascii_inl.h"

static inline size_t next_ws_piece_utf8(const uint8_t *s, size_t i, size_t len, size_t clen0) {
    size_t w = i + clen0;
    size_t last_cp_start = i;
    while (w < len) {
        uint32_t cp = 0;
        size_t clen = 0;
        utf8_decode_unsafe(s, w, &cp, &clen);
        if (!(u16_cat(cp) & HBPE_CAT_WS)) break;
        last_cp_start = w;
        w += clen;
    }
    for (size_t k = w; k > i; k--) {
        if (hbpe_ascii_is_rn(s[k - 1])) return k;
    }
    if (w == len) return w;
    if (last_cp_start > i) return last_cp_start;
    return i + clen0;
}

static inline size_t consume_mistral_word_utf8(const uint8_t *s, size_t start, size_t len) {
    size_t j = start;
    size_t last_l_end = start;
    int seen_ll = 0;
    while (j < len) {
        uint8_t b = s[j];
        if (b < 0x80U) {
            if (hbpe_ascii_is_lower(b)) {
                seen_ll = 1;
                j = hbpe_scan_ascii_lower(s, j + 1, len);
                last_l_end = j;
                continue;
            }
            if (!seen_ll && hbpe_ascii_is_upper(b)) {
                j++;
                while (j < len && hbpe_ascii_is_upper(s[j])) j++;
                continue;
            }
            break;
        }
        uint32_t cp = 0;
        size_t clen = 0;
        utf8_decode_unsafe(s, j, &cp, &clen);
        uint8_t c = u16_cat(cp);
        if (!(c & HBPE_CAT_LM_WORD)) break;
        if (seen_ll) {
            if (!(c & HBPE_CAT_L_CLASS)) break;
            j += clen;
            last_l_end = j;
        } else {
            j += clen;
            if (c & HBPE_CAT_LL) {
                seen_ll = 1;
                last_l_end = j;
            } else if (c & HBPE_CAT_L_CLASS) {
                last_l_end = j;
            }
        }
    }
    return (last_l_end > start) ? last_l_end : j;
}

size_t hbpe_next_piece_mistral_or_o200k_utf8_slow(const uint8_t *s, size_t i, size_t len, int is_o200k) {
    uint32_t cp0 = 0;
    size_t clen0 = 0;
    utf8_decode_unsafe(s, i, &cp0, &clen0);
    uint8_t cat0 = u16_cat(cp0);
    if (cat0 & HBPE_CAT_LM_WORD) {
        size_t j = consume_mistral_word_utf8(s, i, len);
        return is_o200k ? hbpe_match_contraction(s, j, len) : j;
    }
    if (cp0 != '\r' && cp0 != '\n' && !(cat0 & HBPE_CAT_NUM) && i + clen0 < len) {
        uint32_t cp1 = 0;
        size_t clen1 = 0;
        utf8_decode_unsafe(s, i + clen0, &cp1, &clen1);
        if (u16_cat(cp1) & HBPE_CAT_LM_WORD) {
            size_t j = consume_mistral_word_utf8(s, i + clen0, len);
            return is_o200k ? hbpe_match_contraction(s, j, len) : j;
        }
    }
    if (cat0 & HBPE_CAT_NUM) {
        size_t j = i + clen0;
        if (!is_o200k) return j;
        for (int k = 1; k < 3 && j < len; k++) {
            uint32_t cp1 = 0;
            size_t clen1 = 0;
            utf8_decode_unsafe(s, j, &cp1, &clen1);
            if (!(u16_cat(cp1) & HBPE_CAT_NUM)) break;
            j += clen1;
        }
        return j;
    }
    if ((cat0 & HBPE_CAT_NOT_SYM) == 0U) {
        size_t j = i + clen0;
        while (j < len) {
            uint32_t cp = 0;
            size_t clen = 0;
            utf8_decode_unsafe(s, j, &cp, &clen);
            if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
            else break;
        }
        while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
        return j;
    }
    if (cp0 == ' ' && i + 1 < len) {
        uint32_t cp1 = 0;
        size_t clen1 = 0;
        utf8_decode_unsafe(s, i + 1, &cp1, &clen1);
        if ((u16_cat(cp1) & HBPE_CAT_NOT_SYM) == 0U) {
            size_t j = i + 1 + clen1;
            while (j < len) {
                uint32_t cp = 0;
                size_t clen = 0;
                utf8_decode_unsafe(s, j, &cp, &clen);
                if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
                else break;
            }
            while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
            return j;
        }
    }
    return next_ws_piece_utf8(s, i, len, clen0);
}

size_t hbpe_next_piece_mistral_or_o200k_utf8(const uint8_t *s, size_t i, size_t len, int is_o200k) {
    size_t fast_end = hbpe_next_piece_mistral_ascii_core(s, i, len, is_o200k, 1);
    if (fast_end) return fast_end;
    return hbpe_next_piece_mistral_or_o200k_utf8_slow(s, i, len, is_o200k);
}

size_t hbpe_next_piece_cl100k_utf8(const uint8_t *s, size_t i, size_t len) {
    uint8_t c = s[i];
    if (c == '\'') {
        size_t m = hbpe_match_contraction(s, i, len);
        if (m > i) return m;
    }
    if (c < 0x80U) {
        if (c == ' ' && i + 1 < len && hbpe_ascii_is_alpha(s[i + 1])) {
            size_t j = hbpe_scan_ascii_alpha(s, i + 2, len);
            if (j == len || s[j] < 0x80U) return j;
        } else if (hbpe_ascii_is_alpha(c)) {
            size_t j = hbpe_scan_ascii_alpha(s, i + 1, len);
            if (j == len || s[j] < 0x80U) return j;
        } else if (hbpe_ascii_is_digit(c)) {
            return i + 1;
        } else if (!hbpe_ascii_is_rn(c) && i + 1 < len && hbpe_ascii_is_alpha(s[i + 1])) {
            size_t j = hbpe_scan_ascii_alpha(s, i + 2, len);
            if (j == len || s[j] < 0x80U) return j;
        }
    }
    uint32_t cp0 = 0;
    size_t clen0 = 0;
    utf8_decode_unsafe(s, i, &cp0, &clen0);
    uint8_t cat0 = u16_cat(cp0);
    if (cat0 & HBPE_CAT_LETTER) {
        size_t j = i + clen0;
        while (j < len) {
            uint32_t cp = 0;
            size_t clen = 0;
            utf8_decode_unsafe(s, j, &cp, &clen);
            if (u16_cat(cp) & HBPE_CAT_LETTER) j += clen;
            else break;
        }
        return j;
    }
    if (cp0 != '\r' && cp0 != '\n' && !(cat0 & HBPE_CAT_NUM) && i + clen0 < len) {
        uint32_t cp1 = 0;
        size_t clen1 = 0;
        utf8_decode_unsafe(s, i + clen0, &cp1, &clen1);
        if (u16_cat(cp1) & HBPE_CAT_LETTER) {
            size_t j = i + clen0 + clen1;
            while (j < len) {
                uint32_t cp = 0;
                size_t clen = 0;
                utf8_decode_unsafe(s, j, &cp, &clen);
                if (u16_cat(cp) & HBPE_CAT_LETTER) j += clen;
                else break;
            }
            return j;
        }
    }
    if (cat0 & HBPE_CAT_NUM) return i + clen0;
    if ((cat0 & HBPE_CAT_NOT_SYM) == 0U) {
        size_t j = i + clen0;
        while (j < len) {
            uint32_t cp = 0;
            size_t clen = 0;
            utf8_decode_unsafe(s, j, &cp, &clen);
            if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
            else break;
        }
        while (j < len && (s[j] == '\r' || s[j] == '\n')) j++;
        return j;
    }
    if (cp0 == ' ' && i + 1 < len) {
        uint32_t cp1 = 0;
        size_t clen1 = 0;
        utf8_decode_unsafe(s, i + 1, &cp1, &clen1);
        if ((u16_cat(cp1) & HBPE_CAT_NOT_SYM) == 0U) {
            size_t j = i + 1 + clen1;
            while (j < len) {
                uint32_t cp = 0;
                size_t clen = 0;
                utf8_decode_unsafe(s, j, &cp, &clen);
                if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
                else break;
            }
            while (j < len && (s[j] == '\r' || s[j] == '\n')) j++;
            return j;
        }
    }
    return next_ws_piece_utf8(s, i, len, clen0);
}

static inline size_t next_ws_piece_ascii(const uint8_t *s, size_t i, size_t len) {
    size_t w = i + 1;
    while (w < len && hbpe_ascii_is_ws(s[w])) w++;
    for (size_t k = w; k > i; k--) {
        if (hbpe_ascii_is_rn(s[k - 1])) return k;
    }
    if (w == len) return w;
    if (w - i > 1) return w - 1;
    return i + 1;
}

size_t hbpe_next_piece_mistral_or_o200k(const uint8_t *s, size_t i, size_t len, int is_o200k) {
    return hbpe_next_piece_mistral_ascii_core(s, i, len, is_o200k, 0);
}

size_t hbpe_next_piece_cl100k(const uint8_t *s, size_t i, size_t len) {
    uint8_t c = s[i];
    if (c == '\'') {
        size_t m = hbpe_match_contraction(s, i, len);
        if (m > i) return m;
    }
    if (hbpe_ascii_is_alpha(c)) {
        return hbpe_scan_ascii_alpha(s, i + 1, len);
    }
    if (!hbpe_ascii_is_rn(c) && !hbpe_ascii_is_digit(c) && i + 1 < len && hbpe_ascii_is_alpha(s[i + 1])) {
        return hbpe_scan_ascii_alpha(s, i + 2, len);
    }
    if (hbpe_ascii_is_digit(c)) return i + 1;
    if (hbpe_ascii_is_punct(c) || (c == ' ' && i + 1 < len && hbpe_ascii_is_punct(s[i + 1]))) {
        size_t j = (c == ' ') ? i + 2 : i + 1;
        while (j < len && hbpe_ascii_is_punct(s[j])) j++;
        while (j < len && hbpe_ascii_is_rn(s[j])) j++;
        return j;
    }
    return next_ws_piece_ascii(s, i, len);
}
