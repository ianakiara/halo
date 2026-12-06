#include "hbpe_common.h"

uint8_t g_u16_stage1[4352];
uint8_t g_u16_stage2[36864];
int g_u16_ready = 0;

int hbpe_init_unicode_lut(const uint8_t *s1, size_t s1_len, const uint8_t *s2, size_t s2_len) {
    if (!s1 || !s2 || s1_len != 4352 || s2_len != 36864) return 0;
    for (size_t i = 0; i < 4352; i++) {
        if (s1[i] >= 144) return 0;
    }
    memcpy(g_u16_stage1, s1, 4352);
    memcpy(g_u16_stage2, s2, 36864);
    g_u16_ready = 1;
    return 1;
}

int32_t hbpe_vocab_lookup(const hbpe_tokenizer_t *tok, const char *s, size_t len) {
    if (!tok->vocab_ht) return -1;
    uint64_t h = hbpe_hash_bytes((const uint8_t *)s, len);
    size_t idx = (size_t)h & tok->vocab_ht_mask;
    for (;;) {
        const hbpe_vocab_slot_t *slot = &tok->vocab_ht[idx];
        if (slot->id < 0) return -1;
        if (slot->hash == h && slot->len == len &&
            (len == 0 || memcmp(tok->vocab_arena + slot->off, s, len) == 0)) {
            return slot->id;
        }
        idx = (idx + 1) & tok->vocab_ht_mask;
    }
}

static int match_added_token_at(const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len, size_t pos) {
    if (pos + 1 >= len) return 0;
    uint8_t b0 = s[pos], b1 = s[pos + 1];
    uint32_t bkt = ((uint32_t)b0 * 257U ^ (uint32_t)b1) & 4095U;
    for (int32_t idx = tok->pair_bucket_head[bkt]; idx >= 0; idx = tok->added_entries[idx].next) {
        const hbpe_added_entry_t *e = &tok->added_entries[idx];
        if (pos + e->len <= len) {
            const uint8_t *pat = (const uint8_t *)(tok->added_arena + e->off);
            if (pat[0] == b0 && pat[1] == b1 && (e->len == 2 || memcmp(s + pos + 2, pat + 2, e->len - 2) == 0)) {
                return 1;
            }
        }
    }
    return 0;
}

/* Returns 0 = no match, 1 = unique longest match, -1 = tie at best_len. */
int hbpe_match_added_token_best(
    const hbpe_tokenizer_t *tok,
    const uint8_t *s,
    size_t len,
    size_t pos,
    size_t *out_len,
    int32_t *out_id,
    uint8_t *out_flags
) {
    if (pos + 1 >= len) return 0;
    uint8_t b0 = s[pos], b1 = s[pos + 1];
    uint32_t bkt = ((uint32_t)b0 * 257U ^ (uint32_t)b1) & 4095U;
    size_t best_len = 0;
    int32_t best_id = -1;
    uint8_t best_flags = 0;
    int tie = 0;
    for (int32_t idx = tok->pair_bucket_head[bkt]; idx >= 0; idx = tok->added_entries[idx].next) {
        const hbpe_added_entry_t *e = &tok->added_entries[idx];
        if (pos + e->len <= len) {
            const uint8_t *pat = (const uint8_t *)(tok->added_arena + e->off);
            if (pat[0] == b0 && pat[1] == b1 && (e->len == 2 || memcmp(s + pos + 2, pat + 2, e->len - 2) == 0)) {
                if ((size_t)e->len > best_len) {
                    best_len = (size_t)e->len;
                    best_id = e->id;
                    best_flags = e->flags;
                    tie = 0;
                } else if ((size_t)e->len == best_len) {
                    tie = 1;
                }
            }
        }
    }
    if (best_len == 0) return 0;
    if (tie) return -1;
    *out_len = best_len;
    *out_id = best_id;
    *out_flags = best_flags;
    return 1;
}

static int try_clean_plain_added_at(
    const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len, size_t pos, size_t *out_mlen
) {
    const uint8_t *flags = tok->fast_flag;
    if (tok->single_byte_trigger[s[pos]]) return -1;
    if (pos + 1 >= len) return 0;
    uint16_t pair = (uint16_t)(((uint16_t)s[pos] << 8) | s[pos + 1]);
    if (!((tok->pair_bloom[pair >> 6] >> (pair & 63U)) & 1ULL)) return 0;

    size_t mlen = 0;
    int32_t mid = -1;
    uint8_t mflags = 0;
    int rc = hbpe_match_added_token_best(tok, s, len, pos, &mlen, &mid, &mflags);
    if (rc == 0) return 0;
    if (rc < 0 || tok->has_complex_added || !(mflags & 1U) || mid < 0) return -1;

    for (size_t p = pos + 1; p < pos + mlen; p++) {
        uint8_t bp = s[p];
        if (flags[bp] & HBPE_FF_ADDED) {
            if (tok->single_byte_trigger[bp]) return -1;
            if (p + 1 < len) {
                uint16_t pair2 = (uint16_t)(((uint16_t)bp << 8) | s[p + 1]);
                if ((tok->pair_bloom[pair2 >> 6] >> (pair2 & 63U)) & 1ULL) {
                    if (match_added_token_at(tok, s, len, p)) return -1;
                }
            }
        }
    }
    *out_mlen = mlen;
    return 1;
}

/* Returns 0 = fallback, 1 = pure-ASCII fast path, 2 = UTF-8 non-ASCII fast path,
 * 3 = pure-ASCII with plain special added tokens, 4 = UTF-8 with plain special added tokens. */
int hbpe_scan_row_classify(const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len) {
    const uint8_t *flags = tok->fast_flag;
    int has_non_ascii = 0;
    int has_plain_added = 0;
    size_t i = 0;
    while (i < len) {
        uint8_t b = s[i];
        if (b < 0x80U) {
            uint8_t f = flags[b];
            if (f == 0) {
                i++;
                continue;
            }
            if (f & HBPE_FF_ADDED) {
                size_t mlen = 0;
                int arc = try_clean_plain_added_at(tok, s, len, i, &mlen);
                if (arc < 0) return 0;
                if (arc > 0) {
                    has_plain_added = 1;
                    i += mlen;
                    continue;
                }
            }
            if (f & HBPE_FF_FALLBACK) return 0;
            i++;
            continue;
        }
        if (flags[b] & HBPE_FF_ADDED) {
            size_t mlen = 0;
            int arc = try_clean_plain_added_at(tok, s, len, i, &mlen);
            if (arc < 0) return 0;
            if (arc > 0) {
                has_plain_added = 1;
                i += mlen;
                continue;
            }
        }
        if (!g_u16_ready) return 0;
        has_non_ascii = 1;
        uint32_t cp = 0;
        size_t clen = 0;
        if (!utf8_decode_next(s, i, len, &cp, &clen)) return 0;
        uint8_t cat = u16_cat(cp);
        if (tok->norm == HBPE_NORM_NFC && !(cat & HBPE_CAT_NFC_SAFE)) return 0;
        for (size_t k = 0; k < clen; k++) {
            size_t pos = i + k;
            uint8_t bk = s[pos];
            uint8_t fk = flags[bk];
            if (fk & HBPE_FF_FALLBACK) return 0;
            if (k > 0 && (fk & HBPE_FF_ADDED)) {
                if (tok->single_byte_trigger[bk]) return 0;
                if (pos + 1 < len) {
                    uint16_t pair = (uint16_t)(((uint16_t)bk << 8) | s[pos + 1]);
                    if ((tok->pair_bloom[pair >> 6] >> (pair & 63U)) & 1ULL) {
                        if (match_added_token_at(tok, s, len, pos)) return 0;
                    }
                }
            }
        }
        if (tok->pretok == HBPE_PRETOK_GEMMA_SPACE) {
            if (hbpe_vocab_lookup(tok, (const char *)(s + i), clen) < 0) {
                if (!tok->byte_fallback || !tok->has_byte_fallback_ids) return 0;
            }
        }
        i += clen;
    }
    if (has_plain_added) return has_non_ascii ? 4 : 3;
    return has_non_ascii ? 2 : 1;
}

static inline int ascii_is_lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline int ascii_is_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline int ascii_is_alpha(uint8_t c) { return ascii_is_lower(c) || ascii_is_upper(c); }
static inline int ascii_is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static inline int ascii_is_ws(uint8_t c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static inline int ascii_is_rn(uint8_t c) { return c == '\r' || c == '\n'; }
static inline int ascii_is_punct(uint8_t c) { return !ascii_is_ws(c) && !ascii_is_alpha(c) && !ascii_is_digit(c); }

static inline size_t match_contraction(const uint8_t *s, size_t j, size_t len) {
    if (j + 1 >= len || s[j] != '\'') return j;
    uint8_t c1 = s[j + 1] | 0x20U;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return j + 2;
    if (j + 2 < len) {
        uint8_t c2 = s[j + 2] | 0x20U;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return j + 3;
    }
    return j;
}

static inline size_t next_ws_piece(const uint8_t *s, size_t i, size_t len) {
    size_t w = i + 1;
    while (w < len && ascii_is_ws(s[w])) w++;
    for (size_t k = w; k > i; k--) {
        if (ascii_is_rn(s[k - 1])) return k;
    }
    if (w == len) return w;
    if (w - i > 1) return w - 1;
    return i + 1;
}

size_t hbpe_next_piece_mistral_or_o200k(const uint8_t *s, size_t i, size_t len, int is_o200k) {
    uint8_t c = s[i];
    if (ascii_is_alpha(c)) {
        size_t j = i;
        while (j < len && ascii_is_upper(s[j])) j++;
        if (j < len && ascii_is_lower(s[j])) {
            while (j < len && ascii_is_lower(s[j])) j++;
        }
        return is_o200k ? match_contraction(s, j, len) : j;
    }
    if (!ascii_is_rn(c) && !ascii_is_digit(c) && i + 1 < len && ascii_is_alpha(s[i + 1])) {
        size_t j = i + 1;
        while (j < len && ascii_is_upper(s[j])) j++;
        if (j < len && ascii_is_lower(s[j])) {
            while (j < len && ascii_is_lower(s[j])) j++;
        }
        return is_o200k ? match_contraction(s, j, len) : j;
    }
    if (ascii_is_digit(c)) {
        if (!is_o200k) return i + 1;
        size_t j = i + 1;
        if (j < len && ascii_is_digit(s[j])) {
            j++;
            if (j < len && ascii_is_digit(s[j])) j++;
        }
        return j;
    }
    if (ascii_is_punct(c) || (c == ' ' && i + 1 < len && ascii_is_punct(s[i + 1]))) {
        size_t j = (c == ' ') ? i + 2 : i + 1;
        while (j < len && ascii_is_punct(s[j])) j++;
        while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
        return j;
    }
    return next_ws_piece(s, i, len);
}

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
        if (ascii_is_rn(s[k - 1])) return k;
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

size_t hbpe_next_piece_mistral_or_o200k_utf8(const uint8_t *s, size_t i, size_t len, int is_o200k) {
    uint32_t cp0 = 0;
    size_t clen0 = 0;
    utf8_decode_unsafe(s, i, &cp0, &clen0);
    uint8_t cat0 = u16_cat(cp0);
    if (cat0 & HBPE_CAT_LM_WORD) {
        size_t j = consume_mistral_word_utf8(s, i, len);
        return is_o200k ? match_contraction(s, j, len) : j;
    }
    if (cp0 != '\r' && cp0 != '\n' && !(cat0 & HBPE_CAT_NUM) && i + clen0 < len) {
        uint32_t cp1 = 0;
        size_t clen1 = 0;
        utf8_decode_unsafe(s, i + clen0, &cp1, &clen1);
        if (u16_cat(cp1) & HBPE_CAT_LM_WORD) {
            size_t j = consume_mistral_word_utf8(s, i + clen0, len);
            return is_o200k ? match_contraction(s, j, len) : j;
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

size_t hbpe_next_piece_cl100k_utf8(const uint8_t *s, size_t i, size_t len) {
    if (s[i] == '\'') {
        size_t m = match_contraction(s, i, len);
        if (m > i) return m;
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

size_t hbpe_next_piece_cl100k(const uint8_t *s, size_t i, size_t len) {
    uint8_t c = s[i];
    if (c == '\'') {
        size_t m = match_contraction(s, i, len);
        if (m > i) return m;
    }
    if (ascii_is_alpha(c)) {
        size_t j = i + 1;
        while (j < len && ascii_is_alpha(s[j])) j++;
        return j;
    }
    if (!ascii_is_rn(c) && !ascii_is_digit(c) && i + 1 < len && ascii_is_alpha(s[i + 1])) {
        size_t j = i + 2;
        while (j < len && ascii_is_alpha(s[j])) j++;
        return j;
    }
    if (ascii_is_digit(c)) return i + 1;
    if (ascii_is_punct(c) || (c == ' ' && i + 1 < len && ascii_is_punct(s[i + 1]))) {
        size_t j = (c == ' ') ? i + 2 : i + 1;
        while (j < len && ascii_is_punct(s[j])) j++;
        while (j < len && ascii_is_rn(s[j])) j++;
        return j;
    }
    return next_ws_piece(s, i, len);
}
