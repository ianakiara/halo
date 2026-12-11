#include "hbpe_internal.h"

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

static inline int ascii_flags_only_nul_lt_lb(const uint8_t *flags) {
    uint8_t acc = 0;
    for (size_t b = 1; b < 0x3C; b++) acc |= flags[b];
    for (size_t b = 0x3D; b < 0x5B; b++) acc |= flags[b];
    for (size_t b = 0x5C; b < 128; b++) acc |= flags[b];
    return acc == 0;
}

static inline int swar8_clean_nul_lt_lb(uint64_t w) {
    uint64_t hi = w & HBPE_SWAR_HI;
    uint64_t z0 = (w - HBPE_SWAR_ONES) & ~w & HBPE_SWAR_HI;
    uint64_t x1 = w ^ HBPE_SWAR_LT;
    uint64_t z1 = (x1 - HBPE_SWAR_ONES) & ~x1 & HBPE_SWAR_HI;
    uint64_t x2 = w ^ HBPE_SWAR_LB;
    uint64_t z2 = (x2 - HBPE_SWAR_ONES) & ~x2 & HBPE_SWAR_HI;
    return (hi | z0 | z1 | z2) == 0ULL;
}

/* Returns 0 = fallback, 1 = pure-ASCII fast path, 2 = UTF-8 non-ASCII fast path,
 * 3 = pure-ASCII with plain special added tokens, 4 = UTF-8 with plain special added tokens. */
int hbpe_scan_row_classify(const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len) {
    const uint8_t *flags = tok->fast_flag;
    int has_non_ascii = 0;
    int has_plain_added = 0;
    int simple_ascii_flags = (len >= 32U) ? ascii_flags_only_nul_lt_lb(flags) : 0;
    size_t i = 0;
    while (i < len) {
        if (simple_ascii_flags) {
            while (len - i >= 16U) {
                uint64_t w0, w1;
                memcpy(&w0, s + i, 8U);
                memcpy(&w1, s + i + 8, 8U);
                if (!swar8_clean_nul_lt_lb(w0) || !swar8_clean_nul_lt_lb(w1)) break;
                i += 16U;
            }
            while (len - i >= 8U) {
                uint64_t w;
                memcpy(&w, s + i, 8U);
                if (!swar8_clean_nul_lt_lb(w)) break;
                i += 8U;
            }
            if (i >= len) break;
        } else {
            while (len - i >= 8U) {
                uint64_t w;
                memcpy(&w, s + i, 8U);
                if ((w & HBPE_SWAR_HI) != 0ULL) break;
                if ((flags[s[i]] | flags[s[i + 1]] | flags[s[i + 2]] | flags[s[i + 3]] |
                     flags[s[i + 4]] | flags[s[i + 5]] | flags[s[i + 6]] | flags[s[i + 7]]) != 0U) {
                    break;
                }
                i += 8U;
            }
            if (i >= len) break;
        }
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
