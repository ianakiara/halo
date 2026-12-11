#include "hbpe_internal.h"

static const char *const MISTRAL_REGEX =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char *const O200K_REGEX =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char *const CL100K_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

int hbpe_json_parse_normalizer(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (hbpe_json_parse_null(c)) {
        st->norm = HBPE_NORM_NONE;
        st->has_norm = 1;
        return 1;
    }
    if (!hbpe_json_expect_char(c, '{')) return 0;
    uint8_t is_nfc = 0, is_replace = 0, has_space_pat = 0, has_2581_content = 0;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { hbpe_json_set_err(c, "empty normalizer object"); return 0; }
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!hbpe_json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!hbpe_json_expect_char(c, ':')) return 0;
        if (hbpe_json_str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (hbpe_json_str_eq(&st->tmp, voff, vlen, "NFC")) is_nfc = 1;
            else if (hbpe_json_str_eq(&st->tmp, voff, vlen, "Replace")) is_replace = 1;
            else { hbpe_json_set_err(c, "unsupported normalizer type"); return 0; }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "pattern")) {
            if (!hbpe_json_expect_char(c, '{')) return 0;
            uint32_t pkoff, pklen, pvoff, pvlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &pkoff, &pklen)) return 0;
            if (!hbpe_json_expect_char(c, ':')) return 0;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &pvoff, &pvlen)) return 0;
            if (hbpe_json_str_eq(&st->tmp, pkoff, pklen, "String") && hbpe_json_str_eq(&st->tmp, pvoff, pvlen, " ")) {
                has_space_pat = 1;
            } else {
                hbpe_json_set_err(c, "unsupported Replace normalizer pattern");
                return 0;
            }
            if (!hbpe_json_expect_char(c, '}')) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "content")) {
            uint32_t voff, vlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (hbpe_json_str_eq(&st->tmp, voff, vlen, "\xe2\x96\x81")) has_2581_content = 1;
            else { hbpe_json_set_err(c, "unsupported Replace normalizer content"); return 0; }
        } else {
            if (!hbpe_json_skip_value(c, 0)) return 0;
        }
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (is_nfc && !is_replace) { st->norm = HBPE_NORM_NFC; st->has_norm = 1; return 1; }
    if (is_replace && !is_nfc && has_space_pat && has_2581_content) {
        st->norm = HBPE_NORM_REPLACE_SPACE; st->has_norm = 1; return 1;
    }
    hbpe_json_set_err(c, "unsupported normalizer configuration");
    return 0;
}

static int parse_split_pretok(
    hbpe_json_cur_t *c, hbpe_parse_state_t *st, int *out_is_regex, hbpe_pretok_t *out_regex_kind, int *out_is_gemma_space
) {
    uint8_t is_split = 0, has_regex = 0, has_space_str = 0, is_isolated = 0, is_merged_prev = 0, invert = 0;
    hbpe_pretok_t regex_kind = HBPE_PRETOK_MISTRAL;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!hbpe_json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!hbpe_json_expect_char(c, ':')) return 0;
        if (hbpe_json_str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (!hbpe_json_str_eq(&st->tmp, voff, vlen, "Split")) {
                hbpe_json_set_err(c, "expected Split pre_tokenizer");
                return 0;
            }
            is_split = 1;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "pattern")) {
            if (!hbpe_json_expect_char(c, '{')) return 0;
            uint32_t pkoff, pklen, pvoff, pvlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &pkoff, &pklen)) return 0;
            if (!hbpe_json_expect_char(c, ':')) return 0;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &pvoff, &pvlen)) return 0;
            if (hbpe_json_str_eq(&st->tmp, pkoff, pklen, "Regex")) {
                has_regex = 1;
                if (hbpe_json_str_eq(&st->tmp, pvoff, pvlen, MISTRAL_REGEX)) regex_kind = HBPE_PRETOK_MISTRAL;
                else if (hbpe_json_str_eq(&st->tmp, pvoff, pvlen, O200K_REGEX)) regex_kind = HBPE_PRETOK_O200K;
                else if (hbpe_json_str_eq(&st->tmp, pvoff, pvlen, CL100K_REGEX)) regex_kind = HBPE_PRETOK_CL100K;
                else { hbpe_json_set_err(c, "unsupported Split regex pattern"); return 0; }
            } else if (hbpe_json_str_eq(&st->tmp, pkoff, pklen, "String") &&
                       hbpe_json_str_eq(&st->tmp, pvoff, pvlen, " ")) {
                has_space_str = 1;
            } else {
                hbpe_json_set_err(c, "unsupported Split pattern");
                return 0;
            }
            if (!hbpe_json_expect_char(c, '}')) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "behavior")) {
            uint32_t voff, vlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (hbpe_json_str_eq(&st->tmp, voff, vlen, "Isolated")) is_isolated = 1;
            else if (hbpe_json_str_eq(&st->tmp, voff, vlen, "MergedWithPrevious")) is_merged_prev = 1;
            else { hbpe_json_set_err(c, "unsupported Split behavior"); return 0; }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "invert")) {
            if (!hbpe_json_parse_bool(c, &invert)) return 0;
        } else {
            if (!hbpe_json_skip_value(c, 0)) return 0;
        }
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (!is_split || invert) { hbpe_json_set_err(c, "unsupported Split options"); return 0; }
    *out_is_regex = (has_regex && is_isolated) ? 1 : 0;
    *out_regex_kind = regex_kind;
    *out_is_gemma_space = (has_space_str && is_merged_prev) ? 1 : 0;
    return (*out_is_regex || *out_is_gemma_space) ? 1 : 0;
}

static int parse_bytelevel_pretok(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (!hbpe_json_expect_char(c, '{')) return 0;
    uint8_t is_bl = 0, add_prefix_space = 0, use_regex = 0;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!hbpe_json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!hbpe_json_expect_char(c, ':')) return 0;
        if (hbpe_json_str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (!hbpe_json_str_eq(&st->tmp, voff, vlen, "ByteLevel")) {
                hbpe_json_set_err(c, "expected ByteLevel pre_tokenizer");
                return 0;
            }
            is_bl = 1;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "add_prefix_space")) {
            if (!hbpe_json_parse_bool(c, &add_prefix_space)) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "use_regex")) {
            if (!hbpe_json_parse_bool(c, &use_regex)) return 0;
        } else {
            if (!hbpe_json_skip_value(c, 0)) return 0;
        }
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (!is_bl || add_prefix_space || use_regex) {
        hbpe_json_set_err(c, "unsupported ByteLevel pre_tokenizer flags");
        return 0;
    }
    return 1;
}

int hbpe_json_parse_pre_tokenizer(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (!hbpe_json_expect_char(c, '{')) return 0;
    const uint8_t *obj_start = c->p;
    uint8_t is_seq = 0, is_split = 0;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!hbpe_json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!hbpe_json_expect_char(c, ':')) return 0;
        if (hbpe_json_str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (hbpe_json_str_eq(&st->tmp, voff, vlen, "Sequence")) is_seq = 1;
            else if (hbpe_json_str_eq(&st->tmp, voff, vlen, "Split")) is_split = 1;
            else { hbpe_json_set_err(c, "unsupported pre_tokenizer type"); return 0; }
        } else if (is_seq && hbpe_json_str_eq(&st->tmp, koff, klen, "pretokenizers")) {
            if (!hbpe_json_expect_char(c, '[')) return 0;
            if (!hbpe_json_expect_char(c, '{')) return 0;
            int is_rx = 0, is_gs = 0;
            hbpe_pretok_t rk = HBPE_PRETOK_MISTRAL;
            if (!parse_split_pretok(c, st, &is_rx, &rk, &is_gs) || !is_rx) {
                hbpe_json_set_err(c, "unsupported Sequence[0] pre_tokenizer");
                return 0;
            }
            if (!hbpe_json_expect_char(c, ',')) return 0;
            if (!parse_bytelevel_pretok(c, st)) return 0;
            if (!hbpe_json_expect_char(c, ']')) return 0;
            st->pretok = rk;
            st->has_pretok = 1;
        } else {
            if (!hbpe_json_skip_value(c, 0)) return 0;
        }
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (is_split) {
        c->p = obj_start;
        int is_rx = 0, is_gs = 0;
        hbpe_pretok_t rk = HBPE_PRETOK_MISTRAL;
        if (!parse_split_pretok(c, st, &is_rx, &rk, &is_gs) || !is_gs) {
            hbpe_json_set_err(c, "unsupported standalone Split pre_tokenizer");
            return 0;
        }
        st->pretok = HBPE_PRETOK_GEMMA_SPACE;
        st->has_pretok = 1;
        return 1;
    }
    if (is_seq && !st->has_pretok) {
        c->p = obj_start;
        for (;;) {
            uint32_t koff, klen;
            st->tmp.len = 0;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
            if (!hbpe_json_expect_char(c, ':')) return 0;
            if (hbpe_json_str_eq(&st->tmp, koff, klen, "pretokenizers")) {
                if (!hbpe_json_expect_char(c, '[')) return 0;
                if (!hbpe_json_expect_char(c, '{')) return 0;
                int is_rx = 0, is_gs = 0;
                hbpe_pretok_t rk = HBPE_PRETOK_MISTRAL;
                if (!parse_split_pretok(c, st, &is_rx, &rk, &is_gs) || !is_rx) return 0;
                if (!hbpe_json_expect_char(c, ',')) return 0;
                if (!parse_bytelevel_pretok(c, st)) return 0;
                if (!hbpe_json_expect_char(c, ']')) return 0;
                st->pretok = rk;
                st->has_pretok = 1;
            } else {
                if (!hbpe_json_skip_value(c, 0)) return 0;
            }
            hbpe_json_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; break; }
            return 0;
        }
    }
    return st->has_pretok ? 1 : 0;
}

int hbpe_json_parse_added_tokens(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (!hbpe_json_expect_char(c, '[')) return 0;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
    for (;;) {
        if (!hbpe_json_expect_char(c, '{')) return 0;
        uint32_t content_off = 0, content_len = 0;
        int64_t tok_id = -1;
        uint8_t has_content = 0, has_id = 0, has_norm = 0;
        uint8_t special = 0, lstrip = 0, rstrip = 0, single_word = 0, normalized = 0;
        hbpe_json_skip_ws(c);
        if (c->p < c->end && *c->p == '}') return 0;
        for (;;) {
            uint32_t koff, klen;
            st->tmp.len = 0;
            if (!hbpe_json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
            if (!hbpe_json_expect_char(c, ':')) return 0;
            if (hbpe_json_str_eq(&st->tmp, koff, klen, "content")) {
                if (!hbpe_json_parse_string_into(c, &st->added_buf, &content_off, &content_len)) return 0;
                has_content = 1;
            } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "id")) {
                if (!hbpe_json_parse_int64(c, &tok_id)) return 0;
                has_id = 1;
            } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "special")) {
                if (!hbpe_json_parse_bool(c, &special)) return 0;
            } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "lstrip")) {
                if (!hbpe_json_parse_bool(c, &lstrip)) return 0;
            } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "rstrip")) {
                if (!hbpe_json_parse_bool(c, &rstrip)) return 0;
            } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "single_word")) {
                if (!hbpe_json_parse_bool(c, &single_word)) return 0;
            } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "normalized")) {
                if (!hbpe_json_parse_bool(c, &normalized)) return 0;
                has_norm = 1;
            } else {
                if (!hbpe_json_skip_value(c, 0)) return 0;
            }
            hbpe_json_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; break; }
            return 0;
        }
        if (!has_content || content_len == 0) {
            hbpe_json_set_err(c, "empty or missing added_token content");
            return 0;
        }
        if (!has_norm) normalized = special ? 0U : 1U;
        if (!has_id || tok_id < 0 || tok_id > INT32_MAX) st->added_meta_incomplete = 1;
        uint8_t flags = (uint8_t)((special ? 1U : 0U) | (lstrip ? 2U : 0U) | (rstrip ? 4U : 0U) |
                                  (single_word ? 8U : 0U) | (normalized ? 16U : 0U));
        if (st->added_len == st->added_cap) {
            size_t nc = st->added_cap ? st->added_cap * 2 : 64;
            hbpe_raw_added_t *na = (hbpe_raw_added_t *)hbpe_realloc(st->added, nc * sizeof(hbpe_raw_added_t));
            if (!na) return 0;
            st->added = na;
            st->added_cap = nc;
        }
        st->added[st->added_len++] = (hbpe_raw_added_t){
            content_off, content_len, (int32_t)tok_id, normalized, flags
        };
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == ']') { c->p++; break; }
        return 0;
    }
    return 1;
}
