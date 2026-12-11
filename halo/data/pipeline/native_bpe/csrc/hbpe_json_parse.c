#include "hbpe_internal.h"

static int parse_vocab(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (!hbpe_json_expect_char(c, '{')) return 0;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; return 1; }
    for (;;) {
        uint32_t off = 0, len = 0;
        if (!hbpe_json_parse_string_into(c, &st->vocab_buf, &off, &len)) return 0;
        if (!hbpe_json_expect_char(c, ':')) return 0;
        int64_t id = 0;
        if (!hbpe_json_parse_int64(c, &id) || id < 0 || id > INT32_MAX) {
            hbpe_json_set_err(c, "invalid vocab token id");
            return 0;
        }
        if (st->vocab_len == st->vocab_cap) {
            size_t nc = st->vocab_cap ? st->vocab_cap * 2 : 65536;
            if (nc > SIZE_MAX / sizeof(hbpe_raw_vocab_t)) return 0;
            hbpe_raw_vocab_t *nv = (hbpe_raw_vocab_t *)hbpe_realloc(st->vocab, nc * sizeof(hbpe_raw_vocab_t));
            if (!nv) return 0;
            st->vocab = nv;
            st->vocab_cap = nc;
        }
        st->vocab[st->vocab_len++] = (hbpe_raw_vocab_t){off, len, (int32_t)id};
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    return 1;
}

static int parse_merges(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (!hbpe_json_expect_char(c, '[')) return 0;
    hbpe_json_skip_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
    for (;;) {
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        uint32_t lo = 0, ll = 0, ro = 0, rl = 0;
        if (*c->p == '[') {
            c->p++;
            if (!hbpe_json_parse_string_into(c, &st->merge_buf, &lo, &ll)) return 0;
            if (!hbpe_json_expect_char(c, ',')) return 0;
            if (!hbpe_json_parse_string_into(c, &st->merge_buf, &ro, &rl)) return 0;
            if (!hbpe_json_expect_char(c, ']')) return 0;
        } else if (*c->p == '"') {
            uint32_t fo = 0, fl = 0;
            if (!hbpe_json_parse_string_into(c, &st->merge_buf, &fo, &fl)) return 0;
            const char *sp = (const char *)memchr(st->merge_buf.buf + fo, ' ', fl);
            if (!sp) { hbpe_json_set_err(c, "malformed string merge rule"); return 0; }
            lo = fo;
            ll = (uint32_t)(sp - (st->merge_buf.buf + fo));
            ro = fo + ll + 1;
            rl = fl - ll - 1;
        } else {
            hbpe_json_set_err(c, "unexpected merge entry");
            return 0;
        }
        if (st->merges_len == st->merges_cap) {
            size_t nc = st->merges_cap ? st->merges_cap * 2 : 65536;
            if (nc > SIZE_MAX / sizeof(hbpe_raw_merge_t)) return 0;
            hbpe_raw_merge_t *nm = (hbpe_raw_merge_t *)hbpe_realloc(st->merges, nc * sizeof(hbpe_raw_merge_t));
            if (!nm) return 0;
            st->merges = nm;
            st->merges_cap = nc;
        }
        st->merges[st->merges_len++] = (hbpe_raw_merge_t){lo, ll, ro, rl};
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == ']') { c->p++; break; }
        return 0;
    }
    return 1;
}

static int parse_model(hbpe_json_cur_t *c, hbpe_parse_state_t *st) {
    if (!hbpe_json_expect_char(c, '{')) return 0;
    uint8_t is_bpe = 0;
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
            if (!hbpe_json_str_eq(&st->tmp, voff, vlen, "BPE")) {
                hbpe_json_set_err(c, "model.type is not BPE");
                return 0;
            }
            is_bpe = 1;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "dropout")) {
            if (!hbpe_json_parse_null(c)) { hbpe_json_set_err(c, "BPE dropout is unsupported"); return 0; }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "continuing_subword_prefix") ||
                   hbpe_json_str_eq(&st->tmp, koff, klen, "end_of_word_suffix")) {
            if (!hbpe_json_parse_null(c)) {
                uint32_t voff, vlen;
                if (!hbpe_json_parse_string_into(c, &st->tmp, &voff, &vlen) || vlen != 0) {
                    hbpe_json_set_err(c, "non-empty BPE prefix/suffix is unsupported");
                    return 0;
                }
            }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "ignore_merges")) {
            if (!hbpe_json_parse_bool(c, &st->ignore_merges)) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "byte_fallback")) {
            if (!hbpe_json_parse_bool(c, &st->byte_fallback)) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "fuse_unk")) {
            if (!hbpe_json_parse_bool(c, &st->fuse_unk)) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "vocab")) {
            if (!parse_vocab(c, st)) return 0;
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "merges")) {
            if (!parse_merges(c, st)) return 0;
        } else {
            if (!hbpe_json_skip_value(c, 0)) return 0;
        }
        hbpe_json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (!is_bpe || st->vocab_len == 0) { hbpe_json_set_err(c, "missing BPE model or empty vocab"); return 0; }
    st->has_model = 1;
    return 1;
}

void hbpe_free_parse_state(hbpe_parse_state_t *st) {
    free(st->vocab_buf.buf);
    free(st->vocab);
    free(st->merge_buf.buf);
    free(st->merges);
    free(st->added_buf.buf);
    free(st->added);
    free(st->tmp.buf);
    memset(st, 0, sizeof(*st));
}

int hbpe_parse_tokenizer_json(
    const uint8_t *file_buf, size_t file_size, hbpe_parse_state_t *st, char *err_buf, size_t err_cap
) {
    memset(st, 0, sizeof(*st));
    if (file_size >= 8192) {
        size_t vbuf_init = file_size / 3;
        size_t mbuf_init = file_size / 2;
        size_t ent_init = file_size / 64;
        if (vbuf_init < 4096) vbuf_init = 4096;
        if (mbuf_init < 4096) mbuf_init = 4096;
        if (ent_init < 1024) ent_init = 1024;
        if (!hbpe_str_buf_reserve(&st->vocab_buf, vbuf_init) || !hbpe_str_buf_reserve(&st->merge_buf, mbuf_init)) {
            hbpe_free_parse_state(st);
            return 0;
        }
        if (ent_init <= SIZE_MAX / sizeof(hbpe_raw_vocab_t) && ent_init <= SIZE_MAX / sizeof(hbpe_raw_merge_t)) {
            st->vocab = (hbpe_raw_vocab_t *)hbpe_malloc(ent_init * sizeof(hbpe_raw_vocab_t));
            st->merges = (hbpe_raw_merge_t *)hbpe_malloc(ent_init * sizeof(hbpe_raw_merge_t));
            if (!st->vocab || !st->merges) {
                hbpe_free_parse_state(st);
                return 0;
            }
            st->vocab_cap = ent_init;
            st->merges_cap = ent_init;
        }
    }

    hbpe_json_cur_t cur = {file_buf, file_buf + file_size, err_buf, err_cap};
    int ok = 1;
    if (!hbpe_json_expect_char(&cur, '{')) { hbpe_json_set_err(&cur, "tokenizer.json root is not an object"); ok = 0; }
    if (ok) { hbpe_json_skip_ws(&cur); if (cur.p >= cur.end || *cur.p == '}') ok = 0; }
    while (ok) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!hbpe_json_parse_string_into(&cur, &st->tmp, &koff, &klen)) { ok = 0; break; }
        if (!hbpe_json_expect_char(&cur, ':')) { ok = 0; break; }
        if (hbpe_json_str_eq(&st->tmp, koff, klen, "normalizer")) {
            if (!hbpe_json_parse_normalizer(&cur, st)) { ok = 0; break; }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "pre_tokenizer")) {
            if (!hbpe_json_parse_pre_tokenizer(&cur, st)) { ok = 0; break; }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "added_tokens")) {
            if (!hbpe_json_parse_added_tokens(&cur, st)) { ok = 0; break; }
        } else if (hbpe_json_str_eq(&st->tmp, koff, klen, "model")) {
            if (!parse_model(&cur, st)) { ok = 0; break; }
        } else {
            if (!hbpe_json_skip_value(&cur, 0)) { ok = 0; break; }
        }
        hbpe_json_skip_ws(&cur);
        if (cur.p >= cur.end) { ok = 0; break; }
        if (*cur.p == ',') { cur.p++; continue; }
        if (*cur.p == '}') { cur.p++; break; }
        ok = 0;
        break;
    }
    return ok;
}
