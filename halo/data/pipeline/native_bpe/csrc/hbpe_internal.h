#ifndef HBPE_INTERNAL_H
#define HBPE_INTERNAL_H

#include "hbpe_common.h"

#define HBPE_SWAR_HI   0x8080808080808080ULL
#define HBPE_SWAR_ONES 0x0101010101010101ULL
#define HBPE_SWAR_LT   0x3C3C3C3C3C3C3C3CULL
#define HBPE_SWAR_LB   0x5B5B5B5B5B5B5B5BULL

static inline int hbpe_ascii_is_lower(uint8_t c) { return (uint8_t)(c - (uint8_t)'a') < 26U; }
static inline int hbpe_ascii_is_upper(uint8_t c) { return (uint8_t)(c - (uint8_t)'A') < 26U; }
static inline int hbpe_ascii_is_alpha(uint8_t c) { return (uint8_t)((c | 0x20U) - (uint8_t)'a') < 26U; }
static inline int hbpe_ascii_is_digit(uint8_t c) { return (uint8_t)(c - (uint8_t)'0') < 10U; }
static inline int hbpe_ascii_is_ws(uint8_t c) { return c == ' ' || (uint8_t)(c - (uint8_t)'\t') < 5U; }
static inline int hbpe_ascii_is_rn(uint8_t c) { return c == '\r' || c == '\n'; }
static inline int hbpe_ascii_is_punct(uint8_t c) {
    return c < 0x80U && !hbpe_ascii_is_ws(c) && !hbpe_ascii_is_alpha(c) && !hbpe_ascii_is_digit(c);
}

static inline int hbpe_emit_single_id(id_vec_t *out, int32_t id) {
    if (out->len < out->cap || hbpe_id_vec_reserve(out, 1)) {
        out->buf[out->len++] = id;
        return 1;
    }
    return 0;
}

static inline int hbpe_cache_emit_hit(hbpe_worker_scratch_t *sc, const hbpe_cache_slot_t *slot, id_vec_t *out) {
    if (slot->out_count == 1) {
        if (out->len < out->cap || hbpe_id_vec_reserve(out, 1)) {
            out->buf[out->len++] = (int32_t)slot->out_off;
            return 1;
        }
        return 0;
    }
    if (slot->key_len <= 8 && slot->out_count == 2) {
        if ((out->cap - out->len >= 2) || hbpe_id_vec_reserve(out, 2)) {
            out->buf[out->len++] = (int32_t)slot->out_off;
            out->buf[out->len++] = (int32_t)slot->key_off;
            return 1;
        }
        return 0;
    }
    if (!hbpe_id_vec_reserve(out, slot->out_count)) return 0;
    hbpe_memcpy(out->buf + out->len, sc->arena + slot->out_off, (size_t)slot->out_count * sizeof(int32_t));
    out->len += slot->out_count;
    return 1;
}

static inline int hbpe_finish_row_tokens(
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t start, size_t *out_start, size_t *out_count
) {
    size_t ntoks = out->len - start;
    int append_eos_now = (eos_id >= 0);
    if (bfd_truncate && cap >= 0) {
        if (ntoks >= (size_t)cap) {
            ntoks = (size_t)cap;
            out->len = start + ntoks;
            append_eos_now = 0;
        }
    } else if (cap >= 0 && ntoks > (size_t)cap) {
        ntoks = (size_t)cap;
        out->len = start + ntoks;
    }
    if (append_eos_now) {
        if (!hbpe_id_vec_reserve(out, 1)) return 0;
        out->buf[out->len++] = eos_id;
        ntoks++;
    }
    *out_start = start;
    *out_count = ntoks;
    return 1;
}

/* Split-TU internal symbols (hbpe_pretok_utf8.c) */
size_t hbpe_next_piece_mistral_or_o200k_utf8_slow(const uint8_t *s, size_t i, size_t len, int is_o200k);

/* Split-TU internal symbols (hbpe_bpe_core.c, hbpe_bpe_merge.c, hbpe_bpe_gemma.c) */
int hbpe_scratch_ensure_cache(hbpe_worker_scratch_t *sc, uint8_t has_direct_vocab);
int hbpe_scratch_ensure_syms(hbpe_worker_scratch_t *sc, size_t n);
int hbpe_merges_lookup(
    const hbpe_tokenizer_t *tok, int32_t left, int32_t right, uint32_t *out_rank, int32_t *out_merged
);
size_t hbpe_stack_bpe_merge(const hbpe_tokenizer_t *tok, int32_t *syms, size_t n);
void hbpe_cache_store_piece(
    hbpe_worker_scratch_t *sc,
    hbpe_cache_slot_t *slot,
    uint64_t key_or_hash,
    const uint8_t *piece,
    size_t plen,
    const int32_t *syms,
    size_t n_out
);
int hbpe_encode_bytelevel_piece_slow(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *piece,
    size_t plen,
    uint64_t key_or_hash,
    hbpe_cache_slot_t *slot,
    int checked_direct,
    id_vec_t *out
);
int hbpe_heap_bpe_emit(const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, size_t n, id_vec_t *out);
int hbpe_encode_mistral_segment_hot(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_utf8,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
);
int hbpe_encode_cl100k_segment_hot(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_utf8,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
);
int hbpe_encode_gemma_segment(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_ascii,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
);
int hbpe_encode_ascii_segment(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
);
int hbpe_encode_utf8_segment(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
);

/* Split-TU internal symbols (hbpe_json_lex.c, hbpe_json_meta.c, hbpe_json_parse.c) */
typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    char *err;
    size_t err_cap;
} hbpe_json_cur_t;

static inline void hbpe_json_skip_ws(hbpe_json_cur_t *c) {
    while (c->p < c->end) {
        uint8_t ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            c->p++;
        } else {
            break;
        }
    }
}

static inline int hbpe_json_str_eq(const hbpe_str_buf_t *b, uint32_t off, uint32_t len, const char *lit) {
    size_t n = strlen(lit);
    return len == n && (n == 0 || memcmp(b->buf + off, lit, n) == 0);
}

void hbpe_json_set_err(hbpe_json_cur_t *c, const char *msg);
int hbpe_json_expect_char(hbpe_json_cur_t *c, uint8_t ch);
int hbpe_json_parse_string_into(hbpe_json_cur_t *c, hbpe_str_buf_t *dst, uint32_t *out_off, uint32_t *out_len);
int hbpe_json_skip_value(hbpe_json_cur_t *c, int depth);
int hbpe_json_parse_bool(hbpe_json_cur_t *c, uint8_t *out);
int hbpe_json_parse_null(hbpe_json_cur_t *c);
int hbpe_json_parse_int64(hbpe_json_cur_t *c, int64_t *out);

int hbpe_json_parse_normalizer(hbpe_json_cur_t *c, hbpe_parse_state_t *st);
int hbpe_json_parse_pre_tokenizer(hbpe_json_cur_t *c, hbpe_parse_state_t *st);
int hbpe_json_parse_added_tokens(hbpe_json_cur_t *c, hbpe_parse_state_t *st);

/* Split-TU internal symbols (hbpe_json_build.c, hbpe_direct_verify.c) */
size_t hbpe_table_pow2(size_t count);
int hbpe_decode_bytelevel_raw(
    const int16_t inv_cp[512], const uint8_t *s, size_t slen, uint8_t raw16[16], size_t *out_rlen
);
int hbpe_build_verified_direct_vocab(hbpe_tokenizer_t *tok, const hbpe_parse_state_t *st, int32_t num_threads);

#endif /* HBPE_INTERNAL_H */
