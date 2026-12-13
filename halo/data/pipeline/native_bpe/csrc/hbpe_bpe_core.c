#define HBPE_SKIP_CL100K_ASCII
#include "hbpe_piece_inl.h"

#if defined(__GNUC__) && !defined(__clang__)
#define HBPE_SINGLE_COPY __attribute__((noinline, noclone))
#elif defined(__GNUC__) || defined(__clang__)
#define HBPE_SINGLE_COPY __attribute__((noinline))
#else
#define HBPE_SINGLE_COPY
#endif

/* Single compiled Mistral/O200K segment loop (noinline/noclone stops GCC -O2 from cloning it 4x). */
HBPE_SINGLE_COPY
int hbpe_encode_mistral_segment_hot(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_utf8,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
) {
    int is_o200k = (tok->pretok == HBPE_PRETOK_O200K);
    size_t pos = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
        size_t end = hbpe_next_piece_mistral_ascii_core(s, pos, len, is_o200k, is_utf8);
        if (is_utf8 && !end) end = hbpe_next_piece_mistral_or_o200k_utf8_slow(s, pos, len, is_o200k);
        if (!encode_bytelevel_piece_hot(tok, sc, s + pos, end - pos, len - pos, out)) return 0;
        pos = end;
    }
    return 1;
}

static inline int dispatch_segment(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int is_utf8, int64_t cap, size_t row_start, id_vec_t *out
) {
    hbpe_pretok_t pretok = tok->pretok;
    if (pretok == HBPE_PRETOK_GEMMA_SPACE) {
        return hbpe_encode_gemma_segment(tok, sc, s, len, !is_utf8, cap, row_start, out);
    }
    if (pretok == HBPE_PRETOK_CL100K) {
        return hbpe_encode_cl100k_segment_hot(tok, sc, s, len, is_utf8, cap, row_start, out);
    }
    return hbpe_encode_mistral_segment_hot(tok, sc, s, len, is_utf8, cap, row_start, out);
}

int hbpe_encode_ascii_segment(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, size_t row_start, id_vec_t *out
) {
    return dispatch_segment(tok, sc, s, len, 0, cap, row_start, out);
}

int hbpe_encode_utf8_segment(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, size_t row_start, id_vec_t *out
) {
    return dispatch_segment(tok, sc, s, len, 1, cap, row_start, out);
}

int hbpe_encode_ascii_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
) {
    if (!sc->slots && !hbpe_scratch_ensure_cache(sc, (uint8_t)(tok->ignore_merges && tok->has_direct_vocab))) return 0;
    size_t start = out->len;
    if (!dispatch_segment(tok, sc, s, len, 0, cap, start, out)) return 0;
    return hbpe_finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}

int hbpe_encode_utf8_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
) {
    if (!sc->slots && !hbpe_scratch_ensure_cache(sc, (uint8_t)(tok->ignore_merges && tok->has_direct_vocab))) return 0;
    size_t start = out->len;
    if (!dispatch_segment(tok, sc, s, len, 1, cap, start, out)) return 0;
    return hbpe_finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}
