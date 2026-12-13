#define HBPE_SKIP_MISTRAL_ASCII
#include "hbpe_piece_inl.h"

int hbpe_encode_cl100k_segment_hot(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_utf8,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
) {
    size_t pos = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
        size_t end = hbpe_next_piece_cl100k_ascii_core(s, pos, len, is_utf8);
        if (is_utf8 && !end) end = hbpe_next_piece_cl100k_utf8(s, pos, len);
        if (!encode_bytelevel_piece_hot(tok, sc, s + pos, end - pos, len - pos, out)) return 0;
        pos = end;
    }
    return 1;
}
