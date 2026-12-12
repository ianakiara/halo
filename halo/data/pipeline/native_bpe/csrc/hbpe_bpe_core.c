#include "hbpe_ascii_inl.h"

/* Ultra-hot ByteLevel fast-path TU (~125 lines, compiled at -O2):
 * Fuses the ASCII-first Mistral/O200K pre-tokenizer + 1B/2B/direct8/direct16/cache-hit
 * lookup into a single tight segment loop (compiled once at -O2 for low compile latency). */

static int encode_bytelevel_piece_hot(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *piece,
    size_t plen,
    size_t avail,
    id_vec_t *out
) {
    if (plen == 1) {
        return hbpe_emit_single_id(out, tok->byte_level_id[piece[0]]);
    }
    if (plen <= HBPE_STACK_LIMIT) {
        uint64_t key_or_hash = 0;
        hbpe_cache_slot_t *slot = NULL;
        int checked_direct = 0;
        if (plen <= 8) {
            if (plen == 2 && tok->has_direct_vocab && ((piece[0] | piece[1]) < 0x80U)) {
                int32_t did = tok->ascii2_id[((size_t)piece[0] << 7) | piece[1]];
                if (did >= 0) return hbpe_emit_single_id(out, did);
                checked_direct = 1;
                key_or_hash = (uint64_t)piece[0] | ((uint64_t)piece[1] << 8);
            } else {
                key_or_hash = hbpe_load_le_up_to_8(piece, plen, avail);
                if (tok->has_direct_vocab) {
                    int32_t did = hbpe_direct8_lookup(tok, key_or_hash, (uint8_t)plen);
                    if (did >= 0) return hbpe_emit_single_id(out, did);
                    checked_direct = 1;
                }
            }
            slot = &sc->slots[hbpe_short_cache_slot(key_or_hash, plen) & sc->slot_mask];
            if (slot->gen >= sc->gen && slot->key_len == plen && slot->key_or_hash == key_or_hash) {
                return hbpe_cache_emit_hit(sc, slot, out);
            }
        } else {
            if (plen <= 16 && tok->has_direct_vocab) {
                uint64_t lo = hbpe_load_le8(piece);
                uint64_t hi = hbpe_load_le_up_to_8(piece + 8, plen - 8U, avail - 8U);
                int32_t did = hbpe_direct16_lookup(tok, lo, hi, (uint8_t)plen);
                if (did >= 0) return hbpe_emit_single_id(out, did);
                checked_direct = 1;
            }
            key_or_hash = hbpe_hash_bytes(piece, plen);
            slot = &sc->slots[key_or_hash & sc->slot_mask];
            if (slot->gen == sc->gen && slot->key_len == plen && slot->key_or_hash == key_or_hash &&
                memcmp(sc->arena + slot->key_off, piece, plen) == 0) {
                return hbpe_cache_emit_hit(sc, slot, out);
            }
        }
        return hbpe_encode_bytelevel_piece_slow(tok, sc, piece, plen, key_or_hash, slot, checked_direct, out);
    }
    return hbpe_encode_bytelevel_piece_slow(tok, sc, piece, plen, 0, NULL, 0, out);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int encode_cl100k_segment_hot(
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

static int encode_segment_hot(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_utf8,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
) {
    hbpe_pretok_t pretok = tok->pretok;
    if (pretok == HBPE_PRETOK_GEMMA_SPACE) {
        return hbpe_encode_gemma_segment(tok, sc, s, len, !is_utf8, cap, row_start, out);
    }
    if (pretok == HBPE_PRETOK_CL100K) {
        return encode_cl100k_segment_hot(tok, sc, s, len, is_utf8, cap, row_start, out);
    }
    int is_o200k = (pretok == HBPE_PRETOK_O200K);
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

int hbpe_encode_ascii_segment(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, size_t row_start, id_vec_t *out
) {
    return encode_segment_hot(tok, sc, s, len, 0, cap, row_start, out);
}

int hbpe_encode_utf8_segment(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, size_t row_start, id_vec_t *out
) {
    return encode_segment_hot(tok, sc, s, len, 1, cap, row_start, out);
}

int hbpe_encode_ascii_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
) {
    if (!sc->slots && !hbpe_scratch_ensure_cache(sc, tok->ignore_merges)) return 0;
    size_t start = out->len;
    if (!encode_segment_hot(tok, sc, s, len, 0, cap, start, out)) return 0;
    return hbpe_finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}

int hbpe_encode_utf8_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
) {
    if (!sc->slots && !hbpe_scratch_ensure_cache(sc, tok->ignore_merges)) return 0;
    size_t start = out->len;
    if (!encode_segment_hot(tok, sc, s, len, 1, cap, start, out)) return 0;
    return hbpe_finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}
