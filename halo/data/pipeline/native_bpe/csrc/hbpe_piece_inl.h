#ifndef HBPE_PIECE_INL_H
#define HBPE_PIECE_INL_H
#include "hbpe_ascii_inl.h"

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

#endif
