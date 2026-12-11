#include "hbpe_internal.h"

int hbpe_merges_lookup(
    const hbpe_tokenizer_t *tok, int32_t left, int32_t right, uint32_t *out_rank, int32_t *out_merged
) {
    if (!tok->merges_ht) return 0;
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    size_t idx = (size_t)hbpe_hash_pair(left, right) & tok->merges_ht_mask;
    for (;;) {
        const hbpe_merge_slot_t *slot = &tok->merges_ht[idx];
        if (slot->merged_id < 0) return 0;
        if (slot->key == key) {
            *out_rank = slot->rank;
            *out_merged = slot->merged_id;
            return 1;
        }
        idx = (idx + 1) & tok->merges_ht_mask;
    }
}

int hbpe_scratch_init(hbpe_worker_scratch_t *sc) {
    memset(sc, 0, sizeof(*sc));
    sc->gen = 1;
    return 1;
}

int hbpe_scratch_ensure_cache(hbpe_worker_scratch_t *sc, uint8_t has_direct_vocab) {
    if (sc->slots) return 1;
    uint32_t nslots = has_direct_vocab ? HBPE_DIRECT_CACHE_SLOTS : HBPE_CACHE_SLOTS;
    uint32_t arena_cap = has_direct_vocab ? HBPE_DIRECT_CACHE_ARENA_BYTES : HBPE_CACHE_ARENA_BYTES;
    sc->slots = (hbpe_cache_slot_t *)hbpe_calloc(nslots, sizeof(hbpe_cache_slot_t));
    sc->arena = (uint8_t *)hbpe_malloc(arena_cap);
    if (!sc->slots || !sc->arena) {
        free(sc->slots);
        free(sc->arena);
        sc->slots = NULL;
        sc->arena = NULL;
        return 0;
    }
    sc->slot_mask = nslots - 1U;
    sc->arena_cap = arena_cap;
    return 1;
}

void hbpe_scratch_free(hbpe_worker_scratch_t *sc) {
    free(sc->slots);
    free(sc->arena);
    free(sc->sym);
    free(sc->prev);
    free(sc->next);
    free(sc->alive);
    free(sc->heap);
}

int hbpe_scratch_ensure_syms(hbpe_worker_scratch_t *sc, size_t n) {
    if (n <= sc->sym_cap) return 1;
    size_t nc = sc->sym_cap ? sc->sym_cap : 1024;
    while (nc < n) {
        if (nc > SIZE_MAX / 2) return 0;
        nc *= 2;
    }
    int32_t *ns = (int32_t *)hbpe_realloc(sc->sym, nc * sizeof(int32_t));
    int32_t *np = (int32_t *)hbpe_realloc(sc->prev, nc * sizeof(int32_t));
    int32_t *nn = (int32_t *)hbpe_realloc(sc->next, nc * sizeof(int32_t));
    uint8_t *na = (uint8_t *)hbpe_realloc(sc->alive, nc * sizeof(uint8_t));
    if (!ns || !np || !nn || !na) {
        if (ns) sc->sym = ns;
        if (np) sc->prev = np;
        if (nn) sc->next = nn;
        if (na) sc->alive = na;
        return 0;
    }
    sc->sym = ns; sc->prev = np; sc->next = nn; sc->alive = na;
    sc->sym_cap = nc;
    return 1;
}

size_t hbpe_stack_bpe_merge(const hbpe_tokenizer_t *tok, int32_t *syms, size_t n) {
    if (n <= 1) return n;
    uint32_t ranks[HBPE_STACK_LIMIT];
    int32_t mids[HBPE_STACK_LIMIT];
    for (size_t i = 0; i < n - 1; i++) {
        uint32_t rank = UINT32_MAX;
        int32_t new_id = -1;
        if (!hbpe_merges_lookup(tok, syms[i], syms[i + 1], &rank, &new_id)) rank = UINT32_MAX;
        ranks[i] = rank;
        mids[i] = new_id;
    }
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = SIZE_MAX;
        for (size_t i = 0; i < n - 1; i++) {
            if (ranks[i] < best_rank) {
                best_rank = ranks[i];
                best_pos = i;
            }
        }
        if (best_pos == SIZE_MAX) break;
        syms[best_pos] = mids[best_pos];
        for (size_t i = best_pos + 1; i < n - 1; i++) syms[i] = syms[i + 1];
        for (size_t i = best_pos; i + 2 < n; i++) {
            ranks[i] = ranks[i + 1];
            mids[i] = mids[i + 1];
        }
        n--;
        if (best_pos > 0) {
            uint32_t rank = UINT32_MAX;
            int32_t new_id = -1;
            if (!hbpe_merges_lookup(tok, syms[best_pos - 1], syms[best_pos], &rank, &new_id)) rank = UINT32_MAX;
            ranks[best_pos - 1] = rank;
            mids[best_pos - 1] = new_id;
        }
        if (best_pos + 1 < n) {
            uint32_t rank = UINT32_MAX;
            int32_t new_id = -1;
            if (!hbpe_merges_lookup(tok, syms[best_pos], syms[best_pos + 1], &rank, &new_id)) rank = UINT32_MAX;
            ranks[best_pos] = rank;
            mids[best_pos] = new_id;
        }
    }
    return n;
}

void hbpe_cache_store_piece(
    hbpe_worker_scratch_t *sc,
    hbpe_cache_slot_t *slot,
    uint64_t key_or_hash,
    const uint8_t *piece,
    size_t plen,
    const int32_t *syms,
    size_t n_out
) {
    if (plen <= 8 && n_out <= 2) {
        uint32_t second_id = (n_out == 2) ? (uint32_t)syms[1] : 0U;
        *slot = (hbpe_cache_slot_t){key_or_hash, UINT32_MAX, second_id, (uint16_t)plen, (uint16_t)n_out, (uint32_t)syms[0]};
        return;
    }
    size_t kbytes = (plen <= 8) ? 0U : ((plen + 3U) & ~3U);
    size_t obytes = (n_out == 1) ? 0U : (n_out * sizeof(int32_t));
    size_t need = kbytes + obytes;
    if (need > sc->arena_cap) return;
    if ((size_t)sc->arena_used + need > sc->arena_cap) {
        sc->gen++;
        if (sc->gen == UINT32_MAX) {
            memset(sc->slots, 0, ((size_t)sc->slot_mask + 1U) * sizeof(hbpe_cache_slot_t));
            sc->gen = 1;
        }
        sc->arena_used = 0;
    }
    uint32_t koff = 0;
    if (plen > 8) {
        koff = sc->arena_used;
        memcpy(sc->arena + koff, piece, plen);
        sc->arena_used = koff + (uint32_t)kbytes;
    }
    uint32_t ooff = (uint32_t)syms[0];
    if (n_out > 1) {
        ooff = sc->arena_used;
        hbpe_memcpy(sc->arena + ooff, syms, obytes);
        sc->arena_used = ooff + (uint32_t)obytes;
    }
    *slot = (hbpe_cache_slot_t){key_or_hash, sc->gen, koff, (uint16_t)plen, (uint16_t)n_out, ooff};
}

int hbpe_encode_bytelevel_piece_slow(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *piece,
    size_t plen,
    uint64_t key_or_hash,
    hbpe_cache_slot_t *slot,
    int checked_direct,
    id_vec_t *out
) {
    if (plen <= HBPE_STACK_LIMIT) {
        int32_t syms[HBPE_STACK_LIMIT];
        size_t n_out = 0;
        int matched_whole = 0;
        if (tok->ignore_merges && !checked_direct && (!tok->has_direct_vocab || plen <= tok->max_raw_vocab_len)) {
            char bl[HBPE_STACK_LIMIT * 2];
            size_t bl_len = 0;
            for (size_t i = 0; i < plen; i++) {
                uint8_t b = piece[i];
                uint8_t l = tok->byte_level_len[b];
                bl[bl_len++] = (char)tok->byte_level_utf8[b][0];
                if (l == 2) bl[bl_len++] = (char)tok->byte_level_utf8[b][1];
            }
            int32_t whole_id = hbpe_vocab_lookup(tok, bl, bl_len);
            if (whole_id >= 0) {
                syms[0] = whole_id;
                n_out = 1;
                matched_whole = 1;
            }
        }
        if (!matched_whole) {
            for (size_t i = 0; i < plen; i++) syms[i] = tok->byte_level_id[piece[i]];
            n_out = hbpe_stack_bpe_merge(tok, syms, plen);
        }
        if (!hbpe_id_vec_reserve(out, n_out)) return 0;
        hbpe_memcpy(out->buf + out->len, syms, n_out * sizeof(int32_t));
        out->len += n_out;
        hbpe_cache_store_piece(sc, slot, key_or_hash, piece, plen, syms, n_out);
        return 1;
    }

    if (tok->ignore_merges && (!tok->has_direct_vocab || plen <= tok->max_raw_vocab_len)) {
        char *bl = (char *)hbpe_malloc(plen * 2);
        if (!bl) return 0;
        size_t bl_len = 0;
        for (size_t i = 0; i < plen; i++) {
            uint8_t b = piece[i];
            uint8_t l = tok->byte_level_len[b];
            bl[bl_len++] = (char)tok->byte_level_utf8[b][0];
            if (l == 2) bl[bl_len++] = (char)tok->byte_level_utf8[b][1];
        }
        int32_t whole_id = hbpe_vocab_lookup(tok, bl, bl_len);
        free(bl);
        if (whole_id >= 0) {
            return hbpe_emit_single_id(out, whole_id);
        }
    }
    if (!hbpe_scratch_ensure_syms(sc, plen)) return 0;
    for (size_t i = 0; i < plen; i++) sc->sym[i] = tok->byte_level_id[piece[i]];
    return hbpe_heap_bpe_emit(tok, sc, plen, out);
}
