#include "hbpe_internal.h"

static inline size_t next_gemma_safe_chunk(
    const hbpe_tokenizer_t *tok, const uint8_t *s, size_t pos, size_t len, int is_ascii
) {
    size_t p = pos + 1;
    uint8_t prev = s[pos];
    if (is_ascii) {
        while (p < len) {
            uint8_t cur = s[p];
            if (!((tok->gemma_merge_adj[prev][cur >> 6] >> (cur & 63U)) & 1ULL)) return p;
            prev = cur;
            p++;
        }
        return len;
    }
    while (p < len) {
        uint8_t cur = s[p];
        if (((prev | cur) < 0x80U) && !((tok->gemma_merge_adj[prev][cur >> 6] >> (cur & 63U)) & 1ULL)) {
            return p;
        }
        prev = cur;
        p++;
    }
    return len;
}

static int encode_gemma_chunk(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *chunk,
    size_t clen,
    size_t avail,
    int is_ascii,
    id_vec_t *out
) {
    if (clen == 0) return 1;
    if (clen == 1 && chunk[0] < 0x80U && tok->gemma_ascii_id[chunk[0]] >= 0) {
        return hbpe_emit_single_id(out, tok->gemma_ascii_id[chunk[0]]);
    }
    if (clen <= HBPE_STACK_LIMIT) {
        uint64_t key_or_hash = 0;
        hbpe_cache_slot_t *slot = NULL;
        if (clen <= 8) {
            if (clen == 2 && tok->has_direct_vocab && ((chunk[0] | chunk[1]) < 0x80U)) {
                int32_t did = tok->ascii2_id[((size_t)chunk[0] << 7) | chunk[1]];
                if (did >= 0) return hbpe_emit_single_id(out, did);
                key_or_hash = (uint64_t)chunk[0] | ((uint64_t)chunk[1] << 8);
            } else {
                key_or_hash = hbpe_load_le_up_to_8(chunk, clen, avail);
                if (tok->has_direct_vocab) {
                    int32_t did = hbpe_direct8_lookup(tok, key_or_hash, (uint8_t)clen);
                    if (did >= 0) return hbpe_emit_single_id(out, did);
                }
            }
            slot = &sc->slots[hbpe_short_cache_slot(key_or_hash, clen) & sc->slot_mask];
            if (slot->gen >= sc->gen && slot->key_len == clen && slot->key_or_hash == key_or_hash) {
                return hbpe_cache_emit_hit(sc, slot, out);
            }
        } else {
            if (clen <= 16 && tok->has_direct_vocab) {
                uint64_t lo = hbpe_load_le8(chunk);
                uint64_t hi = hbpe_load_le_up_to_8(chunk + 8, clen - 8U, avail - 8U);
                int32_t did = hbpe_direct16_lookup(tok, lo, hi, (uint8_t)clen);
                if (did >= 0) return hbpe_emit_single_id(out, did);
            }
            key_or_hash = hbpe_hash_bytes(chunk, clen);
            slot = &sc->slots[key_or_hash & sc->slot_mask];
            if (slot->gen == sc->gen && slot->key_len == clen && slot->key_or_hash == key_or_hash &&
                memcmp(sc->arena + slot->key_off, chunk, clen) == 0) {
                return hbpe_cache_emit_hit(sc, slot, out);
            }
        }
        int32_t syms[HBPE_STACK_LIMIT];
        size_t n_syms = 0;
        if (is_ascii) {
            for (size_t i = 0; i < clen; i++) syms[i] = tok->gemma_ascii_id[chunk[i]];
            n_syms = clen;
        } else {
            size_t i = 0;
            while (i < clen) {
                if (chunk[i] < 0x80U) {
                    syms[n_syms++] = tok->gemma_ascii_id[chunk[i++]];
                } else {
                    uint32_t cp = 0;
                    size_t cclen = 0;
                    utf8_decode_unsafe(chunk, i, &cp, &cclen);
                    int32_t cid = hbpe_vocab_lookup(tok, (const char *)(chunk + i), cclen);
                    if (cid >= 0) {
                        syms[n_syms++] = cid;
                    } else {
                        for (size_t k = 0; k < cclen; k++) {
                            syms[n_syms++] = tok->byte_fallback_id[chunk[i + k]];
                        }
                    }
                    i += cclen;
                }
            }
        }
        size_t n_out = hbpe_stack_bpe_merge(tok, syms, n_syms);
        if (!hbpe_id_vec_reserve(out, n_out)) return 0;
        hbpe_memcpy(out->buf + out->len, syms, n_out * sizeof(int32_t));
        out->len += n_out;
        hbpe_cache_store_piece(sc, slot, key_or_hash, chunk, clen, syms, n_out);
        return 1;
    }
    if (!hbpe_scratch_ensure_syms(sc, clen)) return 0;
    size_t n_syms = 0;
    if (is_ascii) {
        for (size_t i = 0; i < clen; i++) sc->sym[i] = tok->gemma_ascii_id[chunk[i]];
        n_syms = clen;
    } else {
        size_t i = 0;
        while (i < clen) {
            if (chunk[i] < 0x80U) {
                sc->sym[n_syms++] = tok->gemma_ascii_id[chunk[i++]];
            } else {
                uint32_t cp = 0;
                size_t cclen = 0;
                utf8_decode_unsafe(chunk, i, &cp, &cclen);
                int32_t cid = hbpe_vocab_lookup(tok, (const char *)(chunk + i), cclen);
                if (cid >= 0) {
                    sc->sym[n_syms++] = cid;
                } else {
                    for (size_t k = 0; k < cclen; k++) {
                        sc->sym[n_syms++] = tok->byte_fallback_id[chunk[i + k]];
                    }
                }
                i += cclen;
            }
        }
    }
    return hbpe_heap_bpe_emit(tok, sc, n_syms, out);
}

int hbpe_encode_gemma_segment(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_ascii,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
) {
    int ig = (int)tok->ignore_merges;
    size_t pos = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
        size_t end;
        if (ig) {
            end = len;
        } else {
            uint8_t b0 = s[pos];
            if (tok->gemma_byte_class[b0] == HBPE_GEMMA_BC_ISOLATED) {
                if (!hbpe_emit_single_id(out, tok->gemma_ascii_id[b0])) return 0;
                pos++;
                continue;
            }
            end = next_gemma_safe_chunk(tok, s, pos, len, is_ascii);
            if (end == pos + 1 && b0 < 0x80U && tok->gemma_ascii_id[b0] >= 0) {
                if (!hbpe_emit_single_id(out, tok->gemma_ascii_id[b0])) return 0;
                pos = end;
                continue;
            }
        }
        if (!encode_gemma_chunk(tok, sc, s + pos, end - pos, len - pos, is_ascii, out)) return 0;
        pos = end;
    }
    return 1;
}

#if defined(__GNUC__) || defined(__clang__)
#define HBPE_COLD_FN __attribute__((noinline, cold))
#else
#define HBPE_COLD_FN
#endif

static HBPE_COLD_FN int heap_push(hbpe_worker_scratch_t *sc, int32_t left, int32_t right, uint32_t rank) {
    if (sc->heap_len == sc->heap_cap) {
        size_t nc = sc->heap_cap ? sc->heap_cap * 2 : 1024;
        if (nc > SIZE_MAX / sizeof(hbpe_heap_node_t)) return 0;
        hbpe_heap_node_t *nh = (hbpe_heap_node_t *)hbpe_realloc(sc->heap, nc * sizeof(hbpe_heap_node_t));
        if (!nh) return 0;
        sc->heap = nh;
        sc->heap_cap = nc;
    }
    uint64_t key = ((uint64_t)rank << 32) | (uint32_t)left;
    size_t idx = sc->heap_len++;
    while (idx > 0) {
        size_t parent = (idx - 1) >> 1;
        if (sc->heap[parent].key <= key) break;
        sc->heap[idx] = sc->heap[parent];
        idx = parent;
    }
    sc->heap[idx] = (hbpe_heap_node_t){key, left, right};
    return 1;
}

static HBPE_COLD_FN hbpe_heap_node_t heap_pop(hbpe_worker_scratch_t *sc) {
    hbpe_heap_node_t top = sc->heap[0];
    hbpe_heap_node_t last = sc->heap[--sc->heap_len];
    if (sc->heap_len > 0) {
        size_t idx = 0;
        for (;;) {
            size_t l = (idx << 1) + 1;
            size_t r = l + 1;
            if (l >= sc->heap_len) break;
            size_t sm = (r < sc->heap_len && sc->heap[r].key < sc->heap[l].key) ? r : l;
            if (last.key <= sc->heap[sm].key) break;
            sc->heap[idx] = sc->heap[sm];
            idx = sm;
        }
        sc->heap[idx] = last;
    }
    return top;
}

HBPE_COLD_FN int hbpe_heap_bpe_emit(const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, size_t n, id_vec_t *out) {
    if (n == 0) return 1;
    if (n == 1) {
        if (!hbpe_id_vec_reserve(out, 1)) return 0;
        out->buf[out->len++] = sc->sym[0];
        return 1;
    }
    sc->heap_len = 0;
    for (size_t i = 0; i < n; i++) {
        sc->prev[i] = (i > 0) ? (int32_t)(i - 1) : -1;
        sc->next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        sc->alive[i] = 1;
    }
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t rank = 0;
        int32_t nid = -1;
        if (hbpe_merges_lookup(tok, sc->sym[i], sc->sym[i + 1], &rank, &nid)) {
            if (!heap_push(sc, (int32_t)i, (int32_t)(i + 1), rank)) return 0;
        }
    }
    while (sc->heap_len > 0) {
        hbpe_heap_node_t top = heap_pop(sc);
        int32_t l = top.left, r = top.right;
        uint32_t exp_rank = (uint32_t)(top.key >> 32);
        if (!sc->alive[l] || !sc->alive[r] || sc->next[l] != r) continue;
        uint32_t cur_rank = 0;
        int32_t nid = -1;
        if (!hbpe_merges_lookup(tok, sc->sym[l], sc->sym[r], &cur_rank, &nid) || cur_rank != exp_rank) continue;

        sc->sym[l] = nid;
        sc->alive[r] = 0;
        int32_t nr = sc->next[r];
        sc->next[l] = nr;
        if (nr >= 0) sc->prev[nr] = l;

        int32_t pl = sc->prev[l];
        if (pl >= 0 && sc->alive[pl]) {
            uint32_t rk = 0;
            int32_t dummy = -1;
            if (hbpe_merges_lookup(tok, sc->sym[pl], sc->sym[l], &rk, &dummy)) {
                if (!heap_push(sc, pl, l, rk)) return 0;
            }
        }
        if (nr >= 0 && sc->alive[nr]) {
            uint32_t rk = 0;
            int32_t dummy = -1;
            if (hbpe_merges_lookup(tok, sc->sym[l], sc->sym[nr], &rk, &dummy)) {
                if (!heap_push(sc, l, nr, rk)) return 0;
            }
        }
    }
    size_t count = 0;
    for (int32_t p = 0; p >= 0; p = sc->next[p]) count++;
    if (!hbpe_id_vec_reserve(out, count)) return 0;
    for (int32_t p = 0; p >= 0; p = sc->next[p]) out->buf[out->len++] = sc->sym[p];
    return 1;
}
