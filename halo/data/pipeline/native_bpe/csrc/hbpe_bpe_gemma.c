#include "hbpe_internal.h"

static int heap_push(hbpe_worker_scratch_t *sc, int32_t left, int32_t right, uint32_t rank) {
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

static hbpe_heap_node_t heap_pop(hbpe_worker_scratch_t *sc) {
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

int hbpe_heap_bpe_emit(const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, size_t n, id_vec_t *out) {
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

static size_t next_gemma_safe_chunk(const hbpe_tokenizer_t *tok, const uint8_t *s, size_t pos, size_t len) {
    size_t p = pos + 1;
    while (p < len) {
        if (s[p] == ' ') {
            uint8_t prev_b = s[p - 1];
            if (prev_b < 0x80U && !tok->gemma_unsafe_prev_byte[prev_b]) {
                int is_multi_space = (p + 1 < len && s[p + 1] == ' ');
                int is_space_2581 = (p + 3 < len && s[p + 1] == 0xE2U && s[p + 2] == 0x96U && s[p + 3] == 0x81U);
                if (!is_multi_space && !is_space_2581) return p;
            }
        }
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
    if (tok->ignore_merges) {
        return encode_gemma_chunk(tok, sc, s, len, len, is_ascii, out);
    }
    size_t pos = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
        size_t end = next_gemma_safe_chunk(tok, s, pos, len);
        if (!encode_gemma_chunk(tok, sc, s + pos, end - pos, len - pos, is_ascii, out)) return 0;
        pos = end;
    }
    return 1;
}

int hbpe_encode_added_split_row(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int is_utf8,
    int64_t cap,
    int32_t eos_id,
    int32_t bfd_truncate,
    id_vec_t *out,
    size_t *out_start,
    size_t *out_count
) {
    if (!sc->slots && !hbpe_scratch_ensure_cache(sc, tok->ignore_merges)) return 0;
    size_t start = out->len;
    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - start) >= cap) break;
        uint8_t b = s[pos];
        if ((tok->fast_flag[b] & HBPE_FF_ADDED) && pos + 1 < len) {
            uint16_t pair = (uint16_t)(((uint16_t)b << 8) | s[pos + 1]);
            if ((tok->pair_bloom[pair >> 6] >> (pair & 63U)) & 1ULL) {
                size_t mlen = 0;
                int32_t mid = -1;
                uint8_t mflags = 0;
                if (hbpe_match_added_token_best(tok, s, len, pos, &mlen, &mid, &mflags) == 1) {
                    if (pos > seg_start) {
                        int ok = is_utf8
                            ? hbpe_encode_utf8_segment(tok, sc, s + seg_start, pos - seg_start, cap, start, out)
                            : hbpe_encode_ascii_segment(tok, sc, s + seg_start, pos - seg_start, cap, start, out);
                        if (!ok) return 0;
                        if (cap >= 0 && (int64_t)(out->len - start) >= cap) break;
                    }
                    if (!hbpe_id_vec_reserve(out, 1)) return 0;
                    out->buf[out->len++] = mid;
                    pos += mlen;
                    seg_start = pos;
                    continue;
                }
            }
        }
        pos++;
    }
    if (seg_start < len && (cap < 0 || (int64_t)(out->len - start) < cap)) {
        int ok = is_utf8
            ? hbpe_encode_utf8_segment(tok, sc, s + seg_start, len - seg_start, cap, start, out)
            : hbpe_encode_ascii_segment(tok, sc, s + seg_start, len - seg_start, cap, start, out);
        if (!ok) return 0;
    }
    return hbpe_finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}
