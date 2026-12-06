#include "hbpe_common.h"

static inline int hbpe_merges_lookup(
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
    sc->slots = (hbpe_cache_slot_t *)hbpe_calloc(HBPE_CACHE_SLOTS, sizeof(hbpe_cache_slot_t));
    sc->arena = (uint8_t *)hbpe_malloc(HBPE_CACHE_ARENA_BYTES);
    sc->gen = 1;
    return (sc->slots && sc->arena) ? 1 : 0;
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

static int scratch_ensure_syms(hbpe_worker_scratch_t *sc, size_t n) {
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

static size_t stack_bpe_merge(const hbpe_tokenizer_t *tok, int32_t *syms, size_t n) {
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = SIZE_MAX;
        int32_t best_new_id = -1;
        for (size_t i = 0; i < n - 1; i++) {
            uint32_t rank = 0;
            int32_t new_id = -1;
            if (hbpe_merges_lookup(tok, syms[i], syms[i + 1], &rank, &new_id)) {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_pos = i;
                    best_new_id = new_id;
                }
            }
        }
        if (best_pos == SIZE_MAX) break;
        syms[best_pos] = best_new_id;
        for (size_t i = best_pos + 1; i < n - 1; i++) syms[i] = syms[i + 1];
        n--;
    }
    return n;
}

static int heap_bpe_emit(const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, size_t n, id_vec_t *out) {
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

static inline void cache_store_piece(
    hbpe_worker_scratch_t *sc,
    hbpe_cache_slot_t *slot,
    uint64_t key_or_hash,
    const uint8_t *piece,
    size_t plen,
    const int32_t *syms,
    size_t n_out
) {
    if (plen <= 8 && n_out == 1) {
        *slot = (hbpe_cache_slot_t){key_or_hash, sc->gen, 0, (uint16_t)plen, 1, (uint32_t)syms[0]};
        return;
    }
    size_t kbytes = (plen <= 8) ? 0U : ((plen + 3U) & ~3U);
    size_t obytes = (n_out == 1) ? 0U : (n_out * sizeof(int32_t));
    size_t need = kbytes + obytes;
    if (need > HBPE_CACHE_ARENA_BYTES) return;
    if ((size_t)sc->arena_used + need > HBPE_CACHE_ARENA_BYTES) {
        sc->gen++;
        if (sc->gen == 0) {
            memset(sc->slots, 0, HBPE_CACHE_SLOTS * sizeof(hbpe_cache_slot_t));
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

static inline int cache_emit_hit(hbpe_worker_scratch_t *sc, const hbpe_cache_slot_t *slot, id_vec_t *out) {
    if (slot->out_count == 1) {
        if (out->len < out->cap || hbpe_id_vec_reserve(out, 1)) {
            out->buf[out->len++] = (int32_t)slot->out_off;
            return 1;
        }
        return 0;
    }
    if (!hbpe_id_vec_reserve(out, slot->out_count)) return 0;
    hbpe_memcpy(out->buf + out->len, sc->arena + slot->out_off, (size_t)slot->out_count * sizeof(int32_t));
    out->len += slot->out_count;
    return 1;
}

static int encode_bytelevel_piece(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *piece, size_t plen, id_vec_t *out
) {
    if (plen == 1) {
        if (out->len < out->cap || hbpe_id_vec_reserve(out, 1)) {
            out->buf[out->len++] = tok->byte_level_id[piece[0]];
            return 1;
        }
        return 0;
    }
    if (plen <= HBPE_STACK_LIMIT) {
        uint64_t key_or_hash = 0;
        hbpe_cache_slot_t *slot = NULL;
        if (plen <= 8) {
            memcpy(&key_or_hash, piece, plen);
            uint64_t h = (key_or_hash ^ ((uint64_t)plen << 56)) * 0x9e3779b97f4a7c15ULL;
            h ^= h >> 32;
            slot = &sc->slots[h & (HBPE_CACHE_SLOTS - 1)];
            if (slot->gen == sc->gen && slot->key_len == plen && slot->key_or_hash == key_or_hash) {
                return cache_emit_hit(sc, slot, out);
            }
        } else {
            key_or_hash = hbpe_hash_bytes(piece, plen);
            slot = &sc->slots[key_or_hash & (HBPE_CACHE_SLOTS - 1)];
            if (slot->gen == sc->gen && slot->key_len == plen && slot->key_or_hash == key_or_hash &&
                memcmp(sc->arena + slot->key_off, piece, plen) == 0) {
                return cache_emit_hit(sc, slot, out);
            }
        }

        int32_t syms[HBPE_STACK_LIMIT];
        size_t n_out = 0;
        int matched_whole = 0;
        if (tok->ignore_merges) {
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
            n_out = stack_bpe_merge(tok, syms, plen);
        }

        if (!hbpe_id_vec_reserve(out, n_out)) return 0;
        hbpe_memcpy(out->buf + out->len, syms, n_out * sizeof(int32_t));
        out->len += n_out;
        cache_store_piece(sc, slot, key_or_hash, piece, plen, syms, n_out);
        return 1;
    }

    if (tok->ignore_merges) {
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
            if (!hbpe_id_vec_reserve(out, 1)) return 0;
            out->buf[out->len++] = whole_id;
            return 1;
        }
    }
    if (!scratch_ensure_syms(sc, plen)) return 0;
    for (size_t i = 0; i < plen; i++) sc->sym[i] = tok->byte_level_id[piece[i]];
    return heap_bpe_emit(tok, sc, plen, out);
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
    int is_ascii,
    id_vec_t *out
) {
    if (clen == 1 && is_ascii) {
        if (!hbpe_id_vec_reserve(out, 1)) return 0;
        out->buf[out->len++] = tok->gemma_ascii_id[chunk[0]];
        return 1;
    }
    if (clen <= HBPE_STACK_LIMIT) {
        uint64_t key_or_hash = 0;
        hbpe_cache_slot_t *slot = NULL;
        if (clen <= 8) {
            memcpy(&key_or_hash, chunk, clen);
            uint64_t h = (key_or_hash ^ ((uint64_t)clen << 56)) * 0x9e3779b97f4a7c15ULL;
            h ^= h >> 32;
            slot = &sc->slots[h & (HBPE_CACHE_SLOTS - 1)];
            if (slot->gen == sc->gen && slot->key_len == clen && slot->key_or_hash == key_or_hash) {
                return cache_emit_hit(sc, slot, out);
            }
        } else {
            key_or_hash = hbpe_hash_bytes(chunk, clen);
            slot = &sc->slots[key_or_hash & (HBPE_CACHE_SLOTS - 1)];
            if (slot->gen == sc->gen && slot->key_len == clen && slot->key_or_hash == key_or_hash &&
                memcmp(sc->arena + slot->key_off, chunk, clen) == 0) {
                return cache_emit_hit(sc, slot, out);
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
        size_t n_out = stack_bpe_merge(tok, syms, n_syms);
        if (!hbpe_id_vec_reserve(out, n_out)) return 0;
        hbpe_memcpy(out->buf + out->len, syms, n_out * sizeof(int32_t));
        out->len += n_out;
        cache_store_piece(sc, slot, key_or_hash, chunk, clen, syms, n_out);
        return 1;
    }
    if (!scratch_ensure_syms(sc, clen)) return 0;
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
    return heap_bpe_emit(tok, sc, n_syms, out);
}

static int finish_row_tokens(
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

static int encode_ascii_segment(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
) {
    if (tok->pretok == HBPE_PRETOK_GEMMA_SPACE) {
        if (tok->ignore_merges) {
            return encode_gemma_chunk(tok, sc, s, len, 1, out);
        }
        size_t pos = 0;
        while (pos < len) {
            if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
            size_t end = next_gemma_safe_chunk(tok, s, pos, len);
            if (!encode_gemma_chunk(tok, sc, s + pos, end - pos, 1, out)) return 0;
            pos = end;
        }
        return 1;
    }
    size_t pos = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
        size_t end = (tok->pretok == HBPE_PRETOK_CL100K)
            ? hbpe_next_piece_cl100k(s, pos, len)
            : hbpe_next_piece_mistral_or_o200k(s, pos, len, tok->pretok == HBPE_PRETOK_O200K);
        if (!encode_bytelevel_piece(tok, sc, s + pos, end - pos, out)) return 0;
        pos = end;
    }
    return 1;
}

static int encode_utf8_segment(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int64_t cap,
    size_t row_start,
    id_vec_t *out
) {
    if (tok->pretok == HBPE_PRETOK_GEMMA_SPACE) {
        if (tok->ignore_merges) {
            return encode_gemma_chunk(tok, sc, s, len, 0, out);
        }
        size_t pos = 0;
        while (pos < len) {
            if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
            size_t end = next_gemma_safe_chunk(tok, s, pos, len);
            if (!encode_gemma_chunk(tok, sc, s + pos, end - pos, 0, out)) return 0;
            pos = end;
        }
        return 1;
    }
    size_t pos = 0;
    while (pos < len) {
        if (cap >= 0 && (int64_t)(out->len - row_start) >= cap) break;
        size_t end = (tok->pretok == HBPE_PRETOK_CL100K)
            ? hbpe_next_piece_cl100k_utf8(s, pos, len)
            : hbpe_next_piece_mistral_or_o200k_utf8(s, pos, len, tok->pretok == HBPE_PRETOK_O200K);
        if (!encode_bytelevel_piece(tok, sc, s + pos, end - pos, out)) return 0;
        pos = end;
    }
    return 1;
}

int hbpe_encode_ascii_row(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int64_t cap,
    int32_t eos_id,
    int32_t bfd_truncate,
    id_vec_t *out,
    size_t *out_start,
    size_t *out_count
) {
    size_t start = out->len;
    if (!encode_ascii_segment(tok, sc, s, len, cap, start, out)) return 0;
    return finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}

int hbpe_encode_utf8_row(
    const hbpe_tokenizer_t *tok,
    hbpe_worker_scratch_t *sc,
    const uint8_t *s,
    size_t len,
    int64_t cap,
    int32_t eos_id,
    int32_t bfd_truncate,
    id_vec_t *out,
    size_t *out_start,
    size_t *out_count
) {
    size_t start = out->len;
    if (!encode_utf8_segment(tok, sc, s, len, cap, start, out)) return 0;
    return finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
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
                            ? encode_utf8_segment(tok, sc, s + seg_start, pos - seg_start, cap, start, out)
                            : encode_ascii_segment(tok, sc, s + seg_start, pos - seg_start, cap, start, out);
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
            ? encode_utf8_segment(tok, sc, s + seg_start, len - seg_start, cap, start, out)
            : encode_ascii_segment(tok, sc, s + seg_start, len - seg_start, cap, start, out);
        if (!ok) return 0;
    }
    return finish_row_tokens(cap, eos_id, bfd_truncate, out, start, out_start, out_count);
}
