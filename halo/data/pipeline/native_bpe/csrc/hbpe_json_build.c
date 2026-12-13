#include "hbpe_internal.h"

static size_t hbpe_next_pow2(size_t v) {
    size_t p = 16;
    while (p < v) {
        if (p > SIZE_MAX / 2) return 0;
        p <<= 1;
    }
    return p;
}

size_t hbpe_table_pow2(size_t count) {
    if (count > (SIZE_MAX - 16U) / 2U) return 0;
    return hbpe_next_pow2(count + (count >> 1) + 16U);
}

/* Decode a ByteLevel UTF-8 vocab token back to raw bytes.
 * Writes up to 16 raw bytes into raw16 and always returns the full raw byte length in *out_rlen.
 * Returns 0 if the string contains any byte sequence outside the 256-entry ByteLevel image. */
int hbpe_decode_bytelevel_raw(
    const int16_t inv_cp[512], const uint8_t *s, size_t slen, uint8_t raw16[16], size_t *out_rlen
) {
    size_t i = 0;
    size_t o = 0;
    while (i < slen) {
        uint8_t b0 = s[i];
        uint32_t cp;
        if (b0 < 0x80U) {
            cp = b0;
            i += 1;
        } else if (b0 >= 0xC2U && b0 <= 0xC5U && i + 1 < slen && (s[i + 1] & 0xC0U) == 0x80U) {
            cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(s[i + 1] & 0x3FU);
            i += 2;
        } else {
            return 0;
        }
        if (cp >= 512U || inv_cp[cp] < 0) return 0;
        if (o < 16U) raw16[o] = (uint8_t)inv_cp[cp];
        o++;
    }
    *out_rlen = o;
    return 1;
}

static int hbpe_build_direct_vocab(hbpe_tokenizer_t *tok, const hbpe_parse_state_t *st) {
    int16_t inv_cp[512];
    for (int i = 0; i < 512; i++) inv_cp[i] = -1;
    for (int b = 0; b < 256; b++) {
        uint32_t cp;
        if (tok->byte_level_len[b] == 1) {
            cp = tok->byte_level_utf8[b][0];
        } else {
            cp = ((uint32_t)(tok->byte_level_utf8[b][0] & 0x1FU) << 6) |
                 (uint32_t)(tok->byte_level_utf8[b][1] & 0x3FU);
        }
        inv_cp[cp] = (int16_t)b;
    }

    size_t n8 = 0;
    size_t n16 = 0;
    size_t max_raw = 0;
    uint8_t raw16[16];
    for (size_t i = 0; i < st->vocab_len; i++) {
        const uint8_t *vs = (const uint8_t *)(tok->vocab_arena + st->vocab[i].off);
        size_t rlen = 0;
        if (!hbpe_decode_bytelevel_raw(inv_cp, vs, st->vocab[i].len, raw16, &rlen)) continue;
        if (rlen > max_raw) max_raw = rlen;
        if (rlen == 2U && ((raw16[0] | raw16[1]) < 0x80U)) continue;
        if (rlen >= 2U && rlen <= 8U) n8++;
        else if (rlen >= 9U && rlen <= 16U) n16++;
    }

    size_t cap8 = hbpe_table_pow2(n8);
    size_t cap16 = hbpe_table_pow2(n16);
    if (!cap8 || !cap16) return 0;
    tok->ascii2_id = (int32_t *)hbpe_malloc(HBPE_ASCII2_SLOTS * sizeof(int32_t));
    tok->direct8 = (hbpe_direct8_slot_t *)hbpe_calloc(cap8, sizeof(hbpe_direct8_slot_t));
    tok->direct16 = (hbpe_direct16_slot_t *)hbpe_calloc(cap16, sizeof(hbpe_direct16_slot_t));
    if (!tok->ascii2_id || !tok->direct8 || !tok->direct16) return 0;
    for (size_t i = 0; i < HBPE_ASCII2_SLOTS; i++) tok->ascii2_id[i] = -1;
    tok->direct8_mask = cap8 - 1U;
    tok->direct8_shift = (uint8_t)(64U - hbpe_ctz64((uint64_t)cap8));
    tok->direct16_mask = cap16 - 1U;
    tok->direct16_shift = (uint8_t)(64U - hbpe_ctz64((uint64_t)cap16));
    tok->max_raw_vocab_len = max_raw;

    int no_dups = (tok->base_vocab_size == st->vocab_len) ? 1 : 0;
    for (size_t i = 0; i < st->vocab_len; i++) {
        const uint8_t *vs = (const uint8_t *)(tok->vocab_arena + st->vocab[i].off);
        size_t rlen = 0;
        if (!hbpe_decode_bytelevel_raw(inv_cp, vs, st->vocab[i].len, raw16, &rlen)) continue;
        int32_t id = st->vocab[i].id;
        if (rlen == 2U && ((raw16[0] | raw16[1]) < 0x80U)) {
            tok->ascii2_id[((size_t)raw16[0] << 7) | raw16[1]] = id;
        } else if (rlen >= 2U && rlen <= 8U) {
            uint64_t key = hbpe_load_le_up_to_8(raw16, rlen, 16U);
            uint8_t klen = (uint8_t)rlen;
            size_t idx = (size_t)(hbpe_hash_direct8(key, klen) >> tok->direct8_shift);
            for (;;) {
                hbpe_direct8_slot_t *s = &tok->direct8[idx];
                if (s->len == 0 || (s->len == klen && s->key == key)) {
                    s->key = key;
                    s->id = id;
                    s->len = klen;
                    break;
                }
                if (no_dups && id < s->id) {
                    uint64_t tk = s->key;
                    int32_t tid = s->id;
                    uint8_t tlen = s->len;
                    s->key = key;
                    s->id = id;
                    s->len = klen;
                    key = tk;
                    id = tid;
                    klen = tlen;
                }
                idx = (idx + 1U) & tok->direct8_mask;
            }
        } else if (rlen >= 9U && rlen <= 16U) {
            uint64_t lo = hbpe_load_le8(raw16);
            uint64_t hi = hbpe_load_le_up_to_8(raw16 + 8, rlen - 8U, 8U);
            uint8_t klen = (uint8_t)rlen;
            size_t idx = (size_t)(hbpe_hash_direct16(lo, hi, klen) >> tok->direct16_shift);
            for (;;) {
                hbpe_direct16_slot_t *s = &tok->direct16[idx];
                if (s->len == 0 || (s->len == klen && s->lo == lo && s->hi == hi)) {
                    s->lo = lo;
                    s->hi = hi;
                    s->id = id;
                    s->len = klen;
                    break;
                }
                if (no_dups && id < s->id) {
                    uint64_t tlo = s->lo;
                    uint64_t thi = s->hi;
                    int32_t tid = s->id;
                    uint8_t tlen = s->len;
                    s->lo = lo;
                    s->hi = hi;
                    s->id = id;
                    s->len = klen;
                    lo = tlo;
                    hi = thi;
                    id = tid;
                    klen = tlen;
                }
                idx = (idx + 1U) & tok->direct16_mask;
            }
        }
    }
    tok->has_direct_vocab = 1U;
    return 1;
}

static void hbpe_init_byte_level(hbpe_tokenizer_t *tok) {
    uint8_t is_direct[256];
    memset(is_direct, 0, sizeof(is_direct));
    for (int b = 0x21; b <= 0x7E; b++) is_direct[b] = 1;
    for (int b = 0xA1; b <= 0xAC; b++) is_direct[b] = 1;
    for (int b = 0xAE; b <= 0xFF; b++) is_direct[b] = 1;

    uint32_t extra = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = is_direct[b] ? (uint32_t)b : extra++;
        if (cp < 0x80) {
            tok->byte_level_utf8[b][0] = (uint8_t)cp;
            tok->byte_level_len[b] = 1;
        } else {
            tok->byte_level_utf8[b][0] = (uint8_t)(0xC0 | (cp >> 6));
            tok->byte_level_utf8[b][1] = (uint8_t)(0x80 | (cp & 0x3F));
            tok->byte_level_len[b] = 2;
        }
    }
}

typedef struct {
    int32_t lid;
    int32_t rid;
    int32_t mid;
} resolved_merge_t;

typedef struct {
    const hbpe_tokenizer_t *tok;
    const hbpe_parse_state_t *st;
    resolved_merge_t *resolved;
    int32_t num_threads;
    pthread_mutex_t lock;
    int32_t err; /* 1=missing vocab token, 2=OOM */
} merge_resolve_ctx_t;

typedef struct {
    merge_resolve_ctx_t *ctx;
    int tid;
} merge_resolve_warg_t;

static void *merge_resolve_worker(void *arg_ptr) {
    merge_resolve_warg_t *wa = (merge_resolve_warg_t *)arg_ptr;
    merge_resolve_ctx_t *ctx = wa->ctx;
    const hbpe_tokenizer_t *tok = ctx->tok;
    const hbpe_parse_state_t *st = ctx->st;
    size_t n = st->merges_len;
    size_t nt = (size_t)ctx->num_threads;
    size_t chunk = n / nt;
    size_t rem = n % nt;
    size_t t = (size_t)wa->tid;
    size_t r0 = t * chunk + (t < rem ? t : rem);
    size_t r1 = r0 + chunk + (t < rem ? 1 : 0);

    char stack_cat[256];
    char *heap_cat = NULL;
    size_t heap_cap = 0;

    for (size_t rank = r0; rank < r1; rank++) {
        const hbpe_raw_merge_t *m = &st->merges[rank];
        const char *ls = st->merge_buf.buf + m->l_off;
        const char *rs = st->merge_buf.buf + m->r_off;
        int32_t lid = hbpe_vocab_lookup(tok, ls, m->l_len);
        int32_t rid = hbpe_vocab_lookup(tok, rs, m->r_len);
        size_t llen = (size_t)m->l_len;
        size_t rlen = (size_t)m->r_len;
        size_t tot_len = llen + rlen;
        if (lid < 0 || rid < 0 || tot_len < llen) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->err) ctx->err = 1;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        char *cat = stack_cat;
        if (tot_len > sizeof(stack_cat)) {
            if (tot_len > heap_cap) {
                char *nc = (char *)hbpe_realloc(heap_cat, tot_len);
                if (!nc) {
                    pthread_mutex_lock(&ctx->lock);
                    if (!ctx->err) ctx->err = 2;
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                heap_cat = nc;
                heap_cap = tot_len;
            }
            cat = heap_cat;
        }
        hbpe_memcpy(cat, ls, m->l_len);
        hbpe_memcpy(cat + m->l_len, rs, m->r_len);
        int32_t mid = hbpe_vocab_lookup(tok, cat, tot_len);
        if (mid < 0) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->err) ctx->err = 1;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        ctx->resolved[rank] = (resolved_merge_t){lid, rid, mid};
    }

    free(heap_cat);
    return NULL;
}

static int register_added_token(
    hbpe_tokenizer_t *tok, hbpe_str_buf_t *arena, size_t *added_cap,
    const char *s, size_t len, int32_t id, uint8_t flags
) {
    if (len == 0 || len > UINT32_MAX) return 0;
    for (size_t i = 0; i < len; i++) {
        if ((uint8_t)s[i] == 0) {
            tok->has_complex_added = 1;
            return 1;
        }
    }
    uint8_t b0 = (uint8_t)s[0];
    tok->fast_flag[b0] |= HBPE_FF_ADDED;
    if (len == 1) {
        tok->single_byte_trigger[b0] = 1;
        tok->has_complex_added = 1;
        return 1;
    }
    uint8_t b1 = (uint8_t)s[1];
    uint16_t pair = (uint16_t)(((uint16_t)b0 << 8) | b1);
    tok->pair_bloom[pair >> 6] |= (1ULL << (pair & 63U));

    size_t off = arena->len;
    if (!hbpe_str_buf_reserve(arena, len)) return 0;
    memcpy(arena->buf + off, s, len);
    arena->len += len;

    uint32_t bkt = ((uint32_t)b0 * 257U ^ (uint32_t)b1) & 4095U;
    if (tok->added_count == *added_cap) {
        size_t nc = *added_cap ? (*added_cap * 2) : 64;
        hbpe_added_entry_t *ne = (hbpe_added_entry_t *)hbpe_realloc(
            tok->added_entries, nc * sizeof(hbpe_added_entry_t)
        );
        if (!ne) return 0;
        tok->added_entries = ne;
        *added_cap = nc;
    }
    size_t idx = tok->added_count++;
    tok->added_entries[idx] = (hbpe_added_entry_t){
        (uint32_t)off, (uint32_t)len, id, tok->pair_bucket_head[bkt], flags
    };
    tok->pair_bucket_head[bkt] = (int32_t)idx;
    return 1;
}

void hbpe_free_tokenizer(hbpe_tokenizer_t *tok) {
    if (!tok) return;
    free(tok->vocab_arena);
    free(tok->vocab_ht);
    free(tok->merges_ht);
    free(tok->ascii2_id);
    free(tok->direct8);
    free(tok->direct16);
    free(tok->added_arena);
    free(tok->added_entries);
    free(tok->added_meta_arena);
    free(tok->added_meta);
    free(tok);
}

hbpe_tokenizer_t *hbpe_load_tokenizer(const char *path, int32_t num_threads, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "cannot open %s: %s", path, strerror(errno));
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "fseek failed");
        return NULL;
    }
    long fsz = ftell(f);
    if (fsz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "empty or unreadable tokenizer.json");
        return NULL;
    }
    size_t file_size = (size_t)fsz;
    uint8_t *file_buf = (uint8_t *)hbpe_malloc(file_size);
    if (!file_buf) {
        fclose(f);
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "OOM reading tokenizer.json");
        return NULL;
    }
    if (fread(file_buf, 1, file_size, f) != file_size) {
        free(file_buf);
        fclose(f);
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "short read on tokenizer.json");
        return NULL;
    }
    fclose(f);

    hbpe_parse_state_t st;
    int ok = hbpe_parse_tokenizer_json(file_buf, file_size, &st, err_buf, err_cap);
    free(file_buf);

    if (!ok || !st.has_pretok || !st.has_model) {
        if (ok && err_buf && err_cap > 0 && err_buf[0] == '\0') {
            snprintf(err_buf, err_cap, "missing pre_tokenizer or model in tokenizer.json");
        }
        hbpe_free_parse_state(&st);
        return NULL;
    }
    if (st.pretok == HBPE_PRETOK_GEMMA_SPACE && st.norm != HBPE_NORM_REPLACE_SPACE) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Gemma pre_tokenizer requires Replace(' '->U+2581) normalizer");
        hbpe_free_parse_state(&st);
        return NULL;
    }
    if (st.pretok != HBPE_PRETOK_GEMMA_SPACE && st.has_norm &&
        st.norm != HBPE_NORM_NONE && st.norm != HBPE_NORM_NFC) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "ByteLevel pre_tokenizer with unsupported normalizer");
        hbpe_free_parse_state(&st);
        return NULL;
    }

    hbpe_tokenizer_t *tok = (hbpe_tokenizer_t *)hbpe_calloc(1, sizeof(hbpe_tokenizer_t));
    if (!tok) { hbpe_free_parse_state(&st); return NULL; }
    tok->norm = st.norm;
    tok->pretok = st.pretok;
    tok->ignore_merges = st.ignore_merges;
    tok->byte_fallback = st.byte_fallback;
    tok->fuse_unk = st.fuse_unk;
    for (size_t i = 0; i < 4096; i++) tok->pair_bucket_head[i] = -1;
    hbpe_init_byte_level(tok);

    tok->vocab_arena = st.vocab_buf.buf;
    tok->vocab_arena_size = st.vocab_buf.len;
    st.vocab_buf.buf = NULL;

    size_t vcap = hbpe_table_pow2(st.vocab_len);
    if (!vcap) { hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL; }
    tok->vocab_ht = (hbpe_vocab_slot_t *)hbpe_malloc(vcap * sizeof(hbpe_vocab_slot_t));
    if (!tok->vocab_ht) { hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL; }
    tok->vocab_ht_mask = vcap - 1;
    for (size_t i = 0; i < vcap; i++) tok->vocab_ht[i].id = -1;

    size_t base_vocab_count = 0;
    for (size_t i = 0; i < st.vocab_len; i++) {
        uint32_t off = st.vocab[i].off, len = st.vocab[i].len;
        uint64_t h = hbpe_hash_bytes((const uint8_t *)(tok->vocab_arena + off), len);
        size_t idx = (size_t)h & tok->vocab_ht_mask;
        for (;;) {
            if (tok->vocab_ht[idx].id < 0) {
                base_vocab_count++;
                tok->vocab_ht[idx] = (hbpe_vocab_slot_t){h, off, len, st.vocab[i].id};
                break;
            }
            if (tok->vocab_ht[idx].hash == h && tok->vocab_ht[idx].len == len &&
                (len == 0 || memcmp(tok->vocab_arena + tok->vocab_ht[idx].off, tok->vocab_arena + off, len) == 0)) {
                tok->vocab_ht[idx] = (hbpe_vocab_slot_t){h, off, len, st.vocab[i].id};
                break;
            }
            idx = (idx + 1) & tok->vocab_ht_mask;
        }
    }
    tok->base_vocab_size = base_vocab_count;
    tok->total_vocab_size = base_vocab_count;

    int want_direct = (tok->ignore_merges && tok->pretok != HBPE_PRETOK_GEMMA_SPACE) ? 1 : 0;
    int direct_built = 0;

    size_t mcap = hbpe_table_pow2(st.merges_len);
    if (!mcap) { hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL; }
    tok->merges_ht = (hbpe_merge_slot_t *)hbpe_malloc(mcap * sizeof(hbpe_merge_slot_t));
    if (!tok->merges_ht) { hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL; }
    tok->merges_ht_mask = mcap - 1;
    for (size_t i = 0; i < mcap; i++) tok->merges_ht[i].merged_id = -1;

    if (st.merges_len > 0) {
        if (num_threads < 1) num_threads = 1;
        if (num_threads > 64) num_threads = 64;
        int32_t eff_threads = (st.merges_len < 4096) ? 1 : num_threads;
        if ((size_t)eff_threads > st.merges_len) eff_threads = (int32_t)st.merges_len;

        resolved_merge_t *resolved = (resolved_merge_t *)hbpe_malloc(st.merges_len * sizeof(resolved_merge_t));
        if (!resolved) { hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL; }

        merge_resolve_ctx_t mctx = {tok, &st, resolved, eff_threads, PTHREAD_MUTEX_INITIALIZER, 0};
        int direct_ok = 1;
        if (eff_threads == 1) {
            merge_resolve_warg_t wa = {&mctx, 0};
            merge_resolve_worker(&wa);
        } else {
            pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)eff_threads, sizeof(pthread_t));
            merge_resolve_warg_t *wargs = (merge_resolve_warg_t *)hbpe_calloc((size_t)eff_threads, sizeof(merge_resolve_warg_t));
            if (!threads || !wargs) {
                free(threads); free(wargs); free(resolved);
                pthread_mutex_destroy(&mctx.lock);
                hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st);
                return NULL;
            }
            int spawned = 0;
            for (int t = 0; t < eff_threads; t++) {
                wargs[t] = (merge_resolve_warg_t){&mctx, t};
                if (pthread_create(&threads[t], NULL, merge_resolve_worker, &wargs[t]) != 0) {
                    pthread_mutex_lock(&mctx.lock);
                    if (!mctx.err) mctx.err = 2;
                    pthread_mutex_unlock(&mctx.lock);
                    break;
                }
                spawned++;
            }
            /* Overlap direct-vocab table construction on the main thread with parallel merge resolution:
             * merge_resolve_worker only reads vocab_ht/vocab_arena/st.merges, while hbpe_build_direct_vocab
             * only reads vocab_arena/byte_level/st.vocab and writes disjoint direct-table fields. */
            if (want_direct && spawned == eff_threads) {
                direct_ok = hbpe_build_direct_vocab(tok, &st);
                direct_built = 1;
            }
            for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
            free(threads);
            free(wargs);
            if (spawned != eff_threads && !mctx.err) mctx.err = 2;
        }
        pthread_mutex_destroy(&mctx.lock);

        if (mctx.err || !direct_ok) {
            if (mctx.err == 1 && err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "merge rule references missing vocab token");
            }
            free(resolved);
            hbpe_free_tokenizer(tok);
            hbpe_free_parse_state(&st);
            return NULL;
        }

        for (size_t rank = 0; rank < st.merges_len; rank++) {
            int32_t lid = resolved[rank].lid;
            int32_t rid = resolved[rank].rid;
            int32_t mid = resolved[rank].mid;
            uint64_t key = ((uint64_t)(uint32_t)lid << 32) | (uint32_t)rid;
            size_t idx = (size_t)hbpe_hash_pair(lid, rid) & tok->merges_ht_mask;
            for (;;) {
                if (tok->merges_ht[idx].merged_id < 0 || tok->merges_ht[idx].key == key) {
                    tok->merges_ht[idx] = (hbpe_merge_slot_t){key, (uint32_t)rank, mid};
                    break;
                }
                idx = (idx + 1) & tok->merges_ht_mask;
            }
        }
        free(resolved);
    }

    if (want_direct && !direct_built) {
        if (!hbpe_build_direct_vocab(tok, &st)) {
            hbpe_free_tokenizer(tok);
            hbpe_free_parse_state(&st);
            return NULL;
        }
    }

    memset(tok->fast_flag, 0, sizeof(tok->fast_flag));
    tok->fast_flag[0] = HBPE_FF_FALLBACK;
    for (int b = 0; b < 256; b++) {
        tok->byte_level_id[b] = hbpe_vocab_lookup(tok, (const char *)tok->byte_level_utf8[b], tok->byte_level_len[b]);
        if (tok->pretok != HBPE_PRETOK_GEMMA_SPACE && b > 0 && tok->byte_level_id[b] < 0) {
            tok->fast_flag[b] |= HBPE_FF_FALLBACK;
        }
    }
    for (int b = 0; b < 128; b++) {
        if (tok->pretok == HBPE_PRETOK_GEMMA_SPACE) {
            if (b == ' ') tok->gemma_ascii_id[b] = hbpe_vocab_lookup(tok, "\xe2\x96\x81", 3);
            else if (b > 0) { char ch = (char)b; tok->gemma_ascii_id[b] = hbpe_vocab_lookup(tok, &ch, 1); }
            else tok->gemma_ascii_id[b] = -1;
            if (b > 0 && tok->gemma_ascii_id[b] < 0) tok->fast_flag[b] |= HBPE_FF_FALLBACK;
        } else {
            tok->gemma_ascii_id[b] = -1;
        }
    }

    if (!tok->has_direct_vocab && !tok->ignore_merges) {
        if (!hbpe_build_verified_direct_vocab(tok, &st, num_threads)) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "direct-vocab build failed");
            hbpe_free_tokenizer(tok);
            hbpe_free_parse_state(&st);
            return NULL;
        }
    }

    for (int b = 0; b < 256; b++) tok->byte_fallback_id[b] = -1;
    tok->has_byte_fallback_ids = 0;
    if (tok->byte_fallback) {
        static const char HEX[] = "0123456789ABCDEF";
        char btok[6] = {'<', '0', 'x', '0', '0', '>'};
        int all_found = 1;
        for (int b = 0; b < 256; b++) {
            btok[3] = HEX[(b >> 4) & 0xF];
            btok[4] = HEX[b & 0xF];
            int32_t bid = hbpe_vocab_lookup(tok, btok, 6);
            tok->byte_fallback_id[b] = bid;
            if (bid < 0) all_found = 0;
        }
        tok->has_byte_fallback_ids = (uint8_t)(all_found ? 1 : 0);
    }

    if (tok->pretok == HBPE_PRETOK_GEMMA_SPACE) {
        memset(tok->gemma_byte_class, 0, sizeof(tok->gemma_byte_class));
        memset(tok->gemma_merge_adj, 0, sizeof(tok->gemma_merge_adj));
        tok->gemma_byte_class[' '] = HBPE_GEMMA_BC_SPACE;
        if (!tok->ignore_merges) {
            /* Verify vocab strings map 1-to-1 to token IDs: gemma_merge_adj derives boundary
             * safety from merge spellings while BPE merges look up token IDs. If any two distinct
             * vocab entries share an ID (or IDs exceed the compact bitset bound), conservatively
             * disable safe-chunk cutting so full-segment BPE runs bit-identically. */
            int has_aliased_ids = 0;
            int32_t max_id = -1;
            for (size_t i = 0; i <= tok->vocab_ht_mask; i++) {
                int32_t vid = tok->vocab_ht[i].id;
                if (vid >= 0 && vid > max_id) max_id = vid;
            }
            if (max_id >= (1 << 22)) {
                has_aliased_ids = 1;
            } else if (max_id >= 0) {
                size_t nwords = ((size_t)max_id >> 6) + 1U;
                uint64_t *seen_id = (uint64_t *)hbpe_calloc(nwords, sizeof(uint64_t));
                if (!seen_id) {
                    has_aliased_ids = 1;
                } else {
                    for (size_t i = 0; i <= tok->vocab_ht_mask; i++) {
                        int32_t vid = tok->vocab_ht[i].id;
                        if (vid < 0) continue;
                        size_t w = (size_t)vid >> 6;
                        uint64_t bit = 1ULL << ((unsigned)vid & 63U);
                        if (seen_id[w] & bit) {
                            has_aliased_ids = 1;
                            break;
                        }
                        seen_id[w] |= bit;
                    }
                    free(seen_id);
                }
            }
            if (has_aliased_ids) {
                memset(tok->gemma_merge_adj, 0xFF, sizeof(tok->gemma_merge_adj));
            } else {
                /* Exact ASCII merge-boundary adjacency bitset: adj[x][y] = 1 iff some merge (a, b) has
                 * last_char(a) == x and first_char(b) == y (mapping U+2581 <-> ' '). Whenever adj[x][y] == 0
                 * and both x, y are single-token ASCII bytes with injective vocab IDs, no BPE merge can
                 * ever cross (x, y). */
                uint8_t non_ascii_touch[128] = {0};
                for (size_t i = 0; i < st.merges_len; i++) {
                    const uint8_t *ls = (const uint8_t *)(st.merge_buf.buf + st.merges[i].l_off);
                    size_t llen = st.merges[i].l_len;
                    const uint8_t *rs = (const uint8_t *)(st.merge_buf.buf + st.merges[i].r_off);
                    size_t rlen = st.merges[i].r_len;
                    if (llen == 0 || rlen == 0) continue;
                    int la = -1;
                    if (llen >= 3 && ls[llen - 3] == 0xE2U && ls[llen - 2] == 0x96U && ls[llen - 1] == 0x81U) {
                        la = ' ';
                    } else if (ls[llen - 1] < 0x80U) {
                        la = (int)ls[llen - 1];
                    }
                    int fb = -1;
                    if (rlen >= 3 && rs[0] == 0xE2U && rs[1] == 0x96U && rs[2] == 0x81U) {
                        fb = ' ';
                    } else if (rs[0] < 0x80U) {
                        fb = (int)rs[0];
                    }
                    if (la >= 0 && fb >= 0) {
                        tok->gemma_merge_adj[la][fb >> 6] |= (1ULL << (fb & 63));
                    } else if (la >= 0) {
                        non_ascii_touch[la] = 1;
                    } else if (fb >= 0) {
                        non_ascii_touch[fb] = 1;
                    }
                }
                /* Mark ASCII bytes that never participate in any merge (left, right, or non-ASCII)
                 * before the missing-single-char conservative fill sets bit 0 for NUL. */
                for (int b = 1; b < 128; b++) {
                    if (b == ' ' || tok->gemma_ascii_id[b] < 0 || non_ascii_touch[b]) continue;
                    if (tok->gemma_merge_adj[b][0] == 0ULL && tok->gemma_merge_adj[b][1] == 0ULL) {
                        int has_in = 0;
                        uint64_t bit = 1ULL << (b & 63);
                        int word = b >> 6;
                        for (int a = 0; a < 128; a++) {
                            if (tok->gemma_merge_adj[a][word] & bit) { has_in = 1; break; }
                        }
                        if (!has_in) tok->gemma_byte_class[b] = HBPE_GEMMA_BC_ISOLATED;
                    }
                }
                /* Conservatively disallow cuts next to any ASCII byte lacking a direct single-char token. */
                for (int b = 0; b < 128; b++) {
                    if (tok->gemma_ascii_id[b] < 0) {
                        tok->gemma_merge_adj[b][0] = UINT64_MAX;
                        tok->gemma_merge_adj[b][1] = UINT64_MAX;
                        for (int a = 0; a < 128; a++) {
                            tok->gemma_merge_adj[a][b >> 6] |= (1ULL << (b & 63));
                        }
                    }
                }
            }
        }
    }

    tok->has_complex_added = st.added_meta_incomplete ? 1U : 0U;
    hbpe_str_buf_t added_arena = {0};
    size_t added_cap = 0;
    for (size_t i = 0; i < st.added_len; i++) {
        const char *s = st.added_buf.buf + st.added[i].off;
        size_t len = st.added[i].len;
        if (len == 1 || (st.added[i].flags & 0x1EU) != 0U) tok->has_complex_added = 1;
        if (!register_added_token(tok, &added_arena, &added_cap, s, len, st.added[i].id, st.added[i].flags)) {
            free(added_arena.buf); hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL;
        }
        if (tok->norm == HBPE_NORM_REPLACE_SPACE && st.added[i].normalized && len >= 3) {
            st.tmp.len = 0;
            int replaced = 0;
            for (size_t j = 0; j < len; ) {
                if (j + 2 < len && (uint8_t)s[j] == 0xE2 && (uint8_t)s[j + 1] == 0x96 && (uint8_t)s[j + 2] == 0x81) {
                    if (!hbpe_str_buf_reserve(&st.tmp, 1)) {
                        free(added_arena.buf); hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL;
                    }
                    st.tmp.buf[st.tmp.len++] = ' ';
                    j += 3;
                    replaced = 1;
                } else {
                    if (!hbpe_str_buf_reserve(&st.tmp, 1)) {
                        free(added_arena.buf); hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL;
                    }
                    st.tmp.buf[st.tmp.len++] = s[j++];
                }
            }
            if (replaced && !register_added_token(
                    tok, &added_arena, &added_cap, st.tmp.buf, st.tmp.len, st.added[i].id, st.added[i].flags)) {
                free(added_arena.buf); hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL;
            }
        }
    }
    tok->added_arena = added_arena.buf;
    tok->added_arena_size = added_arena.len;

    if (!st.added_meta_incomplete) {
        tok->has_added_meta = 1;
        tok->added_meta_arena = st.added_buf.buf;
        tok->added_meta_arena_size = st.added_buf.len;
        st.added_buf.buf = NULL;
        tok->added_meta_count = st.added_len;
        if (st.added_len > 0) {
            tok->added_meta = (hbpe_added_meta_t *)hbpe_malloc(st.added_len * sizeof(hbpe_added_meta_t));
            size_t aset_cap = hbpe_next_pow2(st.added_len * 2 + 16);
            size_t *aset = aset_cap ? (size_t *)hbpe_calloc(aset_cap, sizeof(size_t)) : NULL;
            if (!tok->added_meta || !aset) {
                free(aset); hbpe_free_tokenizer(tok); hbpe_free_parse_state(&st); return NULL;
            }
            size_t aset_mask = aset_cap - 1;
            size_t extra_added = 0;
            for (size_t i = 0; i < st.added_len; i++) {
                uint32_t off = st.added[i].off, len = st.added[i].len;
                tok->added_meta[i] = (hbpe_added_meta_t){st.added[i].id, off, len, st.added[i].flags};
                const char *s = tok->added_meta_arena + off;
                uint64_t h = hbpe_hash_bytes((const uint8_t *)s, len);
                size_t slot = (size_t)h & aset_mask;
                int seen = 0;
                while (aset[slot] != 0) {
                    size_t prev_idx = aset[slot] - 1;
                    if (tok->added_meta[prev_idx].len == len &&
                        (len == 0 || memcmp(tok->added_meta_arena + tok->added_meta[prev_idx].off, s, len) == 0)) {
                        seen = 1;
                        break;
                    }
                    slot = (slot + 1) & aset_mask;
                }
                if (!seen) {
                    aset[slot] = i + 1;
                    if (hbpe_vocab_lookup(tok, s, len) < 0) extra_added++;
                }
            }
            free(aset);
            tok->total_vocab_size = tok->base_vocab_size + extra_added;
        }
    }

    hbpe_free_parse_state(&st);
    return tok;
}

int64_t hbpe_vocab_size(const hbpe_tokenizer_t *tok) {
    return tok ? (int64_t)tok->base_vocab_size : -1;
}

int64_t hbpe_total_vocab_size(const hbpe_tokenizer_t *tok) {
    return tok ? (int64_t)tok->total_vocab_size : -1;
}

int32_t hbpe_token_to_id(const hbpe_tokenizer_t *tok, const char *s, size_t len) {
    if (!tok || (!s && len > 0)) return -1;
    if (tok->has_added_meta) {
        for (size_t i = tok->added_meta_count; i > 0; i--) {
            const hbpe_added_meta_t *m = &tok->added_meta[i - 1];
            if (m->len == len && (len == 0 || memcmp(tok->added_meta_arena + m->off, s, len) == 0)) {
                return m->id;
            }
        }
    }
    return hbpe_vocab_lookup(tok, s, len);
}

int32_t hbpe_has_added_meta(const hbpe_tokenizer_t *tok) {
    return (tok && tok->has_added_meta) ? 1 : 0;
}

size_t hbpe_added_meta_count(const hbpe_tokenizer_t *tok) {
    return (tok && tok->has_added_meta) ? tok->added_meta_count : 0;
}

int hbpe_added_meta_get(
    const hbpe_tokenizer_t *tok, size_t idx, int32_t *out_id,
    const char **out_str, uint32_t *out_len, uint8_t *out_flags
) {
    if (!tok || !tok->has_added_meta || idx >= tok->added_meta_count) return 0;
    const hbpe_added_meta_t *m = &tok->added_meta[idx];
    if (out_id) *out_id = m->id;
    if (out_str) *out_str = tok->added_meta_arena + m->off;
    if (out_len) *out_len = m->len;
    if (out_flags) *out_flags = m->flags;
    return 1;
}
