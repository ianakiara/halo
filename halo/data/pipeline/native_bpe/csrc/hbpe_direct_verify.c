#include "hbpe_internal.h"

/* Verified direct-vocab builder for ignore_merges=0 tokenizers (ByteLevel and Gemma Metaspace).
 * Runs exact hbpe_stack_bpe_merge() in parallel over every 2..16 raw-byte vocab piece at load time
 * and admits a piece into ascii2_id/direct8/direct16 iff single-byte BPE merges to that exact ID. */

static int hbpe_decode_gemma_ascii_raw(const uint8_t *s, size_t slen, uint8_t raw16[16], size_t *out_rlen) {
    size_t i = 0;
    size_t o = 0;
    while (i < slen) {
        uint8_t b0 = s[i];
        uint8_t out_b;
        if (b0 == ' ' || b0 == 0) return 0;
        if (b0 < 0x80U) {
            out_b = b0;
            i += 1;
        } else if (b0 == 0xE2U && i + 2 < slen && s[i + 1] == 0x96U && s[i + 2] == 0x81U) {
            out_b = ' ';
            i += 3;
        } else {
            return 0;
        }
        if (o >= 16U) return 0;
        raw16[o++] = out_b;
    }
    *out_rlen = o;
    return (o >= 2U && o <= 16U) ? 1 : 0;
}

typedef struct {
    const hbpe_tokenizer_t *tok;
    const hbpe_parse_state_t *st;
    const int16_t *inv_cp;
    uint8_t *verified; /* 0=no, 1=ascii2, 2=direct8, 3=direct16 */
    int is_gemma;
    int32_t num_threads;
} verify_direct_ctx_t;

typedef struct {
    verify_direct_ctx_t *ctx;
    int tid;
} verify_direct_warg_t;

static void *verify_direct_worker(void *arg_ptr) {
    verify_direct_warg_t *wa = (verify_direct_warg_t *)arg_ptr;
    verify_direct_ctx_t *ctx = wa->ctx;
    const hbpe_tokenizer_t *tok = ctx->tok;
    const hbpe_parse_state_t *st = ctx->st;
    size_t n = st->vocab_len;
    size_t nt = (size_t)ctx->num_threads;
    size_t chunk = n / nt;
    size_t rem = n % nt;
    size_t t = (size_t)wa->tid;
    size_t r0 = t * chunk + (t < rem ? t : rem);
    size_t r1 = r0 + chunk + (t < rem ? 1 : 0);

    uint8_t raw16[16];
    int32_t syms[16];
    for (size_t i = r0; i < r1; i++) {
        const uint8_t *vs = (const uint8_t *)(tok->vocab_arena + st->vocab[i].off);
        size_t vlen = st->vocab[i].len;
        size_t rlen = 0;
        if (ctx->is_gemma) {
            if (!hbpe_decode_gemma_ascii_raw(vs, vlen, raw16, &rlen)) continue;
            int ok = 1;
            for (size_t k = 0; k < rlen; k++) {
                int32_t sid = tok->gemma_ascii_id[raw16[k]];
                if (sid < 0) {
                    ok = 0;
                    break;
                }
                syms[k] = sid;
            }
            if (!ok) continue;
        } else {
            if (!hbpe_decode_bytelevel_raw(ctx->inv_cp, vs, vlen, raw16, &rlen)) continue;
            if (rlen < 2U || rlen > 16U) continue;
            int ok = 1;
            for (size_t k = 0; k < rlen; k++) {
                int32_t sid = tok->byte_level_id[raw16[k]];
                if (sid < 0) {
                    ok = 0;
                    break;
                }
                syms[k] = sid;
            }
            if (!ok) continue;
        }
        if (rlen == 2U) {
            uint32_t rk = 0;
            int32_t nid = -1;
            if (hbpe_merges_lookup(tok, syms[0], syms[1], &rk, &nid) && nid == st->vocab[i].id) {
                ctx->verified[i] = ((raw16[0] | raw16[1]) < 0x80U) ? 1U : 2U;
            }
            continue;
        }
        size_t n_out = hbpe_stack_bpe_merge(tok, syms, rlen);
        if (n_out == 1U && syms[0] == st->vocab[i].id) {
            ctx->verified[i] = (rlen <= 8U) ? 2U : 3U;
        }
    }
    return NULL;
}

int hbpe_build_verified_direct_vocab(hbpe_tokenizer_t *tok, const hbpe_parse_state_t *st, int32_t num_threads) {
    int is_gemma = (tok->pretok == HBPE_PRETOK_GEMMA_SPACE) ? 1 : 0;
    int16_t inv_cp[512];
    if (!is_gemma) {
        for (int i = 0; i < 512; i++) inv_cp[i] = -1;
        for (int b = 0; b < 256; b++) {
            uint32_t cp = (tok->byte_level_len[b] == 1)
                ? (uint32_t)tok->byte_level_utf8[b][0]
                : (((uint32_t)(tok->byte_level_utf8[b][0] & 0x1FU) << 6) |
                   (uint32_t)(tok->byte_level_utf8[b][1] & 0x3FU));
            inv_cp[cp] = (int16_t)b;
        }
    }
    uint8_t *verified = (uint8_t *)hbpe_calloc(st->vocab_len ? st->vocab_len : 1, 1);
    if (!verified) return 0;

    int32_t nt = (num_threads < 1) ? 1 : (num_threads > 64 ? 64 : num_threads);
    if (st->vocab_len < 4096) nt = 1;
    if ((size_t)nt > st->vocab_len) nt = (int32_t)(st->vocab_len ? st->vocab_len : 1);

    verify_direct_ctx_t vctx = {tok, st, inv_cp, verified, is_gemma, nt};
    if (nt == 1) {
        verify_direct_warg_t wa = {&vctx, 0};
        verify_direct_worker(&wa);
    } else {
        pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)nt, sizeof(pthread_t));
        verify_direct_warg_t *wargs = (verify_direct_warg_t *)hbpe_calloc((size_t)nt, sizeof(verify_direct_warg_t));
        if (!threads || !wargs) {
            free(threads);
            free(wargs);
            free(verified);
            return 0;
        }
        int spawned = 0;
        for (int t = 0; t < nt; t++) {
            wargs[t] = (verify_direct_warg_t){&vctx, t};
            if (pthread_create(&threads[t], NULL, verify_direct_worker, &wargs[t]) != 0) break;
            spawned++;
        }
        for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
        free(threads);
        free(wargs);
        if (spawned != nt) {
            free(verified);
            return 0;
        }
    }

    size_t n8 = 0;
    size_t n16 = 0;
    for (size_t i = 0; i < st->vocab_len; i++) {
        if (verified[i] == 2U) n8++;
        else if (verified[i] == 3U) n16++;
    }
    size_t cap8 = hbpe_table_pow2(n8);
    size_t cap16 = hbpe_table_pow2(n16);
    if (!cap8 || !cap16) {
        free(verified);
        return 0;
    }
    tok->ascii2_id = (int32_t *)hbpe_malloc(HBPE_ASCII2_SLOTS * sizeof(int32_t));
    tok->direct8 = (hbpe_direct8_slot_t *)hbpe_calloc(cap8, sizeof(hbpe_direct8_slot_t));
    tok->direct16 = (hbpe_direct16_slot_t *)hbpe_calloc(cap16, sizeof(hbpe_direct16_slot_t));
    if (!tok->ascii2_id || !tok->direct8 || !tok->direct16) {
        free(verified);
        return 0;
    }
    for (size_t i = 0; i < HBPE_ASCII2_SLOTS; i++) tok->ascii2_id[i] = -1;
    tok->direct8_mask = cap8 - 1U;
    tok->direct8_shift = (uint8_t)(64U - hbpe_ctz64((uint64_t)cap8));
    tok->direct16_mask = cap16 - 1U;
    tok->direct16_shift = (uint8_t)(64U - hbpe_ctz64((uint64_t)cap16));

    uint8_t raw16[16];
    size_t max_raw = 0;
    int no_dups = (tok->base_vocab_size == st->vocab_len) ? 1 : 0;
    for (size_t i = 0; i < st->vocab_len; i++) {
        uint8_t v = verified[i];
        if (!v) continue;
        const uint8_t *vs = (const uint8_t *)(tok->vocab_arena + st->vocab[i].off);
        size_t rlen = 0;
        if (is_gemma) hbpe_decode_gemma_ascii_raw(vs, st->vocab[i].len, raw16, &rlen);
        else hbpe_decode_bytelevel_raw(inv_cp, vs, st->vocab[i].len, raw16, &rlen);
        if (rlen > max_raw) max_raw = rlen;
        int32_t id = st->vocab[i].id;
        if (v == 1U) {
            tok->ascii2_id[((size_t)raw16[0] << 7) | raw16[1]] = id;
        } else if (v == 2U) {
            uint64_t key = hbpe_load_le_up_to_8(raw16, rlen, 16U);
            uint8_t klen = (uint8_t)rlen;
            size_t idx = (size_t)(hbpe_hash_direct8(key, klen) >> tok->direct8_shift);
            for (;;) {
                hbpe_direct8_slot_t *sl = &tok->direct8[idx];
                if (sl->len == 0 || (sl->len == klen && sl->key == key)) {
                    sl->key = key;
                    sl->id = id;
                    sl->len = klen;
                    break;
                }
                if (no_dups && id < sl->id) {
                    uint64_t tk = sl->key;
                    int32_t tid = sl->id;
                    uint8_t tlen = sl->len;
                    sl->key = key;
                    sl->id = id;
                    sl->len = klen;
                    key = tk;
                    id = tid;
                    klen = tlen;
                }
                idx = (idx + 1U) & tok->direct8_mask;
            }
        } else {
            uint64_t lo = hbpe_load_le8(raw16);
            uint64_t hi = hbpe_load_le_up_to_8(raw16 + 8, rlen - 8U, 8U);
            uint8_t klen = (uint8_t)rlen;
            size_t idx = (size_t)(hbpe_hash_direct16(lo, hi, klen) >> tok->direct16_shift);
            for (;;) {
                hbpe_direct16_slot_t *sl = &tok->direct16[idx];
                if (sl->len == 0 || (sl->len == klen && sl->lo == lo && sl->hi == hi)) {
                    sl->lo = lo;
                    sl->hi = hi;
                    sl->id = id;
                    sl->len = klen;
                    break;
                }
                if (no_dups && id < sl->id) {
                    uint64_t tlo = sl->lo;
                    uint64_t thi = sl->hi;
                    int32_t tid = sl->id;
                    uint8_t tlen = sl->len;
                    sl->lo = lo;
                    sl->hi = hi;
                    sl->id = id;
                    sl->len = klen;
                    lo = tlo;
                    hi = thi;
                    id = tid;
                    klen = tlen;
                }
                idx = (idx + 1U) & tok->direct16_mask;
            }
        }
    }
    free(verified);
    tok->max_raw_vocab_len = max_raw;
    tok->has_direct_vocab = 1U;
    return 1;
}
