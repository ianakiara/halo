#include "hbpe_internal.h"

void hbpe_free(void *ptr) {
    free(ptr);
}

typedef struct {
    int8_t *buf;
    size_t n;
    int32_t num_threads;
} ones_fill_ctx_t;

typedef struct {
    ones_fill_ctx_t *ctx;
    int tid;
} ones_fill_warg_t;

static void *ones_fill_worker(void *arg_ptr) {
    ones_fill_warg_t *wa = (ones_fill_warg_t *)arg_ptr;
    ones_fill_ctx_t *ctx = wa->ctx;
    size_t nt = (size_t)ctx->num_threads;
    size_t chunk = ctx->n / nt;
    size_t rem = ctx->n % nt;
    size_t t = (size_t)wa->tid;
    size_t s0 = t * chunk + (t < rem ? t : rem);
    size_t s1 = s0 + chunk + (t < rem ? 1U : 0U);
    if (s1 > s0) memset(ctx->buf + s0, 1, s1 - s0);
    return NULL;
}

int8_t *hbpe_alloc_ones_i8_mt(int64_t n, int32_t num_threads) {
    if (n <= 0) return (int8_t *)hbpe_malloc(sizeof(int8_t));
    if ((uint64_t)n > SIZE_MAX) return NULL;
    size_t total = (size_t)n;
    int8_t *buf = (int8_t *)malloc(total);
    if (!buf) return NULL;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (num_threads == 1 || total < (size_t)(4 * 1024 * 1024)) {
        memset(buf, 1, total);
        return buf;
    }
    pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)num_threads, sizeof(pthread_t));
    ones_fill_warg_t *wargs = (ones_fill_warg_t *)hbpe_calloc((size_t)num_threads, sizeof(ones_fill_warg_t));
    if (!threads || !wargs) {
        free(threads);
        free(wargs);
        memset(buf, 1, total);
        return buf;
    }
    ones_fill_ctx_t ctx = {buf, total, num_threads};
    int spawned = 0;
    for (int t = 0; t < num_threads; t++) {
        wargs[t] = (ones_fill_warg_t){&ctx, t};
        if (pthread_create(&threads[t], NULL, ones_fill_worker, &wargs[t]) != 0) break;
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    free(threads);
    free(wargs);
    if (spawned < num_threads) {
        size_t nt = (size_t)num_threads;
        size_t chunk = total / nt;
        size_t rem = total % nt;
        size_t st = (size_t)spawned;
        size_t done = st * chunk + (st < rem ? st : rem);
        if (done < total) memset(buf + done, 1, total - done);
    }
    return buf;
}

int8_t *hbpe_alloc_ones_i8(int64_t n) {
    return hbpe_alloc_ones_i8_mt(n, 1);
}

typedef struct {
    const hbpe_tokenizer_t *tok;
    const uint8_t *validity;
    const void *offsets;
    const uint8_t *data;
    int64_t arr_offset;
    int64_t num_rows;
    int32_t is_large_str;
    int64_t cap;
    int32_t eos_id;
    int32_t bfd_truncate;
    int32_t num_threads;

    pthread_mutex_t lock;
    int64_t next_row;
    int32_t failed;

    uint8_t *row_status;
    uint8_t *row_tid;
    size_t *row_local_off;
    int64_t *row_len;

    id_vec_t *thread_vecs;

    int64_t *out_offsets64;
    int32_t *flat_ids;
} tok_ctx_t;

typedef struct {
    tok_ctx_t *ctx;
    int tid;
} tok_worker_arg_t;

static void *tok_phase1_worker(void *arg_ptr) {
    tok_worker_arg_t *wa = (tok_worker_arg_t *)arg_ptr;
    tok_ctx_t *ctx = wa->ctx;
    int tid = wa->tid;
    hbpe_worker_scratch_t sc;
    if (!hbpe_scratch_init(&sc)) {
        pthread_mutex_lock(&ctx->lock);
        ctx->failed = 1;
        pthread_mutex_unlock(&ctx->lock);
        hbpe_scratch_free(&sc);
        return NULL;
    }
    id_vec_t local_vec = {0, 0, 0};
    id_vec_t *vec = &local_vec;
    size_t init_cap = hbpe_worker_vec_initial_cap(ctx->num_rows, ctx->num_threads);
    if (!hbpe_id_vec_reserve(vec, init_cap)) {
        ctx->thread_vecs[tid] = local_vec;
        pthread_mutex_lock(&ctx->lock);
        ctx->failed = 1;
        pthread_mutex_unlock(&ctx->lock);
        hbpe_scratch_free(&sc);
        return NULL;
    }
    const int64_t CHUNK = 256;

    for (;;) {
        int64_t start_r = 0;
        pthread_mutex_lock(&ctx->lock);
        if (ctx->failed || ctx->next_row >= ctx->num_rows) {
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        start_r = ctx->next_row;
        ctx->next_row = (start_r + CHUNK < ctx->num_rows) ? (start_r + CHUNK) : ctx->num_rows;
        pthread_mutex_unlock(&ctx->lock);

        int64_t end_r = (start_r + CHUNK < ctx->num_rows) ? (start_r + CHUNK) : ctx->num_rows;
        for (int64_t r = start_r; r < end_r; r++) {
            int64_t abs_r = ctx->arr_offset + r;
            if (!row_is_valid(ctx->validity, abs_r)) {
                ctx->row_status[r] = 1;
                ctx->row_len[r] = 0;
                continue;
            }
            int64_t s_off = 0, e_off = 0;
            get_str_span(ctx->offsets, ctx->is_large_str, abs_r, &s_off, &e_off);
            if (e_off <= s_off) {
                ctx->row_status[r] = 1;
                ctx->row_len[r] = 0;
                continue;
            }
            size_t slen = (size_t)(e_off - s_off);
            const uint8_t *ptr = ctx->data + s_off;
            int cls = hbpe_scan_row_classify(ctx->tok, ptr, slen);
            if (cls == 0) {
                ctx->row_status[r] = 2;
                ctx->row_len[r] = 0;
                continue;
            }
            size_t l_start = 0, l_cnt = 0;
            int ok;
            if (cls == 1) {
                ok = hbpe_encode_ascii_row(ctx->tok, &sc, ptr, slen, ctx->cap, ctx->eos_id, ctx->bfd_truncate, vec, &l_start, &l_cnt);
            } else if (cls == 2) {
                ok = hbpe_encode_utf8_row(ctx->tok, &sc, ptr, slen, ctx->cap, ctx->eos_id, ctx->bfd_truncate, vec, &l_start, &l_cnt);
            } else {
                ok = hbpe_encode_added_split_row(ctx->tok, &sc, ptr, slen, cls == 4, ctx->cap, ctx->eos_id, ctx->bfd_truncate, vec, &l_start, &l_cnt);
            }
            if (!ok) {
                ctx->thread_vecs[tid] = local_vec;
                pthread_mutex_lock(&ctx->lock);
                ctx->failed = 1;
                pthread_mutex_unlock(&ctx->lock);
                hbpe_scratch_free(&sc);
                return NULL;
            }
            if (l_cnt == 0) {
                ctx->row_status[r] = 1;
                ctx->row_len[r] = 0;
            } else {
                ctx->row_status[r] = 0;
                ctx->row_tid[r] = (uint8_t)tid;
                ctx->row_local_off[r] = l_start;
                ctx->row_len[r] = (int64_t)l_cnt;
            }
        }
    }
    ctx->thread_vecs[tid] = local_vec;
    hbpe_scratch_free(&sc);
    return NULL;
}

static void *tok_phase2_worker(void *arg_ptr) {
    tok_worker_arg_t *wa = (tok_worker_arg_t *)arg_ptr;
    tok_ctx_t *ctx = wa->ctx;
    int tid = wa->tid;
    int64_t r0 = (ctx->num_rows * tid) / ctx->num_threads;
    int64_t r1 = (ctx->num_rows * (tid + 1)) / ctx->num_threads;
    for (int64_t r = r0; r < r1; r++) {
        if (ctx->row_status[r] != 0) continue;
        int64_t len = ctx->row_len[r];
        const int32_t *src = ctx->thread_vecs[ctx->row_tid[r]].buf + ctx->row_local_off[r];
        int32_t *dst = ctx->flat_ids + ctx->out_offsets64[r];
        hbpe_memcpy(dst, src, (size_t)len * sizeof(int32_t));
    }
    return NULL;
}

hbpe_tok_result_t *hbpe_tokenize_batch(
    const hbpe_tokenizer_t *tok,
    const uint8_t *validity,
    const void *offsets,
    const uint8_t *data,
    int64_t arr_offset,
    int64_t num_rows,
    int32_t is_large_str,
    int64_t max_length,
    int32_t eos_id,
    int32_t bfd_truncate,
    int32_t num_threads,
    int32_t drop_rejected_when_no_fallback
) {
    hbpe_tok_result_t *res = (hbpe_tok_result_t *)hbpe_calloc(1, sizeof(hbpe_tok_result_t));
    if (!res) return NULL;
    if (!tok || !offsets || num_rows < 0) { res->err = 1; return res; }
    if (num_rows == 0) {
        res->flat_offsets32 = (int32_t *)hbpe_calloc(1, sizeof(int32_t));
        res->flat_offsets64 = (int64_t *)hbpe_calloc(1, sizeof(int64_t));
        return res;
    }
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if ((int64_t)num_threads > num_rows) num_threads = (int32_t)num_rows;

    int64_t cap = -1;
    if (max_length >= 0) {
        if (bfd_truncate) cap = max_length;
        else cap = (eos_id >= 0) ? (max_length > 0 ? max_length - 1 : 0) : max_length;
    }

    tok_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.tok = tok;
    ctx.validity = validity;
    ctx.offsets = offsets;
    ctx.data = data;
    ctx.arr_offset = arr_offset;
    ctx.num_rows = num_rows;
    ctx.is_large_str = is_large_str;
    ctx.cap = cap;
    ctx.eos_id = eos_id;
    ctx.bfd_truncate = bfd_truncate ? 1 : 0;
    ctx.num_threads = num_threads;
    pthread_mutex_init(&ctx.lock, NULL);

    ctx.row_status = (uint8_t *)hbpe_calloc((size_t)num_rows, sizeof(uint8_t));
    ctx.row_tid = (uint8_t *)hbpe_calloc((size_t)num_rows, sizeof(uint8_t));
    ctx.row_local_off = (size_t *)hbpe_calloc((size_t)num_rows, sizeof(size_t));
    ctx.row_len = (int64_t *)hbpe_calloc((size_t)num_rows, sizeof(int64_t));
    ctx.thread_vecs = (id_vec_t *)hbpe_calloc((size_t)num_threads, sizeof(id_vec_t));
    pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)num_threads, sizeof(pthread_t));
    tok_worker_arg_t *wargs = (tok_worker_arg_t *)hbpe_calloc((size_t)num_threads, sizeof(tok_worker_arg_t));

    if (!ctx.row_status || !ctx.row_tid || !ctx.row_local_off || !ctx.row_len || !ctx.thread_vecs || !threads || !wargs) {
        res->err = 2;
        goto cleanup;
    }

    int spawned = 0;
    for (int t = 0; t < num_threads; t++) {
        wargs[t] = (tok_worker_arg_t){&ctx, t};
        if (pthread_create(&threads[t], NULL, tok_phase1_worker, &wargs[t]) != 0) {
            pthread_mutex_lock(&ctx.lock);
            ctx.failed = 1;
            pthread_mutex_unlock(&ctx.lock);
            break;
        }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (ctx.failed || spawned != num_threads) { res->err = 3; goto cleanup; }

    int64_t n_fb = 0, n_rej = 0, tot_toks = 0;
    for (int64_t r = 0; r < num_rows; r++) {
        if (ctx.row_status[r] == 2) n_fb++;
        else if (ctx.row_status[r] == 1) n_rej++;
        else tot_toks += ctx.row_len[r];
    }

    int compact_drop = (n_fb == 0 && drop_rejected_when_no_fallback);
    int64_t out_rows = compact_drop ? (num_rows - n_rej) : num_rows;

    ctx.out_offsets64 = (int64_t *)hbpe_malloc((size_t)(num_rows + 1) * sizeof(int64_t));
    res->flat_ids = (int32_t *)hbpe_malloc((size_t)(tot_toks > 0 ? tot_toks : 1) * sizeof(int32_t));
    if (!ctx.out_offsets64 || !res->flat_ids) { res->err = 4; goto cleanup; }

    int64_t cur_off = 0;
    for (int64_t r = 0; r < num_rows; r++) {
        ctx.out_offsets64[r] = cur_off;
        if (ctx.row_status[r] == 0) cur_off += ctx.row_len[r];
    }
    ctx.out_offsets64[num_rows] = cur_off;
    ctx.flat_ids = res->flat_ids;

    spawned = 0;
    for (int t = 0; t < num_threads; t++) {
        if (pthread_create(&threads[t], NULL, tok_phase2_worker, &wargs[t]) != 0) { res->err = 5; break; }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (res->err) goto cleanup;

    if (n_fb > 0) {
        res->fallback_indices = (int64_t *)hbpe_malloc((size_t)n_fb * sizeof(int64_t));
        if (!res->fallback_indices) { res->err = 6; goto cleanup; }
        int64_t k = 0;
        for (int64_t r = 0; r < num_rows; r++) {
            if (ctx.row_status[r] == 2) res->fallback_indices[k++] = r;
        }
    }

    if (compact_drop) {
        int32_t large = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
        res->large_offsets = large;
        if (large) {
            res->flat_offsets64 = (int64_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int64_t));
            if (!res->flat_offsets64) { res->err = 7; goto cleanup; }
            int64_t k = 0;
            for (int64_t r = 0; r < num_rows; r++) {
                if (ctx.row_status[r] == 0) res->flat_offsets64[k++] = ctx.out_offsets64[r];
            }
            res->flat_offsets64[out_rows] = tot_toks;
            free(ctx.out_offsets64);
            ctx.out_offsets64 = NULL;
        } else {
            res->flat_offsets32 = (int32_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int32_t));
            if (!res->flat_offsets32) { res->err = 7; goto cleanup; }
            int64_t k = 0;
            for (int64_t r = 0; r < num_rows; r++) {
                if (ctx.row_status[r] == 0) res->flat_offsets32[k++] = (int32_t)ctx.out_offsets64[r];
            }
            res->flat_offsets32[out_rows] = (int32_t)tot_toks;
            free(ctx.out_offsets64);
            ctx.out_offsets64 = NULL;
        }
    } else {
        res->flat_offsets64 = ctx.out_offsets64;
        ctx.out_offsets64 = NULL;
        res->large_offsets = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
        if (n_fb == 0 && !res->large_offsets) {
            res->flat_offsets32 = (int32_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int32_t));
            if (!res->flat_offsets32) { res->err = 8; goto cleanup; }
            for (int64_t r = 0; r <= out_rows; r++) res->flat_offsets32[r] = (int32_t)res->flat_offsets64[r];
        }
    }

    res->row_status = ctx.row_status; ctx.row_status = NULL;
    res->row_out_lens = ctx.row_len; ctx.row_len = NULL;
    res->num_rows = num_rows;
    res->num_out_rows = out_rows;
    res->total_tokens = tot_toks;
    res->num_fallback = n_fb;
    res->num_rejected = n_rej;

cleanup:
    pthread_mutex_destroy(&ctx.lock);
    free(ctx.row_status);
    free(ctx.row_tid);
    free(ctx.row_local_off);
    free(ctx.row_len);
    free(ctx.out_offsets64);
    if (ctx.thread_vecs) {
        for (int t = 0; t < num_threads; t++) free(ctx.thread_vecs[t].buf);
        free(ctx.thread_vecs);
    }
    free(threads);
    free(wargs);
    if (res->err) {
        free(res->flat_ids); res->flat_ids = NULL;
        free(res->flat_offsets64); res->flat_offsets64 = NULL;
        free(res->flat_offsets32); res->flat_offsets32 = NULL;
        free(res->fallback_indices); res->fallback_indices = NULL;
        free(res->row_status); res->row_status = NULL;
        free(res->row_out_lens); res->row_out_lens = NULL;
        free(res->fb_data); res->fb_data = NULL;
        free(res->fb_offsets); res->fb_offsets = NULL;
    }
    return res;
}

void hbpe_free_tok_result(hbpe_tok_result_t *res, int free_data_buffers) {
    if (!res) return;
    if (free_data_buffers) {
        free(res->flat_ids);
        free(res->flat_offsets64);
        free(res->flat_offsets32);
    }
    free(res->fb_data);
    free(res->fb_offsets);
    free(res->fallback_indices);
    free(res->row_status);
    free(res->row_out_lens);
    free(res);
}

typedef struct {
    const int32_t *fast_ids;
    const int64_t *fast_offsets;
    const uint8_t *row_status;
    const int64_t *fb_map;
    const int64_t *fb_offsets;
    const int32_t *fb_ids;
    const int64_t *out_row_map;
    const int64_t *out_offsets;
    int32_t *dst_ids;
    int64_t num_out_rows;
    int32_t num_threads;
} stitch_ctx_t;

typedef struct {
    stitch_ctx_t *ctx;
    int tid;
} stitch_warg_t;

static void *stitch_worker(void *arg_ptr) {
    stitch_warg_t *wa = (stitch_warg_t *)arg_ptr;
    stitch_ctx_t *ctx = wa->ctx;
    int64_t r0 = (ctx->num_out_rows * wa->tid) / ctx->num_threads;
    int64_t r1 = (ctx->num_out_rows * (wa->tid + 1)) / ctx->num_threads;
    for (int64_t out_r = r0; out_r < r1; out_r++) {
        int64_t r = ctx->out_row_map[out_r];
        int64_t dst_off = ctx->out_offsets[out_r];
        int64_t len = ctx->out_offsets[out_r + 1] - dst_off;
        if (len <= 0) continue;
        if (ctx->row_status[r] == 0) {
            hbpe_memcpy(ctx->dst_ids + dst_off, ctx->fast_ids + ctx->fast_offsets[r], (size_t)len * sizeof(int32_t));
        } else {
            int64_t fb_i = ctx->fb_map[r];
            hbpe_memcpy(ctx->dst_ids + dst_off, ctx->fb_ids + ctx->fb_offsets[fb_i], (size_t)len * sizeof(int32_t));
        }
    }
    return NULL;
}

hbpe_stitch_result_t *hbpe_stitch_batch(
    const hbpe_tok_result_t *fast_res,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    const uint8_t *fb_rejected,
    int64_t num_fb,
    int32_t drop_rejected,
    int32_t num_threads
) {
    hbpe_stitch_result_t *out = (hbpe_stitch_result_t *)hbpe_calloc(1, sizeof(hbpe_stitch_result_t));
    if (!out) return NULL;
    if (!fast_res || (num_fb > 0 && (!fb_offsets || !fb_ids || !fb_rejected))) { out->err = 1; return out; }
    int64_t num_rows = fast_res->num_rows;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;

    int64_t *fb_map = (int64_t *)hbpe_malloc((size_t)(num_rows > 0 ? num_rows : 1) * sizeof(int64_t));
    int64_t *out_row_map = (int64_t *)hbpe_malloc((size_t)(num_rows > 0 ? num_rows : 1) * sizeof(int64_t));
    int64_t *out_off = (int64_t *)hbpe_malloc((size_t)(num_rows + 1) * sizeof(int64_t));
    if (!fb_map || !out_row_map || !out_off) {
        free(fb_map); free(out_row_map); free(out_off); out->err = 2; return out;
    }
    for (int64_t r = 0; r < num_rows; r++) fb_map[r] = -1;
    for (int64_t k = 0; k < num_fb; k++) fb_map[fast_res->fallback_indices[k]] = k;

    int64_t out_rows = 0, tot_toks = 0;
    for (int64_t r = 0; r < num_rows; r++) {
        uint8_t st = fast_res->row_status[r];
        int is_rej = (st == 1) || (st == 2 && fb_rejected[fb_map[r]]);
        if (drop_rejected && is_rej) continue;
        out_off[out_rows] = tot_toks;
        out_row_map[out_rows] = r;
        out_rows++;
        if (st == 0) tot_toks += fast_res->flat_offsets64[r + 1] - fast_res->flat_offsets64[r];
        else if (st == 2) { int64_t fi = fb_map[r]; tot_toks += fb_offsets[fi + 1] - fb_offsets[fi]; }
    }
    out_off[out_rows] = tot_toks;

    int32_t *dst_ids = (int32_t *)hbpe_malloc((size_t)(tot_toks > 0 ? tot_toks : 1) * sizeof(int32_t));
    if (!dst_ids) { free(fb_map); free(out_row_map); free(out_off); out->err = 3; return out; }

    if (out_rows > 0) {
        if ((int64_t)num_threads > out_rows) num_threads = (int32_t)out_rows;
        stitch_ctx_t ctx = {
            fast_res->flat_ids, fast_res->flat_offsets64, fast_res->row_status,
            fb_map, fb_offsets, fb_ids, out_row_map, out_off, dst_ids, out_rows, num_threads
        };
        pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)num_threads, sizeof(pthread_t));
        stitch_warg_t *wargs = (stitch_warg_t *)hbpe_calloc((size_t)num_threads, sizeof(stitch_warg_t));
        if (!threads || !wargs) {
            free(threads); free(wargs); free(dst_ids); free(fb_map); free(out_row_map); free(out_off);
            out->err = 4; return out;
        }
        int spawned = 0;
        for (int t = 0; t < num_threads; t++) {
            wargs[t] = (stitch_warg_t){&ctx, t};
            if (pthread_create(&threads[t], NULL, stitch_worker, &wargs[t]) != 0) { out->err = 5; break; }
            spawned++;
        }
        for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
        free(threads);
        free(wargs);
        if (out->err) { free(dst_ids); free(fb_map); free(out_row_map); free(out_off); return out; }
    }

    free(fb_map);
    free(out_row_map);
    out->flat_ids = dst_ids;
    out->num_out_rows = out_rows;
    out->total_tokens = tot_toks;
    out->large_offsets = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
    if (out->large_offsets) {
        out->flat_offsets64 = out_off;
    } else {
        out->flat_offsets32 = (int32_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int32_t));
        if (!out->flat_offsets32) {
            free(dst_ids); free(out_off); out->flat_ids = NULL; out->err = 6; return out;
        }
        for (int64_t r = 0; r <= out_rows; r++) out->flat_offsets32[r] = (int32_t)out_off[r];
        free(out_off);
    }
    return out;
}

void hbpe_free_stitch_result(hbpe_stitch_result_t *res, int free_data_buffers) {
    if (!res) return;
    if (free_data_buffers) {
        free(res->flat_ids);
        free(res->flat_offsets64);
        free(res->flat_offsets32);
    }
    free(res);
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
    if (!sc->slots && !hbpe_scratch_ensure_cache(sc, (uint8_t)(tok->ignore_merges && tok->has_direct_vocab))) return 0;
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
