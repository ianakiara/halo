#include "hbpe_common.h"

static inline uint32_t pq_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int thrift_read_uleb128(const uint8_t **p, const uint8_t *end, uint64_t *out) {
    uint64_t val = 0;
    int shift = 0;
    while (*p < end) {
        uint8_t b = *(*p)++;
        if (shift >= 63 && b > 1) return 0;
        val |= (uint64_t)(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0) { *out = val; return 1; }
        shift += 7;
    }
    return 0;
}

static inline int32_t thrift_zigzag32(uint32_t n) {
    return (int32_t)((n >> 1) ^ (uint32_t)(-(int32_t)(n & 1U)));
}

static int thrift_read_i32(const uint8_t **p, const uint8_t *end, int32_t *out) {
    uint64_t u = 0;
    if (!thrift_read_uleb128(p, end, &u)) return 0;
    *out = thrift_zigzag32((uint32_t)u);
    return 1;
}

static int thrift_read_field_hdr(
    const uint8_t **p, const uint8_t *end, int16_t *last_fid, int16_t *out_fid, uint8_t *out_type
) {
    if (*p >= end) return 0;
    uint8_t b = *(*p)++;
    if (b == 0) { *out_type = 0; return 1; }
    uint8_t delta = (b >> 4) & 0x0FU;
    *out_type = b & 0x0FU;
    if (delta == 0) {
        int32_t fid = 0;
        if (!thrift_read_i32(p, end, &fid)) return 0;
        *out_fid = (int16_t)fid;
    } else {
        *out_fid = (int16_t)(*last_fid + (int16_t)delta);
    }
    *last_fid = *out_fid;
    return 1;
}

static int thrift_skip_value(const uint8_t **p, const uint8_t *end, uint8_t t, int in_container, int depth) {
    if (depth > 32) return 0;
    switch (t) {
        case 1:
        case 2:
            if (in_container) {
                if (*p >= end) return 0;
                (*p)++;
            }
            return 1;
        case 3:
            if (*p >= end) return 0;
            (*p)++;
            return 1;
        case 4:
        case 5:
        case 6: {
            uint64_t v = 0;
            return thrift_read_uleb128(p, end, &v);
        }
        case 7:
            if ((size_t)(end - *p) < 8) return 0;
            *p += 8;
            return 1;
        case 8: {
            uint64_t n = 0;
            if (!thrift_read_uleb128(p, end, &n) || n > (uint64_t)(end - *p)) return 0;
            *p += (size_t)n;
            return 1;
        }
        case 9:
        case 10: {
            if (*p >= end) return 0;
            uint8_t hdr = *(*p)++;
            uint64_t cnt = (hdr >> 4) & 0x0FU;
            uint8_t et = hdr & 0x0FU;
            if (cnt == 15) {
                if (!thrift_read_uleb128(p, end, &cnt)) return 0;
            }
            for (uint64_t i = 0; i < cnt; i++) {
                if (!thrift_skip_value(p, end, et, 1, depth + 1)) return 0;
            }
            return 1;
        }
        case 11: {
            uint64_t cnt = 0;
            if (!thrift_read_uleb128(p, end, &cnt)) return 0;
            if (cnt > 0) {
                if (*p >= end) return 0;
                uint8_t kv = *(*p)++;
                uint8_t kt = (kv >> 4) & 0x0FU;
                uint8_t vt = kv & 0x0FU;
                for (uint64_t i = 0; i < cnt; i++) {
                    if (!thrift_skip_value(p, end, kt, 1, depth + 1)) return 0;
                    if (!thrift_skip_value(p, end, vt, 1, depth + 1)) return 0;
                }
            }
            return 1;
        }
        case 12: {
            int16_t fid = 0, last_fid = 0;
            uint8_t ft = 0;
            for (;;) {
                if (!thrift_read_field_hdr(p, end, &last_fid, &fid, &ft)) return 0;
                if (ft == 0) break;
                if (!thrift_skip_value(p, end, ft, 0, depth + 1)) return 0;
            }
            return 1;
        }
        default:
            return 0;
    }
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    int32_t rep_encoding;
} pq_page_hdr_t;

static int pq_parse_page_header(const uint8_t **p, const uint8_t *end, pq_page_hdr_t *h) {
    memset(h, 0, sizeof(*h));
    h->page_type = -1;
    h->encoding = -1;
    h->def_encoding = -1;
    h->rep_encoding = -1;
    int16_t fid = 0, last_fid = 0;
    uint8_t ft = 0;
    for (;;) {
        if (!thrift_read_field_hdr(p, end, &last_fid, &fid, &ft)) return 0;
        if (ft == 0) break;
        if (fid == 1 && ft == 5) { if (!thrift_read_i32(p, end, &h->page_type)) return 0; }
        else if (fid == 2 && ft == 5) { if (!thrift_read_i32(p, end, &h->uncomp_size)) return 0; }
        else if (fid == 3 && ft == 5) { if (!thrift_read_i32(p, end, &h->comp_size)) return 0; }
        else if (fid == 5 && ft == 12) {
            int16_t sfid = 0, slast = 0;
            uint8_t sft = 0;
            for (;;) {
                if (!thrift_read_field_hdr(p, end, &slast, &sfid, &sft)) return 0;
                if (sft == 0) break;
                if (sfid == 1 && sft == 5) { if (!thrift_read_i32(p, end, &h->num_values)) return 0; }
                else if (sfid == 2 && sft == 5) { if (!thrift_read_i32(p, end, &h->encoding)) return 0; }
                else if (sfid == 3 && sft == 5) { if (!thrift_read_i32(p, end, &h->def_encoding)) return 0; }
                else if (sfid == 4 && sft == 5) { if (!thrift_read_i32(p, end, &h->rep_encoding)) return 0; }
                else { if (!thrift_skip_value(p, end, sft, 0, 1)) return 0; }
            }
        } else if (fid == 7 && ft == 12) {
            int16_t sfid = 0, slast = 0;
            uint8_t sft = 0;
            for (;;) {
                if (!thrift_read_field_hdr(p, end, &slast, &sfid, &sft)) return 0;
                if (sft == 0) break;
                if (sfid == 1 && sft == 5) { if (!thrift_read_i32(p, end, &h->num_values)) return 0; }
                else if (sfid == 2 && sft == 5) { if (!thrift_read_i32(p, end, &h->encoding)) return 0; }
                else { if (!thrift_skip_value(p, end, sft, 0, 1)) return 0; }
            }
        } else {
            if (!thrift_skip_value(p, end, ft, 0, 0)) return 0;
        }
    }
    return 1;
}

static int pq_decode_rle_bitpacked(
    const uint8_t *in, size_t in_len, uint32_t bit_width, uint32_t target_count, uint32_t *out
) {
    if (bit_width > 32U) return 0;
    if (bit_width == 0U) {
        memset(out, 0, (size_t)target_count * sizeof(uint32_t));
        return 1;
    }
    const uint8_t *p = in;
    const uint8_t *end = in + in_len;
    uint32_t produced = 0;
    uint32_t byte_width = (bit_width + 7U) >> 3;
    uint64_t mask = (bit_width == 32U) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);

    while (produced < target_count) {
        uint64_t header = 0;
        if (!thrift_read_uleb128(&p, end, &header)) return 0;
        if ((header & 1ULL) == 0ULL) {
            uint64_t count = header >> 1;
            if ((size_t)(end - p) < byte_width) return 0;
            uint32_t val = 0;
            for (uint32_t k = 0; k < byte_width; k++) val |= ((uint32_t)p[k]) << (8U * k);
            p += byte_width;
            val &= (uint32_t)mask;
            uint64_t rem = (uint64_t)(target_count - produced);
            uint32_t emit = (count < rem) ? (uint32_t)count : (uint32_t)rem;
            for (uint32_t k = 0; k < emit; k++) out[produced++] = val;
        } else {
            uint64_t ngroups = header >> 1;
            if (ngroups > (uint64_t)(SIZE_MAX / bit_width)) return 0;
            size_t total_bytes = (size_t)(ngroups * bit_width);
            if (total_bytes > (size_t)(end - p)) return 0;
            uint64_t total_vals = ngroups * 8ULL;
            uint64_t bitbuf = 0;
            uint32_t bits_in = 0;
            size_t bp = 0;
            for (uint64_t k = 0; k < total_vals; k++) {
                while (bits_in < bit_width) {
                    bitbuf |= ((uint64_t)p[bp++]) << bits_in;
                    bits_in += 8U;
                }
                uint32_t v = (uint32_t)(bitbuf & mask);
                bitbuf >>= bit_width;
                bits_in -= bit_width;
                if (produced < target_count) out[produced++] = v;
            }
            p += total_bytes;
        }
    }
    return 1;
}

static int pq_decode_def_levels_bw1(
    const uint8_t *in, size_t in_len, uint32_t num_values, uint8_t *out_valid, uint32_t *out_n_valid
) {
    const uint8_t *p = in;
    const uint8_t *end = in + in_len;
    uint32_t produced = 0;
    uint32_t n_valid = 0;
    while (produced < num_values) {
        uint64_t header = 0;
        if (!thrift_read_uleb128(&p, end, &header)) return 0;
        if ((header & 1ULL) == 0ULL) {
            uint64_t count = header >> 1;
            if (p >= end) return 0;
            uint8_t val = (*p++) & 1U;
            uint64_t rem = (uint64_t)(num_values - produced);
            uint32_t emit = (count < rem) ? (uint32_t)count : (uint32_t)rem;
            if (emit > 0) memset(out_valid + produced, val, emit);
            produced += emit;
            if (val) n_valid += emit;
        } else {
            uint64_t ngroups = header >> 1;
            if (ngroups > (uint64_t)(end - p)) return 0;
            for (uint64_t g = 0; g < ngroups; g++) {
                uint8_t byte = *p++;
                for (int b = 0; b < 8 && produced < num_values; b++) {
                    uint8_t v = (byte >> b) & 1U;
                    out_valid[produced++] = v;
                    n_valid += v;
                }
            }
        }
    }
    *out_n_valid = n_valid;
    return 1;
}

typedef struct {
    uint32_t off;
    uint32_t len;
} pq_dict_entry_t;

typedef struct {
    uint8_t *buf;
    size_t buf_size;
    pq_dict_entry_t *entries;
    uint32_t num_entries;
    int ready;
} pq_rg_dict_t;

typedef struct {
    int32_t rg_idx;
    const uint8_t *comp_ptr;
    uint32_t comp_size;
    uint32_t uncomp_size;
    uint32_t num_values;
    int32_t encoding;
    uint8_t comp_type;
    int64_t row_start;
} pq_data_page_t;

typedef struct {
    const hbpe_tokenizer_t *tok;
    const pq_data_page_t *pages;
    int64_t num_pages;
    const pq_rg_dict_t *rg_dicts;
    int32_t max_def_level;
    int64_t cap;
    int32_t eos_id;
    int32_t bfd_truncate;
    int32_t num_threads;

    pthread_mutex_t lock;
    int64_t next_page;
    int32_t failed;

    uint8_t *row_status;
    uint8_t *row_tid;
    size_t *row_local_off;
    int64_t *row_len;

    id_vec_t *thread_vecs;
    fb_byte_vec_t *thread_fb_vecs;

    int64_t *out_offsets64;
    int32_t *flat_ids;
    int64_t num_rows;

    uint8_t *mapped;
    size_t file_size;
    pq_rg_dict_t *rg_dicts_owned;
    int64_t num_rgs;
    pq_data_page_t *pages_owned;
    pthread_t *threads;
    void *wargs;

    int64_t n_fb;
    int64_t n_rej;
    int64_t tot_toks;
    int64_t fb_bytes;
} pq_ctx_t;

typedef struct {
    pq_ctx_t *ctx;
    int tid;
} pq_warg_t;

static void *pq_phase1_worker(void *arg_ptr) {
    pq_warg_t *wa = (pq_warg_t *)arg_ptr;
    pq_ctx_t *ctx = wa->ctx;
    int tid = wa->tid;
    hbpe_worker_scratch_t sc;
    if (!hbpe_scratch_init(&sc)) {
        pthread_mutex_lock(&ctx->lock);
        if (!ctx->failed) ctx->failed = 2;
        pthread_mutex_unlock(&ctx->lock);
        hbpe_scratch_free(&sc);
        return NULL;
    }

    /* Keep hot per-token output headers on each worker's stack to avoid cross-core false sharing
     * across adjacent 24-byte entries in ctx->thread_vecs / ctx->thread_fb_vecs. */
    id_vec_t local_vec = {0, 0, 0};
    id_vec_t *vec = &local_vec;
    size_t init_cap = hbpe_worker_vec_initial_cap(ctx->num_rows, ctx->num_threads);
    if (!hbpe_id_vec_reserve(vec, init_cap)) {
        ctx->thread_vecs[tid] = local_vec;
        pthread_mutex_lock(&ctx->lock);
        if (!ctx->failed) ctx->failed = 2;
        pthread_mutex_unlock(&ctx->lock);
        hbpe_scratch_free(&sc);
        return NULL;
    }

    fb_byte_vec_t local_fb_vec = {0, 0, 0};
    fb_byte_vec_t *fb_vec = &local_fb_vec;
    uint8_t *page_buf = NULL;
    size_t page_buf_cap = 0;
    uint8_t *valid_buf = NULL;
    size_t valid_buf_cap = 0;
    uint32_t *didx_buf = NULL;
    size_t didx_buf_cap = 0;

    for (;;) {
        int64_t pi = 0;
        pthread_mutex_lock(&ctx->lock);
        if (ctx->failed || ctx->next_page >= ctx->num_pages) {
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        pi = ctx->next_page++;
        pthread_mutex_unlock(&ctx->lock);

        const pq_data_page_t *pg = &ctx->pages[pi];
        const uint8_t *raw = NULL;
        if (pg->comp_type == 0) {
            if (pg->comp_size != pg->uncomp_size) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            raw = pg->comp_ptr;
        } else {
            if (pg->uncomp_size > page_buf_cap) {
                size_t nc = pg->uncomp_size ? pg->uncomp_size : 1;
                uint8_t *nb = (uint8_t *)hbpe_realloc(page_buf, nc);
                if (!nb) {
                    pthread_mutex_lock(&ctx->lock);
                    if (!ctx->failed) ctx->failed = 2;
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                page_buf = nb;
                page_buf_cap = nc;
            }
            if (!hbpe_snappy_decompress(pg->comp_ptr, pg->comp_size, page_buf, pg->uncomp_size)) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            raw = page_buf;
        }

        const uint8_t *cur = raw;
        const uint8_t *end = raw + pg->uncomp_size;
        uint32_t nvals = pg->num_values;
        uint32_t n_valid = nvals;

        if (ctx->max_def_level == 1 && nvals > 0) {
            if ((size_t)(end - cur) < 4) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            uint32_t def_len = pq_read_le32(cur);
            cur += 4;
            if ((size_t)(end - cur) < def_len) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            if (nvals > valid_buf_cap) {
                uint8_t *nv = (uint8_t *)hbpe_realloc(valid_buf, nvals);
                if (!nv) {
                    pthread_mutex_lock(&ctx->lock);
                    if (!ctx->failed) ctx->failed = 2;
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                valid_buf = nv;
                valid_buf_cap = nvals;
            }
            if (!pq_decode_def_levels_bw1(cur, def_len, nvals, valid_buf, &n_valid)) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            cur += def_len;
        }

        int is_dict = (pg->encoding == 2 || pg->encoding == 8);
        const pq_rg_dict_t *dict = is_dict ? &ctx->rg_dicts[pg->rg_idx] : NULL;
        if (is_dict && n_valid > 0) {
            if (!dict->ready || cur >= end) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            uint32_t bw = (uint32_t)(*cur++);
            if (n_valid > didx_buf_cap) {
                uint32_t *nd = (uint32_t *)hbpe_realloc(didx_buf, (size_t)n_valid * sizeof(uint32_t));
                if (!nd) {
                    pthread_mutex_lock(&ctx->lock);
                    if (!ctx->failed) ctx->failed = 2;
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                didx_buf = nd;
                didx_buf_cap = n_valid;
            }
            if (!pq_decode_rle_bitpacked(cur, (size_t)(end - cur), bw, n_valid, didx_buf)) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
        }

        uint32_t vi = 0;
        int page_err = 0;
        for (uint32_t v = 0; v < nvals; v++) {
            int64_t r = pg->row_start + (int64_t)v;
            if (ctx->max_def_level == 1 && !valid_buf[v]) {
                ctx->row_status[r] = 1;
                ctx->row_len[r] = 0;
                continue;
            }
            const uint8_t *ptr = NULL;
            size_t slen = 0;
            if (is_dict) {
                uint32_t didx = didx_buf[vi++];
                if (didx >= dict->num_entries) { page_err = 10; break; }
                ptr = dict->buf + dict->entries[didx].off;
                slen = dict->entries[didx].len;
            } else {
                if ((size_t)(end - cur) < 4) { page_err = 10; break; }
                slen = (size_t)pq_read_le32(cur);
                cur += 4;
                if (slen > (size_t)(end - cur)) { page_err = 10; break; }
                ptr = cur;
                cur += slen;
            }
            if (slen == 0) {
                ctx->row_status[r] = 1;
                ctx->row_len[r] = 0;
                continue;
            }
            int cls = hbpe_scan_row_classify(ctx->tok, ptr, slen);
            if (cls == 0) {
                size_t f_off = 0;
                if (!hbpe_fb_byte_vec_append(fb_vec, ptr, slen, &f_off)) { page_err = 2; break; }
                ctx->row_status[r] = 2;
                ctx->row_tid[r] = (uint8_t)tid;
                ctx->row_local_off[r] = f_off;
                ctx->row_len[r] = (int64_t)slen;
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
            if (!ok) { page_err = 2; break; }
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
        if (page_err) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->failed) ctx->failed = page_err;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
    }

    ctx->thread_vecs[tid] = local_vec;
    ctx->thread_fb_vecs[tid] = local_fb_vec;
    free(page_buf);
    free(valid_buf);
    free(didx_buf);
    hbpe_scratch_free(&sc);
    return NULL;
}

static void *pq_phase2_worker(void *arg_ptr) {
    pq_warg_t *wa = (pq_warg_t *)arg_ptr;
    pq_ctx_t *ctx = wa->ctx;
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

static void pq_ctx_release_input(pq_ctx_t *ctx) {
    if (ctx->mapped && ctx->mapped != MAP_FAILED) munmap(ctx->mapped, ctx->file_size);
    ctx->mapped = NULL;
    ctx->file_size = 0;
    if (ctx->rg_dicts_owned) {
        for (int64_t rg = 0; rg < ctx->num_rgs; rg++) {
            free(ctx->rg_dicts_owned[rg].buf);
            free(ctx->rg_dicts_owned[rg].entries);
        }
        free(ctx->rg_dicts_owned);
        ctx->rg_dicts_owned = NULL;
    }
    ctx->num_rgs = 0;
    free(ctx->pages_owned);
    ctx->pages_owned = NULL;
}

static void pq_ctx_free(pq_ctx_t *ctx) {
    pq_ctx_release_input(ctx);
    pthread_mutex_destroy(&ctx->lock);
    free(ctx->row_status);
    free(ctx->row_tid);
    free(ctx->row_local_off);
    free(ctx->row_len);
    free(ctx->out_offsets64);
    if (ctx->thread_vecs) {
        for (int t = 0; t < ctx->num_threads; t++) free(ctx->thread_vecs[t].buf);
        free(ctx->thread_vecs);
    }
    if (ctx->thread_fb_vecs) {
        for (int t = 0; t < ctx->num_threads; t++) free(ctx->thread_fb_vecs[t].buf);
        free(ctx->thread_fb_vecs);
    }
    free(ctx->threads);
    free(ctx->wargs);
}

static int32_t pq_prepare_and_phase1(
    const hbpe_tokenizer_t *tok,
    const char *parquet_path,
    const int64_t *chunk_offsets,
    const int64_t *chunk_sizes,
    const uint8_t *comp_types,
    int64_t num_rgs,
    int64_t expected_rows,
    int32_t max_def_level,
    int64_t max_length,
    int32_t eos_id,
    int32_t bfd_truncate,
    int32_t num_threads,
    pq_ctx_t *ctx
) {
    memset(ctx, 0, sizeof(*ctx));
    pthread_mutex_init(&ctx->lock, NULL);

    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return 10;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return 10; }
    size_t file_size = (size_t)st.st_size;
    uint8_t *mapped = (uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 10;

    ctx->mapped = mapped;
    ctx->file_size = file_size;
    ctx->num_rgs = num_rgs;
    ctx->rg_dicts_owned = (pq_rg_dict_t *)hbpe_calloc((size_t)num_rgs, sizeof(pq_rg_dict_t));
    if (!ctx->rg_dicts_owned) return 2;

    pq_data_page_t *pages = NULL;
    int64_t num_pages = 0, pages_cap = 0, total_rows = 0;

    for (int64_t rg = 0; rg < num_rgs; rg++) {
        int64_t off = chunk_offsets[rg];
        int64_t sz = chunk_sizes[rg];
        uint8_t ctype = comp_types[rg];
        if (off < 0 || sz <= 0 || (uint64_t)off + (uint64_t)sz > (uint64_t)file_size || ctype > 1U) {
            free(pages);
            return 10;
        }
        const uint8_t *cur = mapped + off;
        const uint8_t *cend = cur + sz;
        while (cur < cend) {
            pq_page_hdr_t ph;
            if (!pq_parse_page_header(&cur, cend, &ph)) { free(pages); return 10; }
            if (ph.comp_size < 0 || ph.uncomp_size < 0 || ph.num_values < 0 ||
                (int64_t)(cend - cur) < (int64_t)ph.comp_size) {
                free(pages);
                return 10;
            }
            if (ph.page_type == 2) {
                if (ctx->rg_dicts_owned[rg].ready || (ph.encoding != 0 && ph.encoding != 2)) {
                    free(pages);
                    return 10;
                }
                uint8_t *dbuf = (uint8_t *)hbpe_malloc((size_t)(ph.uncomp_size ? ph.uncomp_size : 1));
                if (!dbuf) { free(pages); return 2; }
                if (ctype == 0) {
                    if (ph.comp_size != ph.uncomp_size) { free(dbuf); free(pages); return 10; }
                    hbpe_memcpy(dbuf, cur, (size_t)ph.uncomp_size);
                } else if (!hbpe_snappy_decompress(cur, (size_t)ph.comp_size, dbuf, (size_t)ph.uncomp_size)) {
                    free(dbuf);
                    free(pages);
                    return 10;
                }
                uint32_t nv = (uint32_t)ph.num_values;
                pq_dict_entry_t *ents = (pq_dict_entry_t *)hbpe_malloc((size_t)(nv ? nv : 1) * sizeof(pq_dict_entry_t));
                if (!ents) { free(dbuf); free(pages); return 2; }
                const uint8_t *dp = dbuf;
                const uint8_t *dend = dbuf + ph.uncomp_size;
                for (uint32_t i = 0; i < nv; i++) {
                    if ((size_t)(dend - dp) < 4) { free(dbuf); free(ents); free(pages); return 10; }
                    uint32_t sl = pq_read_le32(dp);
                    dp += 4;
                    if (sl > (uint32_t)(dend - dp)) { free(dbuf); free(ents); free(pages); return 10; }
                    ents[i] = (pq_dict_entry_t){(uint32_t)(dp - dbuf), sl};
                    dp += sl;
                }
                ctx->rg_dicts_owned[rg] = (pq_rg_dict_t){dbuf, (size_t)ph.uncomp_size, ents, nv, 1};
            } else if (ph.page_type == 0) {
                if (ph.encoding != 0 && ph.encoding != 2 && ph.encoding != 8) { free(pages); return 10; }
                if (max_def_level == 1 && ph.def_encoding != 3) { free(pages); return 10; }
                if (num_pages == pages_cap) {
                    int64_t nc = pages_cap ? pages_cap * 2 : 128;
                    pq_data_page_t *np = (pq_data_page_t *)hbpe_realloc(pages, (size_t)nc * sizeof(pq_data_page_t));
                    if (!np) { free(pages); return 2; }
                    pages = np;
                    pages_cap = nc;
                }
                pages[num_pages++] = (pq_data_page_t){
                    (int32_t)rg, cur, (uint32_t)ph.comp_size, (uint32_t)ph.uncomp_size,
                    (uint32_t)ph.num_values, ph.encoding, ctype, total_rows
                };
                total_rows += (int64_t)ph.num_values;
            } else {
                free(pages);
                return 10;
            }
            cur += (size_t)ph.comp_size;
        }
        if (cur != cend) { free(pages); return 10; }
    }

    ctx->pages_owned = pages;
    if (total_rows != expected_rows || num_pages == 0) return 10;

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if ((int64_t)num_threads > num_pages) num_threads = (int32_t)num_pages;

    int64_t cap = -1;
    if (max_length >= 0) {
        if (bfd_truncate) cap = max_length;
        else cap = (eos_id >= 0) ? (max_length > 0 ? max_length - 1 : 0) : max_length;
    }

    ctx->tok = tok;
    ctx->pages = pages;
    ctx->num_pages = num_pages;
    ctx->rg_dicts = ctx->rg_dicts_owned;
    ctx->max_def_level = max_def_level;
    ctx->cap = cap;
    ctx->eos_id = eos_id;
    ctx->bfd_truncate = bfd_truncate ? 1 : 0;
    ctx->num_threads = num_threads;
    ctx->num_rows = total_rows;

    ctx->row_status = (uint8_t *)hbpe_calloc((size_t)total_rows, sizeof(uint8_t));
    ctx->row_tid = (uint8_t *)hbpe_calloc((size_t)total_rows, sizeof(uint8_t));
    ctx->row_local_off = (size_t *)hbpe_calloc((size_t)total_rows, sizeof(size_t));
    ctx->row_len = (int64_t *)hbpe_calloc((size_t)total_rows, sizeof(int64_t));
    ctx->thread_vecs = (id_vec_t *)hbpe_calloc((size_t)num_threads, sizeof(id_vec_t));
    ctx->thread_fb_vecs = (fb_byte_vec_t *)hbpe_calloc((size_t)num_threads, sizeof(fb_byte_vec_t));
    ctx->threads = (pthread_t *)hbpe_calloc((size_t)num_threads, sizeof(pthread_t));
    pq_warg_t *wargs = (pq_warg_t *)hbpe_calloc((size_t)num_threads, sizeof(pq_warg_t));
    ctx->wargs = wargs;

    if (!ctx->row_status || !ctx->row_tid || !ctx->row_local_off || !ctx->row_len ||
        !ctx->thread_vecs || !ctx->thread_fb_vecs || !ctx->threads || !wargs) {
        return 2;
    }

    int spawned = 0;
    for (int t = 0; t < num_threads; t++) {
        wargs[t] = (pq_warg_t){ctx, t};
        if (pthread_create(&ctx->threads[t], NULL, pq_phase1_worker, &wargs[t]) != 0) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->failed) ctx->failed = 3;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(ctx->threads[t], NULL);
    if (ctx->failed || spawned != num_threads) return ctx->failed ? ctx->failed : 3;

    int64_t n_fb = 0, n_rej = 0, tot_toks = 0, fb_bytes = 0;
    for (int64_t r = 0; r < total_rows; r++) {
        if (ctx->row_status[r] == 2) {
            n_fb++;
            fb_bytes += ctx->row_len[r];
        } else if (ctx->row_status[r] == 1) {
            n_rej++;
        } else {
            tot_toks += ctx->row_len[r];
        }
    }
    ctx->n_fb = n_fb;
    ctx->n_rej = n_rej;
    ctx->tot_toks = tot_toks;
    ctx->fb_bytes = fb_bytes;
    return 0;
}

static hbpe_tok_result_t *pq_finish_tok_result(pq_ctx_t *ctx, int32_t drop_rejected_when_no_fallback) {
    hbpe_tok_result_t *res = (hbpe_tok_result_t *)hbpe_calloc(1, sizeof(hbpe_tok_result_t));
    if (!res) return NULL;
    int64_t total_rows = ctx->num_rows;
    int64_t n_fb = ctx->n_fb, n_rej = ctx->n_rej, tot_toks = ctx->tot_toks, fb_bytes = ctx->fb_bytes;
    int compact_drop = (n_fb == 0 && drop_rejected_when_no_fallback);
    int64_t out_rows = compact_drop ? (total_rows - n_rej) : total_rows;

    ctx->out_offsets64 = (int64_t *)hbpe_malloc((size_t)(total_rows + 1) * sizeof(int64_t));
    res->flat_ids = (int32_t *)hbpe_malloc((size_t)(tot_toks > 0 ? tot_toks : 1) * sizeof(int32_t));
    if (!ctx->out_offsets64 || !res->flat_ids) { res->err = 4; goto fail; }

    int64_t cur_off = 0;
    for (int64_t r = 0; r < total_rows; r++) {
        ctx->out_offsets64[r] = cur_off;
        if (ctx->row_status[r] == 0) cur_off += ctx->row_len[r];
    }
    ctx->out_offsets64[total_rows] = cur_off;
    ctx->flat_ids = res->flat_ids;

    pq_warg_t *wargs = (pq_warg_t *)ctx->wargs;
    int spawned = 0;
    for (int t = 0; t < ctx->num_threads; t++) {
        if (pthread_create(&ctx->threads[t], NULL, pq_phase2_worker, &wargs[t]) != 0) { res->err = 5; break; }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(ctx->threads[t], NULL);
    if (res->err) goto fail;

    if (n_fb > 0) {
        res->fallback_indices = (int64_t *)hbpe_malloc((size_t)n_fb * sizeof(int64_t));
        res->fb_offsets = (int64_t *)hbpe_malloc((size_t)(n_fb + 1) * sizeof(int64_t));
        res->fb_data = (uint8_t *)hbpe_malloc((size_t)(fb_bytes > 0 ? fb_bytes : 1));
        if (!res->fallback_indices || !res->fb_offsets || !res->fb_data) { res->err = 6; goto fail; }
        int64_t k = 0, fb_pos = 0;
        for (int64_t r = 0; r < total_rows; r++) {
            if (ctx->row_status[r] == 2) {
                int64_t slen = ctx->row_len[r];
                res->fallback_indices[k] = r;
                res->fb_offsets[k] = fb_pos;
                hbpe_memcpy(res->fb_data + fb_pos, ctx->thread_fb_vecs[ctx->row_tid[r]].buf + ctx->row_local_off[r], (size_t)slen);
                fb_pos += slen;
                ctx->row_len[r] = 0;
                k++;
            }
        }
        res->fb_offsets[n_fb] = fb_pos;
        res->fb_data_bytes = fb_bytes;
    }

    if (compact_drop) {
        int32_t large = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
        res->large_offsets = large;
        if (large) {
            res->flat_offsets64 = (int64_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int64_t));
            if (!res->flat_offsets64) { res->err = 7; goto fail; }
            int64_t k = 0;
            for (int64_t r = 0; r < total_rows; r++) {
                if (ctx->row_status[r] == 0) res->flat_offsets64[k++] = ctx->out_offsets64[r];
            }
            res->flat_offsets64[out_rows] = tot_toks;
        } else {
            res->flat_offsets32 = (int32_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int32_t));
            if (!res->flat_offsets32) { res->err = 7; goto fail; }
            int64_t k = 0;
            for (int64_t r = 0; r < total_rows; r++) {
                if (ctx->row_status[r] == 0) res->flat_offsets32[k++] = (int32_t)ctx->out_offsets64[r];
            }
            res->flat_offsets32[out_rows] = (int32_t)tot_toks;
        }
    } else {
        res->flat_offsets64 = ctx->out_offsets64;
        ctx->out_offsets64 = NULL;
        res->large_offsets = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
        if (n_fb == 0 && !res->large_offsets) {
            res->flat_offsets32 = (int32_t *)hbpe_malloc((size_t)(out_rows + 1) * sizeof(int32_t));
            if (!res->flat_offsets32) { res->err = 8; goto fail; }
            for (int64_t r = 0; r <= out_rows; r++) res->flat_offsets32[r] = (int32_t)res->flat_offsets64[r];
        }
    }

    res->row_status = ctx->row_status; ctx->row_status = NULL;
    res->row_out_lens = ctx->row_len; ctx->row_len = NULL;
    res->num_rows = total_rows;
    res->num_out_rows = out_rows;
    res->total_tokens = tot_toks;
    res->num_fallback = n_fb;
    res->num_rejected = n_rej;
    return res;

fail:
    free(res->flat_ids); res->flat_ids = NULL;
    free(res->flat_offsets64); res->flat_offsets64 = NULL;
    free(res->flat_offsets32); res->flat_offsets32 = NULL;
    free(res->fallback_indices); res->fallback_indices = NULL;
    free(res->row_status); res->row_status = NULL;
    free(res->row_out_lens); res->row_out_lens = NULL;
    free(res->fb_data); res->fb_data = NULL;
    free(res->fb_offsets); res->fb_offsets = NULL;
    return res;
}

hbpe_tok_result_t *hbpe_tokenize_parquet(
    const hbpe_tokenizer_t *tok,
    const char *parquet_path,
    const int64_t *chunk_offsets,
    const int64_t *chunk_sizes,
    const uint8_t *comp_types,
    int64_t num_rgs,
    int64_t expected_rows,
    int32_t max_def_level,
    int64_t max_length,
    int32_t eos_id,
    int32_t bfd_truncate,
    int32_t num_threads,
    int32_t drop_rejected_when_no_fallback
) {
    hbpe_tok_result_t *res = (hbpe_tok_result_t *)hbpe_calloc(1, sizeof(hbpe_tok_result_t));
    if (!res) return NULL;
    if (!tok || !parquet_path || !chunk_offsets || !chunk_sizes || !comp_types ||
        num_rgs <= 0 || expected_rows < 0 || max_def_level < 0 || max_def_level > 1) {
        res->err = 10;
        return res;
    }
    if (expected_rows == 0) {
        res->flat_offsets32 = (int32_t *)hbpe_calloc(1, sizeof(int32_t));
        res->flat_offsets64 = (int64_t *)hbpe_calloc(1, sizeof(int64_t));
        return res;
    }

    pq_ctx_t ctx;
    int32_t err = pq_prepare_and_phase1(
        tok, parquet_path, chunk_offsets, chunk_sizes, comp_types, num_rgs, expected_rows,
        max_def_level, max_length, eos_id, bfd_truncate, num_threads, &ctx
    );
    if (err) {
        pq_ctx_free(&ctx);
        res->err = err;
        return res;
    }
    free(res);
    res = pq_finish_tok_result(&ctx, drop_rejected_when_no_fallback);
    pq_ctx_free(&ctx);
    return res;
}

typedef struct {
    const pq_ctx_t *p1;
    const int64_t *kept_orig;
    const int32_t *kept_lens;
    const int64_t *fb_offsets;
    const int32_t *fb_ids;
    int64_t kept_count;
    int64_t batch_size;
    int64_t seq_length;
    int32_t num_threads;

    int64_t num_chunks;
    bfd_chunk_t *chunks;
    int64_t *chunk_bin_off;
    int64_t *chunk_tok_off;
    int64_t *chunk_piece_off;

    pthread_mutex_t lock;
    int64_t next_chunk;
    int32_t err;

    int32_t *dst_ids;
    int64_t *dst_seq_lens;
    int32_t *dst_ids_off32;
    int64_t *dst_ids_off64;
    int32_t *dst_seq_off32;
    int64_t *dst_seq_off64;
    int32_t ids_large;
    int32_t seq_large;
} pq_bfd_ctx_t;

typedef struct {
    pq_bfd_ctx_t *ctx;
    int tid;
} pq_bfd_warg_t;

static void *pq_bfd_phase1_worker(void *arg_ptr) {
    pq_bfd_warg_t *wa = (pq_bfd_warg_t *)arg_ptr;
    pq_bfd_ctx_t *ctx = wa->ctx;
    for (;;) {
        int64_t c = 0;
        pthread_mutex_lock(&ctx->lock);
        if (ctx->err || ctx->next_chunk >= ctx->num_chunks) { pthread_mutex_unlock(&ctx->lock); break; }
        c = ctx->next_chunk++;
        pthread_mutex_unlock(&ctx->lock);

        int64_t r0 = c * ctx->batch_size;
        int64_t cnt = (r0 + ctx->batch_size <= ctx->kept_count) ? ctx->batch_size : (ctx->kept_count - r0);
        int rc = hbpe_bfd_pack_chunk(ctx->seq_length, 0, cnt, ctx->kept_lens + r0, &ctx->chunks[c]);
        if (rc != 0) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->err) ctx->err = rc;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
    }
    return NULL;
}

static void *pq_bfd_phase2_worker(void *arg_ptr) {
    pq_bfd_warg_t *wa = (pq_bfd_warg_t *)arg_ptr;
    pq_bfd_ctx_t *ctx = wa->ctx;
    int64_t c0 = (ctx->num_chunks * wa->tid) / ctx->num_threads;
    int64_t c1 = (ctx->num_chunks * (wa->tid + 1)) / ctx->num_threads;
    const pq_ctx_t *p1 = ctx->p1;

    for (int64_t c = c0; c < c1; c++) {
        const bfd_chunk_t *ch = &ctx->chunks[c];
        int64_t b_off = ctx->chunk_bin_off[c];
        int64_t t_off = ctx->chunk_tok_off[c];
        int64_t p_off = ctx->chunk_piece_off[c];
        int64_t r0 = c * ctx->batch_size;
        int64_t local_p = 0;

        for (int64_t b = 0; b < ch->num_bins; b++) {
            int64_t out_b = b_off + b;
            if (ctx->ids_large) ctx->dst_ids_off64[out_b] = t_off;
            else ctx->dst_ids_off32[out_b] = (int32_t)t_off;

            if (ctx->seq_large) ctx->dst_seq_off64[out_b] = p_off;
            else ctx->dst_seq_off32[out_b] = (int32_t)p_off;

            int32_t np = ch->bin_piece_counts[b];
            for (int32_t p = 0; p < np; p++) {
                bfd_piece_t pc_item = ch->pieces[local_p++];
                int64_t orig_r = ctx->kept_orig[r0 + pc_item.orig_idx];
                const int32_t *src = (orig_r >= 0)
                    ? (p1->thread_vecs[p1->row_tid[orig_r]].buf + p1->row_local_off[orig_r])
                    : (ctx->fb_ids + ctx->fb_offsets[-(orig_r + 1)]);
                hbpe_memcpy(ctx->dst_ids + t_off, src, (size_t)pc_item.len * sizeof(int32_t));
                t_off += pc_item.len;
                ctx->dst_seq_lens[p_off++] = (int64_t)pc_item.len;
            }
        }
    }
    return NULL;
}

static hbpe_pack_result_t *pq_alloc_empty_pack_result(void) {
    hbpe_pack_result_t *pres = (hbpe_pack_result_t *)hbpe_calloc(1, sizeof(hbpe_pack_result_t));
    if (!pres) return NULL;
    pres->flat_ids_offsets = hbpe_calloc(1, sizeof(int32_t));
    pres->flat_seq_offsets = hbpe_calloc(1, sizeof(int32_t));
    if (!pres->flat_ids_offsets || !pres->flat_seq_offsets) {
        hbpe_free_pack_result(pres, 1);
        return NULL;
    }
    return pres;
}

static int32_t pq_run_bfd_pack(
    const pq_ctx_t *p1,
    const int64_t *kept_orig,
    const int32_t *kept_lens,
    int64_t kept_count,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    int64_t seq_length,
    int64_t batch_size,
    int32_t num_threads,
    hbpe_pack_result_t **out_pack_res
) {
    hbpe_pack_result_t *pres = (hbpe_pack_result_t *)hbpe_calloc(1, sizeof(hbpe_pack_result_t));
    if (!pres) return 2;

    int64_t eff_bs = (batch_size <= 0) ? kept_count : batch_size;
    int64_t num_chunks = (kept_count + eff_bs - 1) / eff_bs;
    int32_t p_threads = (num_threads < 1) ? 1 : (num_threads > 64 ? 64 : num_threads);
    if ((int64_t)p_threads > num_chunks) p_threads = (int32_t)num_chunks;

    pq_bfd_ctx_t bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.p1 = p1;
    bctx.kept_orig = kept_orig;
    bctx.kept_lens = kept_lens;
    bctx.fb_offsets = fb_offsets;
    bctx.fb_ids = fb_ids;
    bctx.kept_count = kept_count;
    bctx.batch_size = eff_bs;
    bctx.seq_length = seq_length;
    bctx.num_threads = p_threads;
    bctx.num_chunks = num_chunks;
    pthread_mutex_init(&bctx.lock, NULL);

    bctx.chunks = (bfd_chunk_t *)hbpe_calloc((size_t)num_chunks, sizeof(bfd_chunk_t));
    bctx.chunk_bin_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    bctx.chunk_tok_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    bctx.chunk_piece_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)p_threads, sizeof(pthread_t));
    pq_bfd_warg_t *wargs = (pq_bfd_warg_t *)hbpe_calloc((size_t)p_threads, sizeof(pq_bfd_warg_t));

    int32_t ret_err = 0;
    if (!bctx.chunks || !bctx.chunk_bin_off || !bctx.chunk_tok_off || !bctx.chunk_piece_off || !threads || !wargs) {
        ret_err = 2;
        goto cleanup;
    }

    int spawned = 0;
    for (int t = 0; t < p_threads; t++) {
        wargs[t] = (pq_bfd_warg_t){&bctx, t};
        if (pthread_create(&threads[t], NULL, pq_bfd_phase1_worker, &wargs[t]) != 0) {
            pthread_mutex_lock(&bctx.lock);
            if (!bctx.err) bctx.err = 2;
            pthread_mutex_unlock(&bctx.lock);
            break;
        }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (bctx.err || spawned != p_threads) { ret_err = bctx.err ? bctx.err : 2; goto cleanup; }

    int64_t tot_bins = 0, tot_toks = 0, tot_pieces = 0;
    for (int64_t c = 0; c < num_chunks; c++) {
        bctx.chunk_bin_off[c] = tot_bins;
        bctx.chunk_tok_off[c] = tot_toks;
        bctx.chunk_piece_off[c] = tot_pieces;
        tot_bins += bctx.chunks[c].num_bins;
        tot_toks += bctx.chunks[c].total_tokens;
        tot_pieces += bctx.chunks[c].total_pieces;
    }

    bctx.ids_large = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
    bctx.seq_large = (tot_pieces > (int64_t)INT32_MAX) ? 1 : 0;

    pres->flat_ids = hbpe_malloc((size_t)(tot_toks > 0 ? tot_toks : 1) * sizeof(int32_t));
    pres->flat_seq_lengths = (int64_t *)hbpe_malloc((size_t)(tot_pieces > 0 ? tot_pieces : 1) * sizeof(int64_t));
    pres->flat_ids_offsets = hbpe_malloc((size_t)(tot_bins + 1) * (bctx.ids_large ? sizeof(int64_t) : sizeof(int32_t)));
    pres->flat_seq_offsets = hbpe_malloc((size_t)(tot_bins + 1) * (bctx.seq_large ? sizeof(int64_t) : sizeof(int32_t)));
    if (!pres->flat_ids || !pres->flat_seq_lengths || !pres->flat_ids_offsets || !pres->flat_seq_offsets) {
        ret_err = 2;
        goto cleanup;
    }

    bctx.dst_ids = (int32_t *)pres->flat_ids;
    bctx.dst_seq_lens = pres->flat_seq_lengths;
    if (bctx.ids_large) {
        bctx.dst_ids_off64 = (int64_t *)pres->flat_ids_offsets;
        bctx.dst_ids_off64[tot_bins] = tot_toks;
    } else {
        bctx.dst_ids_off32 = (int32_t *)pres->flat_ids_offsets;
        bctx.dst_ids_off32[tot_bins] = (int32_t)tot_toks;
    }
    if (bctx.seq_large) {
        bctx.dst_seq_off64 = (int64_t *)pres->flat_seq_offsets;
        bctx.dst_seq_off64[tot_bins] = tot_pieces;
    } else {
        bctx.dst_seq_off32 = (int32_t *)pres->flat_seq_offsets;
        bctx.dst_seq_off32[tot_bins] = (int32_t)tot_pieces;
    }

    spawned = 0;
    for (int t = 0; t < p_threads; t++) {
        if (pthread_create(&threads[t], NULL, pq_bfd_phase2_worker, &wargs[t]) != 0) { ret_err = 2; break; }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (ret_err) goto cleanup;

    pres->num_bins = tot_bins;
    pres->total_tokens = tot_toks;
    pres->total_pieces = tot_pieces;
    pres->ids_large_offsets = bctx.ids_large;
    pres->seq_large_offsets = bctx.seq_large;
    *out_pack_res = pres;
    pres = NULL;

cleanup:
    pthread_mutex_destroy(&bctx.lock);
    if (bctx.chunks) {
        for (int64_t c = 0; c < num_chunks; c++) {
            free(bctx.chunks[c].bin_piece_counts);
            free(bctx.chunks[c].pieces);
        }
        free(bctx.chunks);
    }
    free(bctx.chunk_bin_off);
    free(bctx.chunk_tok_off);
    free(bctx.chunk_piece_off);
    free(threads);
    free(wargs);
    if (pres) hbpe_free_pack_result(pres, 1);
    return ret_err;
}

int32_t hbpe_tokenize_parquet_bfd(
    const hbpe_tokenizer_t *tok,
    const char *parquet_path,
    const int64_t *chunk_offsets,
    const int64_t *chunk_sizes,
    const uint8_t *comp_types,
    int64_t num_rgs,
    int64_t expected_rows,
    int32_t max_def_level,
    int64_t seq_length,
    int32_t eos_id,
    int64_t batch_size,
    int32_t num_threads,
    hbpe_pack_result_t **out_pack_res,
    hbpe_pq_pending_t **out_pending,
    int64_t *out_original_len,
    int64_t *out_filtered_len
) {
    if (out_pack_res) *out_pack_res = NULL;
    if (out_pending) *out_pending = NULL;
    if (out_original_len) *out_original_len = 0;
    if (out_filtered_len) *out_filtered_len = 0;

    if (!tok || !parquet_path || !chunk_offsets || !chunk_sizes || !comp_types ||
        num_rgs <= 0 || expected_rows < 0 || max_def_level < 0 || max_def_level > 1 ||
        seq_length < 1 || !out_pack_res || !out_pending) {
        return 10;
    }

    pq_ctx_t *p1 = (pq_ctx_t *)hbpe_calloc(1, sizeof(pq_ctx_t));
    if (!p1) return 2;
    int32_t err = pq_prepare_and_phase1(
        tok, parquet_path, chunk_offsets, chunk_sizes, comp_types, num_rgs, expected_rows,
        max_def_level, seq_length, eos_id, 1, num_threads, p1
    );
    if (err) {
        pq_ctx_free(p1);
        free(p1);
        return err;
    }
    pq_ctx_release_input(p1);

    int64_t total_rows = p1->num_rows;
    if (out_original_len) *out_original_len = total_rows;

    if (p1->n_fb > 0) {
        hbpe_pq_pending_t *pend = (hbpe_pq_pending_t *)hbpe_calloc(1, sizeof(hbpe_pq_pending_t));
        int64_t *fb_offs = (int64_t *)hbpe_malloc((size_t)(p1->n_fb + 1) * sizeof(int64_t));
        uint8_t *fb_data = (uint8_t *)hbpe_malloc((size_t)(p1->fb_bytes > 0 ? p1->fb_bytes : 1));
        if (!pend || !fb_offs || !fb_data) {
            free(pend); free(fb_offs); free(fb_data);
            pq_ctx_free(p1);
            free(p1);
            return 2;
        }
        int64_t k = 0, fb_pos = 0;
        for (int64_t r = 0; r < total_rows; r++) {
            if (p1->row_status[r] == 2) {
                int64_t slen = p1->row_len[r];
                fb_offs[k] = fb_pos;
                hbpe_memcpy(
                    fb_data + fb_pos,
                    p1->thread_fb_vecs[p1->row_tid[r]].buf + p1->row_local_off[r],
                    (size_t)slen
                );
                fb_pos += slen;
                p1->row_len[r] = 0;
                k++;
            }
        }
        fb_offs[p1->n_fb] = fb_pos;
        if (p1->thread_fb_vecs) {
            for (int t = 0; t < p1->num_threads; t++) free(p1->thread_fb_vecs[t].buf);
            free(p1->thread_fb_vecs);
            p1->thread_fb_vecs = NULL;
        }
        free(p1->threads); p1->threads = NULL;
        free(p1->wargs); p1->wargs = NULL;

        pend->fb_data = fb_data;
        pend->fb_offsets = fb_offs;
        pend->fb_data_bytes = p1->fb_bytes;
        pend->num_rows = total_rows;
        pend->num_fallback = p1->n_fb;
        pend->internal_ctx = p1;
        *out_pending = pend;
        return 0;
    }

    int64_t kept_count = total_rows - p1->n_rej;
    if (out_filtered_len) *out_filtered_len = kept_count;
    if (kept_count == 0) {
        hbpe_pack_result_t *empty = pq_alloc_empty_pack_result();
        pq_ctx_free(p1);
        free(p1);
        if (!empty) return 2;
        *out_pack_res = empty;
        return 0;
    }

    int64_t *kept_orig = (int64_t *)hbpe_malloc((size_t)kept_count * sizeof(int64_t));
    int32_t *kept_lens = (int32_t *)hbpe_malloc((size_t)kept_count * sizeof(int32_t));
    if (!kept_orig || !kept_lens) {
        free(kept_orig); free(kept_lens);
        pq_ctx_free(p1);
        free(p1);
        return 2;
    }
    int64_t k = 0;
    for (int64_t r = 0; r < total_rows; r++) {
        if (p1->row_status[r] == 0) {
            kept_orig[k] = r;
            kept_lens[k] = (int32_t)p1->row_len[r];
            k++;
        }
    }
    int32_t ret_err = pq_run_bfd_pack(
        p1, kept_orig, kept_lens, kept_count, NULL, NULL, seq_length, batch_size, num_threads, out_pack_res
    );
    free(kept_orig);
    free(kept_lens);
    pq_ctx_free(p1);
    free(p1);
    return ret_err;
}

hbpe_pack_result_t *hbpe_finish_parquet_bfd_with_fb(
    const hbpe_pq_pending_t *pending,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    const uint8_t *fb_rejected,
    int64_t num_fb,
    int64_t seq_length,
    int64_t batch_size,
    int32_t num_threads,
    int64_t *out_filtered_len
) {
    if (out_filtered_len) *out_filtered_len = 0;
    if (!pending || !pending->internal_ctx || seq_length < 1 || num_fb != pending->num_fallback ||
        (num_fb > 0 && (!fb_offsets || !fb_ids || !fb_rejected))) {
        hbpe_pack_result_t *err_res = (hbpe_pack_result_t *)hbpe_calloc(1, sizeof(hbpe_pack_result_t));
        if (err_res) err_res->err = 10;
        return err_res;
    }

    const pq_ctx_t *p1 = (const pq_ctx_t *)pending->internal_ctx;
    int64_t total_rows = p1->num_rows;
    int64_t kept_count = 0;
    int64_t fi = 0;
    for (int64_t r = 0; r < total_rows; r++) {
        uint8_t st = p1->row_status[r];
        if (st == 0) {
            kept_count++;
        } else if (st == 2) {
            int64_t flen = fb_offsets[fi + 1] - fb_offsets[fi];
            if (!fb_rejected[fi] && flen > 0) kept_count++;
            fi++;
        }
    }
    if (out_filtered_len) *out_filtered_len = kept_count;
    if (kept_count == 0) {
        return pq_alloc_empty_pack_result();
    }

    int64_t *kept_orig = (int64_t *)hbpe_malloc((size_t)kept_count * sizeof(int64_t));
    int32_t *kept_lens = (int32_t *)hbpe_malloc((size_t)kept_count * sizeof(int32_t));
    if (!kept_orig || !kept_lens) {
        free(kept_orig); free(kept_lens);
        return NULL;
    }
    int64_t k = 0;
    fi = 0;
    for (int64_t r = 0; r < total_rows; r++) {
        uint8_t st = p1->row_status[r];
        if (st == 0) {
            kept_orig[k] = r;
            kept_lens[k] = (int32_t)p1->row_len[r];
            k++;
        } else if (st == 2) {
            int64_t flen = fb_offsets[fi + 1] - fb_offsets[fi];
            if (!fb_rejected[fi] && flen > 0) {
                if (flen > seq_length) flen = seq_length;
                kept_orig[k] = -(fi + 1);
                kept_lens[k] = (int32_t)flen;
                k++;
            }
            fi++;
        }
    }

    hbpe_pack_result_t *pres = NULL;
    int32_t rc = pq_run_bfd_pack(
        p1, kept_orig, kept_lens, kept_count, fb_offsets, fb_ids, seq_length, batch_size, num_threads, &pres
    );
    free(kept_orig);
    free(kept_lens);
    if (rc != 0) {
        if (!pres) pres = (hbpe_pack_result_t *)hbpe_calloc(1, sizeof(hbpe_pack_result_t));
        if (pres) pres->err = rc;
    }
    return pres;
}

void hbpe_free_pq_pending(hbpe_pq_pending_t *pending) {
    if (!pending) return;
    if (pending->internal_ctx) {
        pq_ctx_t *p1 = (pq_ctx_t *)pending->internal_ctx;
        pq_ctx_free(p1);
        free(p1);
    }
    free(pending->fb_data);
    free(pending->fb_offsets);
    free(pending);
}
