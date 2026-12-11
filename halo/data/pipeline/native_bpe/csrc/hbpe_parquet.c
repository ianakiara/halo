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

#define PQ_TAIL_SLICE_ROWS 128U

typedef struct {
    uint32_t off;
    uint32_t len;
} pq_dict_entry_t;

typedef struct {
    const uint8_t *comp_ptr;
    uint32_t comp_size;
    uint32_t uncomp_size;
    uint32_t num_values;
    uint8_t comp_type;
    int has_dict;
    uint8_t *buf;
    size_t buf_size;
    pq_dict_entry_t *entries;
    uint32_t num_entries;
    int ready; /* 0 = pending, 1 = decoded, <0 = negative error code */
} pq_rg_dict_t;

typedef struct {
    int64_t row_start;
    uint32_t nvals;
    uint32_t next_row;
    uint32_t inflight;
    uint8_t *raw_owned;
    uint8_t *valid_buf;
    const uint8_t **ptrs;
    uint32_t *lens;
    int ready;
    int freed;
} pq_tail_page_t;

typedef struct {
    int32_t rg_idx;
    const uint8_t *comp_ptr;
    uint32_t comp_size;
    uint32_t uncomp_size;
    uint32_t num_values;
    int32_t encoding;
    uint8_t comp_type;
    int64_t row_start;
    uint64_t est_work;
} pq_data_page_t;

static int pq_cmp_data_page_lpt(const void *a, const void *b) {
    const pq_data_page_t *pa = (const pq_data_page_t *)a;
    const pq_data_page_t *pb = (const pq_data_page_t *)b;
    if (pa->est_work > pb->est_work) return -1;
    if (pa->est_work < pb->est_work) return 1;
    if (pa->row_start < pb->row_start) return -1;
    if (pa->row_start > pb->row_start) return 1;
    return 0;
}

typedef struct {
    const hbpe_tokenizer_t *tok;
    const pq_data_page_t *pages;
    int64_t num_pages;
    int64_t total_uncomp_bytes;
    pq_rg_dict_t *rg_dicts;
    int32_t max_def_level;
    int64_t cap;
    int32_t eos_id;
    int32_t bfd_truncate;
    int32_t num_threads;

    pthread_mutex_t lock;
    pthread_mutex_t dict_lock;
    pthread_cond_t cond;
    int lock_init;
    int dict_lock_init;
    int cond_init;
    int64_t next_page;
    int64_t tail_start;
    int64_t tail_count;
    int64_t tail_scan_head;
    int32_t tail_inflight_decomps;
    pq_tail_page_t *tail_pages;
    int32_t failed;
    int32_t scatter_done;
    int32_t scatter_spawned;
    int32_t scatter_spawn_finished;
    int32_t scatter_abort;
    int32_t vecs_freed;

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

static int32_t pq_ensure_rg_dict(pq_ctx_t *ctx, int32_t rg_idx) {
    pthread_mutex_lock(&ctx->dict_lock);
    pq_rg_dict_t *d = &ctx->rg_dicts[rg_idx];
    if (!d->has_dict) {
        pthread_mutex_unlock(&ctx->dict_lock);
        return 10;
    }
    if (d->ready == 1) {
        pthread_mutex_unlock(&ctx->dict_lock);
        return 0;
    }
    if (d->ready < 0) {
        int32_t cached_err = -d->ready;
        pthread_mutex_unlock(&ctx->dict_lock);
        return cached_err;
    }

    uint8_t *dbuf = (uint8_t *)hbpe_malloc((size_t)(d->uncomp_size ? d->uncomp_size : 1));
    if (!dbuf) {
        d->ready = -2;
        pthread_mutex_unlock(&ctx->dict_lock);
        return 2;
    }
    if (d->comp_type == 0) {
        if (d->comp_size != d->uncomp_size) {
            free(dbuf);
            d->ready = -10;
            pthread_mutex_unlock(&ctx->dict_lock);
            return 10;
        }
        hbpe_memcpy(dbuf, d->comp_ptr, (size_t)d->uncomp_size);
    } else if (!hbpe_snappy_decompress(d->comp_ptr, (size_t)d->comp_size, dbuf, (size_t)d->uncomp_size)) {
        free(dbuf);
        d->ready = -10;
        pthread_mutex_unlock(&ctx->dict_lock);
        return 10;
    }
    uint32_t nv = d->num_values;
    pq_dict_entry_t *ents = (pq_dict_entry_t *)hbpe_malloc((size_t)(nv ? nv : 1) * sizeof(pq_dict_entry_t));
    if (!ents) {
        free(dbuf);
        d->ready = -2;
        pthread_mutex_unlock(&ctx->dict_lock);
        return 2;
    }
    const uint8_t *dp = dbuf;
    const uint8_t *dend = dbuf + d->uncomp_size;
    for (uint32_t i = 0; i < nv; i++) {
        if ((size_t)(dend - dp) < 4) {
            free(dbuf);
            free(ents);
            d->ready = -10;
            pthread_mutex_unlock(&ctx->dict_lock);
            return 10;
        }
        uint32_t sl = pq_read_le32(dp);
        dp += 4;
        if (sl > (uint32_t)(dend - dp)) {
            free(dbuf);
            free(ents);
            d->ready = -10;
            pthread_mutex_unlock(&ctx->dict_lock);
            return 10;
        }
        ents[i] = (pq_dict_entry_t){(uint32_t)(dp - dbuf), sl};
        dp += sl;
    }
    d->buf = dbuf;
    d->buf_size = (size_t)d->uncomp_size;
    d->entries = ents;
    d->num_entries = nv;
    d->ready = 1;
    pthread_mutex_unlock(&ctx->dict_lock);
    return 0;
}

static inline int pq_encode_row(
    pq_ctx_t *ctx,
    hbpe_worker_scratch_t *sc,
    id_vec_t *vec,
    fb_byte_vec_t *fb_vec,
    int tid,
    int64_t r,
    const uint8_t *ptr,
    size_t slen
) {
    if (!ptr || slen == 0) {
        ctx->row_status[r] = 1;
        ctx->row_len[r] = 0;
        return 0;
    }
    int cls = hbpe_scan_row_classify(ctx->tok, ptr, slen);
    if (cls == 0) {
        size_t f_off = 0;
        if (!hbpe_fb_byte_vec_append(fb_vec, ptr, slen, &f_off)) return 2;
        ctx->row_status[r] = 2;
        ctx->row_tid[r] = (uint8_t)tid;
        ctx->row_local_off[r] = f_off;
        ctx->row_len[r] = (int64_t)slen;
        return 0;
    }
    size_t l_start = 0, l_cnt = 0;
    int ok;
    if (cls == 1) {
        ok = hbpe_encode_ascii_row(
            ctx->tok, sc, ptr, slen, ctx->cap, ctx->eos_id, ctx->bfd_truncate, vec, &l_start, &l_cnt
        );
    } else if (cls == 2) {
        ok = hbpe_encode_utf8_row(
            ctx->tok, sc, ptr, slen, ctx->cap, ctx->eos_id, ctx->bfd_truncate, vec, &l_start, &l_cnt
        );
    } else {
        ok = hbpe_encode_added_split_row(
            ctx->tok, sc, ptr, slen, cls == 4, ctx->cap, ctx->eos_id, ctx->bfd_truncate, vec, &l_start, &l_cnt
        );
    }
    if (!ok) return 2;
    if (l_cnt == 0) {
        ctx->row_status[r] = 1;
        ctx->row_len[r] = 0;
    } else {
        ctx->row_status[r] = 0;
        ctx->row_tid[r] = (uint8_t)tid;
        ctx->row_local_off[r] = l_start;
        ctx->row_len[r] = (int64_t)l_cnt;
    }
    return 0;
}

static int32_t pq_prepare_tail_page(
    pq_ctx_t *ctx,
    const pq_data_page_t *pg,
    uint32_t **didx_buf_ptr,
    size_t *didx_cap_ptr,
    pq_tail_page_t *out
) {
    memset(out, 0, sizeof(*out));
    uint8_t *raw_owned = NULL;
    const uint8_t *raw = NULL;
    if (pg->comp_type == 0) {
        if (pg->comp_size != pg->uncomp_size) return 10;
        raw = pg->comp_ptr;
    } else {
        size_t nc = pg->uncomp_size ? (size_t)pg->uncomp_size : 1;
        raw_owned = (uint8_t *)hbpe_malloc(nc);
        if (!raw_owned) return 2;
        if (!hbpe_snappy_decompress(pg->comp_ptr, pg->comp_size, raw_owned, pg->uncomp_size)) {
            free(raw_owned);
            return 10;
        }
        raw = raw_owned;
    }

    const uint8_t *cur = raw;
    const uint8_t *end = raw + pg->uncomp_size;
    uint32_t nvals = pg->num_values;
    uint32_t n_valid = nvals;
    uint8_t *valid_buf = NULL;

    if (ctx->max_def_level == 1 && nvals > 0) {
        if ((size_t)(end - cur) < 4) { free(raw_owned); return 10; }
        uint32_t def_len = pq_read_le32(cur);
        cur += 4;
        if ((size_t)(end - cur) < def_len) { free(raw_owned); return 10; }
        valid_buf = (uint8_t *)hbpe_malloc((size_t)nvals);
        if (!valid_buf) { free(raw_owned); return 2; }
        if (!pq_decode_def_levels_bw1(cur, def_len, nvals, valid_buf, &n_valid)) {
            free(valid_buf);
            free(raw_owned);
            return 10;
        }
        cur += def_len;
    }

    int is_dict = (pg->encoding == 2 || pg->encoding == 8);
    const pq_rg_dict_t *dict = NULL;
    if (is_dict && n_valid > 0) {
        int32_t derr = pq_ensure_rg_dict(ctx, pg->rg_idx);
        if (derr) { free(valid_buf); free(raw_owned); return derr; }
        dict = &ctx->rg_dicts[pg->rg_idx];
        if (!dict->ready || cur >= end) { free(valid_buf); free(raw_owned); return 10; }
        uint32_t bw = (uint32_t)(*cur++);
        if (n_valid > *didx_cap_ptr) {
            uint32_t *nd = (uint32_t *)hbpe_realloc(*didx_buf_ptr, (size_t)n_valid * sizeof(uint32_t));
            if (!nd) { free(valid_buf); free(raw_owned); return 2; }
            *didx_buf_ptr = nd;
            *didx_cap_ptr = n_valid;
        }
        if (!pq_decode_rle_bitpacked(cur, (size_t)(end - cur), bw, n_valid, *didx_buf_ptr)) {
            free(valid_buf);
            free(raw_owned);
            return 10;
        }
    }

    const uint8_t **ptrs = (const uint8_t **)hbpe_malloc((size_t)(nvals ? nvals : 1) * sizeof(const uint8_t *));
    uint32_t *lens = (uint32_t *)hbpe_malloc((size_t)(nvals ? nvals : 1) * sizeof(uint32_t));
    if (!ptrs || !lens) {
        free(ptrs);
        free(lens);
        free(valid_buf);
        free(raw_owned);
        return 2;
    }

    uint32_t vi = 0;
    const uint32_t *didx_buf = *didx_buf_ptr;
    for (uint32_t v = 0; v < nvals; v++) {
        if (ctx->max_def_level == 1 && !valid_buf[v]) {
            ptrs[v] = NULL;
            lens[v] = 0;
            continue;
        }
        if (is_dict) {
            uint32_t didx = didx_buf[vi++];
            if (didx >= dict->num_entries) {
                free(ptrs); free(lens); free(valid_buf); free(raw_owned);
                return 10;
            }
            ptrs[v] = dict->buf + dict->entries[didx].off;
            lens[v] = dict->entries[didx].len;
        } else {
            if ((size_t)(end - cur) < 4) {
                free(ptrs); free(lens); free(valid_buf); free(raw_owned);
                return 10;
            }
            uint32_t slen = pq_read_le32(cur);
            cur += 4;
            if ((size_t)slen > (size_t)(end - cur)) {
                free(ptrs); free(lens); free(valid_buf); free(raw_owned);
                return 10;
            }
            ptrs[v] = cur;
            lens[v] = slen;
            cur += slen;
        }
    }

    /* For dict-encoded tail pages, raw_owned is no longer needed once ptrs point into dict->buf. */
    if (is_dict) {
        free(raw_owned);
        raw_owned = NULL;
    }
    free(valid_buf);
    valid_buf = NULL;

    out->row_start = pg->row_start;
    out->nvals = nvals;
    out->next_row = 0;
    out->inflight = 0;
    out->raw_owned = raw_owned;
    out->valid_buf = valid_buf;
    out->ptrs = ptrs;
    out->lens = lens;
    out->ready = 1;
    out->freed = 0;
    return 0;
}

static void *pq_phase1_worker(void *arg_ptr) {
    pq_warg_t *wa = (pq_warg_t *)arg_ptr;
    pq_ctx_t *ctx = wa->ctx;
    int tid = wa->tid;
    hbpe_worker_scratch_t sc;
    if (!hbpe_scratch_init(&sc)) {
        pthread_mutex_lock(&ctx->lock);
        if (!ctx->failed) ctx->failed = 2;
        pthread_cond_broadcast(&ctx->cond);
        pthread_mutex_unlock(&ctx->lock);
        hbpe_scratch_free(&sc);
        return NULL;
    }

    /* Keep hot per-token output headers on each worker's stack to avoid cross-core false sharing
     * across adjacent 24-byte entries in ctx->thread_vecs / ctx->thread_fb_vecs. */
    id_vec_t local_vec = {0, 0, 0};
    id_vec_t *vec = &local_vec;
    size_t init_cap = hbpe_worker_vec_initial_cap(ctx->num_rows, ctx->num_threads);
    if (ctx->total_uncomp_bytes > 0 && ctx->num_rows >= 1024) {
        int64_t per_t_bytes = (ctx->total_uncomp_bytes / ctx->num_threads) + 1;
        /* ~4 raw UTF-8 bytes/token upper bound avoids mid-phase-1 realloc doubling (~200+ MB copies). */
        int64_t byte_est = per_t_bytes / 4;
        if (ctx->cap >= 0) {
            int64_t per_t_rows = (ctx->num_rows / ctx->num_threads) + 1;
            int64_t max_possible = per_t_rows * (ctx->cap + 1);
            if (byte_est > max_possible) byte_est = max_possible;
        }
        if (byte_est > 8388608) byte_est = 8388608;
        if (byte_est > (int64_t)init_cap) init_cap = (size_t)byte_est;
    }
    if (!hbpe_id_vec_reserve(vec, init_cap)) {
        ctx->thread_vecs[tid] = local_vec;
        pthread_mutex_lock(&ctx->lock);
        if (!ctx->failed) ctx->failed = 2;
        pthread_cond_broadcast(&ctx->cond);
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
        int64_t pi = -1;
        int64_t tail_slot = -1;
        uint32_t v0 = 0, v1 = 0;
        int do_tail_decomp = 0;

        pthread_mutex_lock(&ctx->lock);
        for (;;) {
            if (ctx->failed) {
                pthread_mutex_unlock(&ctx->lock);
                goto done;
            }
            /* Priority 1: claim a fine-grained row slice from an already-unpacked tail page. */
            while (ctx->tail_scan_head < ctx->tail_count &&
                   ctx->tail_pages[ctx->tail_scan_head].ready &&
                   ctx->tail_pages[ctx->tail_scan_head].next_row >= ctx->tail_pages[ctx->tail_scan_head].nvals) {
                ctx->tail_scan_head++;
            }
            for (int64_t s = ctx->tail_scan_head; s < ctx->tail_count; s++) {
                pq_tail_page_t *tp = &ctx->tail_pages[s];
                if (tp->ready && tp->next_row < tp->nvals) {
                    tail_slot = s;
                    v0 = tp->next_row;
                    uint32_t rem = tp->nvals - v0;
                    v1 = v0 + (rem < PQ_TAIL_SLICE_ROWS ? rem : PQ_TAIL_SLICE_ROWS);
                    tp->next_row = v1;
                    tp->inflight++;
                    break;
                }
            }
            if (tail_slot >= 0) {
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            /* Priority 2: claim the next whole page (or unpack it into the tail queue if in the tail window). */
            if (ctx->next_page < ctx->num_pages) {
                pi = ctx->next_page++;
                if (pi >= ctx->tail_start && ctx->pages[pi].num_values > PQ_TAIL_SLICE_ROWS) {
                    do_tail_decomp = 1;
                    ctx->tail_inflight_decomps++;
                }
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            /* Priority 3: wait briefly if another worker is currently decompressing a tail page. */
            if (ctx->tail_inflight_decomps > 0) {
                pthread_cond_wait(&ctx->cond, &ctx->lock);
                continue;
            }
            pthread_mutex_unlock(&ctx->lock);
            goto done;
        }

        if (tail_slot >= 0) {
            pq_tail_page_t *tp = &ctx->tail_pages[tail_slot];
            int slice_err = 0;
            for (uint32_t v = v0; v < v1; v++) {
                slice_err = pq_encode_row(
                    ctx, &sc, vec, fb_vec, tid, tp->row_start + (int64_t)v, tp->ptrs[v], (size_t)tp->lens[v]
                );
                if (slice_err) break;
            }
            uint8_t *free_raw = NULL;
            uint8_t *free_valid = NULL;
            const uint8_t **free_ptrs = NULL;
            uint32_t *free_lens = NULL;
            pthread_mutex_lock(&ctx->lock);
            tp->inflight--;
            if (tp->next_row >= tp->nvals && tp->inflight == 0 && !tp->freed) {
                tp->freed = 1;
                free_raw = tp->raw_owned; tp->raw_owned = NULL;
                free_valid = tp->valid_buf; tp->valid_buf = NULL;
                free_ptrs = tp->ptrs; tp->ptrs = NULL;
                free_lens = tp->lens; tp->lens = NULL;
            }
            if (slice_err) {
                if (!ctx->failed) ctx->failed = slice_err;
                pthread_cond_broadcast(&ctx->cond);
            }
            pthread_mutex_unlock(&ctx->lock);
            free(free_raw);
            free(free_valid);
            free((void *)free_ptrs);
            free(free_lens);
            if (slice_err) break;
            continue;
        }

        if (do_tail_decomp) {
            pq_tail_page_t prepared;
            int32_t perr = pq_prepare_tail_page(ctx, &ctx->pages[pi], &didx_buf, &didx_buf_cap, &prepared);
            pthread_mutex_lock(&ctx->lock);
            ctx->tail_inflight_decomps--;
            if (perr) {
                if (!ctx->failed) ctx->failed = perr;
            } else {
                ctx->tail_pages[pi - ctx->tail_start] = prepared;
            }
            pthread_cond_broadcast(&ctx->cond);
            pthread_mutex_unlock(&ctx->lock);
            if (perr) break;
            continue;
        }

        const pq_data_page_t *pg = &ctx->pages[pi];
        const uint8_t *raw = NULL;
        if (pg->comp_type == 0) {
            if (pg->comp_size != pg->uncomp_size) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_cond_broadcast(&ctx->cond);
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
                    pthread_cond_broadcast(&ctx->cond);
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                page_buf = nb;
                page_buf_cap = nc;
            }
            if (!hbpe_snappy_decompress(pg->comp_ptr, pg->comp_size, page_buf, pg->uncomp_size)) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_cond_broadcast(&ctx->cond);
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
                pthread_cond_broadcast(&ctx->cond);
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            uint32_t def_len = pq_read_le32(cur);
            cur += 4;
            if ((size_t)(end - cur) < def_len) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_cond_broadcast(&ctx->cond);
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            if (nvals > valid_buf_cap) {
                uint8_t *nv = (uint8_t *)hbpe_realloc(valid_buf, nvals);
                if (!nv) {
                    pthread_mutex_lock(&ctx->lock);
                    if (!ctx->failed) ctx->failed = 2;
                    pthread_cond_broadcast(&ctx->cond);
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                valid_buf = nv;
                valid_buf_cap = nvals;
            }
            if (!pq_decode_def_levels_bw1(cur, def_len, nvals, valid_buf, &n_valid)) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_cond_broadcast(&ctx->cond);
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            cur += def_len;
        }

        int is_dict = (pg->encoding == 2 || pg->encoding == 8);
        const pq_rg_dict_t *dict = NULL;
        if (is_dict && n_valid > 0) {
            int32_t derr = pq_ensure_rg_dict(ctx, pg->rg_idx);
            if (derr) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = derr;
                pthread_cond_broadcast(&ctx->cond);
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            dict = &ctx->rg_dicts[pg->rg_idx];
            if (!dict->ready || cur >= end) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_cond_broadcast(&ctx->cond);
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            uint32_t bw = (uint32_t)(*cur++);
            if (n_valid > didx_buf_cap) {
                uint32_t *nd = (uint32_t *)hbpe_realloc(didx_buf, (size_t)n_valid * sizeof(uint32_t));
                if (!nd) {
                    pthread_mutex_lock(&ctx->lock);
                    if (!ctx->failed) ctx->failed = 2;
                    pthread_cond_broadcast(&ctx->cond);
                    pthread_mutex_unlock(&ctx->lock);
                    break;
                }
                didx_buf = nd;
                didx_buf_cap = n_valid;
            }
            if (!pq_decode_rle_bitpacked(cur, (size_t)(end - cur), bw, n_valid, didx_buf)) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->failed) ctx->failed = 10;
                pthread_cond_broadcast(&ctx->cond);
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
            page_err = pq_encode_row(ctx, &sc, vec, fb_vec, tid, r, ptr, slen);
            if (page_err) break;
        }
        if (page_err) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->failed) ctx->failed = page_err;
            pthread_cond_broadcast(&ctx->cond);
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
    }

done:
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

    int do_free = 1;
    if (ctx->num_threads > 1) {
        pthread_mutex_lock(&ctx->lock);
        ctx->scatter_done++;
        if (ctx->scatter_done == ctx->num_threads) {
            pthread_cond_broadcast(&ctx->cond);
        }
        while (!ctx->scatter_abort &&
               !(ctx->scatter_spawn_finished && ctx->scatter_done == ctx->scatter_spawned)) {
            pthread_cond_wait(&ctx->cond, &ctx->lock);
        }
        do_free = !ctx->scatter_abort;
        pthread_mutex_unlock(&ctx->lock);
    }
    if (do_free && ctx->thread_vecs) {
        free(ctx->thread_vecs[tid].buf);
        ctx->thread_vecs[tid].buf = NULL;
        ctx->thread_vecs[tid].len = 0;
        ctx->thread_vecs[tid].cap = 0;
    }
    return NULL;
}

static void pq_ctx_release_input(pq_ctx_t *ctx) {
    if (ctx->tail_pages) {
        for (int64_t s = 0; s < ctx->tail_count; s++) {
            free(ctx->tail_pages[s].raw_owned);
            free(ctx->tail_pages[s].valid_buf);
            free((void *)ctx->tail_pages[s].ptrs);
            free(ctx->tail_pages[s].lens);
        }
        free(ctx->tail_pages);
        ctx->tail_pages = NULL;
    }
    ctx->tail_count = 0;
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
    ctx->rg_dicts = NULL;
    ctx->num_rgs = 0;
    free(ctx->pages_owned);
    ctx->pages_owned = NULL;
}

static void pq_ctx_free(pq_ctx_t *ctx) {
    pq_ctx_release_input(ctx);
    if (ctx->cond_init) {
        pthread_cond_destroy(&ctx->cond);
        ctx->cond_init = 0;
    }
    if (ctx->dict_lock_init) {
        pthread_mutex_destroy(&ctx->dict_lock);
        ctx->dict_lock_init = 0;
    }
    if (ctx->lock_init) {
        pthread_mutex_destroy(&ctx->lock);
        ctx->lock_init = 0;
    }
    free(ctx->row_status);
    ctx->row_status = NULL;
    free(ctx->row_tid);
    ctx->row_tid = NULL;
    free(ctx->row_local_off);
    ctx->row_local_off = NULL;
    free(ctx->row_len);
    ctx->row_len = NULL;
    free(ctx->out_offsets64);
    ctx->out_offsets64 = NULL;
    if (ctx->thread_vecs) {
        for (int t = 0; t < ctx->num_threads; t++) {
            free(ctx->thread_vecs[t].buf);
            ctx->thread_vecs[t].buf = NULL;
            ctx->thread_vecs[t].len = 0;
            ctx->thread_vecs[t].cap = 0;
        }
        free(ctx->thread_vecs);
        ctx->thread_vecs = NULL;
    }
    if (ctx->thread_fb_vecs) {
        for (int t = 0; t < ctx->num_threads; t++) {
            free(ctx->thread_fb_vecs[t].buf);
            ctx->thread_fb_vecs[t].buf = NULL;
            ctx->thread_fb_vecs[t].len = 0;
            ctx->thread_fb_vecs[t].cap = 0;
        }
        free(ctx->thread_fb_vecs);
        ctx->thread_fb_vecs = NULL;
    }
    free(ctx->threads);
    ctx->threads = NULL;
    free(ctx->wargs);
    ctx->wargs = NULL;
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
    if (pthread_mutex_init(&ctx->lock, NULL) != 0) return 3;
    ctx->lock_init = 1;
    if (pthread_mutex_init(&ctx->dict_lock, NULL) != 0) return 3;
    ctx->dict_lock_init = 1;
    if (pthread_cond_init(&ctx->cond, NULL) != 0) return 3;
    ctx->cond_init = 1;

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
    int64_t num_pages = 0, pages_cap = 0, total_rows = 0, total_uncomp_bytes = 0;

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
                if (ctx->rg_dicts_owned[rg].has_dict || (ph.encoding != 0 && ph.encoding != 2)) {
                    free(pages);
                    return 10;
                }
                if (ctype == 0 && ph.comp_size != ph.uncomp_size) {
                    free(pages);
                    return 10;
                }
                /* Defer Snappy decompression and entry indexing to the first worker that reads a dict page. */
                ctx->rg_dicts_owned[rg] = (pq_rg_dict_t){
                    cur, (uint32_t)ph.comp_size, (uint32_t)ph.uncomp_size, (uint32_t)ph.num_values,
                    ctype, 1, NULL, 0, NULL, 0, 0
                };
                total_uncomp_bytes += (int64_t)ph.uncomp_size;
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
                uint64_t est_work = (uint64_t)ph.uncomp_size;
                if ((ph.encoding == 2 || ph.encoding == 8) && ctx->rg_dicts_owned[rg].has_dict) {
                    est_work += (uint64_t)ctx->rg_dicts_owned[rg].uncomp_size;
                }
                pages[num_pages++] = (pq_data_page_t){
                    (int32_t)rg, cur, (uint32_t)ph.comp_size, (uint32_t)ph.uncomp_size,
                    (uint32_t)ph.num_values, ph.encoding, ctype, total_rows, est_work
                };
                total_rows += (int64_t)ph.num_values;
                total_uncomp_bytes += (int64_t)ph.uncomp_size;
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
    int64_t max_tasks = (total_rows + (int64_t)PQ_TAIL_SLICE_ROWS - 1) / (int64_t)PQ_TAIL_SLICE_ROWS;
    if (num_pages > max_tasks) max_tasks = num_pages;
    if ((int64_t)num_threads > max_tasks) num_threads = (int32_t)max_tasks;

    /* Longest-processing-time-first ordering schedules the largest pages (and dict page) first,
     * keeping smaller pages in the sub-page-split tail window. Output row order is unaffected
     * because every page records its exact row_start. */
    if (num_threads > 1 && num_pages > 1) {
        qsort(pages, (size_t)num_pages, sizeof(pq_data_page_t), pq_cmp_data_page_lpt);
    }

    int64_t cap = -1;
    if (max_length >= 0) {
        if (bfd_truncate) cap = max_length;
        else cap = (eos_id >= 0) ? (max_length > 0 ? max_length - 1 : 0) : max_length;
    }

    ctx->tok = tok;
    ctx->pages = pages;
    ctx->num_pages = num_pages;
    ctx->total_uncomp_bytes = total_uncomp_bytes;
    ctx->rg_dicts = ctx->rg_dicts_owned;
    ctx->max_def_level = max_def_level;
    ctx->cap = cap;
    ctx->eos_id = eos_id;
    ctx->bfd_truncate = bfd_truncate ? 1 : 0;
    ctx->num_threads = num_threads;
    ctx->num_rows = total_rows;

    if (num_threads > 1) {
        int64_t tail_window = (int64_t)num_threads * 2;
        ctx->tail_count = (num_pages < tail_window) ? num_pages : tail_window;
        ctx->tail_start = num_pages - ctx->tail_count;
        ctx->tail_pages = (pq_tail_page_t *)hbpe_calloc((size_t)ctx->tail_count, sizeof(pq_tail_page_t));
        if (!ctx->tail_pages) return 2;
    } else {
        ctx->tail_count = 0;
        ctx->tail_start = num_pages;
        ctx->tail_pages = NULL;
    }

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
            pthread_cond_broadcast(&ctx->cond);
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

    ctx->scatter_done = 0;
    ctx->scatter_spawned = 0;
    ctx->scatter_spawn_finished = 0;
    ctx->scatter_abort = 0;

    pq_warg_t *wargs = (pq_warg_t *)ctx->wargs;
    int spawned = 0;
    for (int t = 0; t < ctx->num_threads; t++) {
        if (pthread_create(&ctx->threads[t], NULL, pq_phase2_worker, &wargs[t]) != 0) { res->err = 5; break; }
        spawned++;
    }
    if (ctx->num_threads > 1) {
        pthread_mutex_lock(&ctx->lock);
        ctx->scatter_spawned = spawned;
        ctx->scatter_abort = (spawned != ctx->num_threads) ? 1 : 0;
        ctx->scatter_spawn_finished = 1;
        pthread_cond_broadcast(&ctx->cond);
        pthread_mutex_unlock(&ctx->lock);
    }
    for (int t = 0; t < spawned; t++) pthread_join(ctx->threads[t], NULL);
    if (!res->err) ctx->vecs_freed = 1;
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
    pq_ctx_t *p1;
    int free_p1_vecs;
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
    pthread_cond_t cond;
    int lock_init;
    int cond_init;
    int64_t next_chunk;
    int32_t err;
    int32_t scatter_done;
    int32_t scatter_spawned;
    int32_t scatter_spawn_finished;
    int32_t scatter_abort;

    int32_t *dst_ids;
    int64_t *dst_seq_lens;
    int32_t *dst_ids_off32;
    int64_t *dst_ids_off64;
    int32_t *dst_seq_off32;
    int64_t *dst_seq_off64;
    int32_t ids_large;
    int32_t seq_large;

    const char *stream_split_dir;
    const uint8_t *stream_schema_msg;
    size_t stream_schema_len;
    int32_t stream_num_shards;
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
    pq_ctx_t *p1 = ctx->p1;

    for (int64_t c = c0; c < c1; c++) {
        bfd_chunk_t *ch = &ctx->chunks[c];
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
        /* Chunk c is owned exclusively by this worker and never read again. */
        free(ch->bin_piece_counts);
        ch->bin_piece_counts = NULL;
        free(ch->pieces);
        ch->pieces = NULL;
    }

    if (ctx->free_p1_vecs) {
        int do_free = 1;
        if (ctx->num_threads > 1) {
            pthread_mutex_lock(&ctx->lock);
            ctx->scatter_done++;
            if (ctx->scatter_done == ctx->num_threads) {
                pthread_cond_broadcast(&ctx->cond);
            }
            while (!ctx->scatter_abort &&
                   !(ctx->scatter_spawn_finished && ctx->scatter_done == ctx->scatter_spawned)) {
                pthread_cond_wait(&ctx->cond, &ctx->lock);
            }
            do_free = !ctx->scatter_abort;
            pthread_mutex_unlock(&ctx->lock);
        }
        if (do_free) {
            for (int t = wa->tid; t < p1->num_threads; t += ctx->num_threads) {
                free(p1->thread_vecs[t].buf);
                p1->thread_vecs[t].buf = NULL;
                p1->thread_vecs[t].len = 0;
                p1->thread_vecs[t].cap = 0;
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
    pq_ctx_t *p1,
    const int64_t *kept_orig,
    const int32_t *kept_lens,
    int64_t kept_count,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    int64_t seq_length,
    int64_t batch_size,
    int32_t num_threads,
    int free_p1_vecs,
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
    bctx.free_p1_vecs = (free_p1_vecs && p1 && p1->thread_vecs) ? 1 : 0;
    bctx.kept_orig = kept_orig;
    bctx.kept_lens = kept_lens;
    bctx.fb_offsets = fb_offsets;
    bctx.fb_ids = fb_ids;
    bctx.kept_count = kept_count;
    bctx.batch_size = eff_bs;
    bctx.seq_length = seq_length;
    bctx.num_threads = p_threads;
    bctx.num_chunks = num_chunks;

    pthread_t *threads = NULL;
    pq_bfd_warg_t *wargs = NULL;
    int32_t ret_err = 0;

    if (pthread_mutex_init(&bctx.lock, NULL) != 0) {
        ret_err = 2;
        goto cleanup;
    }
    bctx.lock_init = 1;
    if (pthread_cond_init(&bctx.cond, NULL) != 0) {
        ret_err = 2;
        goto cleanup;
    }
    bctx.cond_init = 1;

    bctx.chunks = (bfd_chunk_t *)hbpe_calloc((size_t)num_chunks, sizeof(bfd_chunk_t));
    bctx.chunk_bin_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    bctx.chunk_tok_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    bctx.chunk_piece_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    threads = (pthread_t *)hbpe_calloc((size_t)p_threads, sizeof(pthread_t));
    wargs = (pq_bfd_warg_t *)hbpe_calloc((size_t)p_threads, sizeof(pq_bfd_warg_t));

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

    bctx.scatter_done = 0;
    bctx.scatter_spawned = 0;
    bctx.scatter_spawn_finished = 0;
    bctx.scatter_abort = 0;

    spawned = 0;
    for (int t = 0; t < p_threads; t++) {
        if (pthread_create(&threads[t], NULL, pq_bfd_phase2_worker, &wargs[t]) != 0) { ret_err = 2; break; }
        spawned++;
    }
    if (bctx.free_p1_vecs && p_threads > 1) {
        pthread_mutex_lock(&bctx.lock);
        bctx.scatter_spawned = spawned;
        bctx.scatter_abort = (spawned != p_threads) ? 1 : 0;
        bctx.scatter_spawn_finished = 1;
        pthread_cond_broadcast(&bctx.cond);
        pthread_mutex_unlock(&bctx.lock);
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (!ret_err && bctx.free_p1_vecs) p1->vecs_freed = 1;
    if (ret_err) goto cleanup;

    pres->num_bins = tot_bins;
    pres->total_tokens = tot_toks;
    pres->total_pieces = tot_pieces;
    pres->ids_large_offsets = bctx.ids_large;
    pres->seq_large_offsets = bctx.seq_large;
    *out_pack_res = pres;
    pres = NULL;

cleanup:
    if (bctx.cond_init) pthread_cond_destroy(&bctx.cond);
    if (bctx.lock_init) pthread_mutex_destroy(&bctx.lock);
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

static int32_t pq_build_pending_from_p1(pq_ctx_t *p1, hbpe_pq_pending_t **out_pending) {
    int64_t total_rows = p1->num_rows;
    hbpe_pq_pending_t *pend = (hbpe_pq_pending_t *)hbpe_calloc(1, sizeof(hbpe_pq_pending_t));
    int64_t *fb_offs = (int64_t *)hbpe_malloc((size_t)(p1->n_fb + 1) * sizeof(int64_t));
    uint8_t *fb_data = (uint8_t *)hbpe_malloc((size_t)(p1->fb_bytes > 0 ? p1->fb_bytes : 1));
    if (!pend || !fb_offs || !fb_data) {
        free(pend);
        free(fb_offs);
        free(fb_data);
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
    free(p1->threads);
    p1->threads = NULL;
    free(p1->wargs);
    p1->wargs = NULL;

    pend->fb_data = fb_data;
    pend->fb_offsets = fb_offs;
    pend->fb_data_bytes = p1->fb_bytes;
    pend->num_rows = total_rows;
    pend->num_fallback = p1->n_fb;
    pend->internal_ctx = p1;
    *out_pending = pend;
    return 0;
}

static int32_t pq_collect_kept_rows(
    const pq_ctx_t *p1,
    const int64_t *fb_offsets,
    const uint8_t *fb_rejected,
    int64_t seq_length,
    int has_fb,
    int64_t **out_orig,
    int32_t **out_lens,
    int64_t *out_kept_count
) {
    *out_orig = NULL;
    *out_lens = NULL;
    int64_t total_rows = p1->num_rows;
    int64_t kept_count = 0;
    if (!has_fb) {
        kept_count = total_rows - p1->n_rej;
    } else {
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
    }
    *out_kept_count = kept_count;
    if (kept_count == 0) return 0;

    int64_t *kept_orig = (int64_t *)hbpe_malloc((size_t)kept_count * sizeof(int64_t));
    int32_t *kept_lens = (int32_t *)hbpe_malloc((size_t)kept_count * sizeof(int32_t));
    if (!kept_orig || !kept_lens) {
        free(kept_orig);
        free(kept_lens);
        return 2;
    }
    int64_t k = 0, fi = 0;
    for (int64_t r = 0; r < total_rows; r++) {
        uint8_t st = p1->row_status[r];
        if (st == 0) {
            kept_orig[k] = r;
            kept_lens[k] = (int32_t)p1->row_len[r];
            k++;
        } else if (has_fb && st == 2) {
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
    *out_orig = kept_orig;
    *out_lens = kept_lens;
    return 0;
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
    if (out_original_len) *out_original_len = p1->num_rows;

    if (p1->n_fb > 0) {
        int32_t prc = pq_build_pending_from_p1(p1, out_pending);
        if (prc != 0) {
            pq_ctx_free(p1);
            free(p1);
            return prc;
        }
        return 0;
    }

    int64_t *kept_orig = NULL;
    int32_t *kept_lens = NULL;
    int64_t kept_count = 0;
    int32_t crc = pq_collect_kept_rows(p1, NULL, NULL, seq_length, 0, &kept_orig, &kept_lens, &kept_count);
    if (out_filtered_len) *out_filtered_len = kept_count;
    if (crc != 0) {
        pq_ctx_free(p1);
        free(p1);
        return crc;
    }
    if (kept_count == 0) {
        hbpe_pack_result_t *empty = pq_alloc_empty_pack_result();
        pq_ctx_free(p1);
        free(p1);
        if (!empty) return 2;
        *out_pack_res = empty;
        return 0;
    }

    int32_t ret_err = pq_run_bfd_pack(
        p1, kept_orig, kept_lens, kept_count, NULL, NULL, seq_length, batch_size, num_threads, 1, out_pack_res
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

    pq_ctx_t *p1 = (pq_ctx_t *)pending->internal_ctx;
    if (p1->vecs_freed) {
        hbpe_pack_result_t *err_res = (hbpe_pack_result_t *)hbpe_calloc(1, sizeof(hbpe_pack_result_t));
        if (err_res) err_res->err = 10;
        return err_res;
    }

    int64_t *kept_orig = NULL;
    int32_t *kept_lens = NULL;
    int64_t kept_count = 0;
    int32_t crc = pq_collect_kept_rows(p1, fb_offsets, fb_rejected, seq_length, 1, &kept_orig, &kept_lens, &kept_count);
    if (out_filtered_len) *out_filtered_len = kept_count;
    if (crc != 0) return NULL;
    if (kept_count == 0) return pq_alloc_empty_pack_result();

    hbpe_pack_result_t *pres = NULL;
    int32_t rc = pq_run_bfd_pack(
        p1, kept_orig, kept_lens, kept_count, fb_offsets, fb_ids, seq_length, batch_size, num_threads, 1, &pres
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

/* Arrow IPC V5 Message(RecordBatch) 280-byte FlatBuffer template for schema:
 *   input_ids: list<item: int32>, seq_lengths: list<item: int64>
 * with 4 FieldNodes and 8 Buffers (4 zero-length validity bitmaps + 4 data buffers). */
static const uint8_t k_arrow_rb_template[280] = {
    0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x16, 0x00, 0x06, 0x00, 0x05, 0x00,
    0x08, 0x00, 0x0c, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x03, 0x04, 0x00, 0x18, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x18, 0x00, 0x0c, 0x00,
    0x04, 0x00, 0x08, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x9c, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

static inline void pq_write_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static inline void pq_write_le64(uint8_t *p, uint64_t v) {
    pq_write_le32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    pq_write_le32(p + 4, (uint32_t)(v >> 32));
}

static inline size_t pq_pad8(size_t n) {
    return (n + 7U) & ~(size_t)7U;
}

static int pq_write_all(int fd, const uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        off += (size_t)w;
    }
    return 1;
}

static void pq_arrow_rb_stamp_header(
    uint8_t *dst,
    int64_t n_bins,
    int64_t n_toks,
    int64_t n_pieces,
    size_t *out_ids_val_off,
    size_t *out_seq_off_off,
    size_t *out_seq_val_off,
    size_t *out_body_len
) {
    size_t ids_off_len = (size_t)(n_bins + 1) * sizeof(int32_t);
    size_t ids_val_off = pq_pad8(ids_off_len);
    size_t ids_val_len = (size_t)n_toks * sizeof(int32_t);
    size_t seq_off_off = ids_val_off + pq_pad8(ids_val_len);
    size_t seq_off_len = (size_t)(n_bins + 1) * sizeof(int32_t);
    size_t seq_val_off = seq_off_off + pq_pad8(seq_off_len);
    size_t seq_val_len = (size_t)n_pieces * sizeof(int64_t);
    size_t body_len = seq_val_off + seq_val_len;

    pq_write_le32(dst, 0xFFFFFFFFU);
    pq_write_le32(dst + 4, 280U);
    uint8_t *fb = dst + 8;
    memcpy(fb, k_arrow_rb_template, sizeof(k_arrow_rb_template));

    pq_write_le64(fb + 32, (uint64_t)body_len);
    pq_write_le64(fb + 64, (uint64_t)n_bins);
    pq_write_le64(fb + 104, (uint64_t)ids_off_len);
    pq_write_le64(fb + 112, (uint64_t)ids_val_off);
    pq_write_le64(fb + 128, (uint64_t)ids_val_off);
    pq_write_le64(fb + 136, (uint64_t)ids_val_len);
    pq_write_le64(fb + 144, (uint64_t)seq_off_off);
    pq_write_le64(fb + 160, (uint64_t)seq_off_off);
    pq_write_le64(fb + 168, (uint64_t)seq_off_len);
    pq_write_le64(fb + 176, (uint64_t)seq_val_off);
    pq_write_le64(fb + 192, (uint64_t)seq_val_off);
    pq_write_le64(fb + 200, (uint64_t)seq_val_len);
    pq_write_le64(fb + 216, (uint64_t)n_bins);
    pq_write_le64(fb + 232, (uint64_t)n_toks);
    pq_write_le64(fb + 248, (uint64_t)n_bins);
    pq_write_le64(fb + 264, (uint64_t)n_pieces);

    *out_ids_val_off = ids_val_off;
    *out_seq_off_off = seq_off_off;
    *out_seq_val_off = seq_val_off;
    *out_body_len = body_len;
}

static void pq_unlink_shard_range(const char *split_dir, int32_t k_shards) {
    if (!split_dir || k_shards <= 0) return;
    size_t dir_len = strlen(split_dir);
    char stack_buf[4096];
    char *path = stack_buf;
    size_t cap = sizeof(stack_buf);
    if (dir_len + 64U > cap) {
        cap = dir_len + 64U;
        path = (char *)malloc(cap);
        if (!path) return;
    }
    for (int32_t t = 0; t < k_shards; t++) {
        int n = snprintf(path, cap, "%s/data-%05d-of-%05d.arrow", split_dir, t, k_shards);
        if (n > 0 && (size_t)n < cap) {
            (void)unlink(path);
        }
    }
    if (path != stack_buf) free(path);
}

static void *pq_bfd_stream_write_worker(void *arg_ptr) {
    pq_bfd_warg_t *wa = (pq_bfd_warg_t *)arg_ptr;
    pq_bfd_ctx_t *ctx = wa->ctx;
    int tid = wa->tid;
    int32_t k_shards = ctx->stream_num_shards;
    int64_t c0 = (ctx->num_chunks * tid) / k_shards;
    int64_t c1 = (ctx->num_chunks * (tid + 1)) / k_shards;
    pq_ctx_t *p1 = ctx->p1;

    int32_t local_err = 0;
    int fd = -1;
    uint8_t *stage_buf = NULL;
    size_t stage_cap = 0;

    size_t path_cap = strlen(ctx->stream_split_dir) + 64U;
    char *path = (char *)hbpe_malloc(path_cap);
    if (!path) {
        local_err = 2;
    } else {
        int n = snprintf(path, path_cap, "%s/data-%05d-of-%05d.arrow", ctx->stream_split_dir, tid, k_shards);
        if (n <= 0 || (size_t)n >= path_cap) {
            local_err = 12;
        } else {
            fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) local_err = 12;
        }
        free(path);
    }

    if (!local_err && !pq_write_all(fd, ctx->stream_schema_msg, ctx->stream_schema_len)) {
        local_err = 12;
    }

    for (int64_t c = c0; !local_err && c < c1; c++) {
        bfd_chunk_t *ch = &ctx->chunks[c];
        if (ch->num_bins <= 0) {
            free(ch->bin_piece_counts);
            ch->bin_piece_counts = NULL;
            free(ch->pieces);
            ch->pieces = NULL;
            continue;
        }

        size_t ids_val_off = 0, seq_off_off = 0, seq_val_off = 0, body_len = 0;
        uint8_t hdr_tmp[288];
        pq_arrow_rb_stamp_header(
            hdr_tmp, ch->num_bins, ch->total_tokens, ch->total_pieces,
            &ids_val_off, &seq_off_off, &seq_val_off, &body_len
        );
        size_t msg_len = 288U + body_len;
        if (msg_len > stage_cap) {
            uint8_t *nb = (uint8_t *)hbpe_realloc(stage_buf, msg_len);
            if (!nb) {
                local_err = 2;
                break;
            }
            stage_buf = nb;
            stage_cap = msg_len;
        }

        memcpy(stage_buf, hdr_tmp, 288U);
        uint8_t *body = stage_buf + 288U;
        int32_t *ids_offs = (int32_t *)body;
        int32_t *ids_vals = (int32_t *)(body + ids_val_off);
        int32_t *seq_offs = (int32_t *)(body + seq_off_off);
        int64_t *seq_vals = (int64_t *)(body + seq_val_off);

        int64_t r0 = c * ctx->batch_size;
        int64_t local_p = 0;
        int32_t t_off = 0;
        int32_t p_off = 0;

        for (int64_t b = 0; b < ch->num_bins; b++) {
            ids_offs[b] = t_off;
            seq_offs[b] = p_off;
            int32_t np = ch->bin_piece_counts[b];
            for (int32_t p = 0; p < np; p++) {
                bfd_piece_t pc_item = ch->pieces[local_p++];
                int64_t orig_r = ctx->kept_orig[r0 + pc_item.orig_idx];
                const int32_t *src = (orig_r >= 0)
                    ? (p1->thread_vecs[p1->row_tid[orig_r]].buf + p1->row_local_off[orig_r])
                    : (ctx->fb_ids + ctx->fb_offsets[-(orig_r + 1)]);
                hbpe_memcpy(ids_vals + t_off, src, (size_t)pc_item.len * sizeof(int32_t));
                t_off += pc_item.len;
                seq_vals[p_off++] = (int64_t)pc_item.len;
            }
        }
        ids_offs[ch->num_bins] = t_off;
        seq_offs[ch->num_bins] = p_off;

        /* Zero any 4-byte alignment padding between Arrow IPC buffers. */
        size_t ids_off_raw = (size_t)(ch->num_bins + 1) * sizeof(int32_t);
        if (ids_off_raw < ids_val_off) memset(body + ids_off_raw, 0, ids_val_off - ids_off_raw);
        size_t ids_val_end = ids_val_off + (size_t)ch->total_tokens * sizeof(int32_t);
        if (ids_val_end < seq_off_off) memset(body + ids_val_end, 0, seq_off_off - ids_val_end);
        size_t seq_off_end = seq_off_off + (size_t)(ch->num_bins + 1) * sizeof(int32_t);
        if (seq_off_end < seq_val_off) memset(body + seq_off_end, 0, seq_val_off - seq_off_end);

        if (!pq_write_all(fd, stage_buf, msg_len)) {
            local_err = 12;
        }
        free(ch->bin_piece_counts);
        ch->bin_piece_counts = NULL;
        free(ch->pieces);
        ch->pieces = NULL;
    }

    if (!local_err) {
        static const uint8_t k_eos[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00};
        if (!pq_write_all(fd, k_eos, sizeof(k_eos))) local_err = 12;
    }
    if (fd >= 0) {
        if (close(fd) != 0 && !local_err) local_err = 12;
    }
    free(stage_buf);

    if (local_err) {
        pthread_mutex_lock(&ctx->lock);
        if (!ctx->err) ctx->err = local_err;
        pthread_mutex_unlock(&ctx->lock);
    }

    /* Always participate in the post-scatter barrier so no peer deadlocks on write error,
     * and free p1->thread_vecs in parallel once every worker has finished reading them. */
    if (ctx->free_p1_vecs) {
        int do_free = 1;
        if (k_shards > 1) {
            pthread_mutex_lock(&ctx->lock);
            ctx->scatter_done++;
            if (ctx->scatter_done == k_shards) {
                pthread_cond_broadcast(&ctx->cond);
            }
            while (!ctx->scatter_abort &&
                   !(ctx->scatter_spawn_finished && ctx->scatter_done == ctx->scatter_spawned)) {
                pthread_cond_wait(&ctx->cond, &ctx->lock);
            }
            do_free = !ctx->scatter_abort;
            pthread_mutex_unlock(&ctx->lock);
        }
        if (do_free) {
            for (int t = tid; t < p1->num_threads; t += k_shards) {
                free(p1->thread_vecs[t].buf);
                p1->thread_vecs[t].buf = NULL;
                p1->thread_vecs[t].len = 0;
                p1->thread_vecs[t].cap = 0;
            }
        }
    }
    return NULL;
}

static int32_t pq_write_empty_arrow_shard(
    const char *split_dir, const uint8_t *schema_msg, size_t schema_len
) {
    size_t path_cap = strlen(split_dir) + 64U;
    char *path = (char *)hbpe_malloc(path_cap);
    if (!path) return 2;
    int n = snprintf(path, path_cap, "%s/data-00000-of-00001.arrow", split_dir);
    if (n <= 0 || (size_t)n >= path_cap) { free(path); return 12; }
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { free(path); return 12; }
    static const uint8_t k_eos[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00};
    int ok = pq_write_all(fd, schema_msg, schema_len) && pq_write_all(fd, k_eos, sizeof(k_eos));
    if (close(fd) != 0) ok = 0;
    if (!ok) (void)unlink(path);
    free(path);
    return ok ? 0 : 12;
}

static int32_t pq_run_bfd_pack_write(
    pq_ctx_t *p1,
    const int64_t *kept_orig,
    const int32_t *kept_lens,
    int64_t kept_count,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    int64_t seq_length,
    int64_t batch_size,
    int32_t num_threads,
    const char *split_dir,
    const uint8_t *schema_msg,
    size_t schema_len,
    int32_t requested_shards,
    int free_p1_vecs,
    int64_t *out_num_bins,
    int32_t *out_num_shards
) {
    if (out_num_bins) *out_num_bins = 0;
    if (out_num_shards) *out_num_shards = 0;

    int64_t eff_bs = (batch_size <= 0) ? kept_count : batch_size;
    int64_t num_chunks = (kept_count + eff_bs - 1) / eff_bs;
    int32_t p_threads = (num_threads < 1) ? 1 : (num_threads > 64 ? 64 : num_threads);
    if ((int64_t)p_threads > num_chunks) p_threads = (int32_t)num_chunks;

    pq_bfd_ctx_t bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.p1 = p1;
    bctx.free_p1_vecs = (free_p1_vecs && p1 && p1->thread_vecs) ? 1 : 0;
    bctx.kept_orig = kept_orig;
    bctx.kept_lens = kept_lens;
    bctx.fb_offsets = fb_offsets;
    bctx.fb_ids = fb_ids;
    bctx.kept_count = kept_count;
    bctx.batch_size = eff_bs;
    bctx.seq_length = seq_length;
    bctx.num_threads = p_threads;
    bctx.num_chunks = num_chunks;
    bctx.stream_split_dir = split_dir;
    bctx.stream_schema_msg = schema_msg;
    bctx.stream_schema_len = schema_len;

    pthread_t *threads = NULL;
    pq_bfd_warg_t *wargs = NULL;
    int32_t ret_err = 0;

    if (pthread_mutex_init(&bctx.lock, NULL) != 0) { ret_err = 2; goto cleanup; }
    bctx.lock_init = 1;
    if (pthread_cond_init(&bctx.cond, NULL) != 0) { ret_err = 2; goto cleanup; }
    bctx.cond_init = 1;

    bctx.chunks = (bfd_chunk_t *)hbpe_calloc((size_t)num_chunks, sizeof(bfd_chunk_t));
    threads = (pthread_t *)hbpe_calloc((size_t)p_threads, sizeof(pthread_t));
    wargs = (pq_bfd_warg_t *)hbpe_calloc((size_t)p_threads, sizeof(pq_bfd_warg_t));
    if (!bctx.chunks || !threads || !wargs) { ret_err = 2; goto cleanup; }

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

    int64_t tot_bins = 0, tot_toks = 0;
    for (int64_t c = 0; c < num_chunks; c++) {
        if (bctx.chunks[c].total_tokens > (int64_t)INT32_MAX ||
            bctx.chunks[c].total_pieces > (int64_t)INT32_MAX) {
            ret_err = 11; /* chunk requires 64-bit Arrow list offsets; caller falls back */
            goto cleanup;
        }
        tot_bins += bctx.chunks[c].num_bins;
        tot_toks += bctx.chunks[c].total_tokens;
    }

    int32_t k_shards = 1;
    if (requested_shards > 0) {
        k_shards = requested_shards;
    } else if (tot_toks >= (int64_t)(8LL * 1024LL * 1024LL)) {
        k_shards = (p_threads < 16) ? p_threads : 16;
    }
    if (k_shards > p_threads) k_shards = p_threads;
    if ((int64_t)k_shards > num_chunks) k_shards = (int32_t)num_chunks;
    if (k_shards < 1) k_shards = 1;
    bctx.stream_num_shards = k_shards;

    bctx.scatter_done = 0;
    bctx.scatter_spawned = 0;
    bctx.scatter_spawn_finished = 0;
    bctx.scatter_abort = 0;

    spawned = 0;
    for (int t = 0; t < k_shards; t++) {
        if (pthread_create(&threads[t], NULL, pq_bfd_stream_write_worker, &wargs[t]) != 0) {
            ret_err = 2;
            break;
        }
        spawned++;
    }
    if (bctx.free_p1_vecs && k_shards > 1) {
        pthread_mutex_lock(&bctx.lock);
        bctx.scatter_spawned = spawned;
        bctx.scatter_abort = (spawned != k_shards) ? 1 : 0;
        bctx.scatter_spawn_finished = 1;
        pthread_cond_broadcast(&bctx.cond);
        pthread_mutex_unlock(&bctx.lock);
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (!ret_err && bctx.free_p1_vecs) p1->vecs_freed = 1;
    if (!ret_err && bctx.err) ret_err = bctx.err;
    if (ret_err) {
        pq_unlink_shard_range(split_dir, k_shards);
        goto cleanup;
    }

    if (out_num_bins) *out_num_bins = tot_bins;
    if (out_num_shards) *out_num_shards = k_shards;

cleanup:
    if (bctx.cond_init) pthread_cond_destroy(&bctx.cond);
    if (bctx.lock_init) pthread_mutex_destroy(&bctx.lock);
    if (bctx.chunks) {
        for (int64_t c = 0; c < num_chunks; c++) {
            free(bctx.chunks[c].bin_piece_counts);
            free(bctx.chunks[c].pieces);
        }
        free(bctx.chunks);
    }
    free(threads);
    free(wargs);
    return ret_err;
}

int32_t hbpe_tokenize_pack_write_parquet_bfd(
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
    const char *split_dir,
    const uint8_t *schema_msg,
    int64_t schema_len,
    int32_t requested_shards,
    hbpe_pq_pending_t **out_pending,
    int64_t *out_original_len,
    int64_t *out_filtered_len,
    int64_t *out_num_bins,
    int32_t *out_num_shards
);

int32_t hbpe_tokenize_pack_write_parquet_bfd(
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
    const char *split_dir,
    const uint8_t *schema_msg,
    int64_t schema_len,
    int32_t requested_shards,
    hbpe_pq_pending_t **out_pending,
    int64_t *out_original_len,
    int64_t *out_filtered_len,
    int64_t *out_num_bins,
    int32_t *out_num_shards
) {
    if (out_pending) *out_pending = NULL;
    if (out_original_len) *out_original_len = 0;
    if (out_filtered_len) *out_filtered_len = 0;
    if (out_num_bins) *out_num_bins = 0;
    if (out_num_shards) *out_num_shards = 0;

    if (!tok || !parquet_path || !chunk_offsets || !chunk_sizes || !comp_types ||
        num_rgs <= 0 || expected_rows < 0 || max_def_level < 0 || max_def_level > 1 ||
        seq_length < 1 || !split_dir || !schema_msg || schema_len <= 0 || !out_pending) {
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
    if (out_original_len) *out_original_len = p1->num_rows;

    if (p1->n_fb > 0) {
        int32_t prc = pq_build_pending_from_p1(p1, out_pending);
        if (prc != 0) {
            pq_ctx_free(p1);
            free(p1);
            return prc;
        }
        return 0;
    }

    int64_t *kept_orig = NULL;
    int32_t *kept_lens = NULL;
    int64_t kept_count = 0;
    int32_t crc = pq_collect_kept_rows(p1, NULL, NULL, seq_length, 0, &kept_orig, &kept_lens, &kept_count);
    if (out_filtered_len) *out_filtered_len = kept_count;
    if (crc != 0) {
        pq_ctx_free(p1);
        free(p1);
        return crc;
    }
    if (kept_count == 0) {
        int32_t wrc = pq_write_empty_arrow_shard(split_dir, schema_msg, (size_t)schema_len);
        pq_ctx_free(p1);
        free(p1);
        if (wrc == 0 && out_num_shards) *out_num_shards = 1;
        return wrc;
    }

    int32_t ret_err = pq_run_bfd_pack_write(
        p1, kept_orig, kept_lens, kept_count, NULL, NULL, seq_length, batch_size, num_threads,
        split_dir, schema_msg, (size_t)schema_len, requested_shards, 1, out_num_bins, out_num_shards
    );
    free(kept_orig);
    free(kept_lens);
    pq_ctx_free(p1);
    free(p1);
    return ret_err;
}

int32_t hbpe_finish_parquet_bfd_with_fb_write(
    const hbpe_pq_pending_t *pending,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    const uint8_t *fb_rejected,
    int64_t num_fb,
    int64_t seq_length,
    int64_t batch_size,
    int32_t num_threads,
    const char *split_dir,
    const uint8_t *schema_msg,
    int64_t schema_len,
    int32_t requested_shards,
    int64_t *out_filtered_len,
    int64_t *out_num_bins,
    int32_t *out_num_shards
);

int32_t hbpe_finish_parquet_bfd_with_fb_write(
    const hbpe_pq_pending_t *pending,
    const int64_t *fb_offsets,
    const int32_t *fb_ids,
    const uint8_t *fb_rejected,
    int64_t num_fb,
    int64_t seq_length,
    int64_t batch_size,
    int32_t num_threads,
    const char *split_dir,
    const uint8_t *schema_msg,
    int64_t schema_len,
    int32_t requested_shards,
    int64_t *out_filtered_len,
    int64_t *out_num_bins,
    int32_t *out_num_shards
) {
    if (out_filtered_len) *out_filtered_len = 0;
    if (out_num_bins) *out_num_bins = 0;
    if (out_num_shards) *out_num_shards = 0;
    if (!pending || !pending->internal_ctx || seq_length < 1 || num_fb != pending->num_fallback ||
        !split_dir || !schema_msg || schema_len <= 0 ||
        (num_fb > 0 && (!fb_offsets || !fb_ids || !fb_rejected))) {
        return 10;
    }

    pq_ctx_t *p1 = (pq_ctx_t *)pending->internal_ctx;
    if (p1->vecs_freed) return 10;

    int64_t *kept_orig = NULL;
    int32_t *kept_lens = NULL;
    int64_t kept_count = 0;
    int32_t crc = pq_collect_kept_rows(p1, fb_offsets, fb_rejected, seq_length, 1, &kept_orig, &kept_lens, &kept_count);
    if (out_filtered_len) *out_filtered_len = kept_count;
    if (crc != 0) return crc;
    if (kept_count == 0) {
        int32_t wrc = pq_write_empty_arrow_shard(split_dir, schema_msg, (size_t)schema_len);
        if (wrc == 0 && out_num_shards) *out_num_shards = 1;
        return wrc;
    }

    int32_t rc = pq_run_bfd_pack_write(
        p1, kept_orig, kept_lens, kept_count, fb_offsets, fb_ids, seq_length, batch_size, num_threads,
        split_dir, schema_msg, (size_t)schema_len, requested_shards, 1, out_num_bins, out_num_shards
    );
    free(kept_orig);
    free(kept_lens);
    return rc;
}
