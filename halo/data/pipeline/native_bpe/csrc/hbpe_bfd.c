#include "hbpe_common.h"

int hbpe_bfd_pack_chunk(
    int64_t seq_length, int64_t row_start, int64_t row_count, const int32_t *lens, bfd_chunk_t *out_chunk
) {
    const int64_t seq_len = seq_length;
    if (row_count <= 0) { memset(out_chunk, 0, sizeof(*out_chunk)); return 0; }

    int32_t *order = (int32_t *)hbpe_malloc((size_t)row_count * sizeof(int32_t));
    int32_t *counts = (int32_t *)hbpe_calloc((size_t)(seq_len + 1), sizeof(int32_t));
    int32_t *pos = (int32_t *)hbpe_malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    if (!order || !counts || !pos) { free(order); free(counts); free(pos); return 2; }
    for (int64_t i = 0; i < row_count; i++) counts[lens[i]]++;
    int32_t acc = 0;
    for (int64_t l = seq_len; l >= 1; l--) { pos[l] = acc; acc += counts[l]; }
    for (int64_t i = 0; i < row_count; i++) { int32_t l = lens[i]; order[pos[l]++] = (int32_t)i; }
    free(counts);
    free(pos);

    size_t nwords = (size_t)((seq_len + 63) >> 6);
    size_t ntop = (nwords + 63) >> 6;
    uint64_t *bits = (uint64_t *)hbpe_calloc(nwords ? nwords : 1, sizeof(uint64_t));
    uint64_t *top = (uint64_t *)hbpe_calloc(ntop ? ntop : 1, sizeof(uint64_t));
    int32_t *bkt_head = (int32_t *)hbpe_malloc((size_t)(seq_len > 0 ? seq_len : 1) * sizeof(int32_t));
    int32_t *bkt_tail = (int32_t *)hbpe_malloc((size_t)(seq_len > 0 ? seq_len : 1) * sizeof(int32_t));
    int32_t *bin_next = (int32_t *)hbpe_malloc((size_t)row_count * sizeof(int32_t));
    int32_t *bin_pcount = (int32_t *)hbpe_calloc((size_t)row_count, sizeof(int32_t));
    int32_t *bin_first_item = (int32_t *)hbpe_malloc((size_t)row_count * sizeof(int32_t));
    int32_t *bin_last_item = (int32_t *)hbpe_malloc((size_t)row_count * sizeof(int32_t));
    int32_t *item_next = (int32_t *)hbpe_malloc((size_t)row_count * sizeof(int32_t));

    if (!bits || !top || !bkt_head || !bkt_tail || !bin_next || !bin_pcount ||
        !bin_first_item || !bin_last_item || !item_next) {
        free(order); free(bits); free(top); free(bkt_head); free(bkt_tail);
        free(bin_next); free(bin_pcount); free(bin_first_item); free(bin_last_item); free(item_next);
        return 2;
    }
    for (int64_t s = 0; s < seq_len; s++) { bkt_head[s] = -1; bkt_tail[s] = -1; }

    int32_t num_bins = 0;
    int64_t tot_toks = 0;

    for (int64_t k = 0; k < row_count; k++) {
        int32_t item = order[k];
        int32_t len = lens[item];
        tot_toks += len;

        int64_t space = seq_len;
        if (len < seq_len) {
            size_t w = (size_t)len >> 6;
            uint32_t bit = (uint32_t)len & 63U;
            uint64_t cand = bits[w] & ((~0ULL) << bit);
            if (cand != 0) {
                int64_t s = (int64_t)((w << 6) | hbpe_ctz64(cand));
                if (s < seq_len) space = s;
            } else {
                size_t tw = w >> 6;
                uint32_t tbit = (uint32_t)w & 63U;
                uint64_t tcand = (tbit < 63U) ? (top[tw] & ((~0ULL) << (tbit + 1U))) : 0ULL;
                size_t found_w = SIZE_MAX;
                if (tcand != 0) {
                    found_w = (tw << 6) | hbpe_ctz64(tcand);
                } else {
                    for (size_t tw2 = tw + 1; tw2 < ntop; tw2++) {
                        if (top[tw2] != 0) { found_w = (tw2 << 6) | hbpe_ctz64(top[tw2]); break; }
                    }
                }
                if (found_w < nwords && bits[found_w] != 0) {
                    int64_t s = (int64_t)((found_w << 6) | hbpe_ctz64(bits[found_w]));
                    if (s < seq_len) space = s;
                }
            }
        }

        int32_t bin_id;
        if (space < seq_len) {
            bin_id = bkt_head[space];
            bkt_head[space] = bin_next[bin_id];
            if (bkt_head[space] < 0) {
                bkt_tail[space] = -1;
                size_t w = (size_t)space >> 6;
                bits[w] &= ~(1ULL << ((uint32_t)space & 63U));
                if (bits[w] == 0) top[w >> 6] &= ~(1ULL << ((uint32_t)w & 63U));
            }
        } else {
            bin_id = num_bins++;
            bin_first_item[bin_id] = -1;
            bin_last_item[bin_id] = -1;
        }

        item_next[item] = -1;
        if (bin_last_item[bin_id] >= 0) item_next[bin_last_item[bin_id]] = item;
        else bin_first_item[bin_id] = item;
        bin_last_item[bin_id] = item;
        bin_pcount[bin_id]++;

        int64_t rem = space - (int64_t)len;
        if (rem > 0) {
            bin_next[bin_id] = -1;
            if (bkt_tail[rem] >= 0) {
                bin_next[bkt_tail[rem]] = bin_id;
            } else {
                bkt_head[rem] = bin_id;
                size_t w = (size_t)rem >> 6;
                bits[w] |= (1ULL << ((uint32_t)rem & 63U));
                top[w >> 6] |= (1ULL << ((uint32_t)w & 63U));
            }
            bkt_tail[rem] = bin_id;
        }
    }

    int32_t *out_pcounts = (int32_t *)hbpe_malloc((size_t)(num_bins > 0 ? num_bins : 1) * sizeof(int32_t));
    bfd_piece_t *out_pieces = (bfd_piece_t *)hbpe_malloc((size_t)row_count * sizeof(bfd_piece_t));
    if (!out_pcounts || !out_pieces) {
        free(out_pcounts); free(out_pieces);
        free(order); free(bits); free(top); free(bkt_head); free(bkt_tail);
        free(bin_next); free(bin_pcount); free(bin_first_item); free(bin_last_item); free(item_next);
        return 2;
    }
    int64_t p_idx = 0;
    for (int32_t b = 0; b < num_bins; b++) {
        out_pcounts[b] = bin_pcount[b];
        for (int32_t it = bin_first_item[b]; it >= 0; it = item_next[it]) {
            out_pieces[p_idx++] = (bfd_piece_t){(int32_t)(row_start + it), lens[it]};
        }
    }

    out_chunk->num_bins = num_bins;
    out_chunk->total_tokens = tot_toks;
    out_chunk->total_pieces = row_count;
    out_chunk->bin_piece_counts = out_pcounts;
    out_chunk->pieces = out_pieces;

    free(order); free(bits); free(top); free(bkt_head); free(bkt_tail);
    free(bin_next); free(bin_pcount); free(bin_first_item); free(bin_last_item); free(item_next);
    return 0;
}

typedef struct {
    const void *in_offsets;
    const uint8_t *in_values;
    int64_t arr_offset;
    int64_t num_rows;
    int64_t batch_size;
    int64_t seq_length;
    int32_t in_large_offsets;
    int32_t elem_bytes;
    int32_t num_threads;

    int64_t num_chunks;
    bfd_chunk_t *chunks;
    int64_t *chunk_bin_off;
    int64_t *chunk_tok_off;
    int64_t *chunk_piece_off;

    pthread_mutex_t lock;
    int64_t next_chunk;
    int32_t err;

    uint8_t *dst_ids;
    int64_t *dst_seq_lens;
    int32_t *dst_ids_off32;
    int64_t *dst_ids_off64;
    int32_t *dst_seq_off32;
    int64_t *dst_seq_off64;
    int32_t ids_large;
    int32_t seq_large;
} pack_ctx_t;

typedef struct {
    pack_ctx_t *ctx;
    int tid;
} pack_warg_t;

static void *pack_phase1_worker(void *arg_ptr) {
    pack_warg_t *wa = (pack_warg_t *)arg_ptr;
    pack_ctx_t *ctx = wa->ctx;
    int32_t *lens_buf = NULL;
    size_t lens_cap = 0;

    for (;;) {
        int64_t c = 0;
        pthread_mutex_lock(&ctx->lock);
        if (ctx->err || ctx->next_chunk >= ctx->num_chunks) { pthread_mutex_unlock(&ctx->lock); break; }
        c = ctx->next_chunk++;
        pthread_mutex_unlock(&ctx->lock);

        int64_t r0 = c * ctx->batch_size;
        int64_t cnt = (r0 + ctx->batch_size <= ctx->num_rows) ? ctx->batch_size : (ctx->num_rows - r0);
        if (cnt > 0 && (size_t)cnt > lens_cap) {
            int32_t *nl = (int32_t *)hbpe_realloc(lens_buf, (size_t)cnt * sizeof(int32_t));
            if (!nl) {
                pthread_mutex_lock(&ctx->lock);
                if (!ctx->err) ctx->err = 2;
                pthread_mutex_unlock(&ctx->lock);
                break;
            }
            lens_buf = nl;
            lens_cap = (size_t)cnt;
        }
        int bad_len = 0;
        for (int64_t i = 0; i < cnt; i++) {
            int64_t s = 0, e = 0;
            get_str_span(ctx->in_offsets, ctx->in_large_offsets, ctx->arr_offset + r0 + i, &s, &e);
            int64_t L = e - s;
            if (L <= 0) { bad_len = 1; break; }
            if (L > ctx->seq_length) L = ctx->seq_length;
            lens_buf[i] = (int32_t)L;
        }
        if (bad_len) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->err) ctx->err = 1;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        int rc = hbpe_bfd_pack_chunk(ctx->seq_length, r0, cnt, lens_buf, &ctx->chunks[c]);
        if (rc != 0) {
            pthread_mutex_lock(&ctx->lock);
            if (!ctx->err) ctx->err = rc;
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
    }
    free(lens_buf);
    return NULL;
}

static void *pack_phase2_worker(void *arg_ptr) {
    pack_warg_t *wa = (pack_warg_t *)arg_ptr;
    pack_ctx_t *ctx = wa->ctx;
    int64_t c0 = (ctx->num_chunks * wa->tid) / ctx->num_threads;
    int64_t c1 = (ctx->num_chunks * (wa->tid + 1)) / ctx->num_threads;
    size_t elem_b = (size_t)ctx->elem_bytes;

    for (int64_t c = c0; c < c1; c++) {
        const bfd_chunk_t *ch = &ctx->chunks[c];
        int64_t b_off = ctx->chunk_bin_off[c];
        int64_t t_off = ctx->chunk_tok_off[c];
        int64_t p_off = ctx->chunk_piece_off[c];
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
                int64_t s = 0, e = 0;
                get_str_span(ctx->in_offsets, ctx->in_large_offsets, ctx->arr_offset + pc_item.orig_idx, &s, &e);
                hbpe_memcpy(
                    ctx->dst_ids + (size_t)t_off * elem_b,
                    ctx->in_values + (size_t)s * elem_b,
                    (size_t)pc_item.len * elem_b
                );
                t_off += pc_item.len;
                ctx->dst_seq_lens[p_off++] = (int64_t)pc_item.len;
            }
        }
    }
    return NULL;
}

hbpe_pack_result_t *hbpe_pack_bfd(
    const void *in_offsets,
    const uint8_t *in_values,
    int64_t arr_offset,
    int64_t num_rows,
    int64_t seq_length,
    int64_t batch_size,
    int32_t in_large_offsets,
    int32_t elem_bytes,
    int32_t num_threads
) {
    hbpe_pack_result_t *res = (hbpe_pack_result_t *)hbpe_calloc(1, sizeof(hbpe_pack_result_t));
    if (!res) return NULL;
    if (!in_offsets || num_rows < 0 || seq_length < 1 || (elem_bytes != 4 && elem_bytes != 8)) {
        res->err = 2; return res;
    }
    if (num_rows == 0) {
        res->flat_ids_offsets = hbpe_calloc(1, sizeof(int32_t));
        res->flat_seq_offsets = hbpe_calloc(1, sizeof(int32_t));
        return res;
    }
    if (batch_size <= 0) batch_size = num_rows;
    int64_t num_chunks = (num_rows + batch_size - 1) / batch_size;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if ((int64_t)num_threads > num_chunks) num_threads = (int32_t)num_chunks;

    pack_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.in_offsets = in_offsets;
    ctx.in_values = in_values;
    ctx.arr_offset = arr_offset;
    ctx.num_rows = num_rows;
    ctx.batch_size = batch_size;
    ctx.seq_length = seq_length;
    ctx.in_large_offsets = in_large_offsets;
    ctx.elem_bytes = elem_bytes;
    ctx.num_threads = num_threads;
    ctx.num_chunks = num_chunks;
    pthread_mutex_init(&ctx.lock, NULL);

    ctx.chunks = (bfd_chunk_t *)hbpe_calloc((size_t)num_chunks, sizeof(bfd_chunk_t));
    ctx.chunk_bin_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    ctx.chunk_tok_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    ctx.chunk_piece_off = (int64_t *)hbpe_malloc((size_t)num_chunks * sizeof(int64_t));
    pthread_t *threads = (pthread_t *)hbpe_calloc((size_t)num_threads, sizeof(pthread_t));
    pack_warg_t *wargs = (pack_warg_t *)hbpe_calloc((size_t)num_threads, sizeof(pack_warg_t));

    if (!ctx.chunks || !ctx.chunk_bin_off || !ctx.chunk_tok_off || !ctx.chunk_piece_off || !threads || !wargs) {
        res->err = 2; goto cleanup;
    }

    int spawned = 0;
    for (int t = 0; t < num_threads; t++) {
        wargs[t] = (pack_warg_t){&ctx, t};
        if (pthread_create(&threads[t], NULL, pack_phase1_worker, &wargs[t]) != 0) {
            pthread_mutex_lock(&ctx.lock);
            if (!ctx.err) ctx.err = 2;
            pthread_mutex_unlock(&ctx.lock);
            break;
        }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (ctx.err || spawned != num_threads) { res->err = ctx.err ? ctx.err : 2; goto cleanup; }

    int64_t tot_bins = 0, tot_toks = 0, tot_pieces = 0;
    for (int64_t c = 0; c < num_chunks; c++) {
        ctx.chunk_bin_off[c] = tot_bins;
        ctx.chunk_tok_off[c] = tot_toks;
        ctx.chunk_piece_off[c] = tot_pieces;
        tot_bins += ctx.chunks[c].num_bins;
        tot_toks += ctx.chunks[c].total_tokens;
        tot_pieces += ctx.chunks[c].total_pieces;
    }

    ctx.ids_large = (tot_toks > (int64_t)INT32_MAX) ? 1 : 0;
    ctx.seq_large = (tot_pieces > (int64_t)INT32_MAX) ? 1 : 0;

    res->flat_ids = hbpe_malloc((size_t)(tot_toks > 0 ? tot_toks : 1) * (size_t)elem_bytes);
    res->flat_seq_lengths = (int64_t *)hbpe_malloc((size_t)(tot_pieces > 0 ? tot_pieces : 1) * sizeof(int64_t));
    res->flat_ids_offsets = hbpe_malloc((size_t)(tot_bins + 1) * (ctx.ids_large ? sizeof(int64_t) : sizeof(int32_t)));
    res->flat_seq_offsets = hbpe_malloc((size_t)(tot_bins + 1) * (ctx.seq_large ? sizeof(int64_t) : sizeof(int32_t)));
    if (!res->flat_ids || !res->flat_seq_lengths || !res->flat_ids_offsets || !res->flat_seq_offsets) {
        res->err = 2; goto cleanup;
    }

    ctx.dst_ids = (uint8_t *)res->flat_ids;
    ctx.dst_seq_lens = res->flat_seq_lengths;
    if (ctx.ids_large) {
        ctx.dst_ids_off64 = (int64_t *)res->flat_ids_offsets;
        ctx.dst_ids_off64[tot_bins] = tot_toks;
    } else {
        ctx.dst_ids_off32 = (int32_t *)res->flat_ids_offsets;
        ctx.dst_ids_off32[tot_bins] = (int32_t)tot_toks;
    }
    if (ctx.seq_large) {
        ctx.dst_seq_off64 = (int64_t *)res->flat_seq_offsets;
        ctx.dst_seq_off64[tot_bins] = tot_pieces;
    } else {
        ctx.dst_seq_off32 = (int32_t *)res->flat_seq_offsets;
        ctx.dst_seq_off32[tot_bins] = (int32_t)tot_pieces;
    }

    spawned = 0;
    for (int t = 0; t < num_threads; t++) {
        if (pthread_create(&threads[t], NULL, pack_phase2_worker, &wargs[t]) != 0) { res->err = 2; break; }
        spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(threads[t], NULL);
    if (res->err) goto cleanup;

    res->num_bins = tot_bins;
    res->total_tokens = tot_toks;
    res->total_pieces = tot_pieces;
    res->ids_large_offsets = ctx.ids_large;
    res->seq_large_offsets = ctx.seq_large;

cleanup:
    pthread_mutex_destroy(&ctx.lock);
    if (ctx.chunks) {
        for (int64_t c = 0; c < num_chunks; c++) {
            free(ctx.chunks[c].bin_piece_counts);
            free(ctx.chunks[c].pieces);
        }
        free(ctx.chunks);
    }
    free(ctx.chunk_bin_off);
    free(ctx.chunk_tok_off);
    free(ctx.chunk_piece_off);
    free(threads);
    free(wargs);
    if (res->err) {
        free(res->flat_ids); res->flat_ids = NULL;
        free(res->flat_ids_offsets); res->flat_ids_offsets = NULL;
        free(res->flat_seq_lengths); res->flat_seq_lengths = NULL;
        free(res->flat_seq_offsets); res->flat_seq_offsets = NULL;
    }
    return res;
}

void hbpe_free_pack_result(hbpe_pack_result_t *res, int free_data_buffers) {
    if (!res) return;
    if (free_data_buffers) {
        free(res->flat_ids);
        free(res->flat_ids_offsets);
        free(res->flat_seq_lengths);
        free(res->flat_seq_offsets);
    }
    free(res);
}
