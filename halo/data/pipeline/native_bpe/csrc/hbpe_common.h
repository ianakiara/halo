#ifndef HBPE_COMMON_H
#define HBPE_COMMON_H

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline void *hbpe_malloc(size_t n) {
    return malloc(n ? n : 1);
}

static inline void *hbpe_calloc(size_t count, size_t size) {
    if (count > 0 && size > SIZE_MAX / count) {
        return NULL;
    }
    return calloc(count ? count : 1, size ? size : 1);
}

static inline void *hbpe_realloc(void *ptr, size_t n) {
    return realloc(ptr, n ? n : 1);
}

static inline void hbpe_memcpy(void *dst, const void *src, size_t n) {
    if (n > 0) {
        memcpy(dst, src, n);
    }
}

static inline uint32_t hbpe_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static inline uint64_t hbpe_hash_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)len * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        memcpy(&tail, p + i, len - i);
        h ^= tail;
        h *= 0x94d049bb133111ebULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static inline uint64_t hbpe_hash_pair(int32_t a, int32_t b) {
    uint64_t x = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

#define HBPE_CAT_LL       1U
#define HBPE_CAT_LU_LT    2U
#define HBPE_CAT_LM_LO    4U
#define HBPE_CAT_MARK     8U
#define HBPE_CAT_NUM      16U
#define HBPE_CAT_WS       32U
#define HBPE_CAT_NFC_SAFE 64U

#define HBPE_CAT_LETTER   (HBPE_CAT_LL | HBPE_CAT_LU_LT | HBPE_CAT_LM_LO)
#define HBPE_CAT_U_CLASS  (HBPE_CAT_LU_LT | HBPE_CAT_LM_LO | HBPE_CAT_MARK)
#define HBPE_CAT_L_CLASS  (HBPE_CAT_LL | HBPE_CAT_LM_LO | HBPE_CAT_MARK)
#define HBPE_CAT_LM_WORD  (HBPE_CAT_LETTER | HBPE_CAT_MARK)
#define HBPE_CAT_NOT_SYM  (HBPE_CAT_LETTER | HBPE_CAT_NUM | HBPE_CAT_WS)

extern uint8_t g_u16_stage1[4352];
extern uint8_t g_u16_stage2[36864];
extern int g_u16_ready;

static inline uint8_t u16_cat(uint32_t cp) {
    uint32_t page = (uint32_t)g_u16_stage1[cp >> 8];
    return g_u16_stage2[(page << 8) | (cp & 0xFFU)];
}

static inline int utf8_decode_next(
    const uint8_t *s, size_t i, size_t len, uint32_t *out_cp, size_t *out_clen
) {
    uint8_t b0 = s[i];
    if (b0 < 0x80U) {
        *out_cp = b0;
        *out_clen = 1;
        return 1;
    }
    if ((b0 & 0xE0U) == 0xC0U) {
        if (b0 < 0xC2U || i + 1 >= len) return 0;
        uint8_t b1 = s[i + 1];
        if ((b1 & 0xC0U) != 0x80U) return 0;
        *out_cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(b1 & 0x3FU);
        *out_clen = 2;
        return 1;
    }
    if ((b0 & 0xF0U) == 0xE0U) {
        if (i + 2 >= len) return 0;
        uint8_t b1 = s[i + 1], b2 = s[i + 2];
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return 0;
        if ((b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U)) return 0;
        *out_cp = ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)(b1 & 0x3FU) << 6) | (uint32_t)(b2 & 0x3FU);
        *out_clen = 3;
        return 1;
    }
    if ((b0 & 0xF8U) == 0xF0U) {
        if (b0 > 0xF4U || i + 3 >= len) return 0;
        uint8_t b1 = s[i + 1], b2 = s[i + 2], b3 = s[i + 3];
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) return 0;
        if ((b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 >= 0x90U)) return 0;
        *out_cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(b1 & 0x3FU) << 12) |
                  ((uint32_t)(b2 & 0x3FU) << 6) | (uint32_t)(b3 & 0x3FU);
        *out_clen = 4;
        return 1;
    }
    return 0;
}

static inline void utf8_decode_unsafe(const uint8_t *s, size_t i, uint32_t *out_cp, size_t *out_clen) {
    uint8_t b0 = s[i];
    if (b0 < 0x80U) {
        *out_cp = b0;
        *out_clen = 1;
    } else if ((b0 & 0xE0U) == 0xC0U) {
        *out_cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(s[i + 1] & 0x3FU);
        *out_clen = 2;
    } else if ((b0 & 0xF0U) == 0xE0U) {
        *out_cp = ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)(s[i + 1] & 0x3FU) << 6) |
                  (uint32_t)(s[i + 2] & 0x3FU);
        *out_clen = 3;
    } else {
        *out_cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(s[i + 1] & 0x3FU) << 12) |
                  ((uint32_t)(s[i + 2] & 0x3FU) << 6) | (uint32_t)(s[i + 3] & 0x3FU);
        *out_clen = 4;
    }
}

typedef enum {
    HBPE_NORM_NONE = 0,
    HBPE_NORM_NFC = 1,
    HBPE_NORM_REPLACE_SPACE = 2
} hbpe_norm_t;

typedef enum {
    HBPE_PRETOK_MISTRAL = 0,
    HBPE_PRETOK_O200K = 1,
    HBPE_PRETOK_CL100K = 2,
    HBPE_PRETOK_GEMMA_SPACE = 3
} hbpe_pretok_t;

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    int32_t id;
} hbpe_vocab_slot_t;

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t merged_id;
} hbpe_merge_slot_t;

typedef struct {
    uint64_t key;   /* raw piece bytes (2..8 B), zero-padded in upper bytes (LE order) */
    int32_t id;     /* vocab token id (>= 0) */
    uint8_t len;    /* 0 = empty slot, 2..8 = raw byte length */
    uint8_t pad[3];
} hbpe_direct8_slot_t;

typedef struct {
    uint64_t lo;    /* raw piece bytes 0..7 (LE order) */
    uint64_t hi;    /* raw piece bytes 8..len-1, zero-padded in upper bytes (LE order) */
    int32_t id;     /* vocab token id (>= 0) */
    uint8_t len;    /* 0 = empty slot, 9..16 = raw byte length */
    uint8_t pad[3];
} hbpe_direct16_slot_t;

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t id;
    int32_t next;
    uint8_t flags;
} hbpe_added_entry_t;

typedef struct {
    int32_t id;
    uint32_t off;
    uint32_t len;
    uint8_t flags; /* bit0=special, bit1=lstrip, bit2=rstrip, bit3=single_word, bit4=normalized */
} hbpe_added_meta_t;

#define HBPE_FF_FALLBACK 1U
#define HBPE_FF_ADDED    2U

#define HBPE_GEMMA_BC_NORMAL    0U
#define HBPE_GEMMA_BC_SPACE     1U
#define HBPE_GEMMA_BC_ISOLATED  2U
#define HBPE_GEMMA_BC_SELF_ONLY 3U

typedef struct {
    hbpe_norm_t norm;
    hbpe_pretok_t pretok;
    uint8_t ignore_merges;
    uint8_t byte_fallback;
    uint8_t fuse_unk;

    char *vocab_arena;
    size_t vocab_arena_size;
    hbpe_vocab_slot_t *vocab_ht;
    size_t vocab_ht_mask;
    size_t base_vocab_size;
    size_t total_vocab_size;

    hbpe_merge_slot_t *merges_ht;
    size_t merges_ht_mask;

    int32_t *ascii2_id;
    hbpe_direct8_slot_t *direct8;
    size_t direct8_mask;
    uint8_t direct8_shift;
    hbpe_direct16_slot_t *direct16;
    size_t direct16_mask;
    uint8_t direct16_shift;
    uint8_t has_direct_vocab;
    size_t max_raw_vocab_len;

    uint8_t byte_level_utf8[256][2];
    uint8_t byte_level_len[256];
    int32_t byte_level_id[256];
    int32_t gemma_ascii_id[128];
    uint8_t gemma_byte_class[256];
    uint64_t gemma_merge_adj[128][2];
    int32_t byte_fallback_id[256];
    uint8_t has_byte_fallback_ids;

    uint8_t fast_flag[256];
    uint8_t single_byte_trigger[256];
    uint8_t has_complex_added;
    uint64_t pair_bloom[1024];
    int32_t pair_bucket_head[4096];
    char *added_arena;
    size_t added_arena_size;
    hbpe_added_entry_t *added_entries;
    size_t added_count;

    uint8_t has_added_meta;
    char *added_meta_arena;
    size_t added_meta_arena_size;
    hbpe_added_meta_t *added_meta;
    size_t added_meta_count;
} hbpe_tokenizer_t;

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} hbpe_str_buf_t;

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t id;
} hbpe_raw_vocab_t;

typedef struct {
    uint32_t l_off;
    uint32_t l_len;
    uint32_t r_off;
    uint32_t r_len;
} hbpe_raw_merge_t;

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t id;
    uint8_t normalized;
    uint8_t flags;
} hbpe_raw_added_t;

typedef struct {
    hbpe_norm_t norm;
    hbpe_pretok_t pretok;
    uint8_t has_norm;
    uint8_t has_pretok;
    uint8_t has_model;
    uint8_t ignore_merges;
    uint8_t byte_fallback;
    uint8_t fuse_unk;
    uint8_t added_meta_incomplete;

    hbpe_str_buf_t vocab_buf;
    hbpe_raw_vocab_t *vocab;
    size_t vocab_len;
    size_t vocab_cap;

    hbpe_str_buf_t merge_buf;
    hbpe_raw_merge_t *merges;
    size_t merges_len;
    size_t merges_cap;

    hbpe_str_buf_t added_buf;
    hbpe_raw_added_t *added;
    size_t added_len;
    size_t added_cap;

    hbpe_str_buf_t tmp;
} hbpe_parse_state_t;

typedef struct {
    uint8_t *fb_data;
    int64_t *fb_offsets;
    int64_t fb_data_bytes;
    int64_t num_rows;
    int64_t num_fallback;
    void *internal_ctx;
} hbpe_pq_pending_t;

#define HBPE_STACK_LIMIT 128
#define HBPE_CACHE_BITS 15
#define HBPE_CACHE_SLOTS (1U << HBPE_CACHE_BITS)
#define HBPE_CACHE_ARENA_BYTES (2 * 1024 * 1024)
#define HBPE_DIRECT_CACHE_BITS 14
#define HBPE_DIRECT_CACHE_SLOTS (1U << HBPE_DIRECT_CACHE_BITS)
#define HBPE_DIRECT_CACHE_ARENA_BYTES (2 * 1024 * 1024)
#define HBPE_ASCII2_SLOTS (128U * 128U)

/* Index the 32K-slot short-piece cache from the high product bits after folding upper key/length bits down,
 * so bytes 7-8 and the length salt participate in every index bit instead of colliding on shared 6-byte prefixes. */
static inline uint32_t hbpe_short_cache_slot(uint64_t key, size_t len) {
    uint64_t h = key ^ ((uint64_t)len << 56);
    h ^= h >> 33;
    h *= 0x9e3779b97f4a7c15ULL;
    return (uint32_t)(h >> (64 - HBPE_CACHE_BITS));
}

static inline uint64_t hbpe_load_le8(const uint8_t *p) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t w;
    memcpy(&w, p, 8);
    return w;
#else
    return ((uint64_t)p[0]) | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
#endif
}

/* Load n bytes (0 <= n <= 8) into a little-endian zero-padded uint64_t without reading past p + avail. */
static inline uint64_t hbpe_load_le_up_to_8(const uint8_t *p, size_t n, size_t avail) {
    if (n == 0) return 0ULL;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (avail >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        return w & (~0ULL >> ((8U - (unsigned)n) * 8U));
    }
#else
    (void)avail;
#endif
    uint64_t w = 0;
    for (size_t i = 0; i < n; i++) {
        w |= ((uint64_t)p[i]) << (i * 8U);
    }
    return w;
}

static inline uint64_t hbpe_hash_direct8(uint64_t key, uint8_t len) {
    uint64_t h = key ^ ((uint64_t)len << 56);
    h ^= h >> 33;
    h *= 0x9e3779b97f4a7c15ULL;
    return h;
}

static inline uint64_t hbpe_hash_direct16(uint64_t lo, uint64_t hi, uint8_t len) {
    uint64_t h = lo ^ (hi * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)len << 56);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    return h;
}

static inline int32_t hbpe_direct8_lookup(const hbpe_tokenizer_t *tok, uint64_t key, uint8_t len) {
    size_t mask = tok->direct8_mask;
    size_t idx = (size_t)(hbpe_hash_direct8(key, len) >> tok->direct8_shift);
    for (;;) {
        const hbpe_direct8_slot_t *s = &tok->direct8[idx];
        uint8_t slen = s->len;
        if (slen == len && s->key == key) return s->id;
        if (slen == 0) return -1;
        idx = (idx + 1) & mask;
    }
}

static inline int32_t hbpe_direct16_lookup(const hbpe_tokenizer_t *tok, uint64_t lo, uint64_t hi, uint8_t len) {
    size_t mask = tok->direct16_mask;
    size_t idx = (size_t)(hbpe_hash_direct16(lo, hi, len) >> tok->direct16_shift);
    for (;;) {
        const hbpe_direct16_slot_t *s = &tok->direct16[idx];
        uint8_t slen = s->len;
        if (slen == len && s->lo == lo && s->hi == hi) return s->id;
        if (slen == 0) return -1;
        idx = (idx + 1) & mask;
    }
}

static inline int32_t hbpe_direct_vocab_lookup(
    const hbpe_tokenizer_t *tok, const uint8_t *piece, size_t plen, size_t avail
) {
    if (plen == 2 && ((piece[0] | piece[1]) < 0x80U)) {
        return tok->ascii2_id[((size_t)piece[0] << 7) | piece[1]];
    }
    if (plen >= 2 && plen <= 8) {
        return hbpe_direct8_lookup(tok, hbpe_load_le_up_to_8(piece, plen, avail), (uint8_t)plen);
    }
    if (plen >= 9 && plen <= 16) {
        return hbpe_direct16_lookup(
            tok, hbpe_load_le8(piece), hbpe_load_le_up_to_8(piece + 8, plen - 8U, avail - 8U), (uint8_t)plen
        );
    }
    return -1;
}

typedef struct {
    uint64_t key_or_hash; /* raw zero-padded bytes when key_len <= 8, else hbpe_hash_bytes */
    uint32_t gen;
    uint32_t key_off;     /* second token id when key_len <= 8 && out_count == 2, else arena key offset */
    uint16_t key_len;
    uint16_t out_count;
    uint32_t out_off;     /* (uint32_t)single_id when out_count == 1 or (key_len <= 8 && out_count == 2), else arena offset */
} hbpe_cache_slot_t;

typedef struct {
    uint64_t key;
    int32_t left;
    int32_t right;
} hbpe_heap_node_t;

typedef struct {
    hbpe_cache_slot_t *slots;
    uint8_t *arena;
    uint32_t slot_mask;
    uint32_t arena_cap;
    uint32_t arena_used;
    uint32_t gen;

    size_t sym_cap;
    int32_t *sym;
    int32_t *prev;
    int32_t *next;
    uint8_t *alive;

    size_t heap_cap;
    size_t heap_len;
    hbpe_heap_node_t *heap;
} hbpe_worker_scratch_t;

typedef struct {
    int32_t *buf;
    size_t len;
    size_t cap;
} id_vec_t;

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} fb_byte_vec_t;

typedef struct {
    int32_t *flat_ids;
    int64_t *flat_offsets64;
    int32_t *flat_offsets32;
    int64_t *fallback_indices;
    uint8_t *row_status;
    int64_t *row_out_lens;
    uint8_t *fb_data;
    int64_t *fb_offsets;
    int64_t fb_data_bytes;
    int64_t num_rows;
    int64_t num_out_rows;
    int64_t total_tokens;
    int64_t num_fallback;
    int64_t num_rejected;
    int32_t large_offsets;
    int32_t err;
} hbpe_tok_result_t;

typedef struct {
    int32_t *flat_ids;
    int64_t *flat_offsets64;
    int32_t *flat_offsets32;
    int64_t num_out_rows;
    int64_t total_tokens;
    int32_t large_offsets;
    int32_t err;
} hbpe_stitch_result_t;

typedef struct {
    int32_t orig_idx;
    int32_t len;
} bfd_piece_t;

typedef struct {
    int64_t num_bins;
    int64_t total_tokens;
    int64_t total_pieces;
    int32_t *bin_piece_counts;
    bfd_piece_t *pieces;
} bfd_chunk_t;

typedef struct {
    void *flat_ids;
    void *flat_ids_offsets;
    int64_t *flat_seq_lengths;
    void *flat_seq_offsets;
    int64_t num_bins;
    int64_t total_tokens;
    int64_t total_pieces;
    int32_t ids_large_offsets;
    int32_t seq_large_offsets;
    int32_t err;
} hbpe_pack_result_t;

static inline int row_is_valid(const uint8_t *validity, int64_t abs_idx) {
    if (!validity) return 1;
    return (validity[abs_idx >> 3] >> (abs_idx & 7)) & 1;
}

static inline void get_str_span(const void *offsets, int32_t is_large, int64_t abs_idx, int64_t *s, int64_t *e) {
    if (is_large) {
        const int64_t *o = (const int64_t *)offsets;
        *s = o[abs_idx];
        *e = o[abs_idx + 1];
    } else {
        const int32_t *o = (const int32_t *)offsets;
        *s = (int64_t)o[abs_idx];
        *e = (int64_t)o[abs_idx + 1];
    }
}

static inline int hbpe_id_vec_reserve(id_vec_t *v, size_t extra) {
    if (extra > SIZE_MAX - v->len) return 0;
    size_t need = v->len + extra;
    if (need <= v->cap) return 1;
    size_t nc = v->cap ? v->cap : 4096;
    while (nc < need) {
        if (nc > SIZE_MAX / 2) return 0;
        nc *= 2;
    }
    int32_t *nb = (int32_t *)hbpe_realloc(v->buf, nc * sizeof(int32_t));
    if (!nb) return 0;
    v->buf = nb;
    v->cap = nc;
    return 1;
}

static inline int hbpe_fb_byte_vec_append(fb_byte_vec_t *v, const uint8_t *src, size_t n, size_t *out_off) {
    *out_off = v->len;
    if (n == 0) return 1;
    if (n > SIZE_MAX - v->len) return 0;
    size_t need = v->len + n;
    if (need > v->cap) {
        size_t nc = v->cap ? v->cap : 65536;
        while (nc < need) {
            if (nc > SIZE_MAX / 2) return 0;
            nc *= 2;
        }
        uint8_t *nb = (uint8_t *)hbpe_realloc(v->buf, nc);
        if (!nb) return 0;
        v->buf = nb;
        v->cap = nc;
    }
    memcpy(v->buf + v->len, src, n);
    v->len += n;
    return 1;
}

static inline size_t hbpe_worker_vec_initial_cap(int64_t num_rows, int32_t num_threads) {
    if (num_rows < 1024) return 4096;
    int64_t per_thread = (num_rows / (num_threads > 0 ? num_threads : 1)) + 1;
    int64_t est = per_thread * 512;
    if (est < 65536) return 65536;
    if (est > 4194304) return 4194304;
    return (size_t)est;
}

/* hbpe_pretok.c */
int hbpe_init_unicode_lut(const uint8_t *s1, size_t s1_len, const uint8_t *s2, size_t s2_len);
int32_t hbpe_vocab_lookup(const hbpe_tokenizer_t *tok, const char *s, size_t len);
int hbpe_match_added_token_best(
    const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len, size_t pos,
    size_t *out_len, int32_t *out_id, uint8_t *out_flags
);
int hbpe_scan_row_classify(const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len);
size_t hbpe_next_piece_mistral_or_o200k(const uint8_t *s, size_t i, size_t len, int is_o200k);
size_t hbpe_next_piece_mistral_or_o200k_utf8(const uint8_t *s, size_t i, size_t len, int is_o200k);
size_t hbpe_next_piece_cl100k_utf8(const uint8_t *s, size_t i, size_t len);
size_t hbpe_next_piece_cl100k(const uint8_t *s, size_t i, size_t len);

/* hbpe_bpe_core.c */
int hbpe_scratch_init(hbpe_worker_scratch_t *sc);
void hbpe_scratch_free(hbpe_worker_scratch_t *sc);
int hbpe_encode_ascii_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
);
int hbpe_encode_utf8_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
);
int hbpe_encode_added_split_row(
    const hbpe_tokenizer_t *tok, hbpe_worker_scratch_t *sc, const uint8_t *s, size_t len, int is_utf8,
    int64_t cap, int32_t eos_id, int32_t bfd_truncate, id_vec_t *out, size_t *out_start, size_t *out_count
);

/* hbpe_bpe_batch.c */
void hbpe_free(void *ptr);
int8_t *hbpe_alloc_ones_i8(int64_t n);
int8_t *hbpe_alloc_ones_i8_mt(int64_t n, int32_t num_threads);
hbpe_tok_result_t *hbpe_tokenize_batch(
    const hbpe_tokenizer_t *tok, const uint8_t *validity, const void *offsets, const uint8_t *data,
    int64_t arr_offset, int64_t num_rows, int32_t is_large_str, int64_t max_length, int32_t eos_id,
    int32_t bfd_truncate, int32_t num_threads, int32_t drop_rejected_when_no_fallback
);
void hbpe_free_tok_result(hbpe_tok_result_t *res, int free_data_buffers);
hbpe_stitch_result_t *hbpe_stitch_batch(
    const hbpe_tok_result_t *fast_res, const int64_t *fb_offsets, const int32_t *fb_ids,
    const uint8_t *fb_rejected, int64_t num_fb, int32_t drop_rejected, int32_t num_threads
);
void hbpe_free_stitch_result(hbpe_stitch_result_t *res, int free_data_buffers);

/* hbpe_json_parse.c */
int hbpe_str_buf_reserve(hbpe_str_buf_t *b, size_t extra);
int hbpe_parse_tokenizer_json(
    const uint8_t *file_buf, size_t file_size, hbpe_parse_state_t *st, char *err_buf, size_t err_cap
);
void hbpe_free_parse_state(hbpe_parse_state_t *st);

/* hbpe_json_build.c */
hbpe_tokenizer_t *hbpe_load_tokenizer(const char *path, int32_t num_threads, char *err_buf, size_t err_cap);
void hbpe_free_tokenizer(hbpe_tokenizer_t *tok);
int64_t hbpe_vocab_size(const hbpe_tokenizer_t *tok);
int64_t hbpe_total_vocab_size(const hbpe_tokenizer_t *tok);
int32_t hbpe_token_to_id(const hbpe_tokenizer_t *tok, const char *s, size_t len);
int32_t hbpe_has_added_meta(const hbpe_tokenizer_t *tok);
size_t hbpe_added_meta_count(const hbpe_tokenizer_t *tok);
int hbpe_added_meta_get(
    const hbpe_tokenizer_t *tok, size_t idx, int32_t *out_id,
    const char **out_str, uint32_t *out_len, uint8_t *out_flags
);

/* hbpe_snappy.c */
int hbpe_snappy_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t expected_out_len);

/* hbpe_parquet.c */
hbpe_tok_result_t *hbpe_tokenize_parquet(
    const hbpe_tokenizer_t *tok, const char *parquet_path, const int64_t *chunk_offsets,
    const int64_t *chunk_sizes, const uint8_t *comp_types, int64_t num_rgs, int64_t expected_rows,
    int32_t max_def_level, int64_t max_length, int32_t eos_id, int32_t bfd_truncate,
    int32_t num_threads, int32_t drop_rejected_when_no_fallback
);
int32_t hbpe_tokenize_parquet_bfd(
    const hbpe_tokenizer_t *tok, const char *parquet_path, const int64_t *chunk_offsets,
    const int64_t *chunk_sizes, const uint8_t *comp_types, int64_t num_rgs, int64_t expected_rows,
    int32_t max_def_level, int64_t seq_length, int32_t eos_id, int64_t batch_size, int32_t num_threads,
    hbpe_pack_result_t **out_pack_res, hbpe_pq_pending_t **out_pending,
    int64_t *out_original_len, int64_t *out_filtered_len
);
hbpe_pack_result_t *hbpe_finish_parquet_bfd_with_fb(
    const hbpe_pq_pending_t *pending, const int64_t *fb_offsets, const int32_t *fb_ids,
    const uint8_t *fb_rejected, int64_t num_fb, int64_t seq_length, int64_t batch_size,
    int32_t num_threads, int64_t *out_filtered_len
);
void hbpe_free_pq_pending(hbpe_pq_pending_t *pending);

/* hbpe_bfd.c */
int hbpe_bfd_pack_chunk(
    int64_t seq_length, int64_t row_start, int64_t row_count, const int32_t *lens, bfd_chunk_t *out_chunk
);
hbpe_pack_result_t *hbpe_pack_bfd(
    const void *in_offsets, const uint8_t *in_values, int64_t arr_offset, int64_t num_rows,
    int64_t seq_length, int64_t batch_size, int32_t in_large_offsets, int32_t elem_bytes, int32_t num_threads
);
void hbpe_free_pack_result(hbpe_pack_result_t *res, int free_data_buffers);

#endif /* HBPE_COMMON_H */
