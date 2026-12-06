#include "hbpe_common.h"

static const char *const MISTRAL_REGEX =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char *const O200K_REGEX =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char *const CL100K_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const uint8_t JSON_STR_STOP[256] = {
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    0,0,1,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,1,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
};

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    char *err;
    size_t err_cap;
} json_cur_t;

static void json_set_err(json_cur_t *c, const char *msg) {
    if (c->err && c->err_cap > 0 && c->err[0] == '\0') {
        snprintf(c->err, c->err_cap, "%s", msg);
    }
}

static inline void json_skip_ws(json_cur_t *c) {
    while (c->p < c->end) {
        uint8_t ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            c->p++;
        } else {
            break;
        }
    }
}

static int json_expect_char(json_cur_t *c, uint8_t ch) {
    json_skip_ws(c);
    if (c->p >= c->end || *c->p != ch) return 0;
    c->p++;
    return 1;
}

static int hex_val(uint8_t ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static int json_parse_hex4(json_cur_t *c, uint32_t *out) {
    if ((size_t)(c->end - c->p) < 4) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int d = hex_val(c->p[i]);
        if (d < 0) return 0;
        v = (v << 4) | (uint32_t)d;
    }
    c->p += 4;
    *out = v;
    return 1;
}

int hbpe_str_buf_reserve(hbpe_str_buf_t *b, size_t extra) {
    if (extra > SIZE_MAX - b->len) return 0;
    size_t need = b->len + extra;
    if (need <= b->cap) return 1;
    size_t new_cap = b->cap ? b->cap : 4096;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2) return 0;
        new_cap <<= 1;
    }
    char *nb = (char *)hbpe_realloc(b->buf, new_cap);
    if (!nb) return 0;
    b->buf = nb;
    b->cap = new_cap;
    return 1;
}

static int str_buf_append_utf8(hbpe_str_buf_t *b, uint32_t cp) {
    uint8_t tmp[4];
    size_t n = 0;
    if (cp < 0x80) {
        tmp[0] = (uint8_t)cp;
        n = 1;
    } else if (cp < 0x800) {
        tmp[0] = (uint8_t)(0xC0 | (cp >> 6));
        tmp[1] = (uint8_t)(0x80 | (cp & 0x3F));
        n = 2;
    } else if (cp < 0x10000) {
        tmp[0] = (uint8_t)(0xE0 | (cp >> 12));
        tmp[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        tmp[2] = (uint8_t)(0x80 | (cp & 0x3F));
        n = 3;
    } else if (cp <= 0x10FFFF) {
        tmp[0] = (uint8_t)(0xF0 | (cp >> 18));
        tmp[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
        tmp[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        tmp[3] = (uint8_t)(0x80 | (cp & 0x3F));
        n = 4;
    } else {
        return 0;
    }
    if (!hbpe_str_buf_reserve(b, n)) return 0;
    memcpy(b->buf + b->len, tmp, n);
    b->len += n;
    return 1;
}

static int json_parse_string_into(json_cur_t *c, hbpe_str_buf_t *dst, uint32_t *out_off, uint32_t *out_len) {
    json_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') {
        json_set_err(c, "expected string");
        return 0;
    }
    c->p++;
    size_t start_off = dst->len;
    const uint8_t *scan = c->p;
    while (scan < c->end && !JSON_STR_STOP[*scan]) scan++;
    if (scan < c->end && *scan == '"') {
        size_t slen = (size_t)(scan - c->p);
        if (slen > UINT32_MAX || start_off > UINT32_MAX) return 0;
        if (!hbpe_str_buf_reserve(dst, slen)) return 0;
        hbpe_memcpy(dst->buf + dst->len, c->p, slen);
        dst->len += slen;
        c->p = scan + 1;
        *out_off = (uint32_t)start_off;
        *out_len = (uint32_t)slen;
        return 1;
    }
    size_t prefix = (size_t)(scan - c->p);
    if (prefix > 0) {
        if (!hbpe_str_buf_reserve(dst, prefix)) return 0;
        memcpy(dst->buf + dst->len, c->p, prefix);
        dst->len += prefix;
        c->p = scan;
    }
    while (c->p < c->end) {
        uint8_t ch = *c->p++;
        if (ch == '"') {
            size_t total = dst->len - start_off;
            if (total > UINT32_MAX || start_off > UINT32_MAX) return 0;
            *out_off = (uint32_t)start_off;
            *out_len = (uint32_t)total;
            return 1;
        }
        if (ch < 0x20) {
            json_set_err(c, "unescaped control character in JSON string");
            return 0;
        }
        if (ch != '\\') {
            if (!hbpe_str_buf_reserve(dst, 1)) return 0;
            dst->buf[dst->len++] = (char)ch;
            continue;
        }
        if (c->p >= c->end) {
            json_set_err(c, "unterminated JSON escape");
            return 0;
        }
        uint8_t esc = *c->p++;
        uint8_t rep = 0;
        switch (esc) {
            case '"': rep = '"'; break;
            case '\\': rep = '\\'; break;
            case '/': rep = '/'; break;
            case 'b': rep = '\b'; break;
            case 'f': rep = '\f'; break;
            case 'n': rep = '\n'; break;
            case 'r': rep = '\r'; break;
            case 't': rep = '\t'; break;
            case 'u': {
                uint32_t u1 = 0;
                if (!json_parse_hex4(c, &u1)) {
                    json_set_err(c, "invalid \\uXXXX escape");
                    return 0;
                }
                if (u1 >= 0xD800 && u1 <= 0xDBFF) {
                    if ((size_t)(c->end - c->p) < 2 || c->p[0] != '\\' || c->p[1] != 'u') {
                        json_set_err(c, "lone high surrogate in JSON");
                        return 0;
                    }
                    c->p += 2;
                    uint32_t u2 = 0;
                    if (!json_parse_hex4(c, &u2) || u2 < 0xDC00 || u2 > 0xDFFF) {
                        json_set_err(c, "invalid low surrogate in JSON");
                        return 0;
                    }
                    uint32_t cp = 0x10000U + (((u1 - 0xD800U) << 10) | (u2 - 0xDC00U));
                    if (!str_buf_append_utf8(dst, cp)) return 0;
                } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
                    json_set_err(c, "lone low surrogate in JSON");
                    return 0;
                } else {
                    if (!str_buf_append_utf8(dst, u1)) return 0;
                }
                continue;
            }
            default:
                json_set_err(c, "unknown JSON escape");
                return 0;
        }
        if (!hbpe_str_buf_reserve(dst, 1)) return 0;
        dst->buf[dst->len++] = (char)rep;
    }
    json_set_err(c, "unterminated JSON string");
    return 0;
}

static int json_skip_string(json_cur_t *c) {
    json_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    while (c->p < c->end) {
        uint8_t ch = *c->p++;
        if (ch == '"') return 1;
        if (ch < 0x20) return 0;
        if (ch == '\\') {
            if (c->p >= c->end) return 0;
            uint8_t esc = *c->p++;
            if (esc == 'u') {
                if ((size_t)(c->end - c->p) < 4) return 0;
                c->p += 4;
            }
        }
    }
    return 0;
}

static int json_skip_value(json_cur_t *c, int depth) {
    if (depth > 256) {
        json_set_err(c, "JSON nesting depth exceeded");
        return 0;
    }
    json_skip_ws(c);
    if (c->p >= c->end) return 0;
    uint8_t ch = *c->p;
    if (ch == '"') return json_skip_string(c);
    if (ch == '{') {
        c->p++;
        json_skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return 1; }
        for (;;) {
            if (!json_skip_string(c)) return 0;
            if (!json_expect_char(c, ':')) return 0;
            if (!json_skip_value(c, depth + 1)) return 0;
            json_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; return 1; }
            return 0;
        }
    }
    if (ch == '[') {
        c->p++;
        json_skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
        for (;;) {
            if (!json_skip_value(c, depth + 1)) return 0;
            json_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == ']') { c->p++; return 1; }
            return 0;
        }
    }
    if (ch == 't' && (size_t)(c->end - c->p) >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; return 1; }
    if (ch == 'f' && (size_t)(c->end - c->p) >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return 1; }
    if (ch == 'n' && (size_t)(c->end - c->p) >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return 1; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (*c->p == '-') c->p++;
        if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
        while (c->p < c->end && *c->p >= '0' && *c->p <= '9') c->p++;
        if (c->p < c->end && *c->p == '.') {
            c->p++;
            if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
            while (c->p < c->end && *c->p >= '0' && *c->p <= '9') c->p++;
        }
        if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
            c->p++;
            if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
            if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
            while (c->p < c->end && *c->p >= '0' && *c->p <= '9') c->p++;
        }
        return 1;
    }
    return 0;
}

static int json_parse_bool(json_cur_t *c, uint8_t *out) {
    json_skip_ws(c);
    if ((size_t)(c->end - c->p) >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; *out = 1; return 1; }
    if ((size_t)(c->end - c->p) >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = 0; return 1; }
    return 0;
}

static int json_parse_null(json_cur_t *c) {
    json_skip_ws(c);
    if ((size_t)(c->end - c->p) >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return 1; }
    return 0;
}

static int json_parse_int64(json_cur_t *c, int64_t *out) {
    json_skip_ws(c);
    if (c->p >= c->end) return 0;
    int neg = 0;
    if (*c->p == '-') { neg = 1; c->p++; }
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
    uint64_t val = 0;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return 0;
        val = val * 10ULL + d;
        c->p++;
    }
    if (neg) {
        if (val > (uint64_t)INT64_MAX + 1ULL) return 0;
        *out = (val == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)val;
    } else {
        if (val > (uint64_t)INT64_MAX) return 0;
        *out = (int64_t)val;
    }
    return 1;
}

static int str_eq(const hbpe_str_buf_t *b, uint32_t off, uint32_t len, const char *lit) {
    size_t llen = strlen(lit);
    return len == llen && (len == 0 || memcmp(b->buf + off, lit, len) == 0);
}

static int parse_normalizer(json_cur_t *c, hbpe_parse_state_t *st) {
    if (json_parse_null(c)) {
        st->norm = HBPE_NORM_NONE;
        st->has_norm = 1;
        return 1;
    }
    if (!json_expect_char(c, '{')) return 0;
    uint8_t is_nfc = 0, is_replace = 0, has_space_pat = 0, has_2581_content = 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { json_set_err(c, "empty normalizer object"); return 0; }
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!json_expect_char(c, ':')) return 0;
        if (str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (str_eq(&st->tmp, voff, vlen, "NFC")) is_nfc = 1;
            else if (str_eq(&st->tmp, voff, vlen, "Replace")) is_replace = 1;
            else { json_set_err(c, "unsupported normalizer type"); return 0; }
        } else if (str_eq(&st->tmp, koff, klen, "pattern")) {
            if (!json_expect_char(c, '{')) return 0;
            uint32_t pkoff, pklen, pvoff, pvlen;
            if (!json_parse_string_into(c, &st->tmp, &pkoff, &pklen)) return 0;
            if (!json_expect_char(c, ':')) return 0;
            if (!json_parse_string_into(c, &st->tmp, &pvoff, &pvlen)) return 0;
            if (str_eq(&st->tmp, pkoff, pklen, "String") && str_eq(&st->tmp, pvoff, pvlen, " ")) {
                has_space_pat = 1;
            } else {
                json_set_err(c, "unsupported Replace normalizer pattern");
                return 0;
            }
            if (!json_expect_char(c, '}')) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "content")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (str_eq(&st->tmp, voff, vlen, "\xe2\x96\x81")) has_2581_content = 1;
            else { json_set_err(c, "unsupported Replace normalizer content"); return 0; }
        } else {
            if (!json_skip_value(c, 0)) return 0;
        }
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (is_nfc && !is_replace) { st->norm = HBPE_NORM_NFC; st->has_norm = 1; return 1; }
    if (is_replace && !is_nfc && has_space_pat && has_2581_content) {
        st->norm = HBPE_NORM_REPLACE_SPACE; st->has_norm = 1; return 1;
    }
    json_set_err(c, "unsupported normalizer configuration");
    return 0;
}

static int parse_split_pretok(
    json_cur_t *c, hbpe_parse_state_t *st, int *out_is_regex, hbpe_pretok_t *out_regex_kind, int *out_is_gemma_space
) {
    uint8_t is_split = 0, has_regex = 0, has_space_str = 0, is_isolated = 0, is_merged_prev = 0, invert = 0;
    hbpe_pretok_t regex_kind = HBPE_PRETOK_MISTRAL;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!json_expect_char(c, ':')) return 0;
        if (str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (!str_eq(&st->tmp, voff, vlen, "Split")) { json_set_err(c, "expected Split pre_tokenizer"); return 0; }
            is_split = 1;
        } else if (str_eq(&st->tmp, koff, klen, "pattern")) {
            if (!json_expect_char(c, '{')) return 0;
            uint32_t pkoff, pklen, pvoff, pvlen;
            if (!json_parse_string_into(c, &st->tmp, &pkoff, &pklen)) return 0;
            if (!json_expect_char(c, ':')) return 0;
            if (!json_parse_string_into(c, &st->tmp, &pvoff, &pvlen)) return 0;
            if (str_eq(&st->tmp, pkoff, pklen, "Regex")) {
                has_regex = 1;
                if (str_eq(&st->tmp, pvoff, pvlen, MISTRAL_REGEX)) regex_kind = HBPE_PRETOK_MISTRAL;
                else if (str_eq(&st->tmp, pvoff, pvlen, O200K_REGEX)) regex_kind = HBPE_PRETOK_O200K;
                else if (str_eq(&st->tmp, pvoff, pvlen, CL100K_REGEX)) regex_kind = HBPE_PRETOK_CL100K;
                else { json_set_err(c, "unsupported Split regex pattern"); return 0; }
            } else if (str_eq(&st->tmp, pkoff, pklen, "String") && str_eq(&st->tmp, pvoff, pvlen, " ")) {
                has_space_str = 1;
            } else {
                json_set_err(c, "unsupported Split pattern");
                return 0;
            }
            if (!json_expect_char(c, '}')) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "behavior")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (str_eq(&st->tmp, voff, vlen, "Isolated")) is_isolated = 1;
            else if (str_eq(&st->tmp, voff, vlen, "MergedWithPrevious")) is_merged_prev = 1;
            else { json_set_err(c, "unsupported Split behavior"); return 0; }
        } else if (str_eq(&st->tmp, koff, klen, "invert")) {
            if (!json_parse_bool(c, &invert)) return 0;
        } else {
            if (!json_skip_value(c, 0)) return 0;
        }
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (!is_split || invert) { json_set_err(c, "unsupported Split options"); return 0; }
    *out_is_regex = (has_regex && is_isolated) ? 1 : 0;
    *out_regex_kind = regex_kind;
    *out_is_gemma_space = (has_space_str && is_merged_prev) ? 1 : 0;
    return (*out_is_regex || *out_is_gemma_space) ? 1 : 0;
}

static int parse_bytelevel_pretok(json_cur_t *c, hbpe_parse_state_t *st) {
    if (!json_expect_char(c, '{')) return 0;
    uint8_t is_bl = 0, add_prefix_space = 0, use_regex = 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!json_expect_char(c, ':')) return 0;
        if (str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (!str_eq(&st->tmp, voff, vlen, "ByteLevel")) {
                json_set_err(c, "expected ByteLevel pre_tokenizer");
                return 0;
            }
            is_bl = 1;
        } else if (str_eq(&st->tmp, koff, klen, "add_prefix_space")) {
            if (!json_parse_bool(c, &add_prefix_space)) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "use_regex")) {
            if (!json_parse_bool(c, &use_regex)) return 0;
        } else {
            if (!json_skip_value(c, 0)) return 0;
        }
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (!is_bl || add_prefix_space || use_regex) {
        json_set_err(c, "unsupported ByteLevel pre_tokenizer flags");
        return 0;
    }
    return 1;
}

static int parse_pre_tokenizer(json_cur_t *c, hbpe_parse_state_t *st) {
    if (!json_expect_char(c, '{')) return 0;
    const uint8_t *obj_start = c->p;
    uint8_t is_seq = 0, is_split = 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!json_expect_char(c, ':')) return 0;
        if (str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (str_eq(&st->tmp, voff, vlen, "Sequence")) is_seq = 1;
            else if (str_eq(&st->tmp, voff, vlen, "Split")) is_split = 1;
            else { json_set_err(c, "unsupported pre_tokenizer type"); return 0; }
        } else if (is_seq && str_eq(&st->tmp, koff, klen, "pretokenizers")) {
            if (!json_expect_char(c, '[')) return 0;
            if (!json_expect_char(c, '{')) return 0;
            int is_rx = 0, is_gs = 0;
            hbpe_pretok_t rk = HBPE_PRETOK_MISTRAL;
            if (!parse_split_pretok(c, st, &is_rx, &rk, &is_gs) || !is_rx) {
                json_set_err(c, "unsupported Sequence[0] pre_tokenizer");
                return 0;
            }
            if (!json_expect_char(c, ',')) return 0;
            if (!parse_bytelevel_pretok(c, st)) return 0;
            if (!json_expect_char(c, ']')) return 0;
            st->pretok = rk;
            st->has_pretok = 1;
        } else {
            if (!json_skip_value(c, 0)) return 0;
        }
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (is_split) {
        c->p = obj_start;
        int is_rx = 0, is_gs = 0;
        hbpe_pretok_t rk = HBPE_PRETOK_MISTRAL;
        if (!parse_split_pretok(c, st, &is_rx, &rk, &is_gs) || !is_gs) {
            json_set_err(c, "unsupported standalone Split pre_tokenizer");
            return 0;
        }
        st->pretok = HBPE_PRETOK_GEMMA_SPACE;
        st->has_pretok = 1;
        return 1;
    }
    if (is_seq && !st->has_pretok) {
        c->p = obj_start;
        for (;;) {
            uint32_t koff, klen;
            st->tmp.len = 0;
            if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
            if (!json_expect_char(c, ':')) return 0;
            if (str_eq(&st->tmp, koff, klen, "pretokenizers")) {
                if (!json_expect_char(c, '[')) return 0;
                if (!json_expect_char(c, '{')) return 0;
                int is_rx = 0, is_gs = 0;
                hbpe_pretok_t rk = HBPE_PRETOK_MISTRAL;
                if (!parse_split_pretok(c, st, &is_rx, &rk, &is_gs) || !is_rx) return 0;
                if (!json_expect_char(c, ',')) return 0;
                if (!parse_bytelevel_pretok(c, st)) return 0;
                if (!json_expect_char(c, ']')) return 0;
                st->pretok = rk;
                st->has_pretok = 1;
            } else {
                if (!json_skip_value(c, 0)) return 0;
            }
            json_skip_ws(c);
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; break; }
            return 0;
        }
    }
    return st->has_pretok ? 1 : 0;
}

static int parse_added_tokens(json_cur_t *c, hbpe_parse_state_t *st) {
    if (!json_expect_char(c, '[')) return 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
    for (;;) {
        if (!json_expect_char(c, '{')) return 0;
        uint32_t content_off = 0, content_len = 0;
        int64_t tok_id = -1;
        uint8_t has_content = 0, has_id = 0, has_norm = 0;
        uint8_t special = 0, lstrip = 0, rstrip = 0, single_word = 0, normalized = 0;
        json_skip_ws(c);
        if (c->p < c->end && *c->p == '}') return 0;
        for (;;) {
            uint32_t koff, klen;
            st->tmp.len = 0;
            if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
            if (!json_expect_char(c, ':')) return 0;
            if (str_eq(&st->tmp, koff, klen, "content")) {
                if (!json_parse_string_into(c, &st->added_buf, &content_off, &content_len)) return 0;
                has_content = 1;
            } else if (str_eq(&st->tmp, koff, klen, "id")) {
                if (!json_parse_int64(c, &tok_id)) return 0;
                has_id = 1;
            } else if (str_eq(&st->tmp, koff, klen, "special")) {
                if (!json_parse_bool(c, &special)) return 0;
            } else if (str_eq(&st->tmp, koff, klen, "lstrip")) {
                if (!json_parse_bool(c, &lstrip)) return 0;
            } else if (str_eq(&st->tmp, koff, klen, "rstrip")) {
                if (!json_parse_bool(c, &rstrip)) return 0;
            } else if (str_eq(&st->tmp, koff, klen, "single_word")) {
                if (!json_parse_bool(c, &single_word)) return 0;
            } else if (str_eq(&st->tmp, koff, klen, "normalized")) {
                if (!json_parse_bool(c, &normalized)) return 0;
                has_norm = 1;
            } else {
                if (!json_skip_value(c, 0)) return 0;
            }
            json_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; break; }
            return 0;
        }
        if (!has_content || content_len == 0) { json_set_err(c, "empty or missing added_token content"); return 0; }
        if (!has_norm) normalized = special ? 0U : 1U;
        if (!has_id || tok_id < 0 || tok_id > INT32_MAX) st->added_meta_incomplete = 1;
        uint8_t flags = (uint8_t)((special ? 1U : 0U) | (lstrip ? 2U : 0U) | (rstrip ? 4U : 0U) |
                                  (single_word ? 8U : 0U) | (normalized ? 16U : 0U));
        if (st->added_len == st->added_cap) {
            size_t nc = st->added_cap ? st->added_cap * 2 : 64;
            hbpe_raw_added_t *na = (hbpe_raw_added_t *)hbpe_realloc(st->added, nc * sizeof(hbpe_raw_added_t));
            if (!na) return 0;
            st->added = na;
            st->added_cap = nc;
        }
        st->added[st->added_len++] = (hbpe_raw_added_t){
            content_off, content_len, (int32_t)tok_id, normalized, flags
        };
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == ']') { c->p++; break; }
        return 0;
    }
    return 1;
}

static int parse_vocab(json_cur_t *c, hbpe_parse_state_t *st) {
    if (!json_expect_char(c, '{')) return 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; return 1; }
    for (;;) {
        uint32_t off = 0, len = 0;
        if (!json_parse_string_into(c, &st->vocab_buf, &off, &len)) return 0;
        if (!json_expect_char(c, ':')) return 0;
        int64_t id = 0;
        if (!json_parse_int64(c, &id) || id < 0 || id > INT32_MAX) {
            json_set_err(c, "invalid vocab token id");
            return 0;
        }
        if (st->vocab_len == st->vocab_cap) {
            size_t nc = st->vocab_cap ? st->vocab_cap * 2 : 65536;
            if (nc > SIZE_MAX / sizeof(hbpe_raw_vocab_t)) return 0;
            hbpe_raw_vocab_t *nv = (hbpe_raw_vocab_t *)hbpe_realloc(st->vocab, nc * sizeof(hbpe_raw_vocab_t));
            if (!nv) return 0;
            st->vocab = nv;
            st->vocab_cap = nc;
        }
        st->vocab[st->vocab_len++] = (hbpe_raw_vocab_t){off, len, (int32_t)id};
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    return 1;
}

static int parse_merges(json_cur_t *c, hbpe_parse_state_t *st) {
    if (!json_expect_char(c, '[')) return 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
    for (;;) {
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        uint32_t lo = 0, ll = 0, ro = 0, rl = 0;
        if (*c->p == '[') {
            c->p++;
            if (!json_parse_string_into(c, &st->merge_buf, &lo, &ll)) return 0;
            if (!json_expect_char(c, ',')) return 0;
            if (!json_parse_string_into(c, &st->merge_buf, &ro, &rl)) return 0;
            if (!json_expect_char(c, ']')) return 0;
        } else if (*c->p == '"') {
            uint32_t fo = 0, fl = 0;
            if (!json_parse_string_into(c, &st->merge_buf, &fo, &fl)) return 0;
            const char *sp = (const char *)memchr(st->merge_buf.buf + fo, ' ', fl);
            if (!sp) { json_set_err(c, "malformed string merge rule"); return 0; }
            lo = fo;
            ll = (uint32_t)(sp - (st->merge_buf.buf + fo));
            ro = fo + ll + 1;
            rl = fl - ll - 1;
        } else {
            json_set_err(c, "unexpected merge entry");
            return 0;
        }
        if (st->merges_len == st->merges_cap) {
            size_t nc = st->merges_cap ? st->merges_cap * 2 : 65536;
            if (nc > SIZE_MAX / sizeof(hbpe_raw_merge_t)) return 0;
            hbpe_raw_merge_t *nm = (hbpe_raw_merge_t *)hbpe_realloc(st->merges, nc * sizeof(hbpe_raw_merge_t));
            if (!nm) return 0;
            st->merges = nm;
            st->merges_cap = nc;
        }
        st->merges[st->merges_len++] = (hbpe_raw_merge_t){lo, ll, ro, rl};
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == ']') { c->p++; break; }
        return 0;
    }
    return 1;
}

static int parse_model(json_cur_t *c, hbpe_parse_state_t *st) {
    if (!json_expect_char(c, '{')) return 0;
    uint8_t is_bpe = 0;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') return 0;
    for (;;) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!json_parse_string_into(c, &st->tmp, &koff, &klen)) return 0;
        if (!json_expect_char(c, ':')) return 0;
        if (str_eq(&st->tmp, koff, klen, "type")) {
            uint32_t voff, vlen;
            if (!json_parse_string_into(c, &st->tmp, &voff, &vlen)) return 0;
            if (!str_eq(&st->tmp, voff, vlen, "BPE")) { json_set_err(c, "model.type is not BPE"); return 0; }
            is_bpe = 1;
        } else if (str_eq(&st->tmp, koff, klen, "dropout")) {
            if (!json_parse_null(c)) { json_set_err(c, "BPE dropout is unsupported"); return 0; }
        } else if (str_eq(&st->tmp, koff, klen, "continuing_subword_prefix") ||
                   str_eq(&st->tmp, koff, klen, "end_of_word_suffix")) {
            if (!json_parse_null(c)) {
                uint32_t voff, vlen;
                if (!json_parse_string_into(c, &st->tmp, &voff, &vlen) || vlen != 0) {
                    json_set_err(c, "non-empty BPE prefix/suffix is unsupported");
                    return 0;
                }
            }
        } else if (str_eq(&st->tmp, koff, klen, "ignore_merges")) {
            if (!json_parse_bool(c, &st->ignore_merges)) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "byte_fallback")) {
            if (!json_parse_bool(c, &st->byte_fallback)) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "fuse_unk")) {
            if (!json_parse_bool(c, &st->fuse_unk)) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "vocab")) {
            if (!parse_vocab(c, st)) return 0;
        } else if (str_eq(&st->tmp, koff, klen, "merges")) {
            if (!parse_merges(c, st)) return 0;
        } else {
            if (!json_skip_value(c, 0)) return 0;
        }
        json_skip_ws(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return 0;
    }
    if (!is_bpe || st->vocab_len == 0) { json_set_err(c, "missing BPE model or empty vocab"); return 0; }
    st->has_model = 1;
    return 1;
}

void hbpe_free_parse_state(hbpe_parse_state_t *st) {
    free(st->vocab_buf.buf);
    free(st->vocab);
    free(st->merge_buf.buf);
    free(st->merges);
    free(st->added_buf.buf);
    free(st->added);
    free(st->tmp.buf);
    memset(st, 0, sizeof(*st));
}

int hbpe_parse_tokenizer_json(
    const uint8_t *file_buf, size_t file_size, hbpe_parse_state_t *st, char *err_buf, size_t err_cap
) {
    memset(st, 0, sizeof(*st));
    if (file_size >= 8192) {
        size_t vbuf_init = file_size / 3;
        size_t mbuf_init = file_size / 2;
        size_t ent_init = file_size / 64;
        if (vbuf_init < 4096) vbuf_init = 4096;
        if (mbuf_init < 4096) mbuf_init = 4096;
        if (ent_init < 1024) ent_init = 1024;
        if (!hbpe_str_buf_reserve(&st->vocab_buf, vbuf_init) || !hbpe_str_buf_reserve(&st->merge_buf, mbuf_init)) {
            hbpe_free_parse_state(st);
            return 0;
        }
        if (ent_init <= SIZE_MAX / sizeof(hbpe_raw_vocab_t) && ent_init <= SIZE_MAX / sizeof(hbpe_raw_merge_t)) {
            st->vocab = (hbpe_raw_vocab_t *)hbpe_malloc(ent_init * sizeof(hbpe_raw_vocab_t));
            st->merges = (hbpe_raw_merge_t *)hbpe_malloc(ent_init * sizeof(hbpe_raw_merge_t));
            if (!st->vocab || !st->merges) {
                hbpe_free_parse_state(st);
                return 0;
            }
            st->vocab_cap = ent_init;
            st->merges_cap = ent_init;
        }
    }

    json_cur_t cur = {file_buf, file_buf + file_size, err_buf, err_cap};
    int ok = 1;
    if (!json_expect_char(&cur, '{')) { json_set_err(&cur, "tokenizer.json root is not an object"); ok = 0; }
    if (ok) { json_skip_ws(&cur); if (cur.p >= cur.end || *cur.p == '}') ok = 0; }
    while (ok) {
        uint32_t koff, klen;
        st->tmp.len = 0;
        if (!json_parse_string_into(&cur, &st->tmp, &koff, &klen)) { ok = 0; break; }
        if (!json_expect_char(&cur, ':')) { ok = 0; break; }
        if (str_eq(&st->tmp, koff, klen, "normalizer")) {
            if (!parse_normalizer(&cur, st)) { ok = 0; break; }
        } else if (str_eq(&st->tmp, koff, klen, "pre_tokenizer")) {
            if (!parse_pre_tokenizer(&cur, st)) { ok = 0; break; }
        } else if (str_eq(&st->tmp, koff, klen, "added_tokens")) {
            if (!parse_added_tokens(&cur, st)) { ok = 0; break; }
        } else if (str_eq(&st->tmp, koff, klen, "model")) {
            if (!parse_model(&cur, st)) { ok = 0; break; }
        } else {
            if (!json_skip_value(&cur, 0)) { ok = 0; break; }
        }
        json_skip_ws(&cur);
        if (cur.p >= cur.end) { ok = 0; break; }
        if (*cur.p == ',') { cur.p++; continue; }
        if (*cur.p == '}') { cur.p++; break; }
        ok = 0;
        break;
    }
    return ok;
}
