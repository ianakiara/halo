#include "hbpe_internal.h"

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

void hbpe_json_set_err(hbpe_json_cur_t *c, const char *msg) {
    if (c->err && c->err_cap > 0 && c->err[0] == '\0') {
        snprintf(c->err, c->err_cap, "%s", msg);
    }
}

int hbpe_json_expect_char(hbpe_json_cur_t *c, uint8_t ch) {
    hbpe_json_skip_ws(c);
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

static int json_parse_hex4(hbpe_json_cur_t *c, uint32_t *out) {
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

int hbpe_json_parse_string_into(hbpe_json_cur_t *c, hbpe_str_buf_t *dst, uint32_t *out_off, uint32_t *out_len) {
    hbpe_json_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') {
        hbpe_json_set_err(c, "expected string");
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
            hbpe_json_set_err(c, "unescaped control character in JSON string");
            return 0;
        }
        if (ch != '\\') {
            if (!hbpe_str_buf_reserve(dst, 1)) return 0;
            dst->buf[dst->len++] = (char)ch;
            continue;
        }
        if (c->p >= c->end) {
            hbpe_json_set_err(c, "unterminated JSON escape");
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
                    hbpe_json_set_err(c, "invalid \\uXXXX escape");
                    return 0;
                }
                if (u1 >= 0xD800 && u1 <= 0xDBFF) {
                    if ((size_t)(c->end - c->p) < 2 || c->p[0] != '\\' || c->p[1] != 'u') {
                        hbpe_json_set_err(c, "lone high surrogate in JSON");
                        return 0;
                    }
                    c->p += 2;
                    uint32_t u2 = 0;
                    if (!json_parse_hex4(c, &u2) || u2 < 0xDC00 || u2 > 0xDFFF) {
                        hbpe_json_set_err(c, "invalid low surrogate in JSON");
                        return 0;
                    }
                    uint32_t cp = 0x10000U + (((u1 - 0xD800U) << 10) | (u2 - 0xDC00U));
                    if (!str_buf_append_utf8(dst, cp)) return 0;
                } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
                    hbpe_json_set_err(c, "lone low surrogate in JSON");
                    return 0;
                } else {
                    if (!str_buf_append_utf8(dst, u1)) return 0;
                }
                continue;
            }
            default:
                hbpe_json_set_err(c, "unknown JSON escape");
                return 0;
        }
        if (!hbpe_str_buf_reserve(dst, 1)) return 0;
        dst->buf[dst->len++] = (char)rep;
    }
    hbpe_json_set_err(c, "unterminated JSON string");
    return 0;
}

static int json_skip_string(hbpe_json_cur_t *c) {
    hbpe_json_skip_ws(c);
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

int hbpe_json_skip_value(hbpe_json_cur_t *c, int depth) {
    if (depth > 256) {
        hbpe_json_set_err(c, "JSON nesting depth exceeded");
        return 0;
    }
    hbpe_json_skip_ws(c);
    if (c->p >= c->end) return 0;
    uint8_t ch = *c->p;
    if (ch == '"') return json_skip_string(c);
    if (ch == '{') {
        c->p++;
        hbpe_json_skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return 1; }
        for (;;) {
            if (!json_skip_string(c)) return 0;
            if (!hbpe_json_expect_char(c, ':')) return 0;
            if (!hbpe_json_skip_value(c, depth + 1)) return 0;
            hbpe_json_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; return 1; }
            return 0;
        }
    }
    if (ch == '[') {
        c->p++;
        hbpe_json_skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return 1; }
        for (;;) {
            if (!hbpe_json_skip_value(c, depth + 1)) return 0;
            hbpe_json_skip_ws(c);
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

int hbpe_json_parse_bool(hbpe_json_cur_t *c, uint8_t *out) {
    hbpe_json_skip_ws(c);
    if ((size_t)(c->end - c->p) >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; *out = 1; return 1; }
    if ((size_t)(c->end - c->p) >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = 0; return 1; }
    return 0;
}

int hbpe_json_parse_null(hbpe_json_cur_t *c) {
    hbpe_json_skip_ws(c);
    if ((size_t)(c->end - c->p) >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return 1; }
    return 0;
}

int hbpe_json_parse_int64(hbpe_json_cur_t *c, int64_t *out) {
    hbpe_json_skip_ws(c);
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
