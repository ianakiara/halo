"""Deterministic C99 parity and safety tests for native BPE pre-tokenization and Snappy decompression."""

from __future__ import annotations

import base64
import shutil
import subprocess
import zlib
from pathlib import Path

import pytest

from tests.common.repo import REPO_ROOT

_NATIVE_BPE_DIR = REPO_ROOT / "halo" / "data" / "pipeline" / "native_bpe"
_CSRC_DIR = _NATIVE_BPE_DIR / "csrc"
_UNICODE_LUT_PY = _NATIVE_BPE_DIR / "unicode_lut.py"


def _find_c_compiler() -> str | None:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


def _write_unicode_lut_bin(path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(_UNICODE_LUT_PY.read_text(encoding="utf-8"), namespace)
    b64 = namespace["_UNICODE16_LUT_ZLIB_B64"]
    assert isinstance(b64, str)
    raw = zlib.decompress(base64.b64decode(b64))
    assert len(raw) == 4352 + 36864
    path.write_bytes(raw)


def _compile_and_run_c99(tmp_path: Path, name: str, c_source: str, extra_c_files: list[Path], args: list[str]) -> None:
    compiler = _find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")
    src_path = tmp_path / f"{name}.c"
    exe_path = tmp_path / name
    src_path.write_text(c_source, encoding="utf-8")
    cmd = [
        compiler,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{_CSRC_DIR}",
        str(src_path),
        *(str(p) for p in extra_c_files),
        "-o",
        str(exe_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"C99 compile failed:\n{proc.stderr}"
    run = subprocess.run([str(exe_path), *args], capture_output=True, text=True, check=False)
    assert run.returncode == 0, (
        f"C99 test {name} failed (rc={run.returncode}):\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


def test_snappy_fast_path_boundary_lengths_and_corrupt_streams(tmp_path: Path) -> None:
    c_src = r"""
#include "hbpe_common.h"

static inline uint32_t ref_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int ref_snappy_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t expected_out_len) {
    if (!in || in_len == 0 || (expected_out_len > 0 && !out)) return 0;
    const uint8_t *ip = in;
    const uint8_t *in_end = in + in_len;
    uint64_t ulen = 0;
    int shift = 0;
    for (;;) {
        if (ip >= in_end || shift > 28) return 0;
        uint8_t b = *ip++;
        ulen |= (uint64_t)(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0) break;
        shift += 7;
    }
    if (ulen != (uint64_t)expected_out_len) return 0;
    uint8_t *op = out;
    uint8_t *out_end = out + expected_out_len;
    while (ip < in_end) {
        uint8_t tag = *ip++;
        uint8_t et = tag & 0x03U;
        if (et == 0) {
            uint32_t lm1 = (uint32_t)(tag >> 2) & 0x3FU;
            size_t lit_len = 0;
            if (lm1 < 60U) {
                lit_len = (size_t)lm1 + 1U;
            } else {
                size_t extra = (size_t)(lm1 - 59U);
                if ((size_t)(in_end - ip) < extra) return 0;
                uint32_t v = 0;
                for (size_t k = 0; k < extra; k++) v |= ((uint32_t)ip[k]) << (8U * k);
                ip += extra;
                uint64_t lit_len64 = (uint64_t)v + 1ULL;
                if (lit_len64 > (uint64_t)(in_end - ip) || lit_len64 > (uint64_t)(out_end - op)) return 0;
                lit_len = (size_t)lit_len64;
            }
            if (lit_len > (size_t)(in_end - ip) || lit_len > (size_t)(out_end - op)) return 0;
            memcpy(op, ip, lit_len);
            ip += lit_len;
            op += lit_len;
        } else {
            size_t copy_len = 0, offset = 0;
            if (et == 1) {
                if (ip >= in_end) return 0;
                copy_len = (size_t)((tag >> 2) & 0x07U) + 4U;
                offset = ((size_t)(tag & 0xE0U) << 3) | (size_t)(*ip++);
            } else if (et == 2) {
                if ((size_t)(in_end - ip) < 2) return 0;
                copy_len = (size_t)(tag >> 2) + 1U;
                offset = (size_t)ip[0] | ((size_t)ip[1] << 8);
                ip += 2;
            } else {
                if ((size_t)(in_end - ip) < 4) return 0;
                copy_len = (size_t)(tag >> 2) + 1U;
                offset = (size_t)ref_read_le32(ip);
                ip += 4;
            }
            if (offset == 0 || offset > (size_t)(op - out) || copy_len > (size_t)(out_end - op)) return 0;
            const uint8_t *src = op - offset;
            for (size_t k = 0; k < copy_len; k++) op[k] = src[k];
            op += copy_len;
        }
    }
    return (op == out_end) ? 1 : 0;
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} vec_t;

static void vec_push(vec_t *v, uint8_t b) {
    if (v->len == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 256;
        v->buf = (uint8_t *)realloc(v->buf, v->cap);
    }
    v->buf[v->len++] = b;
}

static void emit_varint(vec_t *v, uint64_t val) {
    do {
        uint8_t b = (uint8_t)(val & 0x7FU);
        val >>= 7;
        if (val) b |= 0x80U;
        vec_push(v, b);
    } while (val);
}

static void emit_lit(vec_t *v, const uint8_t *data, size_t n) {
    uint32_t lm1 = (uint32_t)(n - 1U);
    if (lm1 < 60U) {
        vec_push(v, (uint8_t)(lm1 << 2));
    } else if (lm1 < 256U) {
        vec_push(v, (uint8_t)(60U << 2));
        vec_push(v, (uint8_t)lm1);
    } else {
        vec_push(v, (uint8_t)(61U << 2));
        vec_push(v, (uint8_t)(lm1 & 0xFFU));
        vec_push(v, (uint8_t)((lm1 >> 8) & 0xFFU));
    }
    for (size_t i = 0; i < n; i++) vec_push(v, data[i]);
}

static void emit_copy1(vec_t *v, size_t len, size_t off) {
    uint8_t tag = (uint8_t)(1U | (((len - 4U) & 7U) << 2) | (((off >> 8) & 7U) << 5));
    vec_push(v, tag);
    vec_push(v, (uint8_t)(off & 0xFFU));
}

static void emit_copy2(vec_t *v, size_t len, size_t off) {
    vec_push(v, (uint8_t)(2U | (((len - 1U) & 0x3FU) << 2)));
    vec_push(v, (uint8_t)(off & 0xFFU));
    vec_push(v, (uint8_t)((off >> 8) & 0xFFU));
}

static void emit_copy4(vec_t *v, size_t len, uint32_t off) {
    vec_push(v, (uint8_t)(3U | (((len - 1U) & 0x3FU) << 2)));
    vec_push(v, (uint8_t)(off & 0xFFU));
    vec_push(v, (uint8_t)((off >> 8) & 0xFFU));
    vec_push(v, (uint8_t)((off >> 16) & 0xFFU));
    vec_push(v, (uint8_t)((off >> 24) & 0xFFU));
}

static int check_stream(const uint8_t *in, size_t in_len, size_t expected_len, const char *label) {
    const size_t pad = 32;
    uint8_t *ref_buf = (uint8_t *)malloc(expected_len + 2 * pad);
    uint8_t *opt_buf = (uint8_t *)malloc(expected_len + 2 * pad);
    memset(ref_buf, 0xCC, expected_len + 2 * pad);
    memset(opt_buf, 0xCC, expected_len + 2 * pad);
    int r_ref = ref_snappy_decompress(in, in_len, ref_buf + pad, expected_len);
    int r_opt = hbpe_snappy_decompress(in, in_len, opt_buf + pad, expected_len);
    if (r_ref != r_opt) {
        fprintf(stderr, "FAIL %s: rc ref=%d opt=%d\n", label, r_ref, r_opt);
        free(ref_buf); free(opt_buf);
        return 0;
    }
    /* Verify canary guard bytes before and after out buffer were never touched. */
    for (size_t i = 0; i < pad; i++) {
        if (opt_buf[i] != 0xCCU || opt_buf[pad + expected_len + i] != 0xCCU) {
            fprintf(stderr, "FAIL %s: canary clobbered at pad %zu\n", label, i);
            free(ref_buf); free(opt_buf);
            return 0;
        }
    }
    if (r_opt == 1 && expected_len > 0 && memcmp(ref_buf + pad, opt_buf + pad, expected_len) != 0) {
        fprintf(stderr, "FAIL %s: output bytes mismatch\n", label);
        free(ref_buf); free(opt_buf);
        return 0;
    }
    free(ref_buf);
    free(opt_buf);
    return 1;
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

int main(void) {
    /* 1. NULL / zero-length edge cases */
    uint8_t zero_varint[1] = {0x00};
    if (hbpe_snappy_decompress(NULL, 0, NULL, 0) != 0) return 1;
    if (hbpe_snappy_decompress(zero_varint, 0, NULL, 0) != 0) return 2;
    if (hbpe_snappy_decompress(zero_varint, 1, NULL, 0) != 1) return 3;
    uint8_t one_lit[3] = {0x01, 0x00, 'A'};
    if (hbpe_snappy_decompress(one_lit, 3, NULL, 1) != 0) return 4;

    /* 2. Pure literal boundary lengths: 1..66 plus 256, 300 */
    uint8_t seed[320];
    for (size_t i = 0; i < sizeof(seed); i++) seed[i] = (uint8_t)((i * 37U + 13U) & 0xFFU);
    size_t lit_lens[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 19, 20, 21, 31, 32, 59, 60, 61, 64, 65, 256, 300};
    for (size_t i = 0; i < sizeof(lit_lens) / sizeof(lit_lens[0]); i++) {
        vec_t v = {0};
        emit_varint(&v, lit_lens[i]);
        emit_lit(&v, seed, lit_lens[i]);
        if (!check_stream(v.buf, v.len, lit_lens[i], "single_lit")) return 10;
        free(v.buf);
    }

    /* 3. Copy offset & length matrix across all 3 copy tag types (et=1, et=2, et=3)
     *    placed before a 24-byte tail (exercising fast loop) AND with 0..20 trailing bytes (fast->tail edge). */
    size_t offsets[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 32, 64, 255, 256, 2047};
    size_t clens[] = {1, 4, 7, 8, 9, 11, 15, 16, 17, 24, 32, 64};
    size_t tails[] = {0, 1, 8, 15, 16, 17, 20, 24};
    for (size_t oi = 0; oi < sizeof(offsets) / sizeof(offsets[0]); oi++) {
        size_t off = offsets[oi];
        size_t prefix = (off > 64) ? off : 64;
        uint8_t *pref = (uint8_t *)malloc(prefix);
        for (size_t k = 0; k < prefix; k++) pref[k] = (uint8_t)((k * 29U + 7U) & 0xFFU);
        for (size_t ci = 0; ci < sizeof(clens) / sizeof(clens[0]); ci++) {
            size_t cl = clens[ci];
            for (size_t ti = 0; ti < sizeof(tails) / sizeof(tails[0]); ti++) {
                size_t tl = tails[ti];
                size_t total = prefix + cl + tl;
                /* et=1 when valid (4 <= cl <= 11 && off < 2048) */
                if (cl >= 4 && cl <= 11 && off < 2048) {
                    vec_t v = {0};
                    emit_varint(&v, total);
                    emit_lit(&v, pref, prefix);
                    emit_copy1(&v, cl, off);
                    if (tl) emit_lit(&v, seed, tl);
                    if (!check_stream(v.buf, v.len, total, "copy1")) return 11;
                    free(v.buf);
                }
                /* et=2 */
                {
                    vec_t v = {0};
                    emit_varint(&v, total);
                    emit_lit(&v, pref, prefix);
                    emit_copy2(&v, cl, off);
                    if (tl) emit_lit(&v, seed, tl);
                    if (!check_stream(v.buf, v.len, total, "copy2")) return 12;
                    free(v.buf);
                }
                /* et=3 (4-byte offset) */
                if (ti == 0 || ti == 4 || ti == 7) {
                    vec_t v = {0};
                    emit_varint(&v, total);
                    emit_lit(&v, pref, prefix);
                    emit_copy4(&v, cl, (uint32_t)off);
                    if (tl) emit_lit(&v, seed, tl);
                    if (!check_stream(v.buf, v.len, total, "copy4")) return 13;
                    free(v.buf);
                }
            }
        }
        free(pref);
    }

    /* 4. Explicit corrupt streams (including 32-bit lit_len overflow, zero offset, out-of-range offset, short output) */
    const uint8_t corrupt_varint_long[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
    if (!check_stream(corrupt_varint_long, sizeof(corrupt_varint_long), 0, "corrupt_varint")) return 20;

    /* lm1=63 (4 extra bytes) with v=0xFFFFFFFF inside fast loop (20+ bytes input, 32 bytes out) */
    uint8_t corrupt_lit_ovf[32];
    memset(corrupt_lit_ovf, 0, sizeof(corrupt_lit_ovf));
    corrupt_lit_ovf[0] = 32;
    corrupt_lit_ovf[1] = (uint8_t)(63U << 2);
    corrupt_lit_ovf[2] = 0xFF; corrupt_lit_ovf[3] = 0xFF;
    corrupt_lit_ovf[4] = 0xFF; corrupt_lit_ovf[5] = 0xFF;
    if (!check_stream(corrupt_lit_ovf, sizeof(corrupt_lit_ovf), 32, "corrupt_lit_ovf")) return 21;

    /* Copy with offset=0 inside fast loop */
    uint8_t corrupt_off0[32];
    memset(corrupt_off0, 0, sizeof(corrupt_off0));
    corrupt_off0[0] = 32;
    corrupt_off0[1] = (uint8_t)(3U << 2); /* lit 4 */
    corrupt_off0[6] = 0x01; /* copy1, len=4, off=0 */
    corrupt_off0[7] = 0x00;
    if (!check_stream(corrupt_off0, sizeof(corrupt_off0), 32, "corrupt_off0")) return 22;

    /* Copy with offset > op - out inside fast loop */
    uint8_t corrupt_off_oob[32];
    memset(corrupt_off_oob, 0, sizeof(corrupt_off_oob));
    corrupt_off_oob[0] = 32;
    corrupt_off_oob[1] = (uint8_t)(3U << 2); /* lit 4 */
    corrupt_off_oob[6] = 0x01; /* copy1, len=4, off=5 (>4) */
    corrupt_off_oob[7] = 0x05;
    if (!check_stream(corrupt_off_oob, sizeof(corrupt_off_oob), 32, "corrupt_off_oob")) return 23;

    /* Copy with copy_len > out_rem (e.g. copy_len=64 when only 20 bytes remain in fast loop) */
    uint8_t corrupt_clen_oob[40];
    memset(corrupt_clen_oob, 0, sizeof(corrupt_clen_oob));
    corrupt_clen_oob[0] = 24;
    corrupt_clen_oob[1] = (uint8_t)(3U << 2); /* lit 4 -> op=4, out_rem=20 >= 16 */
    corrupt_clen_oob[6] = (uint8_t)(2U | (63U << 2)); /* copy2, len=64, off=4 */
    corrupt_clen_oob[7] = 4;
    corrupt_clen_oob[8] = 0;
    if (!check_stream(corrupt_clen_oob, sizeof(corrupt_clen_oob), 24, "corrupt_clen_oob")) return 24;

    /* 5. Deterministic PRNG fuzz: 2,000 random & mutated valid/corrupt streams */
    uint64_t rng = 0x20261211CAFEBABEULL;
    for (int t = 0; t < 2000; t++) {
        vec_t v = {0};
        size_t expected = 0;
        size_t n_ops = 1 + (size_t)(xorshift64(&rng) % 40U);
        /* Build valid stream first */
        vec_t body = {0};
        for (size_t op = 0; op < n_ops; op++) {
            if (expected == 0 || (xorshift64(&rng) % 3U) == 0U) {
                size_t ll = 1 + (size_t)(xorshift64(&rng) % 24U);
                if ((xorshift64(&rng) % 16U) == 0U) ll = 61 + (size_t)(xorshift64(&rng) % 40U);
                uint8_t tmp[128];
                for (size_t k = 0; k < ll; k++) tmp[k] = (uint8_t)(xorshift64(&rng) & 0xFFU);
                emit_lit(&body, tmp, ll);
                expected += ll;
            } else {
                size_t max_off = expected < 4096 ? expected : 4096;
                size_t off = 1 + (size_t)(xorshift64(&rng) % max_off);
                uint64_t kind = xorshift64(&rng) % 3U;
                if (kind == 0 && off < 2048) {
                    size_t cl = 4 + (size_t)(xorshift64(&rng) % 8U);
                    emit_copy1(&body, cl, off);
                    expected += cl;
                } else if (kind == 1) {
                    size_t cl = 1 + (size_t)(xorshift64(&rng) % 32U);
                    emit_copy2(&body, cl, off);
                    expected += cl;
                } else {
                    size_t cl = 1 + (size_t)(xorshift64(&rng) % 32U);
                    emit_copy4(&body, cl, (uint32_t)off);
                    expected += cl;
                }
            }
        }
        emit_varint(&v, expected);
        for (size_t k = 0; k < body.len; k++) vec_push(&v, body.buf[k]);
        free(body.buf);
        if (!check_stream(v.buf, v.len, expected, "fuzz_valid")) return 30;

        /* Mutate 1 random byte or truncate and verify identical reject/accept */
        if (v.len > 2) {
            if (t & 1) {
                size_t pos = (size_t)(xorshift64(&rng) % v.len);
                v.buf[pos] ^= (uint8_t)(1U + (xorshift64(&rng) % 255U));
                if (!check_stream(v.buf, v.len, expected, "fuzz_mut")) return 31;
            } else {
                size_t cut = 1 + (size_t)(xorshift64(&rng) % (v.len - 1U));
                if (!check_stream(v.buf, cut, expected, "fuzz_trunc")) return 32;
            }
        }
        free(v.buf);
    }
    return 0;
}
"""
    _compile_and_run_c99(
        tmp_path,
        "test_snappy_parity",
        c_src,
        [_CSRC_DIR / "hbpe_snappy.c"],
        [],
    )


def test_pretok_swar_classify_and_utf8_ascii_fast_path_parity(tmp_path: Path) -> None:
    lut_bin = tmp_path / "u16_lut.bin"
    _write_unicode_lut_bin(lut_bin)
    c_src = r"""
#include "hbpe_common.h"

/* Clean byte-by-byte reference implementations matching pre-optimization semantics. */
static int ref_ascii_is_rn(uint8_t c) { return c == '\r' || c == '\n'; }

static size_t ref_match_contraction(const uint8_t *s, size_t j, size_t len) {
    if (j + 1 >= len || s[j] != '\'') return j;
    uint8_t c1 = s[j + 1] | 0x20U;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return j + 2;
    if (j + 2 < len) {
        uint8_t c2 = s[j + 2] | 0x20U;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return j + 3;
    }
    return j;
}

static size_t ref_next_ws_utf8(const uint8_t *s, size_t i, size_t len, size_t clen0) {
    size_t w = i + clen0;
    size_t last_cp_start = i;
    while (w < len) {
        uint32_t cp = 0; size_t clen = 0;
        utf8_decode_unsafe(s, w, &cp, &clen);
        if (!(u16_cat(cp) & HBPE_CAT_WS)) break;
        last_cp_start = w;
        w += clen;
    }
    for (size_t k = w; k > i; k--) {
        if (ref_ascii_is_rn(s[k - 1])) return k;
    }
    if (w == len) return w;
    if (last_cp_start > i) return last_cp_start;
    return i + clen0;
}

static size_t ref_consume_mistral_word_utf8(const uint8_t *s, size_t start, size_t len) {
    size_t j = start, last_l_end = start;
    int seen_ll = 0;
    while (j < len) {
        uint32_t cp = 0; size_t clen = 0;
        utf8_decode_unsafe(s, j, &cp, &clen);
        uint8_t c = u16_cat(cp);
        if (!(c & HBPE_CAT_LM_WORD)) break;
        if (seen_ll) {
            if (!(c & HBPE_CAT_L_CLASS)) break;
            j += clen;
            last_l_end = j;
        } else {
            j += clen;
            if (c & HBPE_CAT_LL) { seen_ll = 1; last_l_end = j; }
            else if (c & HBPE_CAT_L_CLASS) { last_l_end = j; }
        }
    }
    return (last_l_end > start) ? last_l_end : j;
}

static size_t ref_next_piece_mistral_utf8(const uint8_t *s, size_t i, size_t len, int is_o200k) {
    uint32_t cp0 = 0; size_t clen0 = 0;
    utf8_decode_unsafe(s, i, &cp0, &clen0);
    uint8_t cat0 = u16_cat(cp0);
    if (cat0 & HBPE_CAT_LM_WORD) {
        size_t j = ref_consume_mistral_word_utf8(s, i, len);
        return is_o200k ? ref_match_contraction(s, j, len) : j;
    }
    if (cp0 != '\r' && cp0 != '\n' && !(cat0 & HBPE_CAT_NUM) && i + clen0 < len) {
        uint32_t cp1 = 0; size_t clen1 = 0;
        utf8_decode_unsafe(s, i + clen0, &cp1, &clen1);
        if (u16_cat(cp1) & HBPE_CAT_LM_WORD) {
            size_t j = ref_consume_mistral_word_utf8(s, i + clen0, len);
            return is_o200k ? ref_match_contraction(s, j, len) : j;
        }
    }
    if (cat0 & HBPE_CAT_NUM) {
        size_t j = i + clen0;
        if (!is_o200k) return j;
        for (int k = 1; k < 3 && j < len; k++) {
            uint32_t cp1 = 0; size_t clen1 = 0;
            utf8_decode_unsafe(s, j, &cp1, &clen1);
            if (!(u16_cat(cp1) & HBPE_CAT_NUM)) break;
            j += clen1;
        }
        return j;
    }
    if ((cat0 & HBPE_CAT_NOT_SYM) == 0U) {
        size_t j = i + clen0;
        while (j < len) {
            uint32_t cp = 0; size_t clen = 0;
            utf8_decode_unsafe(s, j, &cp, &clen);
            if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
            else break;
        }
        while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
        return j;
    }
    if (cp0 == ' ' && i + 1 < len) {
        uint32_t cp1 = 0; size_t clen1 = 0;
        utf8_decode_unsafe(s, i + 1, &cp1, &clen1);
        if ((u16_cat(cp1) & HBPE_CAT_NOT_SYM) == 0U) {
            size_t j = i + 1 + clen1;
            while (j < len) {
                uint32_t cp = 0; size_t clen = 0;
                utf8_decode_unsafe(s, j, &cp, &clen);
                if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
                else break;
            }
            while (j < len && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
            return j;
        }
    }
    return ref_next_ws_utf8(s, i, len, clen0);
}

static size_t ref_next_piece_cl100k_utf8(const uint8_t *s, size_t i, size_t len) {
    if (s[i] == '\'') {
        size_t m = ref_match_contraction(s, i, len);
        if (m > i) return m;
    }
    uint32_t cp0 = 0; size_t clen0 = 0;
    utf8_decode_unsafe(s, i, &cp0, &clen0);
    uint8_t cat0 = u16_cat(cp0);
    if (cat0 & HBPE_CAT_LETTER) {
        size_t j = i + clen0;
        while (j < len) {
            uint32_t cp = 0; size_t clen = 0;
            utf8_decode_unsafe(s, j, &cp, &clen);
            if (u16_cat(cp) & HBPE_CAT_LETTER) j += clen;
            else break;
        }
        return j;
    }
    if (cp0 != '\r' && cp0 != '\n' && !(cat0 & HBPE_CAT_NUM) && i + clen0 < len) {
        uint32_t cp1 = 0; size_t clen1 = 0;
        utf8_decode_unsafe(s, i + clen0, &cp1, &clen1);
        if (u16_cat(cp1) & HBPE_CAT_LETTER) {
            size_t j = i + clen0 + clen1;
            while (j < len) {
                uint32_t cp = 0; size_t clen = 0;
                utf8_decode_unsafe(s, j, &cp, &clen);
                if (u16_cat(cp) & HBPE_CAT_LETTER) j += clen;
                else break;
            }
            return j;
        }
    }
    if (cat0 & HBPE_CAT_NUM) return i + clen0;
    if ((cat0 & HBPE_CAT_NOT_SYM) == 0U) {
        size_t j = i + clen0;
        while (j < len) {
            uint32_t cp = 0; size_t clen = 0;
            utf8_decode_unsafe(s, j, &cp, &clen);
            if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
            else break;
        }
        while (j < len && (s[j] == '\r' || s[j] == '\n')) j++;
        return j;
    }
    if (cp0 == ' ' && i + 1 < len) {
        uint32_t cp1 = 0; size_t clen1 = 0;
        utf8_decode_unsafe(s, i + 1, &cp1, &clen1);
        if ((u16_cat(cp1) & HBPE_CAT_NOT_SYM) == 0U) {
            size_t j = i + 1 + clen1;
            while (j < len) {
                uint32_t cp = 0; size_t clen = 0;
                utf8_decode_unsafe(s, j, &cp, &clen);
                if ((u16_cat(cp) & HBPE_CAT_NOT_SYM) == 0U) j += clen;
                else break;
            }
            while (j < len && (s[j] == '\r' || s[j] == '\n')) j++;
            return j;
        }
    }
    return ref_next_ws_utf8(s, i, len, clen0);
}

static int ref_scan_classify_simple(const hbpe_tokenizer_t *tok, const uint8_t *s, size_t len) {
    int has_non_ascii = 0, has_plain_added = 0;
    size_t i = 0;
    while (i < len) {
        uint8_t b = s[i];
        if (b < 0x80U) {
            uint8_t f = tok->fast_flag[b];
            if (f == 0) { i++; continue; }
            if (f & HBPE_FF_ADDED) {
                if (tok->single_byte_trigger[b]) return 0;
                if (i + 1 < len) {
                    size_t mlen = 0; int32_t mid = -1; uint8_t mflags = 0;
                    int rc = hbpe_match_added_token_best(tok, s, len, i, &mlen, &mid, &mflags);
                    if (rc < 0) return 0;
                    if (rc > 0) {
                        if (tok->has_complex_added || !(mflags & 1U) || mid < 0) return 0;
                        has_plain_added = 1;
                        i += mlen;
                        continue;
                    }
                }
            }
            if (f & HBPE_FF_FALLBACK) return 0;
            i++;
            continue;
        }
        has_non_ascii = 1;
        uint32_t cp = 0; size_t clen = 0;
        if (!utf8_decode_next(s, i, len, &cp, &clen)) return 0;
        uint8_t cat = u16_cat(cp);
        if (tok->norm == HBPE_NORM_NFC && !(cat & HBPE_CAT_NFC_SAFE)) return 0;
        for (size_t k = 0; k < clen; k++) {
            if (tok->fast_flag[s[i + k]] & HBPE_FF_FALLBACK) return 0;
        }
        i += clen;
    }
    if (has_plain_added) return has_non_ascii ? 4 : 3;
    return has_non_ascii ? 2 : 1;
}

static int check_all_pieces(const uint8_t *s, size_t len, int is_pure_ascii) {
    for (int o = 0; o <= 1; o++) {
        size_t pos = 0;
        while (pos < len) {
            size_t e_ref = ref_next_piece_mistral_utf8(s, pos, len, o);
            size_t e_opt = hbpe_next_piece_mistral_or_o200k_utf8(s, pos, len, o);
            if (e_ref != e_opt) {
                fprintf(stderr, "FAIL mistral_utf8(o200k=%d) pos=%zu len=%zu ref=%zu opt=%zu\n", o, pos, len, e_ref, e_opt);
                return 0;
            }
            if (is_pure_ascii) {
                size_t e_asc = hbpe_next_piece_mistral_or_o200k(s, pos, len, o);
                if (e_ref != e_asc) {
                    fprintf(stderr, "FAIL mistral_ascii(o200k=%d) pos=%zu len=%zu ref=%zu opt=%zu\n", o, pos, len, e_ref, e_asc);
                    return 0;
                }
            }
            pos = e_ref;
        }
    }
    size_t pos = 0;
    while (pos < len) {
        size_t e_ref = ref_next_piece_cl100k_utf8(s, pos, len);
        size_t e_opt = hbpe_next_piece_cl100k_utf8(s, pos, len);
        if (e_ref != e_opt) {
            fprintf(stderr, "FAIL cl100k_utf8 pos=%zu len=%zu ref=%zu opt=%zu\n", pos, len, e_ref, e_opt);
            return 0;
        }
        if (is_pure_ascii) {
            size_t e_asc = hbpe_next_piece_cl100k(s, pos, len);
            if (e_ref != e_asc) {
                fprintf(stderr, "FAIL cl100k_ascii pos=%zu len=%zu ref=%zu opt=%zu\n", pos, len, e_ref, e_asc);
                return 0;
            }
        }
        pos = e_ref;
    }
    return 1;
}

static void init_tok_with_added(hbpe_tokenizer_t *tok, int extra_flag_byte, hbpe_norm_t norm) {
    memset(tok, 0, sizeof(*tok));
    tok->norm = norm;
    tok->pretok = HBPE_PRETOK_MISTRAL;
    tok->fast_flag[0] = HBPE_FF_FALLBACK;
    for (int i = 0; i < 4096; i++) tok->pair_bucket_head[i] = -1;
    static char added_arena[] = "<eos>[INST]";
    static hbpe_added_entry_t entries[2];
    tok->added_arena = added_arena;
    tok->added_arena_size = sizeof(added_arena) - 1;
    tok->added_entries = entries;
    tok->added_count = 2;

    const char *pats[2] = {"<eos>", "[INST]"};
    uint32_t offs[2] = {0, 5};
    uint32_t lens[2] = {5, 6};
    for (int k = 0; k < 2; k++) {
        uint8_t b0 = (uint8_t)pats[k][0], b1 = (uint8_t)pats[k][1];
        tok->fast_flag[b0] |= HBPE_FF_ADDED;
        uint16_t pair = (uint16_t)(((uint16_t)b0 << 8) | b1);
        tok->pair_bloom[pair >> 6] |= 1ULL << (pair & 63U);
        uint32_t bkt = ((uint32_t)b0 * 257U ^ (uint32_t)b1) & 4095U;
        entries[k] = (hbpe_added_entry_t){offs[k], lens[k], 10 + k, tok->pair_bucket_head[bkt], 1U};
        tok->pair_bucket_head[bkt] = k;
    }
    if (extra_flag_byte >= 0) {
        tok->fast_flag[extra_flag_byte] |= HBPE_FF_FALLBACK;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    uint8_t lut[4352 + 36864];
    if (fread(lut, 1, sizeof(lut), f) != sizeof(lut)) { fclose(f); return 3; }
    fclose(f);
    if (!hbpe_init_unicode_lut(lut, 4352, lut + 4352, 36864)) return 4;

    /* 1. Exhaustive ASCII 0..127 Unicode LUT invariant check */
    for (uint32_t cp = 0; cp < 128; cp++) {
        uint8_t cat = u16_cat(cp);
        int is_ll = (cp >= 'a' && cp <= 'z');
        int is_lu = (cp >= 'A' && cp <= 'Z');
        int is_num = (cp >= '0' && cp <= '9');
        int is_ws = (cp == ' ' || (cp >= '\t' && cp <= '\r'));
        if (((cat & HBPE_CAT_LL) != 0) != is_ll) return 10;
        if (((cat & HBPE_CAT_LU_LT) != 0) != is_lu) return 11;
        if ((cat & (HBPE_CAT_LM_LO | HBPE_CAT_MARK)) != 0) return 12;
        if (((cat & HBPE_CAT_NUM) != 0) != is_num) return 13;
        if (((cat & HBPE_CAT_WS) != 0) != is_ws) return 14;
    }

    /* 2. Exhaustive combinatorial adversarial UTF-8 parity: all 1..5 symbol strings over 11 symbols (177,155 strings) */
    const char *syms[11] = {
        " ", "a", "A", "0", "!", "\n", "'",
        "\xC3\xA9",       /* U+00E9 e-acute (Ll) */
        "\xCC\x81",       /* U+0301 combining acute (Mn) */
        "\xC2\xA0",       /* U+00A0 NBSP (Zs) */
        "\xE2\x80\x94"    /* U+2014 em-dash (Pd) */
    };
    size_t sym_lens[11] = {1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3};
    uint8_t buf[32];
    for (int depth = 1; depth <= 5; depth++) {
        int idx[5] = {0, 0, 0, 0, 0};
        for (;;) {
            size_t n = 0;
            int pure_ascii = 1;
            for (int d = 0; d < depth; d++) {
                int sidx = idx[d];
                if (sidx >= 7) pure_ascii = 0;
                memcpy(buf + n, syms[sidx], sym_lens[sidx]);
                n += sym_lens[sidx];
            }
            if (!check_all_pieces(buf, n, pure_ascii)) return 20 + depth;
            int carry = depth - 1;
            while (carry >= 0) {
                idx[carry]++;
                if (idx[carry] < 11) break;
                idx[carry] = 0;
                carry--;
            }
            if (carry < 0) break;
        }
    }

    /* 3. Targeted adversarial UTF-8 & SWAR 8-byte word-boundary cases */
    const char *cases[] = {
        "1\xD9\xA3", "12\xD9\xA3", "123\xD9\xA3", "1234\xD9\xA3",
        "AB\xCC\x81" "C", " A\xCC\x81" "b", "don't they're we've I'll I'm he's she'd IT'S",
        "caf\xC3\xA9's", " word's\xCC\x81", " \xC3\x89" "cole \xC3\xBC" "ber",
        "!!!///\r\n", " ?!#/\n\xE2\x80\x94", "  \xC2\xA0\r\n  ",
        "a", "ab", "abcdefg", "abcdefgh", "abcdefghi", "abcdefghijklmno", "abcdefghijklmnop", "abcdefghijklmnopq",
        " a", " ab", " abcdefg", " abcdefgh", " abcdefghi", " abcdefghijklmno", " abcdefghijklmnop",
        " Abcdefgh", " ABCdefgh", " ABCDEFGHijklmno", " abcdefgh\xC3\xA9", " abcdefgh\xCC\x81",
        " abcdefg\xC3\xA9", " abcdefghi\xC3\xA9", " (abcdefgh)", " [abcdefgh]\n",
    };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        const uint8_t *s = (const uint8_t *)cases[k];
        size_t n = strlen(cases[k]);
        int pure_ascii = 1;
        for (size_t j = 0; j < n; j++) if (s[j] >= 0x80U) pure_ascii = 0;
        if (!check_all_pieces(s, n, pure_ascii)) return 30;
    }
    /* NUL byte inside punctuation */
    uint8_t nul_case[6] = {' ', '!', 0x00, '?', '\n', 'a'};
    if (!check_all_pieces(nul_case, sizeof(nul_case), 1)) return 31;

    /* 4. SWAR classify parity across all lanes, lengths 0..64, simple & complex flag tables, and NFC */
    hbpe_tokenizer_t tok_simple, tok_extra, tok_nfc;
    init_tok_with_added(&tok_simple, -1, HBPE_NORM_NONE);
    init_tok_with_added(&tok_extra, '@', HBPE_NORM_NONE);
    init_tok_with_added(&tok_nfc, -1, HBPE_NORM_NFC);
    hbpe_tokenizer_t *toks[3] = {&tok_simple, &tok_extra, &tok_nfc};

    /* Empty & NULL safe */
    if (hbpe_scan_row_classify(&tok_simple, NULL, 0) != 1) return 40;

    const char *injects[] = {
        "\x00", "<", "[", "@", "<eos>", "[INST]", "<nope>", "[nope]",
        "\xC3\xA9", "\xE2\x80\x99", "\xF0\x9F\x9A\x80",
        "e\xCC\x81", "\xFF", "\xC3", "\xC0\xAF", "\xED\xA0\x80"
    };
    size_t inj_lens[] = {1, 1, 1, 1, 5, 6, 6, 6, 2, 3, 4, 3, 1, 1, 2, 3};

    for (int ti = 0; ti < 3; ti++) {
        for (size_t total_len = 0; total_len <= 64; total_len++) {
            uint8_t row[80];
            memset(row, 'a', sizeof(row));
            int c_ref = ref_scan_classify_simple(toks[ti], row, total_len);
            int c_opt = hbpe_scan_row_classify(toks[ti], row, total_len);
            if (c_ref != c_opt) {
                fprintf(stderr, "FAIL classify clean ti=%d len=%zu ref=%d opt=%d\n", ti, total_len, c_ref, c_opt);
                return 41;
            }
            if (total_len == 0) continue;
            for (size_t ii = 0; ii < sizeof(injects) / sizeof(injects[0]); ii++) {
                size_t il = inj_lens[ii];
                if (il > total_len) continue;
                /* Test placement at start, every lane 0..15, mid, and end */
                size_t positions[20];
                size_t np = 0;
                for (size_t p = 0; p < 16 && p + il <= total_len; p++) positions[np++] = p;
                if (total_len >= il) positions[np++] = total_len - il;
                if (total_len > 32 && 31 + il <= total_len) positions[np++] = 31;
                if (total_len > 40 && 32 + il <= total_len) positions[np++] = 32;
                for (size_t pi = 0; pi < np; pi++) {
                    memset(row, 'x', total_len);
                    memcpy(row + positions[pi], injects[ii], il);
                    c_ref = ref_scan_classify_simple(toks[ti], row, total_len);
                    c_opt = hbpe_scan_row_classify(toks[ti], row, total_len);
                    if (c_ref != c_opt) {
                        fprintf(stderr, "FAIL classify inj ti=%d len=%zu ii=%zu pos=%zu ref=%d opt=%d\n",
                                ti, total_len, ii, positions[pi], c_ref, c_opt);
                        return 42;
                    }
                }
            }
        }
    }
    return 0;
}
"""
    _compile_and_run_c99(
        tmp_path,
        "test_pretok_parity",
        c_src,
        [_CSRC_DIR / "hbpe_pretok.c", _CSRC_DIR / "hbpe_pretok_utf8.c"],
        [str(lut_bin)],
    )


def test_pretok_and_snappy_compile_strict_c99_werror(tmp_path: Path) -> None:
    compiler = _find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")
    for src_name in ("hbpe_pretok.c", "hbpe_pretok_utf8.c", "hbpe_snappy.c"):
        obj = tmp_path / f"{src_name}.o"
        proc = subprocess.run(
            [
                compiler,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_CSRC_DIR}",
                "-c",
                str(_CSRC_DIR / src_name),
                "-o",
                str(obj),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{src_name} failed strict C99 compile:\n{proc.stderr}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
