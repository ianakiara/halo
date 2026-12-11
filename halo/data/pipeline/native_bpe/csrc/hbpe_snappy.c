#include "hbpe_common.h"

static inline uint32_t snappy_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int hbpe_snappy_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t expected_out_len) {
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

    if ((size_t)(in_end - ip) >= 20U && expected_out_len >= 16U) {
        const uint8_t *fast_in_end = in_end - 20U;
        uint8_t *fast_out_end = out_end - 16U;
        while (ip <= fast_in_end && op <= fast_out_end) {
            uint8_t tag = *ip++;
            uint8_t et = tag & 0x03U;
            if (et == 0U) {
                uint32_t lm1 = (uint32_t)(tag >> 2);
                if (lm1 < 16U) {
                    size_t lit_len = (size_t)lm1 + 1U;
                    memcpy(op, ip, 16U);
                    ip += lit_len;
                    op += lit_len;
                    continue;
                }
                size_t lit_len = 0;
                if (lm1 < 60U) {
                    lit_len = (size_t)lm1 + 1U;
                } else {
                    size_t extra = (size_t)(lm1 - 59U);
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
                continue;
            }
            size_t copy_len = 0;
            size_t offset = 0;
            if (et != 3U) {
                uint32_t raw = snappy_read_le32(ip);
                uint32_t is2 = (uint32_t)(et - 1U);
                copy_len = is2 ? ((size_t)(tag >> 2) + 1U) : ((size_t)((tag >> 2) & 0x07U) + 4U);
                size_t off_hi = is2 ? 0U : ((size_t)(tag & 0xE0U) << 3);
                uint32_t mask = is2 ? 0xFFFFU : 0xFFU;
                offset = off_hi | (size_t)(raw & mask);
                ip += 1U + is2;
            } else {
                copy_len = (size_t)(tag >> 2) + 1U;
                offset = (size_t)snappy_read_le32(ip);
                ip += 4;
            }
            if ((size_t)(offset - 1U) >= (size_t)(op - out)) return 0;
            if (copy_len <= 16U && offset >= 16U) {
                memcpy(op, op - offset, 16U);
                op += copy_len;
                continue;
            }
            if (copy_len <= 16U && offset >= 8U) {
                memcpy(op, op - offset, 8U);
                memcpy(op + 8, op + 8 - offset, 8U);
                op += copy_len;
                continue;
            }
            if (copy_len > (size_t)(out_end - op)) return 0;
            if (offset >= copy_len) {
                memcpy(op, op - offset, copy_len);
                op += copy_len;
            } else if (offset == 1) {
                memset(op, op[-1], copy_len);
                op += copy_len;
            } else {
                const uint8_t *src = op - offset;
                for (size_t k = 0; k < copy_len; k++) op[k] = src[k];
                op += copy_len;
            }
        }
    }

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
            size_t copy_len = 0;
            size_t offset = 0;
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
                offset = (size_t)snappy_read_le32(ip);
                ip += 4;
            }
            if (offset == 0 || offset > (size_t)(op - out) || copy_len > (size_t)(out_end - op)) return 0;
            if (offset >= copy_len) {
                memcpy(op, op - offset, copy_len);
                op += copy_len;
            } else if (offset == 1) {
                memset(op, op[-1], copy_len);
                op += copy_len;
            } else {
                const uint8_t *src = op - offset;
                for (size_t k = 0; k < copy_len; k++) op[k] = src[k];
                op += copy_len;
            }
        }
    }
    return (op == out_end) ? 1 : 0;
}
