/* NCP1: one cubic uint8 field coded with the help of its half-size copy.
 * This file holds the frame, its header and the choice between NCP1 and the
 * ordinary NCF1 frame; ng_pyramid_kernels.h holds prediction and coding. */
#include "ng_pyramid.h"
#include "ng_frame.h"
#include <stdlib.h>
#include <string.h>

/* ---- header: adaptive binary range coder ---- */
typedef struct { uint8_t *p; size_t n, cap; uint64_t low; uint32_t range; uint8_t cache; uint64_t held; int ok; } writer;
typedef struct { const uint8_t *p, *end; uint32_t range, code; size_t over; } rdr;
typedef struct { writer *w; rdr *r; } coder; /* one of the two is set */

static void put_byte(writer *w, uint8_t v) { if (w->n < w->cap) w->p[w->n++] = v; else w->ok = 0; }
static void shift_low(writer *w)
{
    if ((uint32_t)w->low < 0xFF000000u || w->low >> 32) {
        uint8_t carry = (uint8_t)(w->low >> 32), v = w->cache;
        do { put_byte(w, (uint8_t)(v + carry)); v = 0xFF; } while (--w->held);
        w->cache = (uint8_t)(w->low >> 24);
    }
    ++w->held;
    w->low = (w->low & 0x00FFFFFFu) << 8;
}
static uint8_t get_byte(rdr *r) { if (r->p < r->end) return *r->p++; ++r->over; return 0; }
static unsigned bit(coder *c, uint16_t *prob, unsigned v)
{
    uint32_t range = c->w ? c->w->range : c->r->range, bound = (range >> 12) * *prob;
    if (c->r) v = c->r->code >= bound;
    if (!v) { range = bound; *prob = (uint16_t)(*prob + ((4096 - *prob) >> 4)); }
    else {
        range -= bound; *prob = (uint16_t)(*prob - (*prob >> 4));
        if (c->w) c->w->low += bound; else c->r->code -= bound;
    }
    while (range < 1u << 24) {
        range <<= 8;
        if (c->w) shift_low(c->w); else c->r->code = c->r->code << 8 | get_byte(c->r);
    }
    if (c->w) c->w->range = range; else c->r->range = range;
    return v;
}
typedef struct { uint16_t len[18], top[18], flat; } number; /* Elias-gamma with adaptive length */
static unsigned value(coder *c, number *m, unsigned v)
{
    unsigned n = 0, x = 1;
    if (c->w) while ((v + 1) >> (n + 1)) ++n;
    unsigned k = 0;
    while (k < 17 && bit(c, &m->len[k], k < n)) ++k;
    n = k;
    for (unsigned i = n; i-- > 0;) {
        uint16_t half = 2048;
        x = x << 1 | bit(c, i + 1 == n ? &m->top[n] : &half, ((v + 1) >> i) & 1);
    }
    return x - 1;
}
static void reset(void *p, size_t bytes) { uint16_t *q = p; for (size_t i = 0; i < bytes / 2; ++i) q[i] = 2048; }

static int walk(coder *c, vc_ng_pyramid_model *m)
{
    uint16_t zero[4][3], sign[4];
    number mag[4][3], step, count, freq[14];
    reset(zero, sizeof zero); reset(sign, sizeof sign); reset(mag, sizeof mag);
    reset(&step, sizeof step); reset(&count, sizeof count); reset(freq, sizeof freq);
    for (int i = 0; i < VC_PYR_INPUTS; ++i) {
        int g = i < 24 ? 0 : i < 73 ? 1 : i < VC_PYR_NEAR ? 2 : 3, seen = 0;
        for (int k = 0; k < 8; ++k) {
            int32_t w = m->weight[k][i];
            unsigned ctx = seen > 1 ? 2 : (unsigned)seen;
            if (!bit(c, &zero[g][ctx], w != 0)) { m->weight[k][i] = 0; continue; }
            ++seen;
            unsigned neg = bit(c, &sign[g], w < 0), a = value(c, &mag[g][ctx], (unsigned)(w < 0 ? -w : w) - 1) + 1;
            if (a > 32767u + neg) return 0;
            m->weight[k][i] = neg ? -(int32_t)a : (int32_t)a;
        }
    }
    for (int k = 0; k < 8; ++k)
        for (int j = 0; j < VC_PYR_CLASSES - 1; ++j) {
            unsigned prev = j ? m->threshold[k][j - 1] : 0, t = prev + value(c, &step, m->threshold[k][j] - prev);
            if (t >= VC_PYR_ACTIVITY) return 0;
            m->threshold[k][j] = (uint16_t)t;
        }
    for (int k = 0; k < VC_PYR_CLASSES; ++k) {
        unsigned used = 256, left = 4096u, near = 13;
        if (c->w) while (used > 1 && !m->freq[k][used - 1]) --used;
        used = value(c, &count, used - 1) + 1;
        if (used > 256) return 0;
        for (unsigned s = 0; s < 256; ++s) {
            if (s >= used) { m->freq[k][s] = 0; continue; }
            unsigned f = s + 1 == used ? left : value(c, &freq[near], m->freq[k][s]);
            if (f > left) return 0;
            left -= f; m->freq[k][s] = (uint16_t)f;
            for (near = 0; f >> near; ++near) {}
            if (near > 12) near = 12;
        }
        if (left) return 0;
    }
    return 1;
}

int vc_ng_pyramid_header_write(vc_ng_pyramid_model *m, uint8_t *out, size_t cap, size_t *size)
{
    writer w = {out, 0, cap, 0, 0xFFFFFFFFu, 0, 1, 1};
    coder c = {&w, NULL};
    if (!walk(&c, m)) return 0;
    for (int i = 0; i < 5; ++i) shift_low(&w);
    *size = w.n;
    return w.ok;
}
int vc_ng_pyramid_header_read(const uint8_t *src, size_t size, vc_ng_pyramid_model *m)
{
    rdr r = {src, src + size, 0xFFFFFFFFu, 0, 0};
    coder c = {NULL, &r};
    for (int i = 0; i < 5; ++i) r.code = r.code << 8 | get_byte(&r);
    return walk(&c, m) && !r.over;
}

/* Identifies the half-size copy, so that a wrong one is refused. */
static uint32_t checksum(const uint8_t *p, size_t n)
{
    uint64_t h = 0x9E3779B97F4A7C15u ^ n;
    for (size_t i = 0; i < n; i += 8) {
        uint64_t v = 0;
        for (int k = 0; k < 8; ++k) v |= (uint64_t)p[i + k] << (8 * k);
        h = (h ^ v) * 0xFF51AFD7ED558CCDu;
        h ^= h >> 32;
    }
    return (uint32_t)h;
}

#define VC_PYR_CASES(CALL) switch (edge) { case 32: CALL(32); case 64: CALL(64); case 128: CALL(128); case 256: CALL(256); default: return -1; }
enum { PREFIX = 12 }; /* magic, version, edge / 32, header bytes, checksum */

unsigned vc_ng_pyramid_edge(const uint8_t *src, size_t size)
{
    if (!src || size < PREFIX || memcmp(src, "NCP1", 4) || src[4] != 1) return 0;
    return src[5] == 1 || src[5] == 2 || src[5] == 4 || src[5] == 8 ? 32u * src[5] : 0;
}
int vc_ng_pyramid_encode(const uint8_t *src, const uint8_t *half, unsigned edge, const vc_ng_pyramid_tuning *tune, uint8_t *out, size_t cap, size_t *size)
{
    if (!src || !half || !tune || !out || !size || cap < PREFIX) return -1;
    const uint32_t sum = checksum(half, (size_t)edge * edge * edge / 8);
    memcpy(out, "NCP1", 4); out[4] = 1; out[5] = (uint8_t)(edge / 32);
    for (int k = 0; k < 4; ++k) out[8 + k] = (uint8_t)(sum >> (8 * k));
    size_t header = 0, n = 0;
#define CALL(d) if (ng_fixed##d##_pyramid_encode(src, half, tune, out + PREFIX, cap - PREFIX, &header, &n)) return -1; break
    VC_PYR_CASES(CALL)
#undef CALL
    if (header > 65535) return -1;
    out[6] = (uint8_t)header; out[7] = (uint8_t)(header >> 8);
    *size = PREFIX + n;
    return 0;
}
int vc_ng_pyramid_decode(const uint8_t *src, size_t size, const uint8_t *half, uint8_t *out, size_t cap)
{
    const unsigned edge = vc_ng_pyramid_edge(src, size);
    if (!edge || !half || !out) return -1;
    const size_t header = src[6] | (size_t)src[7] << 8;
    if (cap != (size_t)edge * edge * edge || header > size - PREFIX) return -1;
    uint32_t sum = checksum(half, cap / 8);
    for (int k = 0; k < 4; ++k) if (src[8 + k] != (uint8_t)(sum >> (8 * k))) return -2;
#define CALL(d) return ng_fixed##d##_pyramid_decode(src + PREFIX, header, size - PREFIX, half, out)
    VC_PYR_CASES(CALL)
#undef CALL
}
