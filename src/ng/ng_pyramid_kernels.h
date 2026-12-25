/* NCP1 prediction and coding for one compile-time edge (see ng_fixed.c).
 *
 * As in NCF1, a voxel is predicted by a weighted sum of decoded neighbours and
 * its residual is coded with a class chosen by the residuals around it. Two
 * things differ: 18 half-size voxels join the sum, and each of the eight
 * positions in a 2x2x2 cell has its own weights and thresholds. Within a row
 * only two positions alternate, so rows keep their SIMD form.
 * Samples are handled as signed bytes (value - 128). */
#pragma once
#include "ng_kernels.h"
#include "ng_pyramid.h"
#include "ng_symbol_mapping.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { PYR_D = NG_X, PYR_NEAR = VC_PYR_NEAR, PYR_IN = VC_PYR_INPUTS, PYR_K = VC_PYR_CLASSES, PYR_ACT = VC_PYR_ACTIVITY, PYR_BINS = 64,
       PYR_SPAN = PYR_D < 64 ? PYR_D : 64, PYR_VOXELS = PYR_D * PYR_D * PYR_D };
/* vcn_wasm_neon.h lacks some of the intrinsics used below; WebAssembly takes the C form there. */
#if VCN_HAVE_NEON && !defined(__wasm_simd128__)
#define PYR_NEON 1
#else
#define PYR_NEON 0
#endif
#if VCN_HAVE_AVX2
#define PYR_CLONE(name, args, call) \
    __attribute__((target("avx2"))) static void name##_avx2 args { name##_c call; } \
    static void name args { if (vcn_use_avx2()) name##_avx2 call; else name##_c call; }
#else
#define PYR_CLONE(name, args, call) static void name args { name##_c call; }
#endif

/* ---- the half-size copy, enlarged ---- */
/* Slices and rows stay half-size, columns are doubled; edges are repeated. */
enum { PYR_H = PYR_D / 2, PYR_HROW = PYR_D + 8, PYR_HSLICE = PYR_HROW * (PYR_H + 4), PYR_HALF_BYTES = PYR_HSLICE * (PYR_H + 4) };
static size_t pyr_half_at(int z, int y) { return (size_t)(z + 2) * PYR_HSLICE + (size_t)(y + 2) * PYR_HROW + 4; }
static int8_t *pyr_enlarge(const uint8_t *half)
{
    int8_t *u = malloc(PYR_HALF_BYTES);
    if (!u) return NULL;
    for (int z = -2; z < PYR_H + 2; ++z)
        for (int y = -2; y < PYR_H + 2; ++y) {
            const int cz = z < 0 ? 0 : z >= PYR_H ? PYR_H - 1 : z, cy = y < 0 ? 0 : y >= PYR_H ? PYR_H - 1 : y;
            const uint8_t *s = half + ((size_t)cz * PYR_H + cy) * PYR_H;
            int8_t *o = u + pyr_half_at(z, y);
            for (int x = 0; x < PYR_H; ++x) o[2 * x] = o[2 * x + 1] = (int8_t)(s[x] ^ 128);
            memset(o - 4, o[0], 4);
            memset(o + PYR_D, o[PYR_D - 1], 4);
        }
    return u;
}
/* The padded field before decoding: the enlarged copy stands in everywhere. */
static int8_t *pyr_field(const int8_t *u)
{
    int8_t *b = malloc(VCN_LC_NB);
    for (int z = -VCN_LC_ZP; b && z < PYR_D; ++z)
        for (int y = -VCN_LC_YP; y < PYR_D + VCN_LC_YP; ++y)
            memcpy(b + VCN_LC_IDX(z, y, -4), u + pyr_half_at(z >> 1, y >> 1) - 4, PYR_HROW);
    return b;
}
/* Input i of row (z, y), at column 0. */
static const int8_t *pyr_input(const int8_t *b, const int8_t *u, const vcn_lc_taps *t, int z, int y, int i)
{
    if (i < PYR_NEAR) return b + VCN_LC_IDX(z, y, 0) + t->off[i];
    i -= PYR_NEAR;
    return u + pyr_half_at((z >> 1) + i / 9, (y >> 1) + i / 3 % 3 - 1) + 2 * (i % 3 - 1);
}

/* ---- prediction of a row ---- */
/* Weights of the even and odd columns as signed bytes; a weight outside a
 * byte is split over several terms. The three voxels to the left are apart. */
typedef struct { int n; int16_t input[4 * PYR_IN]; int8_t w[4 * PYR_IN][16]; int16_t bias[2], left[3][2]; } pyr_plan;
static void pyr_make_plan(pyr_plan *p, const int32_t even[PYR_IN], const int32_t odd[PYR_IN])
{
    p->n = 0;
    for (int i = 3; i < PYR_IN - 1; ++i)
        for (int a = even[i], b = odd[i]; (a || b) && p->n < 4 * PYR_IN;) {
            const int c = a < -128 ? -128 : a > 127 ? 127 : a, d = b < -128 ? -128 : b > 127 ? 127 : b;
            for (int x = 0; x < 16; ++x) p->w[p->n][x] = (int8_t)(x & 1 ? d : c);
            p->input[p->n++] = (int16_t)i;
            a -= c; b -= d;
        }
    for (int j = 0; j < 3; ++j) p->left[j][0] = (int16_t)even[j], p->left[j][1] = (int16_t)odd[j];
    p->bias[0] = (int16_t)even[PYR_IN - 1];
    p->bias[1] = (int16_t)odd[PYR_IN - 1];
}
/* Everything but the three voxels to the left, modulo 2^16. */
VCN_INLINE void pyr_predict_c(const pyr_plan *p, const int8_t *const *in, uint16_t *restrict pre)
{
    for (int x0 = 0; x0 < PYR_D; x0 += PYR_SPAN) {
#if PYR_NEON
        int16x8_t a[PYR_SPAN / 8];
        const int16_t both[8] = {p->bias[0], p->bias[1], p->bias[0], p->bias[1], p->bias[0], p->bias[1], p->bias[0], p->bias[1]};
        for (int h = 0; h < PYR_SPAN / 8; ++h) a[h] = vld1q_s16(both);
        for (int i = 0; i < p->n; ++i) {
            const int8x16_t w = vld1q_s8(p->w[i]);
            for (int h = 0; h < PYR_SPAN / 16; ++h) {
                const int8x16_t s = vld1q_s8(in[i] + x0 + 16 * h);
                a[2 * h] = vmlal_s8(a[2 * h], vget_low_s8(w), vget_low_s8(s));
                a[2 * h + 1] = vmlal_high_s8(a[2 * h + 1], w, s);
            }
        }
        for (int h = 0; h < PYR_SPAN / 8; ++h) vst1q_s16((int16_t *)pre + x0 + 8 * h, a[h]);
#else
        uint16_t a[PYR_SPAN];
        for (int x = 0; x < PYR_SPAN; ++x) a[x] = (uint16_t)p->bias[x & 1];
        for (int i = 0; i < p->n; ++i)
            for (int c = 0; c < PYR_SPAN; c += 16)
                for (int x = 0; x < 16; ++x) a[c + x] = (uint16_t)(a[c + x] + (int16_t)p->w[i][x] * (int16_t)in[i][x0 + c + x]);
        memcpy(pre + x0, a, sizeof a);
#endif
    }
}
PYR_CLONE(pyr_predict, (const pyr_plan *p, const int8_t *const *in, uint16_t *restrict pre), (p, in, pre))

/* Activity (see ng_activity_vector.h), saturated to a byte, and its class. */
VCN_INLINE void pyr_classify_c(const uint8_t *e, const uint8_t (*t)[16], uint8_t *restrict act, uint8_t *restrict cls)
{
    const uint8_t *n = e - VCN_LC_RP, *nn = n - VCN_LC_RP, *u = e - VCN_LC_SP, *uu = u - VCN_LC_SP;
    for (int c = 0; c < PYR_D; c += 16) {
        uint8_t a[16], k[16] = {0};
        for (int j = 0; j < 16; ++j) {
            const int x = c + j;
            const uint16_t v = (uint16_t)(2 * n[x] + 2 * u[x] + n[x - 1] + n[x + 1] + u[x - 1] + u[x + 1] + u[x - VCN_LC_RP] + u[x + VCN_LC_RP] + nn[x] + uu[x]);
            a[j] = (uint8_t)(v < PYR_ACT ? v : PYR_ACT);
        }
        if (act) memcpy(act + c, a, 16);
        for (int q = 0; q < PYR_K - 1; ++q) for (int j = 0; j < 16; ++j) k[j] = (uint8_t)(k[j] + (a[j] > t[q][j]));
        memcpy(cls + c, k, 16);
    }
}
PYR_CLONE(pyr_classify, (const uint8_t *e, const uint8_t (*t)[16], uint8_t *restrict act, uint8_t *restrict cls), (e, t, act, cls))
static void pyr_thresholds(const vc_ng_pyramid_model *m, uint8_t t[4][PYR_K - 1][16])
{
    for (int k = 0; k < 4; ++k) for (int q = 0; q < PYR_K - 1; ++q) for (int x = 0; x < 16; ++x) t[k][q][x] = (uint8_t)m->threshold[2 * k + (x & 1)][q];
}

/* ---- decoder ---- */
/* Up to 32 independent rows, one per lane: add the voxels to the left, round,
 * add the residual. `sym` and `out` are [column][lane]. */
typedef struct { int16_t w[2][3][32], last[3][32]; } pyr_lanes;
VCN_INLINE void pyr_rebuild_c(int lanes, const uint16_t (*restrict pre)[32], const uint8_t (*restrict sym)[32], pyr_lanes *restrict l, uint8_t (*restrict out)[32])
{
#if PYR_NEON
    for (int j = 0; j < lanes; j += 8) {
        int16x8_t p0 = vld1q_s16(l->last[0] + j), p1 = vld1q_s16(l->last[1] + j), p2 = vld1q_s16(l->last[2] + j), w[2][3];
        for (int k = 0; k < 6; ++k) w[k / 3][k % 3] = vld1q_s16(l->w[k / 3][k % 3] + j);
        for (int x = 0; x < PYR_D; ++x) {
            const int16x8_t *c = w[x & 1];
            const int16x8_t q = vmlaq_s16(vmlaq_s16(vmlaq_s16(vreinterpretq_s16_u16(vld1q_u16(pre[x] + j)), c[2], p2), c[1], p1), c[0], p0);
            const uint8x8_t s = vld1_u8(sym[x] + j);
            const int8x8_t r = veor_s8(vreinterpret_s8_u8(vshr_n_u8(s, 1)), vneg_s8(vreinterpret_s8_u8(vand_u8(s, vdup_n_u8(1)))));
            const int8x8_t f = vshr_n_s8(vmovn_s16(q), 7), v = vadd_s8(vrshrn_n_s16(q, 8), vsub_s8(veor_s8(r, f), f));
            vst1_u8(out[x] + j, vreinterpret_u8_s8(v));
            p2 = p1; p1 = p0; p0 = vmovl_s8(v);
        }
    }
#else
    (void)lanes;
    for (int x = 0; x < PYR_D; ++x)
        for (int j = 0; j < 32; ++j) {
            const int16_t q = (int16_t)(pre[x][j] + (uint32_t)(l->w[x & 1][0][j] * l->last[0][j]) + (uint32_t)(l->w[x & 1][1][j] * l->last[1][j]) + (uint32_t)(l->w[x & 1][2][j] * l->last[2][j]));
            const int16_t r = (int16_t)((sym[x][j] >> 1) ^ -(sym[x][j] & 1)), f = (int16_t)-(q >> 7 & 1);
            const int16_t v = (int16_t)(((uint16_t)(q + 128) >> 8) + ((r ^ f) - f));
            out[x][j] = (uint8_t)v;
            l->last[2][j] = l->last[1][j]; l->last[1][j] = l->last[0][j]; l->last[0][j] = (int8_t)(uint8_t)v;
        }
#endif
}
PYR_CLONE(pyr_rebuild, (int lanes, const uint16_t (*restrict pre)[32], const uint8_t (*restrict sym)[32], pyr_lanes *restrict l, uint8_t (*restrict out)[32]), (lanes, pre, sym, l, out))

static void pyr_symbols(int n, const uint8_t *cls, vcn_lc_dec *d, uint8_t *sym)
{
#if VCN_HAVE_AVX2
    if (vcn_use_avx2()) { vcn_lc_syms_gather_avx2(n, cls, d, sym); return; }
#elif VCN_HAVE_NEON
    vcn_lc_syms_neon(n, cls, d, sym); return;
#endif
    vcn_lc_syms_c(n, cls, d, sym);
}
/* rows to lanes and back; `rows` counts up to a multiple of 16 */
static void pyr_to_lanes(int rows, const uint16_t (*pre)[PYR_D], const uint8_t (*sym)[PYR_D], uint16_t (*lpre)[32], uint8_t (*lsym)[32])
{
#if VCN_HAVE_AVX2
    if (vcn_use_avx2()) { vcn_lc_tr_a(rows, pre, lpre); vcn_lc_tr_y(rows, sym, lsym); return; }
#elif VCN_HAVE_NEON
    vcn_lc_tr_a_neon(rows, pre, lpre);
    for (int j = 0; j < rows; j += 16) for (int x = 0; x < PYR_D; x += 16) {
        uint8x16_t o[16];
        vcn_lc_tr16_neon(sym[j] + x, PYR_D, o);
        for (int c = 0; c < 16; ++c) vst1q_u8(lsym[x + c] + j, o[c]);
    }
    return;
#endif
    for (int j = 0; j < rows; ++j) for (int x = 0; x < PYR_D; ++x) lpre[x][j] = pre[j][x], lsym[x][j] = sym[j][x];
}
static void pyr_to_rows(int rows, const uint8_t (*v)[32], uint8_t *const *out)
{
#if VCN_HAVE_AVX2
    if (vcn_use_avx2()) { vcn_lc_tr_v(rows, v, out); return; }
#elif VCN_HAVE_NEON
    vcn_lc_tr_v_neon(rows, v, out); return;
#endif
    for (int j = 0; j < rows; ++j) for (int x = 0; x < PYR_D; ++x) out[j][x] = v[x][j];
}
typedef struct {
    _Alignas(32) uint16_t pre[32][PYR_D], lpre[PYR_D][32];
    uint8_t cls[32][PYR_D], sym[32][PYR_D], lsym[PYR_D][32], v[PYR_D][32], t[4][PYR_K - 1][16];
    pyr_plan plan[4];
    pyr_lanes lanes;
    vc_ng_pyramid_model m;
    uint32_t table[PYR_K << VCN_LC_TB];
} pyr_decoder;

int NG_FIXED_NAME(_pyramid_decode)(const uint8_t *src, size_t header, size_t size, const uint8_t *half, uint8_t *out)
{
    if (size < header || size - header < 4 * VCN_LC_NS) return -1;
    int rc = -1;
    int8_t *u = pyr_enlarge(half), *b = u ? pyr_field(u) : NULL;
    uint8_t *e = calloc(VCN_LC_NB, 1);
    pyr_decoder *s = calloc(1, sizeof *s);
    vcn_lc_taps taps;
    vcn_lc_sched sc = {0, NULL, NULL};
    vcn_lc_build(&taps, 3, 3, 2);
    if (!b || !e || !s || !vc_ng_pyramid_header_read(src, header, &s->m) || vcn_lc_mksched(vcn_lc_delta(&taps), &sc)) goto done;
    pyr_thresholds(&s->m, s->t);
    for (int k = 0; k < 4; ++k) pyr_make_plan(&s->plan[k], s->m.weight[2 * k], s->m.weight[2 * k + 1]);
    for (unsigned k = 0; k < PYR_K; ++k)
        for (uint32_t v = 0, cum = 0; v < 256; ++v)
            for (uint32_t j = 0, f = s->m.freq[k][v]; j < f; ++j) s->table[(k << VCN_LC_TB) + cum++] = v | (f - 1) << 8 | j << 20;
    vcn_lc_dec dec = {s->table, src + header + 4 * VCN_LC_NS, src + size, 0, VCN_LC_TB, {0}};
    for (int k = 0; k < VCN_LC_NS; ++k) dec.S[k] = vcn_rd32(src + header + 4 * k);
    for (int g = 0; g < sc.ng; ++g) {
        const int n = sc.n[g], rows = (n + 15) & ~15;
        uint8_t *v[32];
        for (int j = 0; j < n; ++j) {
            const int z = sc.row[g][j] / PYR_D, y = sc.row[g][j] % PYR_D;
            const pyr_plan *p = &s->plan[(z & 1) * 2 + (y & 1)];
            const int8_t *in[4 * PYR_IN];
            for (int i = 0; i < p->n; ++i) in[i] = pyr_input(b, u, &taps, z, y, p->input[i]);
            pyr_predict(p, in, s->pre[j]);
            vcn_lc_row_begin(e, z, y, 0);
            pyr_classify(e + VCN_LC_IDX(z, y, 0), s->t[(z & 1) * 2 + (y & 1)], NULL, s->cls[j]);
            v[j] = (uint8_t *)b + VCN_LC_IDX(z, y, 0);
            for (int c = 0; c < 3; ++c) {
                s->lanes.last[c][j] = (int8_t)v[j][-1 - c];
                s->lanes.w[0][c][j] = p->left[c][0]; s->lanes.w[1][c][j] = p->left[c][1];
            }
        }
        pyr_symbols(n * PYR_D, s->cls[0], &dec, s->sym[0]);
        pyr_to_lanes(rows, s->pre, s->sym, s->lpre, s->lsym);
        pyr_rebuild(rows, s->lpre, s->lsym, &s->lanes, s->v);
        pyr_to_rows(n, s->v, v);
        for (int j = 0; j < n; ++j) {
            const int z = sc.row[g][j] / PYR_D, y = sc.row[g][j] % PYR_D;
            uint8_t *o = out + (size_t)sc.row[g][j] * PYR_D, *er = e + VCN_LC_IDX(z, y, 0);
            for (int x = 0; x < PYR_D; ++x) o[x] = v[j][x] ^ 128;
            for (int x = 0; x < PYR_D; ++x) er[x] = (uint8_t)((s->sym[j][x] >> 1) + (s->sym[j][x] & 1));
            vcn_lc_row_end(e, z, y);
        }
    }
    if (dec.over || dec.p != dec.end) goto done;
    for (int k = 0; k < VCN_LC_NS; ++k) if (dec.S[k] != VCN_LC_RL) goto done;
    rc = 0;
done:
    free(u); free(b); free(e); free(s); free(sc.row); free(sc.n);
    return rc;
}
#include "ng_pyramid_fit.h"
