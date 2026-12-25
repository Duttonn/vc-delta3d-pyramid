/* NCP1 encoder: weights, classes, frame body. Included by ng_pyramid_kernels.h. */
#pragma once

/* ---- weights ---- */
/* One least-squares problem: I is the inverse of the normal matrix of the
 * inputs still in use, w their weights, sse the remaining squared error. */
typedef struct { double G[PYR_IN][PYR_IN], I[PYR_IN][PYR_IN], c[PYR_IN], w[PYR_IN], sse; int on[PYR_IN]; } pyr_problem;
static double pyr_bits(double q) /* header bits of a weight in 1/256 */
{
    double bits = 3;
    if (q < 0) q = -q;
    if (q < 1) return 1.3;
    for (int v = (int)q; v > 1; v >>= 1) ++bits;
    return bits;
}
static int pyr_solve(pyr_problem *p, double yy)
{
    double trace = 0;
    for (int i = 0; i < PYR_IN; ++i) trace += p->G[i][i];
    memcpy(p->I, p->G, sizeof p->I);
    for (int i = 0; i < PYR_IN; ++i) p->I[i][i] += 1e-7 * trace / PYR_IN + 1e-3;
    for (int k = 0; k < PYR_IN; ++k) { /* symmetric sweeps of the lower triangle give -inverse */
        const double d = p->I[k][k];
        double col[PYR_IN];
        if (!(d > 0)) return 0;
        for (int i = 0; i < PYR_IN; ++i) col[i] = i < k ? p->I[k][i] : p->I[i][k];
        for (int i = 0; i < PYR_IN; ++i) {
            const double f = col[i] / d;
            if (i != k) for (int j = 0; j <= i; ++j) p->I[i][j] -= f * col[j];
        }
        for (int i = 0; i < PYR_IN; ++i) *(i < k ? &p->I[k][i] : &p->I[i][k]) = i == k ? -1 / d : col[i] / d;
    }
    for (int i = 0; i < PYR_IN; ++i) for (int j = 0; j <= i; ++j) p->I[i][j] = p->I[j][i] = -p->I[i][j];
    p->sse = yy;
    for (int i = 0; i < PYR_IN; ++i) {
        p->on[i] = 1; p->w[i] = 0;
        for (int j = 0; j < PYR_IN; ++j) p->w[i] += p->I[i][j] * p->c[j];
        p->sse -= p->w[i] * p->c[i];
    }
    if (p->sse < 1e-3 * PYR_VOXELS / 8) p->sse = 1e-3 * PYR_VOXELS / 8;
    return 1;
}
static const double pyr_nats = PYR_VOXELS / 8 / (2 * 0.69314718055994531); /* bits per unit of log(sse) */
static double pyr_loss(const pyr_problem *p, int i) /* payload bits lost minus header bits saved without input i */
{
    return pyr_nats * log1p(p->w[i] * p->w[i] / p->I[i][i] / p->sse) - pyr_bits(rint(p->w[i] * 256)) + 1.3;
}
static void pyr_drop(pyr_problem *p, int i)
{
    const double d = p->I[i][i], w = p->w[i];
    double row[PYR_IN];
    memcpy(row, p->I[i], sizeof row);
    p->sse += w * w / d;
    for (int r = 0; r < PYR_IN; ++r) if (p->on[r] && r != i) {
        const double f = p->I[r][i] / d;
        p->w[r] -= f * w;
        for (int k = 0; k < PYR_IN; ++k) p->I[r][k] -= f * row[k];
    }
    p->on[i] = 0; p->w[i] = 0;
}
/* The two positions of a row share the decoding cost of an input. */
static void pyr_prune(pyr_problem *p, double tap_bits)
{
    double loss[2][PYR_IN];
    for (;;) {
        double best = 0; int at = -1, which = 0;
        for (int k = 0; k < 2; ++k) for (int i = 0; i < PYR_IN; ++i) loss[k][i] = p[k].on[i] ? pyr_loss(&p[k], i) : 0;
        for (int i = 0; i < PYR_IN; ++i) {
            const double tap = i < PYR_IN - 1 ? tap_bits : 0;
            const int both = p[0].on[i] && p[1].on[i];
            if (both && loss[0][i] + loss[1][i] - tap < best) best = loss[0][i] + loss[1][i] - tap, at = i, which = 3;
            for (int k = 0; k < 2; ++k) {
                const double v = loss[k][i] - (both ? 0 : tap);
                if (p[k].on[i] && v < best) best = v, at = i, which = 1 << k;
            }
        }
        if (at < 0) return;
        for (int k = 0; k < 2; ++k) if (which >> k & 1) pyr_drop(&p[k], at);
    }
}
/* Round to 1/256, then take single steps while they save bits. */
static void pyr_round(const pyr_problem *p, int32_t out[PYR_IN])
{
    double q[PYR_IN], g[PYR_IN] = {0}, up[PYR_IN], down[PYR_IN];
    const double lam = pyr_nats / p->sse;
    for (int i = 0; i < PYR_IN; ++i) q[i] = rint(p->w[i] * 256);
    for (int j = 0; j < PYR_IN; ++j) { const double d = q[j] / 256 - p->w[j]; for (int i = 0; i < PYR_IN; ++i) g[i] += p->G[j][i] * d; }
    for (int i = 0; i < PYR_IN; ++i) up[i] = pyr_bits(q[i] + 1) - pyr_bits(q[i]), down[i] = pyr_bits(q[i] - 1) - pyr_bits(q[i]);
    for (int it = 0; it < 40 * PYR_IN; ++it) {
        double best = -.05, step = 0; int at = -1;
        for (int i = 0; i < PYR_IN; ++i) if (p->on[i]) {
            const double a = lam * g[i] / 128, c = lam * p->G[i][i] / 65536;
            if (c + a + up[i] < best) best = c + a + up[i], at = i, step = 1;
            if (c - a + down[i] < best) best = c - a + down[i], at = i, step = -1;
        }
        if (at < 0) break;
        q[at] += step;
        up[at] = pyr_bits(q[at] + 1) - pyr_bits(q[at]); down[at] = pyr_bits(q[at] - 1) - pyr_bits(q[at]);
        for (int j = 0; j < PYR_IN; ++j) g[j] += step / 256 * p->G[at][j];
    }
    for (int i = 0; i < PYR_IN; ++i) out[i] = (int32_t)(q[i] < -32767 ? -32767 : q[i] > 32767 ? 32767 : q[i]);
}
enum { PYR_BATCH = 512, PYR_VARS = PYR_IN + 1 }; /* inputs, then the voxel itself */
VCN_INLINE void pyr_products_c(const int8_t (*restrict v)[PYR_BATCH], int32_t (*restrict sum)[PYR_VARS + 3])
{
    for (int i = 0; i < PYR_VARS; ++i) for (int j = 0; j <= i; j += 4) { /* four at a time: one load of v[i] */
        const int8_t *a = v[i], *b0 = v[j], *b1 = v[j + 1 < PYR_VARS ? j + 1 : j], *b2 = v[j + 2 < PYR_VARS ? j + 2 : j], *b3 = v[j + 3 < PYR_VARS ? j + 3 : j];
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int x = 0; x < PYR_BATCH; ++x) { s0 += a[x] * b0[x]; s1 += a[x] * b1[x]; s2 += a[x] * b2[x]; s3 += a[x] * b3[x]; }
        sum[i][j] += s0; sum[i][j + 1] += s1; sum[i][j + 2] += s2; sum[i][j + 3] += s3;
    }
}
PYR_CLONE(pyr_products, (const int8_t (*restrict v)[PYR_BATCH], int32_t (*restrict sum)[PYR_VARS + 3]), (v, sum))
static int pyr_fit(const int8_t *b, const int8_t *u, const vcn_lc_taps *t, const vc_ng_pyramid_tuning *tune, vc_ng_pyramid_model *m)
{
    struct { int8_t v[PYR_VARS][PYR_BATCH]; int32_t sum[PYR_VARS][PYR_VARS + 3]; pyr_problem p[2]; } *s = malloc(sizeof *s);
    int ok = 0;
    if (!s) return 0;
    for (int k = 0; k < 8; ++k) {
        double S[PYR_VARS][PYR_VARS] = {{0}};
        int n = 0, rows = 0;
        memset(s->sum, 0, sizeof s->sum);
        for (int z = k >> 2; z < PYR_D; z += 2) for (int y = k >> 1 & 1; y < PYR_D; y += 2) {
            if (((z >> 1) + 3 * (y >> 1)) % tune->step == 0) {
                for (int i = 0; i < PYR_VARS; ++i) {
                    const int8_t *in = i == PYR_IN ? b + VCN_LC_IDX(z, y, 0) : i == PYR_IN - 1 ? NULL : pyr_input(b, u, t, z, y, i);
                    for (int x = 0; x < PYR_H; ++x) s->v[i][n + x] = in ? in[2 * x + (k & 1)] : 64;
                }
                n += PYR_H; ++rows;
            }
            const int last = z + 2 >= PYR_D && y + 2 >= PYR_D;
            if (last) for (int i = 0; i < PYR_VARS; ++i) memset(s->v[i] + n, 0, (size_t)(PYR_BATCH - n));
            if (n == PYR_BATCH || last) { pyr_products(s->v, s->sum); n = 0; }
            if (last || rows * PYR_H % 65536 == 0) { /* sums stay below 2^31 */
                for (int i = 0; i < PYR_VARS; ++i) for (int j = 0; j <= i; ++j) S[i][j] += s->sum[i][j];
                memset(s->sum, 0, sizeof s->sum);
            }
        }
        pyr_problem *p = &s->p[k & 1];
        const double f = PYR_VOXELS / 8. / ((double)rows * PYR_H); /* scale to all voxels; the constant was 64 */
        for (int i = 0; i < PYR_IN; ++i) {
            const double a = i == PYR_IN - 1 ? f / 64 : f;
            p->c[i] = a * S[PYR_IN][i];
            for (int j = 0; j <= i; ++j) p->G[i][j] = p->G[j][i] = (j == PYR_IN - 1 ? a / 64 : a) * S[i][j];
        }
        if (!pyr_solve(p, f * S[PYR_IN][PYR_IN])) goto done;
        if (k & 1) {
            pyr_prune(s->p, tune->tap_bits);
            pyr_round(&s->p[0], m->weight[k - 1]);
            pyr_round(&s->p[1], m->weight[k]);
        }
    }
    ok = 1;
done:
    free(s);
    return ok;
}

/* ---- classes ---- */
static double pyr_table_cost(const uint32_t *h, int symbols, const float *lg) /* payload and table bits */
{
    uint32_t n = 0;
    for (int s = 0; s < symbols; ++s) n += h[s];
    if (!n) return 8;
    float bits = 0; int side = 0;
    const float r = 4096.f / (float)n;
    for (int s = 0; s < symbols; ++s)
        if (h[s]) {
            int f = (int)((float)h[s] * r + .5f);
            f = f < 1 ? 1 : f > 4096 ? 4096 : f;
            bits += (float)h[s] * (12.f - lg[f]);
            side += f < 16 ? 3 : 3 + (int)lg[f];
        } else if (s && h[s - 1]) side += 2;
    return bits + side;
}
typedef struct { double key; uint32_t n; uint8_t act, pos; } pyr_level;
static int pyr_by_key(const void *a, const void *b)
{
    const pyr_level *x = a, *y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return (x->pos << 8 | x->act) - (y->pos << 8 | y->act);
}
/* Rank all (position, activity) pairs by the mean error they announce, cut the
 * ranking into 64 equal parts, then into 16 classes by dynamic programming. */
static int pyr_classes(const uint8_t *sym, const uint8_t *act, vc_ng_pyramid_model *m)
{
    enum { A = PYR_ACT + 1 };
    typedef struct { uint32_t n[8][A], sum[8][A], h[PYR_BINS][256], t[256]; pyr_level lv[8 * A]; uint8_t bin[8][A];
        double cost[PYR_BINS][PYR_BINS + 1], best[PYR_K + 1][PYR_BINS + 1]; int from[PYR_K + 1][PYR_BINS + 1]; float lg[4097]; } work;
    work *w = calloc(1, sizeof *w);
    int count = 0, symbols = 0, cut[PYR_K + 1];
    double seen = 0;
    if (!w) return 0;
    for (int i = 1; i <= 4096; ++i) w->lg[i] = log2f((float)i);
    for (int z = 0, i = 0; z < PYR_D; ++z) for (int y = 0; y < PYR_D; ++y) for (int x = 0; x < PYR_D; ++x, ++i) {
        const int k = (z & 1) * 4 + (y & 1) * 2 + (x & 1);
        ++w->n[k][act[i]]; w->sum[k][act[i]] += (sym[i] + 1u) >> 1;
        if (sym[i] >= symbols) symbols = sym[i] + 1;
    }
    for (int k = 0; k < 8; ++k) { /* pool neighbours until the mean error grows with the activity */
        struct { double s, n; int c; } st[A]; int top = 0;
        for (int a = 0; a < A; ++a) {
            st[top].s = w->sum[k][a]; st[top].n = w->n[k][a]; st[top++].c = 1;
            for (; top > 1 && (!st[top - 1].n || st[top - 2].s * st[top - 1].n >= st[top - 1].s * st[top - 2].n); --top)
                st[top - 2].s += st[top - 1].s, st[top - 2].n += st[top - 1].n, st[top - 2].c += st[top - 1].c;
        }
        for (int i = 0, a = 0; i < top; ++i) for (int j = 0; j < st[i].c; ++j, ++a)
            w->lv[count++] = (pyr_level){st[i].n ? st[i].s / st[i].n : 0, w->n[k][a], (uint8_t)a, (uint8_t)k};
    }
    qsort(w->lv, (size_t)count, sizeof *w->lv, pyr_by_key);
    for (int i = 0; i < count; ++i) {
        const int q = (int)((seen + w->lv[i].n * .5) * PYR_BINS / PYR_VOXELS);
        w->bin[w->lv[i].pos][w->lv[i].act] = (uint8_t)(q < PYR_BINS ? q : PYR_BINS - 1);
        seen += w->lv[i].n;
    }
    for (int z = 0, i = 0; z < PYR_D; ++z) for (int y = 0; y < PYR_D; ++y) for (int x = 0; x < PYR_D; ++x, ++i)
        ++w->h[w->bin[(z & 1) * 4 + (y & 1) * 2 + (x & 1)][act[i]]][sym[i]];
    for (int i = 0; i < PYR_BINS; ++i) {
        memset(w->t, 0, sizeof w->t);
        for (int j = i; j < PYR_BINS; ++j) { for (int s = 0; s < symbols; ++s) w->t[s] += w->h[j][s]; w->cost[i][j + 1] = pyr_table_cost(w->t, symbols, w->lg); }
    }
    for (int j = 1; j <= PYR_BINS; ++j) w->best[0][j] = 1e300;
    for (int k = 1; k <= PYR_K; ++k) for (int j = 0; j <= PYR_BINS; ++j) {
        w->best[k][j] = w->best[k - 1][j] + 8; w->from[k][j] = j; /* a class may stay empty */
        for (int i = 0; i < j; ++i) if (w->best[k - 1][i] + w->cost[i][j] < w->best[k][j]) w->best[k][j] = w->best[k - 1][i] + w->cost[i][j], w->from[k][j] = i;
    }
    for (int k = PYR_K, j = PYR_BINS; k > 0; --k) { cut[k] = j; j = w->from[k][j]; }
    for (int k = 0; k < 8; ++k) for (int c = 1; c < PYR_K; ++c) {
        int a = 0;
        while (a < PYR_ACT - 1 && w->bin[k][a + 1] < cut[c]) ++a;
        m->threshold[k][c - 1] = (uint16_t)a;
    }
    free(w);
    return 1;
}

/* ---- frame body ---- */
VCN_INLINE void pyr_left_c(const pyr_plan *p, const int8_t *restrict v, uint16_t *restrict q)
{
    for (int x = 0; x < PYR_D; x += 2) for (int k = 0; k < 2; ++k)
        q[x + k] = (uint16_t)(q[x + k] + p->left[0][k] * v[x + k - 1] + p->left[1][k] * v[x + k - 2] + p->left[2][k] * v[x + k - 3]);
}
PYR_CLONE(pyr_left, (const pyr_plan *p, const int8_t *restrict v, uint16_t *restrict q), (p, v, q))
int NG_FIXED_NAME(_pyramid_encode)(const uint8_t *src, const uint8_t *half, const vc_ng_pyramid_tuning *tune, uint8_t *out, size_t cap, size_t *header, size_t *size)
{
    typedef struct {
        vc_ng_pyramid_model m; pyr_plan plan[4]; uint8_t t[4][PYR_K - 1][16];
        uint8_t sym[PYR_VOXELS], cls[PYR_VOXELS], act[PYR_VOXELS];
        uint16_t words[PYR_VOXELS + 64]; uint32_t count[PYR_K][256]; vcn_lc_esym es[PYR_K][256];
    } work;
    int rc = -1;
    int8_t *u = pyr_enlarge(half), *b = u ? pyr_field(u) : NULL;
    uint8_t *e = calloc(VCN_LC_NB, 1);
    work *s = malloc(sizeof *s);
    vcn_lc_taps taps;
    vcn_lc_sched sc = {0, NULL, NULL};
    vcn_lc_build(&taps, 3, 3, 2);
    if (!b || !e || !s || vcn_lc_mksched(vcn_lc_delta(&taps), &sc)) goto done;
    for (int z = 0; z < PYR_D; ++z) for (int y = 0; y < PYR_D; ++y) {
        int8_t *v = b + VCN_LC_IDX(z, y, 0);
        for (int x = 0; x < PYR_D; ++x) v[x] = (int8_t)(src[((size_t)z * PYR_D + y) * PYR_D + x] ^ 128);
    }
    if (!pyr_fit(b, u, &taps, tune, &s->m)) goto done;
    for (int k = 0; k < 4; ++k) pyr_make_plan(&s->plan[k], s->m.weight[2 * k], s->m.weight[2 * k + 1]);
    memset(s->t, 0, sizeof s->t);
    for (int z = 0; z < PYR_D; ++z) for (int y = 0; y < PYR_D; ++y) {
        const size_t o = ((size_t)z * PYR_D + y) * PYR_D;
        const pyr_plan *p = &s->plan[(z & 1) * 2 + (y & 1)];
        const int8_t *in[4 * PYR_IN], *v = b + VCN_LC_IDX(z, y, 0);
        uint16_t q[PYR_D];
        for (int i = 0; i < p->n; ++i) in[i] = pyr_input(b, u, &taps, z, y, p->input[i]);
        pyr_predict(p, in, q);
        pyr_left(p, v, q);
        vcn_lc_row_begin(e, z, y, 0);
        pyr_classify(e + VCN_LC_IDX(z, y, 0), s->t[0], s->act + o, s->cls + o);
        VCN_LC_SYMS(q, (const uint8_t *)v, s->sym + o, e + VCN_LC_IDX(z, y, 0));
        vcn_lc_row_end(e, z, y);
    }
    if (!pyr_classes(s->sym, s->act, &s->m)) goto done;
    pyr_thresholds(&s->m, s->t);
    memset(s->count, 0, sizeof s->count);
    for (int z = 0, i = 0; z < PYR_D; ++z) for (int y = 0; y < PYR_D; ++y, i += PYR_D) {
        const uint8_t (*t)[16] = s->t[(z & 1) * 2 + (y & 1)];
        memset(s->cls + i, 0, PYR_D);
        for (int c = 0; c < PYR_D; c += 16) for (int q = 0; q < PYR_K - 1; ++q)
            for (int x = 0; x < 16; ++x) s->cls[i + c + x] = (uint8_t)(s->cls[i + c + x] + (s->act[i + c + x] > t[q][x]));
        for (int x = 0; x < PYR_D; ++x) ++s->count[s->cls[i + x]][s->sym[i + x]];
    }
    for (int k = 0; k < PYR_K; ++k) {
        uint32_t used = 0, cum = 0;
        for (int v = 0; v < 256; ++v) used += s->count[k][v];
        if (!used) s->count[k][0] = 1;
        vcn_lc_norm(s->count[k], s->m.freq[k], VCN_LC_TB);
        for (int v = 0; v < 256; ++v) { vcn_lc_init_esym(&s->es[k][v], s->m.freq[k][v], cum, 1u << VCN_LC_TB, VCN_LC_TB); cum += s->m.freq[k][v]; }
    }
    if (!vc_ng_pyramid_header_write(&s->m, out, cap, header)) goto done;
    size_t nw = 0;
    uint32_t S[VCN_LC_NS];
    for (int k = 0; k < VCN_LC_NS; ++k) S[k] = VCN_LC_RL;
    for (int g = sc.ng; g-- > 0;) for (int j = sc.n[g]; j-- > 0;) {
        const uint8_t *cls = s->cls + (size_t)sc.row[g][j] * PYR_D, *sym = s->sym + (size_t)sc.row[g][j] * PYR_D;
        for (int x = PYR_D; x-- > 0;) S[x & (VCN_LC_NS - 1)] = vcn_lc_put_esym(S[x & (VCN_LC_NS - 1)], &s->es[cls[x]][sym[x]], s->words, &nw);
    }
    *size = *header + 4 * VCN_LC_NS + 2 * nw;
    if (*size > cap) goto done;
    out += *header;
    for (int k = 0; k < VCN_LC_NS; ++k) vcn_wr32(out + 4 * k, S[k]);
    for (size_t j = 0; j < nw; ++j) vcn_wr16(out + 4 * VCN_LC_NS + 2 * j, s->words[nw - 1 - j]);
    rc = 0;
done:
    free(u); free(b); free(e); free(s); free(sc.row); free(sc.n);
    return rc;
}
