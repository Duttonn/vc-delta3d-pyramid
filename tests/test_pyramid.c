/* Chunks coded with their half-size copy: exact round trips on easy, hard,
 * partly empty and unrelated input, refusal of a wrong copy, damaged frames. */
#include <vc_delta3d/pyramid.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t seed = 1;
static uint32_t next(void) { seed ^= seed << 13; seed ^= seed >> 17; return seed ^= seed << 5; }
enum { SMOOTH, NOISE, MASKED, EMPTY, ONE_VOXEL, STEPS, EXTREME, KINDS };

static void fill(uint8_t *v, unsigned d, int kind)
{
    for (unsigned z = 0, i = 0; z < d; ++z) for (unsigned y = 0; y < d; ++y) for (unsigned x = 0; x < d; ++x, ++i) {
        const int s = (int)((z * 3 + y * 5 + (x * x) / 16) % 160 + next() % 9 + next() % 9);
        v[i] = (uint8_t)(kind == NOISE ? next() : kind == MASKED ? (x + y > d ? s : 0) : kind == EMPTY ? 0 :
            kind == ONE_VOXEL ? (i == 777) * 255 : kind == STEPS ? 100 * ((x / 8 + y / 8 + z / 8) % 3) :
            kind == EXTREME ? 255 * (next() % 2) : s);
    }
}
static void halve(const uint8_t *v, unsigned d, uint8_t *h) /* mean of 8, ties to even */
{
    for (unsigned z = 0; z < d; z += 2) for (unsigned y = 0; y < d; y += 2) for (unsigned x = 0; x < d; x += 2) {
        unsigned s = 0;
        for (unsigned k = 0; k < 8; ++k) s += v[((z + (k >> 2)) * d + y + (k >> 1 & 1)) * d + x + (k & 1)];
        *h++ = (uint8_t)(s % 8 == 4 ? s / 8 + (s / 8 & 1) : (s + 4) / 8);
    }
}
static size_t check(const uint8_t *v, const uint8_t *h, unsigned d, int *pyramid)
{
    const size_t n = (size_t)d * d * d;
    vc_encode_options opt = vc_default_options();
    uint8_t *a = NULL, *b = NULL, *o = malloc(n);
    size_t an = 0, bn = 0;
    vc_frame_info info;
    opt.shape[0] = opt.shape[1] = opt.shape[2] = d;
    assert(o && vc_compress(v, n, &opt, &a, &an) && vc_compress_with_half(v, n, h, n / 8, &opt, &b, &bn));
    assert(bn <= an);
    memset(o, 0xA5, n);
    assert(vc_decompress_with_half(b, bn, h, n / 8, o, n) && !memcmp(o, v, n));
    assert(vc_frame_inspect(b, bn, &info) && info.decoded_bytes == n && info.channels == 1);
    /* ordinary frames decode without a copy, whichever function reads them */
    memset(o, 0xA5, n);
    assert(vc_decompress_with_half(a, an, NULL, 0, o, n) && !memcmp(o, v, n));
    *pyramid = vc_frame_needs_half(b, bn);
    if (*pyramid) {
        uint8_t *w = malloc(n / 8);
        assert(w && !vc_decompress(b, bn, o, n) && !vc_decompress_with_half(b, bn, NULL, 0, o, n));
        assert(!vc_decompress_with_half(b, bn, h, n / 8 - 1, o, n) && !vc_decompress_with_half(b, bn, h, n / 8, o, n - 1));
        memcpy(w, h, n / 8); w[next() % (n / 8)] ^= 1;
        assert(!vc_decompress_with_half(b, bn, w, n / 8, o, n));
        free(w);
        for (int k = 0; k < (d < 256 ? 40 : 4); ++k) { /* damage may go unnoticed, but must stay inside the buffers */
            const size_t at = k & 1 ? next() % 600 % bn : next() % bn;
            b[at] ^= (uint8_t)(1u << next() % 8);
            (void)vc_decompress_with_half(b, bn, h, n / 8, o, n);
        }
        for (size_t cut = 0; cut < bn; cut += 1 + bn / 23) assert(!vc_decompress_with_half(b, cut, h, n / 8, o, n));
    }
    vc_free(a); vc_free(b); free(o);
    return bn;
}
int main(void)
{
    static const unsigned edges[] = {32, 64, 128, 256};
    int smooth = 0;
    for (int e = 0; e < 4; ++e) for (int kind = 0; kind < KINDS; ++kind) {
        if (edges[e] == 256 && kind != SMOOTH) continue; /* slow */
        const unsigned d = edges[e]; const size_t n = (size_t)d * d * d;
        uint8_t *v = malloc(n), *h = malloc(n / 8);
        int pyramid;
        assert(v && h);
        fill(v, d, kind); halve(v, d, h);
        check(v, h, d, &pyramid);
        if (kind == SMOOTH && d > 32) smooth += pyramid;
        for (size_t i = 0; i < n / 8; ++i) h[i] = (uint8_t)next(); /* an unrelated copy */
        check(v, h, d, &pyramid);
        free(v); free(h);
    }
    assert(smooth == 3);
    /* input NCP1 does not cover goes through vc_compress */
    uint8_t v[48 * 48 * 48], o[sizeof v], *out = NULL; size_t n = 0;
    vc_encode_options opt = vc_default_options();
    opt.shape[0] = opt.shape[1] = opt.shape[2] = 48;
    fill(v, 48, SMOOTH);
    assert(vc_compress_with_half(v, sizeof v, o, sizeof v / 8, &opt, &out, &n) && !vc_frame_needs_half(out, n));
    assert(vc_decompress_with_half(out, n, NULL, 0, o, sizeof o) && !memcmp(o, v, sizeof v));
    vc_free(out);
    puts("pyramid tests passed");
    return 0;
}
