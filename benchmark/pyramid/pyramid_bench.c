/* Size and speed of chunks coded with their half-size copy, against a preset.
 *
 *   pyramid_bench <rounds> <edge> <chunk.l0>...
 *
 * Next to every chunk.l0 (edge^3 uint8) lies chunk.l1, the same region one
 * pyramid level up. Every frame is round-trip checked. Per chunk: bytes of
 * fast, of small, with the copy; 1 if NCP1 was chosen; fraction of zero
 * voxels; encode ms of fast and with the copy; fastest decode ms of both. */
#include <vc_delta3d/pyramid.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static int load(const char *path, uint8_t *to, size_t n) { FILE *f = fopen(path, "rb"); size_t k = f ? fread(to, 1, n, f) : 0; if (f) fclose(f); return k == n; }
int main(int argc, char **argv)
{
    if (argc < 4) return 1;
    const int rounds = atoi(argv[1]); const unsigned d = (unsigned)atoi(argv[2]); const size_t n = (size_t)d * d * d;
    uint8_t *v = malloc(n), *h = malloc(n / 8), *o = malloc(n);
    vc_encode_options opt = vc_default_options();
    opt.shape[0] = opt.shape[1] = opt.shape[2] = d;
    for (int i = 3; i < argc; ++i) {
        char path[1024]; snprintf(path, sizeof path, "%s", argv[i]);
        uint8_t *a, *b, *c; size_t an, bn, cn, zero = 0;
        if (!load(path, v, n)) return 2;
        path[strlen(path) - 1] = '1';
        if (!load(path, h, n / 8)) return 2;
        for (size_t k = 0; k < n; ++k) zero += !v[k];
        opt.preset = VC_SMALL; if (!vc_compress(v, n, &opt, &c, &cn)) return 3;
        double ea = 1e9, eb = 1e9, da = 1e9, db = 1e9, t;
        opt.preset = VC_FAST;
        for (int r = 0; r < (rounds + 1) / 2; ++r) {
            if (r) vc_free(a), vc_free(b);
            t = now(); if (!vc_compress(v, n, &opt, &a, &an)) return 3; t = now() - t; if (t < ea) ea = t;
            t = now(); if (!vc_compress_with_half(v, n, h, n / 8, &opt, &b, &bn)) return 3; t = now() - t; if (t < eb) eb = t;
        }
        for (int r = 0; r < rounds; ++r) {
            t = now(); if (!vc_decompress(a, an, o, n)) return 4; t = now() - t; if (t < da) da = t;
            memset(o, 0xA5, n);
            t = now(); if (!vc_decompress_with_half(b, bn, h, n / 8, o, n)) return 4; t = now() - t; if (t < db) db = t;
            if (memcmp(o, v, n)) { fprintf(stderr, "round trip failed: %s\n", argv[i]); return 5; }
        }
        const char *name = strrchr(argv[i], '/');
        printf("%s %zu %zu %zu %d %.4f %.3f %.3f %.3f %.3f\n", name ? name + 1 : argv[i], an, cn, bn, vc_frame_needs_half(b, bn), (double)zero / n, ea, eb, da, db);
        fflush(stdout); vc_free(a); vc_free(b); vc_free(c);
    }
    return 0;
}
