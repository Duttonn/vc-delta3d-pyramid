/* Public entry points for chunks coded with their half-size copy. */
#include <vc_delta3d/pyramid.h>
#include "ng/ng_pyramid.h"
#include <stdlib.h>
#include <string.h>

/* Every fourth row is enough for the fit; an input that saves fewer than 40
 * bits per row type is not worth its decoding time. */
static const vc_ng_pyramid_tuning tuning = {4, 40.};

int vc_frame_needs_half(const uint8_t *src, size_t size) { return src && size >= 4 && !memcmp(src, "NCP1", 4); }

int vc_compress_with_half(const void *src, size_t size, const uint8_t *half, size_t half_size,
                          const vc_encode_options *opt, uint8_t **out, size_t *out_size)
{
    if (!vc_compress(src, size, opt, out, out_size)) return 0;
    const uint32_t d = opt->shape[0];
    if (!half || half_size != size / 8 || opt->channels || opt->element_size != 1 || opt->quantization != 1 ||
        opt->preset == VC_DELTA || d != opt->shape[1] || d != opt->shape[2] || (d != 32 && d != 64 && d != 128 && d != 256)) return 1;
    size_t n = 0;
    uint8_t *frame = malloc(*out_size);
    /* The ordinary frame is the space limit: a larger one is abandoned. */
    if (frame && !vc_ng_pyramid_encode(src, half, d, &tuning, frame, *out_size, &n) && n < *out_size) {
        free(*out);
        *out = frame; *out_size = n;
    } else free(frame);
    return 1;
}
int vc_decompress_with_half(const uint8_t *src, size_t size, const uint8_t *half, size_t half_size, void *out, size_t out_size)
{
    if (!vc_frame_needs_half(src, size)) return vc_decompress(src, size, out, out_size);
    return half && half_size == out_size / 8 && !vc_ng_pyramid_decode(src, size, half, out, out_size);
}
