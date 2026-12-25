#ifndef VC_NG_PYRAMID_H
#define VC_NG_PYRAMID_H
#include <stddef.h>
#include <stdint.h>
enum {
    VC_PYR_NEAR = 98,       /* decoded neighbours: 3 in the row, 7x3 in the slice, 7x7 and 5x5 in the slices before */
    VC_PYR_HALF = 18,       /* half-size voxels: 3x3 around the cell, at its depth and at the next */
    VC_PYR_INPUTS = VC_PYR_NEAR + VC_PYR_HALF + 1, /* and a constant */
    VC_PYR_CLASSES = 16,
    VC_PYR_ACTIVITY = 255   /* thresholds stay below; larger activities count as this one */
};
/* Everything the decoder needs besides the payload. The first index is the
 * position in the 2x2x2 cell, 4 (z & 1) + 2 (y & 1) + (x & 1). */
typedef struct {
    int32_t weight[8][VC_PYR_INPUTS]; /* in 1/256 */
    uint16_t threshold[8][VC_PYR_CLASSES - 1], freq[VC_PYR_CLASSES][256];
} vc_ng_pyramid_model;
/* step: the fit uses every step-th row; tap_bits: what an input must save,
 * beyond the size of its weights, to be worth its decoding time. */
typedef struct { int step; double tap_bits; } vc_ng_pyramid_tuning;
int vc_ng_pyramid_encode(const uint8_t *src, const uint8_t *half, unsigned edge, const vc_ng_pyramid_tuning *, uint8_t *out, size_t cap, size_t *size);
/* 0, or -2 when `half` is not the copy used by the encoder, -1 for any other error. */
int vc_ng_pyramid_decode(const uint8_t *src, size_t size, const uint8_t *half, uint8_t *out, size_t cap);
/* Edge of an NCP1 frame, 0 for anything else. */
unsigned vc_ng_pyramid_edge(const uint8_t *src, size_t size);
int vc_ng_pyramid_header_write(vc_ng_pyramid_model *, uint8_t *out, size_t cap, size_t *size);
int vc_ng_pyramid_header_read(const uint8_t *src, size_t size, vc_ng_pyramid_model *);
#define VC_PYR_DECLARE(d) \
    int ng_fixed##d##_pyramid_encode(const uint8_t *, const uint8_t *, const vc_ng_pyramid_tuning *, uint8_t *, size_t, size_t *, size_t *); \
    int ng_fixed##d##_pyramid_decode(const uint8_t *, size_t, size_t, const uint8_t *, uint8_t *);
VC_PYR_DECLARE(32) VC_PYR_DECLARE(64) VC_PYR_DECLARE(128) VC_PYR_DECLARE(256)
#undef VC_PYR_DECLARE
#endif
