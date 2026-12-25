#ifndef VC_DELTA3D_PYRAMID_H
#define VC_DELTA3D_PYRAMID_H
#include <vc_delta3d/codec.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Coding a chunk with the help of its half-size copy (NCP1 frames).
 *
 * `half` is the same region one pyramid level up: a cube of half the edge,
 * uint8, Z,Y,X order. Any content is safe: the frame is lossless whatever the
 * copy holds, a copy that does not resemble the chunk only brings no gain.
 * Decoding needs exactly the same copy and refuses any other.
 *
 * vc_compress_with_half writes the smaller of an NCP1 frame and what
 * vc_compress writes for the same options, so a frame never grows. NCP1
 * covers lossless scalar uint8 cubes with an edge of 32, 64, 128 or 256;
 * other input is passed to vc_compress. Return values as in codec.h. */
int vc_compress_with_half(const void *src, size_t size, const uint8_t *half, size_t half_size,
                          const vc_encode_options *options, uint8_t **out, size_t *out_size);
/* Decodes every frame of this library. `half` is only read for NCP1 frames
 * and may be NULL (size 0) for all others. */
int vc_decompress_with_half(const uint8_t *src, size_t size, const uint8_t *half, size_t half_size,
                            void *out, size_t out_size);
/* 1 when the frame can only be decoded with its half-size copy. */
int vc_frame_needs_half(const uint8_t *src, size_t size);
#ifdef __cplusplus
}
#endif
#endif
