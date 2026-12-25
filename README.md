# vc-delta3d-pyramid

Makes the full-size level of lossless scroll scans smaller, by 16.3 % on blocks
of 10 scrolls and 13 to 14 % on two whole volumes, by coding it with the
half-size copy that is already stored beside it. It is a modified
[vc-delta3d](https://github.com/ScrollPrize/vc-delta3d), the codec of the
Vesuvius Challenge volumes, plus a small local server that lets existing tools
open a converted volume.

![Reduction of level 0 for 23 volumes](benchmark/pyramid/gain.svg)

## What you gain and what it costs

Against the published files (preset `fast`, chunks of 64 cubed). Mean of 10
scrolls that were not used for development, 24 blocks each, fixed before any of
their sizes was seen:

| | Change |
|---|---|
| Level 0 on disk | **16.3 % smaller** (15.4 to 17.2) |
| Level 0 + level 1 on disk | 13.5 % smaller |
| Level 0 against the smallest preset of the codec (`small`) | 14.7 % smaller |
| Decoding a chunk, level 1 already in memory | 1.3 to 1.4 x as fast |
| Reading a region through Zarr, level 1 read as well | 1.0 to 1.25 x as fast |
| **Reading one isolated chunk of 64 through Zarr** | **0.6 x as fast** |
| **Encoding** | **2.7 to 2.8 x slower** |
| **Download, for a program that reads level 0 only** | **4.2 % more bytes**, because it must fetch level 1 too |
| **Download, for one isolated chunk of 64** | **about 2.5 x the bytes** |
| **Tools that do not know the new coding** | **refuse level 0**, unless they go through the server below |

Speeds: one core of an Apple M6. Not measured on x86. On 8 volumes published on
2026-12-23 the gain is 14.3 %; on the 5 scrolls used to develop it, 16.8 %.
All 632 blocks (18 volumes x 24, 5 volumes x 40) came back exactly and none
grew. A chunk needs exactly one chunk of level 1, never its neighbours.

Two whole public volumes, converted on a 12-core Mac mini (M6) and
compared voxel by voxel. The gain is lower than in the sample of blocks:

| Volume | Level 0 | All levels | Convert | Voxels that differ |
|---|---|---|---|---|
| PHerc. Paris. 4, 45.5 um | 1506 -> 1295 MB (-14.0 %) | -11.8 % | 56 s | 0 of 20.9 billion |
| PHerc. 343P, 8.6 um, published 2026-12-23 | 2465 -> 2144 MB (-13.0 %) | -11.2 % | 82 s | 0 of 138.0 billion |

![A slice of PHerc. Paris. 4 before, after, and the difference](benchmark/pyramid/slice.png)

*Left: the published volume. Middle: the converted one, read by plain
zarr-python through the server. Right: the difference, which is zero.
Data: Vesuvius Challenge.*

## Install

Linux or macOS, a C and C++20 compiler, Python 3.12 or newer. It replaces the
`vc-delta3d` package in the environment, so use a new one:

```sh
git clone https://github.com/Duttonn/vc-delta3d-pyramid && cd vc-delta3d-pyramid
python3 -m venv env && . env/bin/activate
pip install '.[zarr]' fsspec aiohttp
```

## Check the 16.3 %

```sh
python benchmark/pyramid/reproduce.py
```

It fetches the 240 blocks from the public bucket (about 80 MB, one or two
minutes), codes them, decodes them, compares every voxel and prints the gain per
scroll. To convert and check the whole volume of the table (1.8 GB to
download, 3.4 GB on disk):

```sh
python benchmark/pyramid/whole_volume.py some_folder
```

## Use it

```sh
python -m vc_delta3d.pyramid SOURCE.zarr DESTINATION.zarr   # convert a local volume
python -m vc_delta3d.serve DESTINATION.zarr                 # show it at http://127.0.0.1:8064/
```

**With the tools you have.** The server decodes on the fly and shows the volume
as ordinary Zarr v3, on your computer only. Tested, every voxel equal: zarr-python
3.5, tensorstore 0.1.87, and `vc_reader` of villa (commit 61a1a0b), none of them
changed, on a real region of 512 cubed; zarr-python also on the whole volumes above.

```python
from vc_reader.reader import ZarrReader
volume = ZarrReader.open("http://127.0.0.1:8064/", level=0)
```

**In Python, without the server**, one line changes:

```python
volume = zarr.open_group(path)["0"]                  # before
volume = vc_delta3d.pyramid.open_group(path)["0"]    # after
```

## Limits

- The gain is in storage, for whoever keeps both levels. Reading scrolls gets
  easier only indirectly: more scan fits on a disk.
- Level 0 now depends on level 1. If level 1 is lost or changed, level 0 cannot
  be decoded. A checksum catches a wrong level 1; it does not repair it.
- Lossless uint8 only, in cubes of 32, 64, 128 or 256, in sharded Zarr v3.
  Conversion reads and writes local folders.
- The gain needs a level 1 that is an average of level 0, as in all 23 volumes
  measured. On 23 blocks, a blurred copy gave 11 % and a maximum 2 %. The encoder
  keeps the ordinary frame when it is smaller, so no chunk grows.
- Neuroglancer and the VC3D window have not been tried with the server.
- Windows has not been tried. macOS and Linux arm64 pass all tests. Linux x86-64 was tested on a translated processor
  (Rosetta), not on a real one: all tests pass, and the 240 blocks get the same sizes.

## How it works

vc-delta3d predicts each voxel from its neighbours that are already decoded and
stores the error. Here the prediction also sees 18 voxels of the half-size copy,
which say something about the voxels that are not decoded yet. Each of the eight
positions in a 2x2x2 cell has its own weights. With the copy of another place the
gain is 0.0 %, so it does come from the copy. The format (`NCP1`) is in
[FORMAT.md](FORMAT.md), section 4; the measurements, block by block, in
[benchmark/pyramid](benchmark/pyramid/README.md).

## What changed from vc-delta3d

The first commit is vc-delta3d at `e7c46b0`, unmodified (same git tree), so
`git diff` against it shows every change. New: `src/ng/ng_pyramid*`,
`src/pyramid.c`, `include/vc_delta3d/pyramid.h`, `python/vc_delta3d/pyramid.py`
and `serve.py`, their tests and `benchmark/pyramid`. Everything the codec did
before works as before; its own documentation is in
[UPSTREAM_README.md](UPSTREAM_README.md).

Tests: `cmake -S . -B build -DVC_DELTA3D_BUILD_TESTS=ON -DVC_DELTA3D_MODERN_SMOKE=ON &&
cmake --build build && ctest --test-dir build`, then `pip install pytest && pytest tests`.

MIT licence. The authors of vc-delta3d and of the NG codec keep their notices:
[LICENSE](LICENSE), [src/ng/LICENSE](src/ng/LICENSE), [AUTHORS.md](AUTHORS.md).
