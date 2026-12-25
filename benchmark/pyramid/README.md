# Measurements of the half-size copy

`blocks.csv` has one line per block of 64 cubed: scroll, scan (start of the
volume's name), voxel size, position (z, y, x in blocks), bytes in the published volume (`published`, preset `fast`), bytes with
the preset `small`, bytes with the half-size copy (`with_copy`), bytes of the
published level 1 chunk that serves the block and its 7 neighbours, fraction of
zero voxels. Data: the public vc-delta3d volumes of the Vesuvius Challenge.

- `first`: 5 scrolls, 5 regions of 128 cubed each, in the middle of the volume.
- `sealed`: 10 other scrolls, 24 blocks each over the whole volume, borders and
  masked blocks included. Volumes, positions and rule were fixed beforehand; one run.
- `new`: the same for 8 volumes published on 2026-12-23.

All choices were made on 68 other blocks of the 5 first scrolls.
Control on the 200 blocks of `first`: with the copy of another place in the same
scroll the gain is 0.0 %, and 199 of them keep the ordinary frame.

`reproduce.py` measures the blocks again from the public data; `volumes.txt` lists the
volumes. `whole_volume.py` converts one whole volume and compares every voxel.

`python3 score.py` prints the table below from `blocks.csv` and redraws `gain.svg`.
`pyramid_bench.c` measures sizes and speeds on raw blocks:

```sh
cc -O3 -Iinclude benchmark/pyramid/pyramid_bench.c build/libvc_delta3d.a -lm -lpthread -o pyramid_bench
```

- gain: level 0 against the published bytes.
- both levels: level 0 and level 1 stored together.
- level 0 only: change in bytes for a reader that does not need level 1 itself.

| Volume | Blocks | Gain | Against small | Both levels | Level 0 only |
|---|---:|---:|---:|---:|---:|
| PHerc0343, 8.6 um | 24 | 15.6 % | 14.3 % | 13.0 % | +3.8 % |
| PHerc0268, 8.6 um | 24 | 16.6 % | 15.1 % | 13.8 % | +3.9 % |
| PHerc1299, 2.4 um | 24 | 16.5 % | 14.9 % | 13.8 % | +3.4 % |
| PHerc0800, 8.6 um | 24 | 16.0 % | 15.2 % | 13.5 % | +2.3 % |
| PHerc1203, 2.4 um | 24 | 17.2 % | 15.1 % | 14.0 % | +5.9 % |
| PHerc0490B, 8.6 um | 24 | 15.6 % | 14.7 % | 13.1 % | +3.7 % |
| PHerc0813, 9.4 um | 24 | 16.9 % | 14.8 % | 13.9 % | +4.7 % |
| PHerc0358, 9.4 um | 24 | 16.3 % | 14.5 % | 13.5 % | +4.7 % |
| PHerc0175A, 8.6 um | 24 | 15.4 % | 13.7 % | 12.8 % | +4.5 % |
| PHerc0257, 9.4 um | 24 | 16.6 % | 14.6 % | 13.6 % | +5.2 % |
| **mean, 10 scrolls chosen before measuring** | | **16.3 %** | **14.7 %** | **13.5 %** | **+4.2 %** |
| PHerc1218, 8.6 um | 24 | 13.6 % | 13.0 % | 11.8 % | +0.9 % |
| PHerc0211, 9.4 um | 24 | 13.7 % | 13.0 % | 12.0 % | +0.9 % |
| PHerc0139, 9.4 um | 24 | 13.5 % | 12.3 % | 11.8 % | +0.4 % |
| PHerc0814, 9.4 um | 24 | 13.8 % | 12.8 % | 12.1 % | +0.6 % |
| PHerc0343, 8.6 um | 24 | 13.4 % | 12.8 % | 11.8 % | +0.6 % |
| PHerc1447, 8.1 um | 24 | 15.7 % | 14.6 % | 13.2 % | +3.1 % |
| PHerc1592p, 8.1 um | 24 | 15.5 % | 13.3 % | 12.9 % | +4.5 % |
| PHerc1756p, 8.1 um | 24 | 15.4 % | 13.4 % | 13.1 % | +2.2 % |
| **mean, 8 volumes published on 2026-12-23** | | **14.3 %** | **13.1 %** | **12.3 %** | **+1.6 %** |
| PHerc0139, 9.4 um | 40 | 16.1 % | 12.4 % | 13.4 % | +3.8 % |
| PHerc0172, 7.9 um | 40 | 15.3 % | 14.3 % | 13.0 % | +1.8 % |
| PHerc0841, 2.4 um | 40 | 17.6 % | 15.1 % | 14.4 % | +4.6 % |
| PHerc1667, 1.1 um | 40 | 18.1 % | 15.6 % | 15.0 % | +2.4 % |
| PHercParis4, 2.4 um | 40 | 16.9 % | 15.3 % | 14.1 % | +2.9 % |
| **mean, 5 scrolls used for the go / no-go test** | | **16.8 %** | **14.5 %** | **14.0 %** | **+3.1 %** |
