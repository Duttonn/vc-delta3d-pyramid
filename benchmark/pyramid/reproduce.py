"""Measure the gain again on the public data.

    pip install .
    python benchmark/pyramid/reproduce.py              # the 240 sealed blocks
    python benchmark/pyramid/reproduce.py new first    # the other samples

Every block of blocks.csv is fetched from the open-data bucket with the level 1
chunk above it, coded with that half-size copy, decoded and compared. Sizes are
checked against blocks.csv. About 80 MB for the sealed sample; nothing is
written.
"""
import csv
import json
import pathlib
import struct
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from vc_delta3d import decompress
from vc_delta3d._codec import compress_with_half, decompress_with_half

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
here = pathlib.Path(__file__).parent


def fetch(path, asked=None):
    request = urllib.request.Request(BUCKET + path, headers={"Range": f"bytes={asked}"} if asked else {})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.read()
        except (OSError, urllib.error.URLError) as error:
            if getattr(error, "code", 0) in (403, 404) or attempt == 5:
                raise
            time.sleep(2**attempt)


def frame(level, chunk):
    """One inner chunk of 64 cubed, as stored in its shard."""
    meta = json.loads(fetch(level + "zarr.json"))
    per = meta["chunk_grid"]["configuration"]["chunk_shape"][0] // 64
    shard = level + "c/" + "/".join(str(i // per) for i in chunk)
    index = fetch(shard, f"-{16 * per**3 + 4}")
    z, y, x = (i % per for i in chunk)
    offset, size = struct.unpack_from("<QQ", index, 16 * ((z * per + y) * per + x))
    return fetch(shard, f"{offset}-{offset + size - 1}")


def measure(row):
    volume = next(v for v in volumes if v.startswith(f"{row['volume']}/volumes/{row['scan']}-"))
    chunk = [int(row[k]) for k in "zyx"]
    published = frame(volume + "0/", chunk)
    block = decompress(published, 64**3)
    above = np.frombuffer(decompress(frame(volume + "1/", [i // 2 for i in chunk]), 64**3), np.uint8).reshape(64, 64, 64)
    half = np.ascontiguousarray(above[tuple(slice(32 * (i % 2), 32 * (i % 2) + 32) for i in chunk)])
    coded = compress_with_half(np.frombuffer(block, np.uint8).reshape(64, 64, 64), half, "fast")
    exact = decompress_with_half(coded, half, 64**3) == block
    same = (len(published), len(coded)) == (int(row["published"]), int(row["with_copy"]))
    return row, len(published), len(coded), exact, same


volumes = (here / "volumes.txt").read_text().split()
samples = sys.argv[1:] or ["sealed"]
rows = [r for r in csv.DictReader(open(here / "blocks.csv")) if r["sample"] in samples]
with ThreadPoolExecutor(8) as pool:
    results = list(pool.map(measure, rows))
for sample in samples:
    total = defaultdict(lambda: [0, 0])
    for row, before, after, _, _ in results:
        if row["sample"] == sample:
            total[row["volume"], row["scan"]][0] += before
            total[row["volume"], row["scan"]][1] += after
    gains = []
    for (volume, _), (before, after) in total.items():
        gains.append(1 - after / before)
        print(f"{volume:12} {before:>10} -> {after:>10} bytes  -{100 * gains[-1]:.1f} %")
    print(f"{sample}: mean of {len(gains)} volumes -{100 * sum(gains) / len(gains):.1f} %")
print(f"{sum(r[3] for r in results)} of {len(results)} blocks decode exactly, {sum(r[4] for r in results)} have the sizes in blocks.csv")
sys.exit(not all(r[3] and r[4] for r in results))
