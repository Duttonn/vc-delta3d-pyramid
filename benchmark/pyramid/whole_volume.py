"""Convert one whole public volume and read it back with plain Zarr.

    pip install '.[zarr]' fsspec aiohttp
    python benchmark/pyramid/whole_volume.py FOLDER [VOLUME]

Downloads VOLUME from the open-data bucket into FOLDER/source (default: a whole
scan of PHerc. Paris. 4 at 45.5 um, 1.8 GB), writes the converted volume to
FOLDER/converted, shows it with vc_delta3d.serve and compares every voxel of
level 0 with the source. The reader is zarr-python opening the web address; it
knows nothing about the new coding. Also writes FOLDER/slice.png: a slice
before, the same slice after, and their difference.
"""
import pathlib
import re
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import zarr

from vc_delta3d import pyramid, serve

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
folder = pathlib.Path(sys.argv[1])
volume = sys.argv[2] if len(sys.argv) > 2 else "PHercParis4/volumes/20260310170716-45.532um-11.0m-74keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/"


def objects():
    token = ""
    while True:
        page = urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={urllib.parse.quote(volume)}{token}", timeout=60).read().decode()
        yield from ((k, int(n)) for k, n in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", page, re.S))
        more = re.search(r"<NextContinuationToken>(.*?)</", page)
        if not more:
            return
        token = "&continuation-token=" + urllib.parse.quote(more[1], safe="")


def download(item):
    key, size = item
    path = folder / "source" / key[len(volume):]
    if key.endswith("/") or path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            try:
                request = urllib.request.Request(BUCKET + urllib.parse.quote(key), headers={"Range": f"bytes={have}-"})
                with urllib.request.urlopen(request, timeout=60) as reply, open(part, "ab") as out:
                    while data := reply.read(1 << 20):
                        out.write(data)
            except OSError:
                time.sleep(2**attempt)
        if part.exists() and part.stat().st_size == size:
            part.rename(path)
            return
    raise SystemExit(f"download failed: {key}")


def png(path, image):
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", image.shape[1], image.shape[0], 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


with ThreadPoolExecutor(6) as pool:
    list(pool.map(download, list(objects())))
old, new = folder / "source", folder / "converted"
start = time.time()
total = pyramid.convert(old, new)
print(f"level 0: {total['before']} -> {total['after']} bytes ({100 * (total['after'] / total['before'] - 1):+.1f} %), {total['pyramid']} of {total['chunks']} chunks use the copy, {time.time() - start:.0f} s", flush=True)
print(f"whole volume, all levels: {size(old)} -> {size(new)} bytes ({100 * (size(new) / size(old) - 1):+.1f} %)", flush=True)

http = serve.server(new, 0)
threading.Thread(target=http.serve_forever, daemon=True).start()
before = zarr.open_group(old, mode="r")["0"]
after = zarr.open_group(f"http://127.0.0.1:{http.server_port}/", mode="r")["0"]
assert before.shape == after.shape
wrong = filled = 0
for corner in product(*(range(0, n, 512) for n in before.shape)):
    region = tuple(slice(c, c + 512) for c in corner)
    a, b = before[region], after[region]
    wrong += int((a != b).sum())
    filled += int((a != 0).sum())
print(f"read back through the server: {wrong} of {np.prod(before.shape)} voxels differ ({filled} are not empty)", flush=True)

z, y, x = (n // 2 for n in before.shape)
cut = z, slice(max(0, y - 400), y + 400), slice(max(0, x - 400), x + 400)
a, b = before[cut], after[cut]
gap = np.full((a.shape[0], 12), 255, np.uint8)
png(folder / "slice.png", np.hstack([a, gap, b, gap, np.abs(a.astype(int) - b).astype(np.uint8)]))
http.shutdown()
sys.exit(wrong > 0)
