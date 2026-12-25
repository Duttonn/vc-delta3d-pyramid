"""Zarr v3 volumes whose full-size level is coded with its half-size copy.

Reading, one changed line::

    volume = zarr.open_group(path)["0"]                  # before
    volume = vc_delta3d.pyramid.open_group(path)["0"]    # after

Every level behaves as before. A level written by :func:`convert` names the
level it needs in its codec configuration (``vc-delta3d-half``, ``"half": "1"``); reading a region
of it also reads the same region of that level, one eighth of the voxels.
All other levels and all older volumes are plain zarr arrays.

Zarr codecs see one chunk at a time and cannot fetch another array, which is
why this is a small reader on top of zarr and not a codec option.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from typing import Any

import google_crc32c
import numpy as np
import zarr
from zarr.abc.store import RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import cpu, default_buffer_prototype
from zarr.core.sync import sync

from ._codec import compress_with_half, decompress, decompress_with_half, needs_half
from .zarr3 import CODEC_NAME, HALF_CODEC_NAME

_EMPTY = 2**64 - 1
Index3 = tuple[int, int, int]


class _Shards:
    """Raw access to the inner chunks of a sharded, vc-delta3d coded uint8 level."""

    def __init__(self, array: zarr.Array) -> None:
        self.array = array
        self.meta = array.metadata.to_dict()
        codecs = self.meta["codecs"]
        inner = codecs[0]["configuration"]["codecs"] if codecs[0]["name"] == "sharding_indexed" else []
        if [c["name"] for c in inner] not in (["bytes", CODEC_NAME], ["bytes", HALF_CODEC_NAME]) or len(codecs) != 1 or array.ndim != 3:
            raise ValueError("expected a 3-D sharding_indexed level with the inner codecs [bytes, vc-delta3d]")
        if array.dtype != np.uint8:
            raise ValueError("coding with a half-size copy covers uint8 only")
        sharding = codecs[0]["configuration"]
        self.config: dict[str, Any] = inner[1].setdefault("configuration", {})
        self.shard = tuple(array.metadata.chunk_grid.chunk_shape)
        self.edge = tuple(sharding["chunk_shape"])
        if array.fill_value != 0:
            raise ValueError("coding with a half-size copy expects the fill value 0")
        if len(set(self.edge)) != 1 or self.edge[0] not in (32, 64, 128, 256):
            raise ValueError("inner chunks must be cubes of 32, 64, 128 or 256")
        self.per: Index3 = tuple(s // e for s, e in zip(self.shard, self.edge))  # type: ignore[assignment]
        self.at_end = sharding.get("index_location", "end") == "end"
        self.indexes: dict[Index3, np.ndarray | None] = {}

    def key(self, shard: Index3) -> str:
        path = self.array.path
        return (path + "/" if path else "") + self.array.metadata.encode_chunk_key(shard)

    async def index(self, shard: Index3) -> np.ndarray | None:
        """(offset, size) of every inner chunk, or None for an absent shard."""
        if shard not in self.indexes:
            size = 16 * int(np.prod(self.per)) + 4
            request = SuffixByteRequest(size) if self.at_end else RangeByteRequest(0, size)
            data = await self.array.store.get(self.key(shard), default_buffer_prototype(), request)
            table = None
            if data is not None:
                raw = data.to_bytes()
                if len(raw) != size or google_crc32c.value(raw[:-4]) != int.from_bytes(raw[-4:], "little"):
                    raise ValueError(f"damaged shard index: {self.key(shard)}")
                table = np.frombuffer(raw[:-4], "<u8").reshape(*self.per, 2)
            self.indexes[shard] = table
        return self.indexes[shard]

    async def frame(self, chunk: Index3) -> bytes | None:
        shard = tuple(c // p for c, p in zip(chunk, self.per))
        index = await self.index(shard)  # type: ignore[arg-type]
        if index is None:
            return None
        offset, size = (int(v) for v in index[tuple(c % p for c, p in zip(chunk, self.per))])
        if offset == _EMPTY:
            return None
        data = await self.array.store.get(
            self.key(shard), default_buffer_prototype(), RangeByteRequest(offset, offset + size)  # type: ignore[arg-type]
        )
        if data is None or len(data) != size:
            raise ValueError(f"truncated shard: {self.key(shard)}")  # type: ignore[arg-type]
        return data.to_bytes()

    async def frames(self, chunks: list[Index3], limit: int) -> list[bytes | None]:
        for shard in {tuple(c // p for c, p in zip(chunk, self.per)) for chunk in chunks}:
            await self.index(shard)  # type: ignore[arg-type]
        gate = asyncio.Semaphore(limit)

        async def one(chunk: Index3) -> bytes | None:
            async with gate:
                return await self.frame(chunk)

        return list(await asyncio.gather(*(one(c) for c in chunks)))


def _check_half(array: Any, half: Any) -> None:
    """Half the size, rounded up or down."""
    if half.ndim != array.ndim or any(h not in (n // 2, (n + 1) // 2) for h, n in zip(half.shape, array.shape)):
        raise ValueError(f"a level of shape {array.shape} cannot use a half-size copy of shape {half.shape}")


def _half_region(half: Any, low: Index3, high: Index3, edge: int) -> np.ndarray:
    """Half-size voxels under the chunks low..high, zeros outside the level."""
    e = edge // 2
    out = np.zeros([(b - a) * e for a, b in zip(low, high)], np.uint8)
    part = np.asarray(half[tuple(slice(a * e, min(b * e, n)) for a, b, n in zip(low, high, half.shape))])
    out[tuple(slice(0, n) for n in part.shape)] = part
    return out


class PyramidArray:
    """One read-only level that needs the next smaller level for decoding.

    Supports integers and slices with step 1, like ``array[10, :, 5:80]``.
    """

    def __init__(self, array: zarr.Array, half: Any, *, concurrency: int = 32, threads: int | None = None) -> None:
        self._shards = _Shards(array)
        self._half = half
        self._concurrency = concurrency
        self._threads = threads
        _check_half(array, half)
        self.shape, self.dtype, self.ndim = array.shape, array.dtype, array.ndim
        self.chunks, self.shards, self.attrs = self._shards.edge, self._shards.shard, array.attrs

    def __repr__(self) -> str:
        return f"<PyramidArray shape={self.shape} dtype={self.dtype}>"

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self[...], dtype=dtype)

    def __getitem__(self, key: Any) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        if Ellipsis in key:
            at = key.index(Ellipsis)
            key = key[:at] + (slice(None),) * (4 - len(key)) + key[at + 1 :]
        key += (slice(None),) * (3 - len(key))
        if len(key) != 3:
            raise IndexError("too many indices")
        start, stop, drop = [], [], []
        for axis, (k, n) in enumerate(zip(key, self.shape)):
            if isinstance(k, slice):
                a, b, step = k.indices(n)
                if step != 1:
                    raise IndexError("only slices with step 1 are supported")
            else:
                a = int(k) + (n if k < 0 else 0)
                b = a + 1
                drop.append(axis)
                if not 0 <= a < n:
                    raise IndexError("index out of range")
            start.append(a)
            stop.append(max(a, b))
        out = self._read(start, stop)
        return out[tuple(0 if a in drop else slice(None) for a in range(3))]

    def _read(self, start: list[int], stop: list[int]) -> np.ndarray:
        edge = self.chunks[0]
        out = np.zeros([b - a for a, b in zip(start, stop)], np.uint8)
        if not out.size:
            return out
        low = tuple(a // edge for a in start)
        high = tuple(-(-b // edge) for b in stop)
        chunks = list(product(*(range(a, b) for a, b in zip(low, high))))
        with ThreadPoolExecutor(self._threads) as pool:
            # both levels are fetched at the same time
            pending = pool.submit(_half_region, self._half, low, high, edge)
            frames = sync(self._shards.frames(chunks, self._concurrency))
            half = pending.result()
            e = edge // 2

            def place(chunk: Index3, frame: bytes) -> None:
                small = half[tuple(slice((c - a) * e, (c - a + 1) * e) for c, a in zip(chunk, low))]
                block = np.frombuffer(decompress_with_half(frame, np.ascontiguousarray(small), edge**3), np.uint8)
                begin = [c * edge for c in chunk]
                a = [max(s, b) for s, b in zip(start, begin)]
                z = [min(s, b + edge) for s, b in zip(stop, begin)]
                out[tuple(slice(p - s, q - s) for p, q, s in zip(a, z, start))] = block.reshape(edge, edge, edge)[
                    tuple(slice(p - b, q - b) for p, q, b in zip(a, z, begin))
                ]

            jobs = [pool.submit(place, c, f) for c, f in zip(chunks, frames) if f is not None]
            for job in jobs:
                job.result()
        return out


class PyramidGroup:
    """A multiscale group: like the zarr group, with levels that find their half-size copy."""

    def __init__(self, group: zarr.Group) -> None:
        self.group = group
        self.attrs = group.attrs

    def __getitem__(self, name: str) -> Any:
        array = self.group[name]
        half = isinstance(array, zarr.Array) and _half_name(array)
        return PyramidArray(array, self[half]) if half else array

    def __iter__(self) -> Iterator[str]:
        return iter(self.group)

    def __contains__(self, name: str) -> bool:
        return name in self.group


def _half_name(array: zarr.Array) -> str | None:
    path = (array.path + "/" if array.path else "") + "zarr.json"
    if array.metadata.zarr_format != 3:
        return None
    data = sync(array.store.get(path, default_buffer_prototype()))
    codecs = json.loads(data.to_bytes())["codecs"] if data is not None else []
    for codec in codecs:
        for inner in codec.get("configuration", {}).get("codecs", []):
            if inner["name"] == HALF_CODEC_NAME:
                return inner.get("configuration", {}).get("half")
    return None


def open_group(store: Any, mode: str = "r", **kwargs: Any) -> PyramidGroup:
    """Open a multiscale volume for reading; arguments as for ``zarr.open_group``."""
    if mode != "r":
        raise ValueError("volumes are opened for reading only; use convert to write one")
    return PyramidGroup(zarr.open_group(store, mode="r", **kwargs))


def convert(source: Any, destination: Any, *, level: str = "0", half: str = "1", predictor: str = "fast", threads: int | None = None) -> dict[str, int]:
    """Copy a volume, coding ``level`` with ``half``; returns bytes before and after for that level.

    Both levels must be sharded as described in :class:`_Shards`. All other
    keys are copied unchanged. Each new chunk is decoded and compared before
    its shard is written, and no chunk becomes larger.
    """
    src = zarr.open_group(source, mode="r")
    if src.path:
        raise ValueError("open the multiscale group itself as the root of a store")
    shards, small = _Shards(src[level]), src[half]
    if _half_name(shards.array):
        raise ValueError(f"level {level} already uses a half-size copy")
    _check_half(shards.array, small)
    if zarr.storage.StorePath is type(destination) or isinstance(destination, Store):
        store = destination.store if not isinstance(destination, Store) else destination
    else:
        store = zarr.storage.LocalStore(destination)
    prototype = default_buffer_prototype()
    edge, total = shards.edge[0], {"before": 0, "after": 0, "chunks": 0, "pyramid": 0}

    def code(job: tuple[Index3, bytes, np.ndarray]) -> tuple[Index3, bytes, int]:
        chunk, old, copy = job
        block = decompress(old, edge**3)
        new = compress_with_half(np.frombuffer(block, np.uint8).reshape(edge, edge, edge), copy, predictor)
        if len(new) >= len(old):
            new = old
        elif decompress_with_half(new, copy, edge**3) != block:
            raise RuntimeError(f"chunk {chunk} does not decode to itself")
        return chunk, new, len(old)

    async def copy_rest() -> None:
        prefix = level + "/c/"
        async for key in src.store.list():
            if not key.startswith(prefix) and key != level + "/zarr.json":
                data = await src.store.get(key, prototype)
                if data is not None:
                    await store.set(key, data)

    sync(copy_rest())
    with ThreadPoolExecutor(threads) as pool:
        for shard in product(*(range(-(-n // s)) for n, s in zip(shards.array.shape, shards.shard))):
            index = sync(shards.index(shard))
            if index is None:
                continue
            inner = [i for i in product(*map(range, shards.per)) if int(index[i][0]) != _EMPTY]
            low = tuple(s * p for s, p in zip(shard, shards.per))
            frames = sync(shards.frames([tuple(a + b for a, b in zip(low, i)) for i in inner], 32))  # type: ignore[misc]
            region = _half_region(small, low, tuple(a + p for a, p in zip(low, shards.per)), edge)  # type: ignore[arg-type]
            e = edge // 2
            jobs = [(i, f, np.ascontiguousarray(region[tuple(slice(k * e, k * e + e) for k in i)])) for i, f in zip(inner, frames)]
            table = np.full((*shards.per, 2), _EMPTY, "<u8")
            size = 16 * int(np.prod(shards.per)) + 4
            body, offset = [], 0 if shards.at_end else size
            for i, new, old_size in pool.map(code, jobs):  # type: ignore[arg-type]
                table[i] = offset, len(new)
                body.append(new)
                offset += len(new)
                total["before"] += old_size
                total["after"] += len(new)
                total["chunks"] += 1
                total["pyramid"] += needs_half(new)
            raw = table.tobytes()
            raw += google_crc32c.value(raw).to_bytes(4, "little")
            data = b"".join([*body, raw] if shards.at_end else [raw, *body])
            sync(store.set(shards.key(shard), cpu.Buffer.from_bytes(data)))
            shards.indexes.clear()
    path = level + "/zarr.json"
    meta = json.loads(sync(src.store.get(path, prototype)).to_bytes())
    codec = meta["codecs"][0]["configuration"]["codecs"][1]
    codec["name"] = HALF_CODEC_NAME  # readers that do not know it refuse the level instead of misreading it
    codec.setdefault("configuration", {})["half"] = half
    sync(store.set(path, cpu.Buffer.from_bytes(json.dumps(meta, indent=2).encode())))
    return total


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m vc_delta3d.pyramid", description=convert.__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--level", default="0")
    parser.add_argument("--half", default="1")
    args = parser.parse_args()
    t = convert(args.source, args.destination, level=args.level, half=args.half)
    change = 100 * (t["after"] / t["before"] - 1) if t["before"] else 0.0
    print(f"level {args.level}: {t['before']} -> {t['after']} bytes ({change:+.1f} %), {t['pyramid']} of {t['chunks']} chunks use the copy")


if __name__ == "__main__":
    main()
