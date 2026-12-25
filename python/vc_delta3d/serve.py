"""Show a converted volume to programs that do not know the half-size coding.

    python -m vc_delta3d.serve VOLUME.zarr        # http://127.0.0.1:8064/

The volume appears at that address as an ordinary Zarr v3 group. A level coded
with its half-size copy is decoded on the fly and shown as plain, unsharded
uint8 chunks; metadata and every other level are passed on as stored. Tested
readers: zarr-python, tensorstore, and vc_reader from the villa repository.

It listens on this computer only and never writes.
"""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from zarr.abc.store import RangeByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from .pyramid import PyramidArray, open_group

_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class _Volume:
    """Store keys and their bytes, with the converted levels in plain form."""

    def __init__(self, store: Any) -> None:
        group = open_group(store)
        self.store, self.root = group.group.store, group.group.path
        self.levels = {name: array for name in group if isinstance(array := group[name], PyramidArray)}

    @staticmethod
    def edge(array: PyramidArray) -> int:
        # two chunks a side need exactly one chunk of the half-size level
        return min(2 * array.chunks[0], 256)

    def metadata(self, name: str, data: bytes) -> bytes:
        meta = json.loads(data)
        edge = self.edge(self.levels[name])
        meta["chunk_grid"] = {"name": "regular", "configuration": {"chunk_shape": [edge] * 3}}
        meta["chunk_key_encoding"] = {"name": "default", "configuration": {"separator": "/"}}
        meta["codecs"] = [{"name": "bytes"}]
        meta["storage_transformers"] = []
        return json.dumps(meta).encode()

    def chunk(self, name: str, index: list[int]) -> bytes | None:
        array = self.levels[name]
        edge = self.edge(array)
        if any(i * edge >= n for i, n in zip(index, array.shape)):
            return None
        part = array[tuple(slice(i * edge, (i + 1) * edge) for i in index)]
        out = np.zeros((edge,) * 3, np.uint8)
        out[tuple(slice(0, n) for n in part.shape)] = part
        return out.tobytes() if out.any() else None

    def stored(self, key: str, request: Any = None) -> bytes | None:
        path = f"{self.root}/{key}" if self.root else key
        data = sync(self.store.get(path, default_buffer_prototype(), request))
        return None if data is None else data.to_bytes()

    def get(self, key: str) -> bytes | None:
        """A whole object that differs from what is stored, else KeyError."""
        name, _, rest = key.partition("/")
        if not key or key == "zarr.json":
            data = self.stored("zarr.json")
            if data is None:
                return None
            meta = json.loads(data)
            meta.pop("consolidated_metadata", None)  # it would describe the stored form
            return json.dumps(meta).encode()
        if name not in self.levels:
            raise KeyError(key)
        if rest == "zarr.json":
            data = self.stored(key)
            return None if data is None else self.metadata(name, data)
        found = re.fullmatch(r"c/(\d+)/(\d+)/(\d+)", rest)
        return self.chunk(name, [int(i) for i in found.groups()]) if found else None

    def size(self, key: str) -> int | None:
        try:
            return sync(self.store.getsize(f"{self.root}/{key}" if self.root else key))
        except FileNotFoundError:
            return None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    volume: _Volume

    def log_request(self, *args: Any) -> None:
        pass

    def reply(self, status: int, body: bytes = b"", length: int | None = None, **headers: str) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.reply(204)

    def do_GET(self) -> None:
        try:
            self.answer()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:  # a damaged chunk must not look like an empty one
            self.log_error("%s", error)
            self.reply(500, f"{type(error).__name__}: {error}".encode())

    do_HEAD = do_GET

    def answer(self) -> None:
        key = self.path.partition("?")[0].strip("/")
        if key and any(not re.fullmatch(r"[\w\-][\w.\-]*", part, re.ASCII) for part in key.split("/")):
            return self.reply(404)
        asked = _RANGE.match(self.headers.get("Range", ""))
        first, last = asked.groups() if asked else ("", "")
        try:
            body = self.volume.get(key)
            size = None if body is None else len(body)
        except KeyError:
            body, size = None, self.volume.size(key)
        if size is None:
            return self.reply(404)
        if not (first or last):
            start, stop, status = 0, size, 200
        else:
            start = int(first) if first else max(0, size - int(last))
            stop = min(size, int(last) + 1) if first and last else size
            status = 206
            if start >= stop:
                return self.reply(416, Content_Range=f"bytes */{size}")
        extra = {"Content_Range": f"bytes {start}-{stop - 1}/{size}"} if status == 206 else {}
        if self.command == "HEAD":
            return self.reply(status, length=stop - start, **extra)
        part = body[start:stop] if body is not None else self.volume.stored(key, RangeByteRequest(start, stop))
        if part is None or len(part) != stop - start:
            raise OSError(f"could not read {key}")
        self.reply(status, part, **extra)


def server(store: Any, port: int = 8064) -> ThreadingHTTPServer:
    """A server for the volume on 127.0.0.1; port 0 picks a free one."""
    handler = type("Handler", (_Handler,), {"volume": _Volume(store)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m vc_delta3d.serve", description=__doc__.split("\n")[0])
    parser.add_argument("volume")
    parser.add_argument("--port", type=int, default=8064)
    args = parser.parse_args()
    with server(args.volume, args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/  (decoded on the fly: {', '.join(http.RequestHandlerClass.volume.levels) or 'none'})", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
