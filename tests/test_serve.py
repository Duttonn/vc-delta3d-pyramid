import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from test_pyramid import build  # noqa: E402
from zarr.core.buffer import cpu  # noqa: E402
from zarr.storage import MemoryStore  # noqa: E402

from vc_delta3d import pyramid, serve  # noqa: E402


@pytest.fixture(scope="module")
def volume():
    source, levels = build((150, 129, 200))
    target = MemoryStore()
    pyramid.convert(source, target)
    http = serve.server(target, 0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/", levels
    http.shutdown()
    http.server_close()


def ask(url, method="GET", **headers):
    return urllib.request.urlopen(urllib.request.Request(url, method=method, headers=headers), timeout=30)


def status(url, **headers):
    try:
        return ask(url, **headers).status
    except urllib.error.HTTPError as error:
        return error.code


def test_an_unaware_reader_gets_every_voxel(volume, tmp_path):
    # what a reader of plain Zarr v3 fetches, laid down as files and opened by zarr alone
    url, levels = volume
    (tmp_path / "zarr.json").write_bytes(ask(url + "zarr.json").read())
    for name, data in enumerate(levels):
        meta = json.loads(ask(f"{url}{name}/zarr.json").read())
        assert "half" not in json.dumps(meta["codecs"])
        chunk = meta["chunk_grid"]["configuration"]["chunk_shape"]
        (tmp_path / str(name)).mkdir()
        (tmp_path / str(name) / "zarr.json").write_text(json.dumps(meta))
        for index in np.ndindex(*(-(-n // c) for n, c in zip(data.shape, chunk))):
            key = f"{name}/c/" + "/".join(map(str, index))
            if status(url + key) == 200:
                path = tmp_path / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(ask(url + key).read())
    group = zarr.open_group(tmp_path, mode="r")
    for name, data in enumerate(levels):
        assert np.array_equal(group[str(name)][...], data)


@pytest.mark.parametrize("key", ["0/c/0/0/0", "1/c/0/0/0"])  # decoded, passed on as stored
def test_ranges_and_head(volume, key):
    url = volume[0] + key
    whole = ask(url).read()
    head = ask(url, "HEAD")
    assert int(head.headers["Content-Length"]) == len(whole) and head.read() == b""
    for asked, part in [("bytes=5-20", whole[5:21]), ("bytes=100-", whole[100:]), ("bytes=-68", whole[-68:]), ("bytes=9-999999999", whole[9:])]:
        reply = ask(url, Range=asked)
        assert reply.status == 206 and reply.read() == part
    assert status(url, Range="bytes=999999999-") == 416


def test_what_is_not_there(volume):
    url = volume[0]
    for key in ["9/zarr.json", "0/c/9/0/0", "0/c/0/0", "../secret", "0/../zarr.json", "%2e%2e/x", "0//zarr.json"]:
        assert status(url + key) == 404, key


def test_browser_headers(volume):
    reply = ask(volume[0] + "0/zarr.json", "OPTIONS", Origin="https://example.org")
    assert reply.status == 204 and reply.headers["Access-Control-Allow-Origin"] == "*"


def test_damaged_chunk_is_an_error():
    source, _ = build((64, 64, 64))
    target = MemoryStore()
    pyramid.convert(source, target)
    data = bytearray(target._store_dict["0/c/0/0/0"].to_bytes())
    assert data[:4] == b"NCP1"
    data[8] ^= 1  # the checksum of the half-size copy
    target._store_dict["0/c/0/0/0"] = cpu.Buffer.from_bytes(bytes(data))
    http = serve.server(target, 0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        assert status(f"http://127.0.0.1:{http.server_port}/0/c/0/0/0") == 500
    finally:
        http.shutdown()
        http.server_close()
