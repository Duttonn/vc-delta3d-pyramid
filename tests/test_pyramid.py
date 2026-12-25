import json

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from zarr.codecs import BytesCodec  # noqa: E402
from zarr.core.buffer import cpu  # noqa: E402
from zarr.core.sync import sync  # noqa: E402
from zarr.storage import MemoryStore, StorePath  # noqa: E402

import vc_delta3d  # noqa: E402
from vc_delta3d import pyramid  # noqa: E402
from vc_delta3d.zarr3 import Delta3DCodec  # noqa: E402


def field(shape, seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    v = 100 + 50 * np.sin(z / 9 + y / 23) + 30 * np.sin(x / 7) + rng.normal(0, 4, shape)
    v[x + y < shape[2] // 3] = 0  # an empty, masked corner
    return np.clip(v, 0, 255).astype(np.uint8)


def halve(v):
    v = np.pad(v, [(0, n % 2) for n in v.shape])
    mean = v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, v.shape[2] // 2, 2).mean((1, 3, 5))
    return np.rint(mean).astype(np.uint8)


def build(shape, location="end", floor=False):
    store, levels = MemoryStore(), [field(shape)]
    levels += [halve(levels[0])]
    if floor:
        levels[1] = levels[1][tuple(slice(0, n // 2) for n in shape)]
    levels += [halve(levels[1])]
    group = zarr.create_group(store, attributes={"name": "test"})
    for i, data in enumerate(levels):
        sharding = zarr.codecs.ShardingCodec(chunk_shape=(64,) * 3, codecs=[BytesCodec(), Delta3DCodec()], index_location=location)
        array = group.create_array(str(i), shape=data.shape, dtype="uint8", chunks=(128,) * 3, serializer=sharding, compressors=None, fill_value=0)
        array[...] = data
    return store, levels


@pytest.mark.parametrize("location", ["end", "start"])
def test_convert_and_read(location):
    source, levels = build((150, 129, 200), location)
    target = MemoryStore()
    total = pyramid.convert(source, target)
    assert 0 < total["after"] < 0.95 * total["before"] and total["pyramid"] > 0
    group = pyramid.open_group(target)
    assert group.attrs["name"] == "test" and sorted(group) == ["0", "1", "2"]
    volume = group["0"]
    assert isinstance(volume, pyramid.PyramidArray) and isinstance(group["1"], zarr.Array)
    assert np.array_equal(volume[...], levels[0]) and np.array_equal(np.asarray(volume), levels[0])
    for key in [np.s_[3], np.s_[-1, :, 5:80], np.s_[60:70, 127:129, 190:], np.s_[..., 199], np.s_[149, 128, 199], np.s_[5:5], np.s_[10:500, 0]]:
        got = volume[key]
        assert np.array_equal(got, levels[0][key]) and got.shape == levels[0][key].shape
    for i in (1, 2):
        assert np.array_equal(group[str(i)][...], levels[i])


def test_half_size_rounded_down():
    source, levels = build((150, 129, 201), floor=True)
    target = MemoryStore()
    assert pyramid.convert(source, target)["pyramid"] > 0
    assert np.array_equal(pyramid.open_group(target, mode="r")["0"][...], levels[0])
    with pytest.raises(ValueError, match="reading only"):
        pyramid.open_group(target, mode="a")


def test_unsuitable_volumes_are_refused_before_writing():
    source, _ = build((130, 130, 130))
    target, again = MemoryStore(), MemoryStore()
    with pytest.raises(ValueError, match="half-size copy of shape"):
        pyramid.convert(source, again, half="2")
    pyramid.convert(source, target)
    with pytest.raises(ValueError, match="already"):
        pyramid.convert(target, again)
    nested = MemoryStore()
    zarr.create_group(nested).create_group("scan")
    with pytest.raises(ValueError, match="root"):
        pyramid.convert(StorePath(nested, "scan"), again)
    assert not again._store_dict


def test_volumes_without_the_copy_read_as_before():
    source, levels = build((130, 64, 64))
    level = pyramid.open_group(source)["0"]
    assert isinstance(level, zarr.Array) and np.array_equal(level[...], levels[0])


def test_other_downsampling_is_exact_and_never_larger():
    source, levels = build((128, 128, 128))
    group = zarr.open_group(source, mode="r+")
    group["1"][...] = levels[0][::2, ::2, ::2]  # single voxels instead of means
    target = MemoryStore()
    total = pyramid.convert(source, target)
    assert total["after"] <= total["before"]
    assert np.array_equal(pyramid.open_group(target)["0"][...], levels[0])


def test_plain_zarr_and_wrong_copies_fail_loudly():
    source, levels = build((64, 64, 128))
    target = MemoryStore()
    pyramid.convert(source, target)
    with pytest.raises(Exception, match="half-size copy"):
        zarr.open_group(target, mode="r")["0"][...]
    copy = zarr.open_group(target, mode="r+")["1"]
    copy[10, 20, 40] = 255 - copy[10, 20, 40]
    with pytest.raises(ValueError, match="half-size copy"):
        pyramid.open_group(target)["0"][...]


def test_damaged_index_is_reported():
    source, _ = build((64, 64, 64))
    target = MemoryStore()
    pyramid.convert(source, target)
    raw = bytearray(sync(target.get("0/c/0/0/0", zarr.core.buffer.default_buffer_prototype())).to_bytes())
    raw[-9] ^= 1
    sync(target.set("0/c/0/0/0", cpu.Buffer.from_bytes(bytes(raw))))
    with pytest.raises(ValueError, match="damaged shard index"):
        pyramid.open_group(target)["0"][...]


def test_metadata_names_the_copy():
    source, _ = build((64, 64, 64))
    target = MemoryStore()
    pyramid.convert(source, target)
    meta = json.loads(sync(target.get("0/zarr.json", zarr.core.buffer.default_buffer_prototype())).to_bytes())
    codec = meta["codecs"][0]["configuration"]["codecs"][1]
    assert codec["name"] == "vc-delta3d-half" and codec["configuration"]["half"] == "1"


@pytest.mark.parametrize("edge", [32, 64, 128, 256])
def test_bytes_functions(edge):
    v = field((edge,) * 3, 1)
    h = halve(v)
    frame = vc_delta3d.compress_with_half(v, h)
    assert vc_delta3d.decompress_with_half(frame, h, edge**3) == v.tobytes()
    if vc_delta3d.needs_half(frame):
        with pytest.raises(ValueError, match="half-size copy"):
            vc_delta3d.decompress(frame, edge**3)
    plain = vc_delta3d.compress_array(v)
    assert len(frame) <= len(plain) and not vc_delta3d.needs_half(plain)
    assert vc_delta3d.decompress_with_half(plain, h, edge**3) == v.tobytes()
    with pytest.raises(ValueError):
        vc_delta3d.compress_with_half(v, h[1:])
