"""Opt-in native codec, corruption, arbitrary rows and asynchronous transfer tests."""

import json
import os
import random

import pytest
import torch
from safetensors.torch import save_file

predict = pytest.importorskip("kiboengine._predict")
from kiboengine.video.detail import FileHistory
from kiboengine.video.pack_wan import STAGES, pack_model
from kiboengine.video.predictive import PredictiveStore


@pytest.mark.parametrize("width", [2, 4])
def test_prediction_roundtrip(width):
    rng = random.Random(26)
    for n in (1, 16, 64, 256, 1024, 4071, 1048576):
        for kind in ("random", "clustered"):
            data = bytearray(rng.randbytes(width * n))
            if kind == "clustered":
                data[width - 1 :: width] = bytes([61, 189] * (n // 2) + [61] * (n % 2))
                data[-1] = 255
            buf = bytearray(len(data))
            count, check = predict.transform(data, buf, width, True)
            if kind == "clustered" and n >= 64 and n % 16 == 0:
                assert count < len(data)
            raw = bytearray(len(data))
            assert predict.transform(buf[:count], raw, width, False) == (len(data), check)
            assert raw == data


def test_predictor_rejects_invalid_buffers():
    a = bytearray(256)
    for src, dst, width in [
        (a, a, 4),
        (b"", a, 2),
        (a[:100], a, 2),
        (a, a[:10], 4),
        (a[:30], a, 3),
        (bytes(193) + b"\xff" * 4, a, 2),
    ]:
        with pytest.raises(ValueError):
            predict.transform(src, dst, width, False)


def test_packed_history_uses_exact_blocks_and_checks_reads(tmp_path):
    history = FileHistory(tmp_path, minimum=1, chunks=3, packed=True)
    data = torch.ones(1, 8, 2, 257, 256).transpose(-1, -2)
    data[0, 0, 0, 0, :3] = torch.tensor([float("inf"), -0.0, float("nan")])
    history.bind(None, (), {})
    history[0] = data
    assert history.codec.encoded == 2
    assert history.bytes_written < data.nbytes
    history.bind(None, (), {})
    previous = history[0]
    assert previous is history[0]
    assert history.codec.read_bytes == history.bytes_written
    assert torch.equal(previous.view(torch.int32), data.view(torch.int32))
    history[0] = -data
    assert len(list(tmp_path.iterdir())) == 1
    history.bind(None, (), {})
    assert torch.equal(history[0].view(torch.int32), (-data).view(torch.int32))
    history[0] = data
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="Unexpected reuse"):
        _ = history[0]


def test_bad_history_checksum(tmp_path):
    history = FileHistory(tmp_path, minimum=1, packed=True)
    history[0] = torch.ones(256)
    path = next(tmp_path.iterdir())
    with path.open("r+b") as fp:
        fp.seek(1)
        fp.write(b"\x7f")
    with pytest.raises(IOError, match="checksum"):
        _ = history[0]
    path.write_bytes(b"")
    with pytest.raises(IOError, match="Truncated"):
        _ = history[0]


@pytest.fixture
def weights(tmp_path):
    generator = torch.Generator().manual_seed(81)
    model = tmp_path / "original"
    root = tmp_path / "packed"
    tensors = {}
    for stage in STAGES:
        folder = model / stage
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        file = "diffusion_pytorch_model.safetensors" if stage == "vae" else "model.safetensors"
        dtype = torch.bfloat16 if stage == "text_encoder" else torch.float32
        tensors[stage] = {
            "shared.weight": torch.randn((128, 1024), generator=generator, dtype=dtype),
            "b": torch.randn((31,), generator=generator, dtype=dtype),
        }
        save_file(tensors[stage], str(folder / file))
    pack_model(model, root)
    return model, root, tensors


def test_predicted_rows_and_corruption(weights):
    model, root, tensors = weights
    with pytest.raises(ValueError, match="outside"):
        pack_model(model, model / "bad")
    with pytest.raises(FileExistsError):
        pack_model(model, root)
    for stage in STAGES:
        with PredictiveStore(root, stage, model / stage) as store:
            expected = tensors[stage]["shared.weight"]
            assert torch.equal(store.rows("shared.weight", 12, 116), expected[12:116])
            assert torch.equal(store.rows("shared.weight"), expected)
            assert torch.equal(store.rows("b"), tensors[stage]["b"])
            with pytest.raises(ValueError):
                store.rows("b", 10, 32)
    with (root / "vae" / "weights.kibo").open("r+b") as f:
        first = f.read(1)
        f.seek(0)
        f.write(bytes([first[0] ^ 1]))
    with PredictiveStore(root, "vae", model / "vae") as store, pytest.raises(IOError, match="checksum"):
        store.rows("b")
    (root / "vae" / "kibo.index.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="checksum"):
        PredictiveStore(root, "vae", model / "vae")
    os.utime(model / "transformer" / "model.safetensors", ns=(1000000000, 1000000000))
    with pytest.raises(ValueError, match="changed"):
        PredictiveStore(root, "transformer", model / "transformer")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_prediction_pinned_slots(weights):
    model, root, tensors = weights
    for stage in STAGES:
        with PredictiveStore(root, stage, model / stage) as store:
            keys = ["shared.weight", "b"] * 4
            values = [store.to_cuda(k, torch.device("cuda")) for k in keys]
            for k, value in zip(keys, values):
                assert torch.equal(value.cpu(), tensors[stage][k])
            assert store.stats()["staging_bytes"] <= 16 * 1024**2
