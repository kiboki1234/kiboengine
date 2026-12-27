"""The online reader must fail closed when a block or the traversal changes."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("kiboengine._predict")
from kiboengine.video.cli import parse
from kiboengine.video.online import BLOCK, BlockCache, FixedTextProjection, OnlineStore


def test_block_limit_checksum_and_tail():
    data = memoryview(bytearray(BLOCK + 64))
    cache = BlockCache(len(data))
    cache.remember("w", data)
    cache.remember("x", data)
    assert 0 < cache.size < len(data)
    dst = memoryview(bytearray(len(data)))
    assert not cache.restore("x", dst)
    assert cache.restore("w", dst) and data == dst
    encoded, crc = cache.blocks["w"][0]
    cache.blocks["w"][0] = (encoded, crc ^ 1)
    with pytest.raises(IOError):
        cache.restore("w", dst)


@pytest.mark.parametrize("rows", [1, 17, 512])
@torch.no_grad()
def test_whole_prompt_projection(rows):
    counts = SimpleNamespace(context_hits=0, context_bytes=0)
    layer = FixedTextProjection(torch.nn.Identity(), counts)
    x = torch.zeros(2, rows, 64)
    x[0, : min(rows, 42)] = 3.5
    x[1, 0, :2] = torch.tensor([-0.0, float("nan")])
    y = layer(x)
    assert torch.equal(layer(x).view(torch.int32), y.view(torch.int32))
    assert counts.context_hits == 1 and counts.context_bytes <= x.nbytes


def test_online_cli():
    base = ["--plan", "--online-predictive"]
    assert parse(base + ["--detail"]).lean_vae
    for flags in [[], ["--detail", "--predictive", "x"], ["--detail", "--resume-from", "x"]]:
        with pytest.raises(SystemExit):
            parse(base + flags)


def test_online_resume(tmp_path):
    base = ["--plan", "--detail", "--online-predictive"]
    options = vars(parse(base + ["--prompt", "Rain", "--seed", "4817", "--frames", "81"]))
    metadata = tmp_path / "metrics.json"
    metadata.write_text(json.dumps({"options": options}, default=str))
    args = base + ["--resume-from", str(tmp_path)]
    resumed = parse(args)
    assert (resumed.prompt, resumed.frames, resumed.seed) == ("Rain", 81, 4817)
    with pytest.raises(SystemExit):
        parse(args + ["--prompt", "Sun"])
    options["online_predictive"] = False
    metadata.write_text(json.dumps({"options": options}, default=str))
    with pytest.raises(SystemExit):
        parse(args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_online_reader_order_and_device(tmp_path):
    weights = {str(i): torch.randn(128 + i, 1024) for i in range(6)}
    weights["blocks.0.attn2.to_k.weight"] = torch.randn(512)
    save_file(weights, str(tmp_path / "model.safetensors"))
    with OnlineStore(tmp_path, 2**31) as reader:
        for step in range(3):
            reader.start_step()
            for key, val in weights.items():
                if step and "attn2" in key:
                    continue
                assert torch.equal(reader.to_cuda(key, "cuda").cpu(), val)
            reader.end_step()
        assert reader.read_bytes == sum(t.nbytes for t in weights.values())
        assert reader.prefetched == 12
        reader.start_step()
        with pytest.raises(RuntimeError, match="traversal changed"):
            reader.to_cuda("5", "cuda")
