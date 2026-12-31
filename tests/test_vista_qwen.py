"""Imágenes de Qwen3.6 en el núcleo propio, frente a transformers con los mismos pesos."""

import ctypes
import json

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")
torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

import gguf  # noqa: E402
import tiny_hybrid  # noqa: E402
from test_gemma import fake  # noqa: E402, F401
from test_quant import small  # noqa: E402

from kiboengine import mirar  # noqa: E402
from kiboengine.qwen_vision import QwenVision, readable, shape  # noqa: E402
from kiboengine.sights import spans  # noqa: E402

WIDE, HEADS, INNER, DEPTH, R = 128, 4, 272, 3, np.random.default_rng(9)
VISION = dict(depth=DEPTH, hidden_size=WIDE, intermediate_size=INNER, num_heads=HEADS, in_channels=3, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=tiny_hybrid.H, num_position_embeddings=144, hidden_act="gelu_pytorch_tanh")


def write_eyes(folder, model):
    """La vista de ``model`` en el formato de llama.cpp."""
    w = gguf.GGUFWriter(folder / "mmproj-f16.gguf", "clip")
    w.add_string("clip.projector_type", "qwen3vl_merger")
    for k, v in dict(projection_dim=tiny_hybrid.H, patch_size=16, embedding_length=WIDE, feed_forward_length=INNER, block_count=DEPTH, spatial_merge_size=2).items():
        w.add_uint32("clip.vision." + k, v)
    w.add_uint32("clip.vision.attention.head_count", HEADS)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    names = {"attn.qkv": "attn_qkv", "attn.proj": "attn_out", "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down", "norm1": "ln1", "norm2": "ln2"}
    whole = {"pos_embed.weight": "v.position_embd.weight", "patch_embed.proj.bias": "v.patch_embd.bias", "merger.norm.": "v.post_ln.", "merger.linear_fc1.": "mm.0.", "merger.linear_fc2.": "mm.2."}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.ndim > 1 and "pos_embed" not in k:
                v.copy_(v.half().float())
            a = v.numpy()
            if k == "patch_embed.proj.weight":
                w.add_tensor("v.patch_embd.weight", np.ascontiguousarray(a[:, :, 0], np.float16)), w.add_tensor("v.patch_embd.weight.1", np.ascontiguousarray(a[:, :, 1], np.float16))
                continue
            if k.startswith("blocks."):
                _, l, rest = k.split(".", 2)
                part, end = rest.rsplit(".", 1)
                name = f"v.blk.{l}.{names[part]}.{end}"
            else:
                name = next(b + k[len(a_) :] for a_, b in whole.items() if k.startswith(a_))
            w.add_tensor(name, a.astype(np.float16) if a.ndim > 1 and "position" not in name else a.copy())
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe as c
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q

    root = tmp_path_factory.mktemp("vista")
    text = tiny_hybrid.write(root)
    torch.manual_seed(2)
    config = c.Qwen3_5MoeConfig(text_config=tiny_hybrid.TEXT, vision_config=VISION, image_token_id=7, video_token_id=8, vision_start_token_id=5, vision_end_token_id=6)
    whole = q.Qwen3_5MoeForConditionalGeneration(config).float().eval()
    whole.model.language_model.load_state_dict(text.model.state_dict())
    whole.lm_head.load_state_dict(text.lm_head.state_dict())
    with torch.no_grad():
        for p in whole.model.visual.parameters():
            p.copy_(torch.randn_like(p) * (0.03 if p.ndim > 1 else 0.1) + (1.0 if p.ndim == 1 else 0))
    write_eyes(root, whole.model.visual)
    return root, whole


def seen(whole, photo):
    """Lo que ve transformers: (casillas, [1, filas, columnas])."""
    side = 32
    w, h = shape(*photo.size, side)
    x = np.asarray(photo.resize((w, h), Image.BICUBIC) if photo.size != (w, h) else photo, np.float32).transpose(2, 0, 1) / 255 * 2 - 1
    x = np.stack([x, x])
    rows, cols = h // 16, w // 16
    x = x.reshape(1, 2, 3, rows // 2, 2, 16, cols // 2, 2, 16).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(rows * cols, -1)
    grid = torch.tensor([[1, rows, cols]])
    with torch.no_grad():
        return whole.model.visual(torch.from_numpy(np.ascontiguousarray(x)), grid_thw=grid).pooler_output.numpy(), grid, torch.from_numpy(x.copy())


def photo(w, h):
    return Image.fromarray(R.integers(0, 256, (h, w, 3), np.uint8))


@pytest.mark.parametrize("size", [((256, 320), (256, 320)), ((900, 600), (896, 608)), ((48, 48), (256, 256)), ((1600, 1600), (1024, 1024)), ((1600, 1200), (1152, 864)), ((9000, 20), (8992, 32)), ((40, 90000), (32, 32768))])
def test_sizes(size):
    w, h = shape(*size[0], 32)
    assert (w, h) == size[1] and 64 <= w * h // 1024 <= 1024


def test_it_sees_the_same_as_transformers(pair, fake):  # noqa: F811
    root, whole = pair
    a, b = photo(256, 320), photo(500, 330)
    wants = [seen(whole, x)[0] for x in (a, b)]
    assert mirar.own(root) and readable(mirar.own(root))["inner"] == INNER
    close = lambda x, y: x.shape == y.shape and np.abs(x - y).max() < 2e-4 * np.abs(y).max()  # noqa: E731
    with small(root) as m:
        eyes = QwenVision(m, mirar.own(root))
        here = [eyes.look(x) for x in (a, b)]
        assert all(map(close, here, wants)) and eyes.grid == (10, 16)
        eyes.close()
    fake[0].fake_set(-1, ctypes.c_double(0))
    with small(root, gpu_mib=None, library=fake[1], cache_mib=20) as m:
        eyes, slots = QwenVision(m, mirar.own(root)), m.card.slots
        assert all(close(eyes.look(x), y) and eyes.bench for x, y in zip((a, b), wants, strict=True)), eyes.error
        eyes.rest()
        assert not m.card.loan and m.card.slots >= slots - 1
        fake[0].fake_set(9, ctypes.c_double(0))
        assert eyes.look(a).tobytes() == here[0].tobytes() and eyes.error and not eyes.bench
        eyes.close()


@pytest.mark.parametrize("card", [False, True])
def test_a_text_with_pictures_matches_transformers(pair, fake, card):  # noqa: F811
    root, whole = pair
    pictures = [photo(256, 320), photo(352, 256)]
    looks = [seen(whole, x) for x in pictures]
    ids, types, blocks = R.integers(10, 300, 12).tolist(), [0] * 12, []
    for cells, _, _ in looks:
        ids += [5]
        types += [0]
        blocks.append((len(ids), len(ids) + len(cells)))
        ids += [7] * len(cells)
        types += [1] * len(cells)
        ids += [6, *R.integers(10, 300, 9).tolist()]
        types += [0] * 10
    more = R.integers(10, 300, 6).tolist()
    ids, types = ids + more, types + [0] * 6
    with torch.no_grad():
        want = whole(
            input_ids=torch.tensor([ids]), mm_token_type_ids=torch.tensor([types]), pixel_values=torch.cat([x for _, _, x in looks]), image_grid_thw=torch.cat([g for _, g, _ in looks]), use_cache=False
        ).logits[0].numpy()  # fmt: skip
    fake[0].fake_set(-1, ctypes.c_double(0))
    options = dict(gpu_mib=None, library=fake[1], cache_mib=20, bulk=2) if card else {}
    with small(root, **options) as m:
        mine = list(ids)
        for i, ((a, b), (cells, grid, _)) in enumerate(zip(blocks, looks, strict=True)):
            mine[a:b] = m.show(bytes([i]) * 8, cells, (int(grid[0, 1]) // 2, int(grid[0, 2]) // 2))
        assert spans(mine) == blocks and bool(m.seat) == card
        for cut in (blocks[1][0] - 1, len(ids) - 6):  # de dos veces, y de una
            got = [m.prefill(mine[:cut], m.forward)] if cut < len(ids) - 6 else []
            at = cut if got else 0
            got += [m.prefill(mine[at : len(ids) - 6], m.forward), *(m.forward([t]) for t in more)]
            marks = [*([cut - 1] if cut < len(ids) - 6 else []), *range(len(ids) - 7, len(ids))]
            assert np.abs(np.stack(got) - want[marks]).max() < 3e-4 * np.abs(want).max()
            m.reset()


def test_the_place_of_each_cell_matters(pair):
    """El límite de la prueba anterior distingue filas de columnas: con los ejes cambiados no se cumple."""
    root, whole = pair
    cells, grid, pixels = seen(whole, photo(256, 320))
    ids = [9, 5, *[7] * 80, 6, *R.integers(10, 300, 8).tolist()]
    with torch.no_grad():
        want = whole(input_ids=torch.tensor([ids]), mm_token_type_ids=torch.tensor([[int(i == 7) for i in ids]]), pixel_values=pixels, image_grid_thw=grid, use_cache=False).logits[0, -1].numpy()
    with small(root) as m:
        mine = [9, 5, *m.show(b"a" * 8, cells, (10, 8)), *ids[82:]]
        off = []
        for turn in (0, 1):
            m.side = np.roll(m.side, turn)
            m.reset()
            off.append(np.abs(m.forward(mine) - want).max() / np.abs(want).max())
        assert off[0] < 3e-4 and off[1] > 3 * off[0], off


def test_a_conversation_with_a_picture(pair, monkeypatch):
    """De la foto a las casillas, con sus marcas y su forma, y la siguiente pregunta solo lee lo nuevo."""
    root, _ = pair
    assert json.loads((root / "config.json").read_text())["model_type"] == "qwen3_5_moe"

    class Words:
        def token_to_id(self, name):
            return {"<|vision_start|>": 5, "<|vision_end|>": 6}.get(name)

    with small(root) as m:
        sight = mirar.Sight(m, Words(), mirar.own(root), lambda **_: None)
        image = mirar.picture(photo(352, 256))
        placed = sight.place([dict(role="user", content="mira", images=[image])])
        ids = sight.encode(placed[0]["content"], lambda part: [20] * len(part))
        assert spans(ids) == [(1, 1 + 88)] and ids[0] == 5 and ids[89:] == [6, 20, 20, 20, 20]
        m.forward(ids)
        assert m.pos == len(ids) and m.turned == 1 + 11 + 5
        sight.forget()
        assert len(m.sights) == 1
        sight.images = []
        sight.forget()
        assert not m.sights
        sight.close()
