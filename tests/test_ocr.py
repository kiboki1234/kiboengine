"""Unlimited-OCR en miniatura. La referencia usa las piezas de transformers: SAM, CLIP y Llama."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
Image = pytest.importorskip("PIL.Image")
from safetensors.torch import save_file  # noqa: E402

from kiboengine import vision  # noqa: E402
from kiboengine.ocr import IMAGE, Ocr, barred, blocks, clean  # noqa: E402

H, LAST, FIRST, EXPERTS, TOP = 1280, 6, 1, 8, 3
CONFIG = dict(
    model_type="unlimited_ocr", hidden_size=H, num_hidden_layers=3, num_attention_heads=10, num_key_value_heads=10, intermediate_size=128, moe_intermediate_size=64,
    n_routed_experts=EXPERTS, num_experts_per_tok=TOP, n_shared_experts=2, first_k_dense_replace=FIRST, max_position_embeddings=2048, sliding_window_size=LAST, topk_method="greedy",
    use_mla=False, bos_token_id=0, eos_token_id=1, vocab_size=512,
    vision_config=dict(width={"sam_vit_b": dict(heads=3, global_attn_indexes=[1]), "clip-l-14-224": dict(heads=16)}),
)  # fmt: skip


class Text(torch.nn.Module):
    """El modelo de texto con piezas de Llama. Lo recalcula todo en cada paso, con una máscara explícita."""

    def __init__(self):
        super().__init__()
        c = self.c = tr.LlamaConfig(hidden_size=H, num_attention_heads=10, num_key_value_heads=10, intermediate_size=128, num_hidden_layers=3, vocab_size=512, rms_norm_eps=1e-6, attn_implementation="eager")
        from transformers.models.llama import modeling_llama as L

        def mlp(inner):
            return L.LlamaMLP(tr.LlamaConfig(hidden_size=H, intermediate_size=inner))

        class Layer(torch.nn.Module):
            def __init__(self, l):
                super().__init__()
                self.input_layernorm, self.post_attention_layernorm = L.LlamaRMSNorm(H, 1e-6), L.LlamaRMSNorm(H, 1e-6)
                self.self_attn = L.LlamaAttention(c, l)
                self.mlp = mlp(128)
                if l >= FIRST:
                    self.mlp = torch.nn.Module()
                    self.mlp.experts = torch.nn.ModuleList(mlp(64) for _ in range(EXPERTS))
                    self.mlp.shared_experts, self.mlp.gate = mlp(128), torch.nn.Linear(H, EXPERTS, bias=False)

        self.embed_tokens, self.norm = torch.nn.Embedding(512, H), L.LlamaRMSNorm(H, 1e-6)
        self.layers, self.turn = torch.nn.ModuleList(Layer(l) for l in range(3)), L.LlamaRotaryEmbedding(c)
        self.lm_head = torch.nn.Linear(H, 512, bias=False)

    def forward(self, x, fixed):
        n = x.shape[1]
        row, col = torch.arange(n)[:, None], torch.arange(n)[None]
        see = (col <= row) & ((col < fixed) | (col > row - LAST))
        mask = torch.where(see, 0.0, -math.inf)[None, None]
        turn = self.turn(x, torch.arange(n)[None])
        for l, layer in enumerate(self.layers):
            x = x + layer.self_attn(layer.input_layernorm(x), position_embeddings=turn, attention_mask=mask)[0]
            y = layer.post_attention_layernorm(x)
            if l < FIRST:
                x = x + layer.mlp(y)
                continue
            weight, ids = layer.mlp.gate(y).softmax(-1).topk(TOP, -1)
            every = torch.stack([e(y) for e in layer.mlp.experts], -2)
            x = x + (every.gather(-2, ids[..., None].expand(*ids.shape, H)) * weight[..., None]).sum(-2) + layer.mlp.shared_experts(y)
        return self.lm_head(self.norm(x))[0]


def eyes():
    from transformers.models.clip.modeling_clip import CLIPEncoder
    from transformers.models.sam.modeling_sam import SamVisionEncoder

    c = tr.SamVisionConfig(hidden_size=96, num_hidden_layers=3, num_attention_heads=3, global_attn_indexes=[1], window_size=14, mlp_dim=384, output_channels=256, attn_implementation="eager")
    sam = SamVisionEncoder(c)
    clip = CLIPEncoder(tr.CLIPVisionConfig(hidden_size=1024, intermediate_size=128, num_hidden_layers=2, num_attention_heads=16, hidden_act="quick_gelu", layer_norm_eps=1e-5, attn_implementation="eager"))
    more = torch.nn.ParameterDict(dict(
        two=torch.randn(512, 256, 3, 3) * 0.02, three=torch.randn(1024, 512, 3, 3) * 0.02, start=torch.randn(1024), place=torch.randn(257, 1024) * 0.1,
        pre_w=torch.ones(1024) + 0.1 * torch.randn(1024), pre_b=torch.randn(1024) * 0.1, join_w=torch.randn(H, 2048) * 0.02, join_b=torch.randn(H) * 0.1, line=torch.randn(H), end=torch.randn(H),
    ))  # fmt: skip
    return sam, clip, more


def saved(sam, clip, more, text):
    """Los pesos con los nombres con que los publica Baidu."""
    out, s = {}, sam.state_dict()
    for k, v in s.items():
        for a, b in (("patch_embed.projection", "patch_embed.proj"), ("layers.", "blocks."), ("layer_norm1", "norm1"), ("layer_norm2", "norm2"), ("neck.conv1", "neck.0"), ("neck.layer_blocks.", "neck."), ("neck.conv2", "neck.2")):
            k = k.replace(a, b)
        k = k.replace("neck.norm1", "neck.1").replace("neck.norm2", "neck.3")
        out["model.sam_model." + k] = v
    c = clip.state_dict()
    for l in range(2):
        a, b = f"layers.{l}.", f"model.vision_model.transformer.layers.{l}."
        for x in ("weight", "bias"):
            out[f"{b}self_attn.qkv_proj.{x}"] = torch.cat([c[f"{a}self_attn.{n}_proj.{x}"] for n in "qkv"])
            for n in ("self_attn.out_proj", "mlp.fc1", "mlp.fc2", "layer_norm1", "layer_norm2"):
                out[f"{b}{n}.{x}"] = c[f"{a}{n}.{x}"]
    names = dict(two="sam_model.net_2.weight", three="sam_model.net_3.weight", start="vision_model.embeddings.class_embedding", place="vision_model.embeddings.position_embedding.weight")
    names |= dict(pre_w="vision_model.pre_layrnorm.weight", pre_b="vision_model.pre_layrnorm.bias", join_w="projector.layers.weight", join_b="projector.layers.bias", line="image_newline", end="view_seperator")
    out |= {"model." + n: more[k].data for k, n in names.items()}
    out |= {(k if k.startswith("lm_head") else "model." + k): v for k, v in text.state_dict().items()}
    return {k: v.bfloat16().contiguous().clone() for k, v in out.items() if "inv_freq" not in k}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("ocr")
    text, (sam, clip, more) = Text(), eyes()
    with torch.no_grad():
        for m in (text, sam, clip, more):
            for name, p in m.named_parameters():
                if "rel_pos" in name or "pos_embed" in name:
                    p.normal_(0, 0.05)
                p.data = p.data.bfloat16().float()
    save_file(saved(sam, clip, more, text), folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    return folder, text.eval(), sam.eval(), clip.eval(), more


def reference(sam, clip, more, images):
    """Las casillas de cada imagen, según transformers."""
    F = torch.nn.functional
    n = images.shape[-1] // 16
    x = sam.patch_embed.projection(images).permute(0, 2, 3, 1)
    place = F.interpolate(sam.pos_embed.permute(0, 3, 1, 2), size=(n, n), mode="bicubic", antialias=True, align_corners=False) if n != 64 else sam.pos_embed.permute(0, 3, 1, 2)
    x = x + place.permute(0, 2, 3, 1)
    for layer in sam.layers:
        x = layer(x)
        x = x[0] if isinstance(x, tuple) else x
    x = F.conv2d(F.conv2d(sam.neck(x), more["two"], stride=2, padding=1), more["three"], stride=2, padding=1)
    seen, side = x.flatten(2).transpose(1, 2), x.shape[-1]
    place = more["place"]
    if side != 16:
        grid = F.interpolate(place[1:].view(1, 16, 16, -1).permute(0, 3, 1, 2), size=(side, side), mode="bicubic", antialias=True, align_corners=False)
        place = torch.cat([place[:1], grid.permute(0, 2, 3, 1).reshape(side * side, -1)])
    y = torch.cat([more["start"].expand(len(seen), 1, -1), seen], 1) + place
    y = F.layer_norm(y, (1024,), more["pre_w"], more["pre_b"], 1e-5)
    y = clip(inputs_embeds=y).last_hidden_state[:, 1:]
    return F.linear(torch.cat([y, seen], -1), more["join_w"], more["join_b"]).view(len(seen), side, side, H)


def near(a, b, limit):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    assert np.abs(a - b).max() < limit * np.abs(b).max(), np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("side,many", [(1024, 1), (640, 3)])
def test_the_eyes_match_transformers(tiny, side, many):
    folder, _, *parts = tiny
    images = np.random.default_rng(1).uniform(-1, 1, (many, 3, side, side)).astype(np.float32)
    with torch.no_grad(), Ocr(folder, context=2000, cache_mib=2, threads=2) as m:
        m.vision.done = m.vision.total = 0
        near(m.vision.features(images), reference(*parts, torch.from_numpy(images)), 2e-4)


def written(m, ids, cells, count):
    """Las puntuaciones de cada palabra escrita. ``ids``: con los huecos de la imagen."""
    order = np.full(len(ids), -1)
    order[1 : 1 + len(cells)] = np.arange(len(cells))
    m.reset()
    m.seen, out = (cells, order), []
    out.append(m.prefill([t if o < 0 else 0 for t, o in zip(ids, order, strict=True)], m.forward))
    m.seen = None
    for r in m.memory:
        r.fixed = m.pos
    for _ in range(count):
        out.append(m.forward([int(out[-1].argmax())]))
    return np.stack(out)


@pytest.mark.parametrize("options", [dict(cache_mib=2), dict(cache_mib=64, look=1), dict(cache_mib=2, ahead=3)])
def test_writing_matches_llama_and_forgets_old_words(tiny, options):
    """La página se ve siempre entera y de lo escrito solo lo último, también tras dar la vuelta varias veces."""
    folder, text, *_ = tiny
    cells = np.random.default_rng(2).standard_normal((40, H)).astype(np.float32) * 0.5
    ids = [0, *[IMAGE] * 40, 5, 6, 7]
    with Ocr(folder, context=2000, threads=2, **options) as m:
        got = written(m, ids, cells, 4 * LAST)
        assert all(r.keys.shape[1] < len(ids) + LAST + 600 for r in m.memory)
        assert written(m, ids, cells, 4 * LAST).tobytes() == got.tobytes()  # otra página igual da lo mismo
    said = [int(g.argmax()) for g in got[:-1]]
    with torch.no_grad():
        x = text.embed_tokens(torch.tensor([[0, *[0] * 40, 5, 6, 7, *said]]))
        x[0, 1:41] = torch.from_numpy(cells)
        expected = text(x, len(ids))[len(ids) - 1 :].numpy()
        near(got, expected, 2e-3)
        whole = text(x, 10**6)[len(ids) - 1 :].numpy()
    assert np.abs(whole - expected)[LAST + 2 :].max() > 20 * np.abs(got - expected).max()  # la ventana importa


def test_a_page_becomes_text(tiny, monkeypatch):
    """De la imagen a los tokens: huecos, recortes, orden de las filas y final."""
    folder, _, *parts = tiny
    image = Image.fromarray(np.random.default_rng(3).integers(0, 255, (60, 45, 3), np.uint8)).resize((900, 1200))
    whole, crops, shape = vision.prepare(image, detail=True)
    wide, tall = shape
    assert shape == (3, 4) and crops.shape == (12, 3, 640, 640) and whole.shape == (3, 1024, 1024) and vision.prepare(image)[1] is None
    line, end = parts[2]["line"], parts[2]["end"]
    with torch.no_grad():
        local = reference(*parts, torch.from_numpy(crops))
        local = torch.cat([torch.cat(list(local[j * wide : (j + 1) * wide]), 1) for j in range(tall)])
        page = reference(*parts, torch.from_numpy(whole[None]))[0]
        rows = [torch.cat([row, line[None]]) for grid in (local, page) for row in grid]
        expected = torch.cat([*rows, end[None]]).numpy()
    seen = []
    with Ocr(folder, context=2000, cache_mib=8, threads=2) as m:
        near(m.vision.page(whole, crops, shape), expected, 2e-4)
        monkeypatch.setattr(m, "tokens", lambda text: [5, 6])
        monkeypatch.setattr("kiboengine.ocr.IMAGE", 9)  # el vocabulario de la miniatura es corto
        out = list(m.read(image, detail=True, limit=12, progress=lambda *a: seen.append(a)))
        assert len(out) == 12 and out == list(m.read(image, detail=True, limit=12)) and m.pos == 1 + len(expected) + 2 + 11
        assert seen[0][0] == "mirar" and seen[-1] == ("leer", 3, 3)
        first = out[3]
        monkeypatch.setattr("kiboengine.ocr.STOP", first)
        assert list(m.read(image, detail=True, limit=12)) == out[: out.index(first)]
        with pytest.raises(ValueError):
            list(m.read(image, limit=0))


def test_repetitions_are_barred():
    def slow(ids, size, back):
        out = set()
        for i in range(max(0, len(ids) - back), len(ids) - size + 1):
            if ids[i : i + size - 1] == ids[len(ids) - size + 1 :]:
                out.add(ids[i + size - 1])
        return out

    r = np.random.default_rng(0)
    for _ in range(300):
        ids = r.integers(0, 3, r.integers(1, 40)).tolist()
        size, back = int(r.integers(2, 6)), int(r.integers(6, 20))
        assert barred(ids, size, back) == (slow(ids, size, back) if len(ids) >= size else set())


def test_marks_are_removed():
    raw = "<|det|>title [61, 40, 500, 80]<|/det|># Factura 12\n<|det|>image [1, 2, 3, 4]<|/det|>\n<|det|>text [61, 90, 500, 120]<|/det|>Total: 5 < 6\n"
    assert blocks(raw)[0] == ("title", [61, 40, 500, 80], "# Factura 12") and clean(raw) == "# Factura 12\n\nTotal: 5 < 6" and clean("hola") == "hola"


def test_tables_become_markdown():
    raw = "<|det|>table [1, 2, 3, 4]<|/det|><table><tr><td>Pan</td><td>Total</td></tr><tr><td>a|b &amp; c</td></tr></table>"
    assert clean(raw) == "| Pan | Total |\n| --- | --- |\n| a\\|b & c |  |"
    joined = '<table><tr><td colspan="2">x</td></tr></table>'
    assert clean(joined) == joined
    assert clean("<|det|>title [1, 2, 3, 4]<|/det|>Hola") == "## Hola"


def test_one_line_for_other_programs(tiny, tmp_path, monkeypatch, capsys):
    from tokenizers import Tokenizer, models

    from kiboengine import ocr
    from kiboengine.app.library import Library
    from kiboengine.run import inspect

    folder = tiny[0]
    Tokenizer(models.WordLevel({f"w{i}": i for i in range(512)}, "w0")).save(str(folder / "tokenizer.json"))
    monkeypatch.setattr(ocr, "IMAGE", 9)
    pdfium = pytest.importorskip("pypdfium2")
    book = pdfium.PdfDocument.new()
    for _ in range(2):
        book.new_page(200, 300)
    book.save(tmp_path / "dos.pdf")
    image, pages = ocr.picture(tmp_path / "dos.pdf", 2)
    assert pages == 2 and max(image.size) == 2048 and image.mode == "RGB"

    def ask(*args):
        ocr.main([str(folder), *map(str, args), "--json", "--cpu", "--limite", "4"])
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    said = ask(tmp_path / "dos.pdf")
    assert "error" not in said, said
    assert said["pages"] == 2 and said["tokens"] == 4 and said["cut"] and said["text"].startswith("w")
    assert ask(tmp_path / "dos.pdf", "--pagina", 3) == dict(error="Tiene 2 páginas")
    (tmp_path / "rota.png").write_bytes(b"no")
    assert "No se pudo abrir" in ask(tmp_path / "rota.png")["error"]
    assert inspect(folder)["mode"] == "lector" and Library(folder.parent).reader() == folder
