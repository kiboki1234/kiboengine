"""Lecturas adelantadas para modelos densos, planificador y plantillas de conversación."""

import json

import pytest
import torch
from safetensors.torch import save_file

from kiboengine.core.stream import AheadStore
from kiboengine.run import inspect
from kiboengine.store import Store
from kiboengine.swarm import chat, next_turn


def weights(folder, count=9):
    g = torch.Generator().manual_seed(0)
    data = {f"b{i}.w": torch.randn(200 + 31 * i, 301, generator=g).to((torch.float32, torch.bfloat16, torch.float16)[i % 3]) for i in range(count)}
    data["small"] = torch.arange(6.0).view(2, 3)
    save_file(data, folder / "model.safetensors")
    return data


def test_ahead_returns_the_same_tensors_and_learns_the_order(tmp_path):
    data = weights(tmp_path)
    with AheadStore(tmp_path, ahead_mib=2) as s:
        kept = {}
        for _ in range(3):
            for k in data:
                x = s.rows(k)
                assert x.dtype == data[k].dtype and torch.equal(x, data[k])
                kept[k] = x
        # Una ranura nunca se reutiliza mientras alguien tenga el tensor.
        assert all(torch.equal(kept[k], data[k]) for k in data)
        assert s.stats()["ahead_ready"] >= 9 and s.stats()["ahead_missed"] <= 10
        assert torch.equal(s.rows("b1.w", 3, 9), data["b1.w"][3:9])
        # Un cambio de orden cancela lo pedido y sigue siendo correcto.
        for k in ("b7.w", "b2.w", "b5.w", "b0.w"):
            assert torch.equal(s.rows(k), data[k])


def test_ahead_respects_the_ram_limit(tmp_path):
    data = weights(tmp_path)
    with AheadStore(tmp_path, ram_bytes=1) as s:
        for _ in range(2):
            for k in data:
                assert torch.equal(s.rows(k), data[k])
        assert not s.stats()["ahead_ready"]


def test_same_reads_as_the_plain_store(tmp_path):
    data = weights(tmp_path)
    with AheadStore(tmp_path) as a, Store(tmp_path) as b:
        assert a.info == b.info
        for k in data:
            assert torch.equal(a.rows(k), b.rows(k))
        assert a.read_bytes == b.read_bytes


def test_plan_picks_a_mode(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    weights(tmp_path)
    assert inspect(tmp_path)["mode"] == "universal"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x", "quantization_config": {"bits": 4}}))
    with pytest.raises(ValueError, match="cuantizados"):
        inspect(tmp_path)
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "WanPipeline"}))
    assert inspect(tmp_path)["mode"] == "video"
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "Otro"}))
    with pytest.raises(ValueError, match="Otro"):
        inspect(tmp_path)


def test_turns_come_from_the_template(tmp_path):
    template = (
        "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}<u>{{ m.content }}</u>"
        "{% else %}<a>{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}<a>{% endif %}"
    )
    extra = {"chat_template": template, "bos_token": {"content": "<s>"}, "eos_token": "</s>"}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(extra))
    assert chat(tmp_path, "hola", "low") == "<s><u>hola</u><a>"
    assert next_turn(tmp_path, "sigue", "low") == "</s><u>sigue</u><a>"
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        chat(tmp_path, "hola", "low")


def test_known_order_helps_from_the_first_pass(tmp_path):
    data = weights(tmp_path)
    with AheadStore(tmp_path) as s:
        s.expect([*data, "otro"])
        for k in data:
            assert torch.equal(s.rows(k), data[k])
        assert s.stats()["ahead_missed"] == 1


def test_a_weight_used_twice_per_pass_does_not_break_the_order(tmp_path):
    data = weights(tmp_path)
    order = ["b0.w", "b1.w", "b2.w", "b0.w", "b3.w", "b4.w"]
    with AheadStore(tmp_path) as s:
        for turn in range(4):
            before = s.missed
            for k in order:
                assert torch.equal(s.rows(k), data[k])
        assert s.missed == before
