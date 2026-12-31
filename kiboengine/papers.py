"""Los papeles de un GGUF: configuración, vocabulario y plantilla, sacados del propio archivo.

Un modelo en su formato original los trae en archivos aparte. Un GGUF los lleva dentro, con otros nombres. Aquí se escriben una vez,
en la carpeta de datos de KiboEngine y con los nombres de siempre, para las familias que ejecuta el núcleo propio.
"""

import functools
import hashlib
import json
import os
from pathlib import Path

from . import tuning
from .core.gguf import header
from .core.store import gguf_file

FORMAT = 3  # cambia si cambia lo que se escribe
WORDS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?LETRAS+|\p{N}| ?[^\s\p{L}MARCAS\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
SPLITS = {  # cómo parte el texto cada vocabulario antes de buscar sus trozos
    "qwen2": WORDS.replace("LETRAS", r"\p{L}").replace("MARCAS", ""),
    "qwen35": WORDS.replace("LETRAS", r"[\p{L}\p{M}]").replace("MARCAS", r"\p{M}"),
}


def qwen35moe(get):
    layers = get("block_count") - get("nextn_predict_layers", 0)  # las últimas son para adelantar palabras: no entran en la respuesta
    gap, turned = get("full_attention_interval", 4), get("rope.dimension_count")
    return dict(
        model_type="qwen3_5_moe_text", hidden_size=get("embedding_length"), num_hidden_layers=layers, num_attention_heads=get("attention.head_count"),
        num_key_value_heads=get("attention.head_count_kv"), head_dim=get("attention.key_length"), max_position_embeddings=get("context_length"),
        rms_norm_eps=round(get("attention.layer_norm_rms_epsilon"), 12), hidden_act="silu", num_experts=get("expert_count"), num_experts_per_tok=get("expert_used_count"),
        moe_intermediate_size=get("expert_feed_forward_length"), shared_expert_intermediate_size=get("expert_shared_feed_forward_length"),
        linear_conv_kernel_dim=get("ssm.conv_kernel"), linear_key_head_dim=get("ssm.state_size"), linear_value_head_dim=get("ssm.state_size"),
        linear_num_key_heads=get("ssm.group_count"), linear_num_value_heads=get("ssm.time_step_rank"),
        layer_types=["linear_attention" if (i + 1) % gap else "full_attention" for i in range(layers)],
        rope_parameters=dict(rope_type="default", rope_theta=get("rope.freq_base"), partial_rotary_factor=turned / get("attention.key_length"), mrope_section=list(get("rope.dimension_sections", (11, 11, 10))[:3])),
    )  # fmt: skip


CONFIGS = {"qwen35moe": qwen35moe}


def vocabulary(facts):
    """tokenizer.json de un vocabulario por trozos de bytes."""
    get = lambda key: facts.get("tokenizer.ggml." + key)  # noqa: E731
    if get("model") != "gpt2" or get("pre") not in SPLITS:
        raise ValueError(f"Vocabulario no admitido: {get('model')} {get('pre')}")
    words, kinds = get("tokens"), get("token_type")
    added = [dict(id=i, content=words[i], single_word=False, lstrip=False, rstrip=False, normalized=False, special=k == 3) for i, k in enumerate(kinds) if k in (3, 4)]
    space = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="", fuse_unk=False, byte_fallback=False, ignore_merges=False)
    # Las marcas van también en el vocabulario: si no, la biblioteca les da otros números.
    model.update(vocab={w: i for i, w in enumerate(words)}, merges=[m.split(" ", 1) for m in get("merges")])
    split = dict(type="Split", pattern=dict(Regex=SPLITS[get("pre")]), behavior="Isolated", invert=False)
    return dict(version="1.0", truncation=None, padding=None, added_tokens=added, normalizer=dict(type="NFC"), pre_tokenizer=dict(type="Sequence", pretokenizers=[split, space]), post_processor=None, decoder=space, model=model)


def write(folder, facts):
    arch = facts.get("general.architecture")
    if arch not in CONFIGS:
        raise ValueError(f"El núcleo propio todavía no conoce la familia {arch}")
    words, ids = facts["tokenizer.ggml.tokens"], {k: facts.get(f"tokenizer.ggml.{k}_token_id") for k in ("bos", "eos", "eot", "padding")}
    config = CONFIGS[arch](lambda key, other=None: facts.get(f"{arch}.{key}", other)) | dict(vocab_size=len(words))
    names = {f"{k}_token": words[ids[k]] for k in ("bos", "eos") if ids[k] is not None}
    papers = {
        "config.json": config, "tokenizer.json": vocabulary(facts), "tokenizer_config.json": names,
        "generation_config.json": dict(eos_token_id=sorted({i for i in ids.values() if i is not None})),
    }  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chat_template.jinja").write_text(facts["tokenizer.chat_template"], encoding="utf-8", newline="\n")
    for name in reversed(papers):  # config.json, al final: si está, están los demás
        part = folder / f"{name}.{os.getpid()}.tmp"
        part.write_text(json.dumps(papers[name], ensure_ascii=False), encoding="utf-8", newline="\n")
        part.replace(folder / name)


def papers(root):
    """La carpeta con config.json, tokenizer.json y la plantilla: la del modelo o, si solo hay un GGUF, la que se escribe con lo que lleva dentro."""
    root = Path(root)
    if (root / "config.json").exists():
        return root
    path = gguf_file(root)
    if path is None:
        return root
    s = path.stat()
    return drawn(path, s.st_size, s.st_mtime_ns)


@functools.lru_cache(8)
def drawn(path, size, when):
    name = hashlib.sha256(f"{FORMAT} {path.name} {size} {when}".encode()).hexdigest()[:24]
    folder = tuning.place().parent / "papeles" / name
    if not (folder / "config.json").exists():
        try:
            write(folder, header(path, strict=False, whole=True)[0])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"A {path.name} le faltan datos para abrirlo: {exc}") from exc
    return folder
