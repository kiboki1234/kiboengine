"""Elige cómo ejecutar cada modelo según sus archivos.

    python -m kiboengine run MODELO --plan            qué haría y cuánto necesita
    python -m kiboengine run MODELO                   conversación (modelos de expertos)
    python -m kiboengine run MODELO --prompt "Hola"   una respuesta
    python -m kiboengine run MODELO …                 las demás opciones son las de cada modo

Modos, por orden de preferencia:
  enjambre   texto con expertos: solo se leen los que elige cada palabra
  general    cualquier otro GGUF de texto, con llama.cpp y el reparto de KiboEngine
  3d, video  TripoSG y Wan 2.2, por bloques
  universal  cualquier otro modelo de texto que conozca transformers, por bloques
"""

import argparse
import json
import sys
from pathlib import Path

from .core.gguf import header
from .core.store import Checkpoint, gguf_file
from .families import FAMILIES, family, read_config
from .general import plan as general
from .papers import papers
from . import sonido


def own(root, weights):
    """Si KiboEngine tiene ficha para este GGUF. La configuración y el tokenizador pueden venir aparte o dentro."""
    if "-of-" in weights.name:
        return False
    try:
        if not all((papers(root) / n).is_file() for n in ("config.json", "tokenizer.json")):
            return False
        cfg = read_config(root)
        card, info = family(cfg), {k: (weights, *v) for k, v in header(weights)[1].items()}
        if card.experts:  # cada capa puede llevar su formato: tienen que servir todas
            for l in range(card.layers):
                card.expert_table(info, l)
        if hasattr(card, "linear") and card.experts:  # la última capa del archivo, para adelantar palabras, no se usa
            used = {v[3] for k, v in info.items() if not k.startswith("blk.") or int(k.split(".")[1]) < card.layers}
            return used <= {"Q4_K", "Q5_K", "Q6_K", "Q8_0", "F32"}
        return cfg.get("model_type") != "qwen3_moe" or {v[3] for v in info.values()} <= {"Q4_K", "Q5_K", "Q6_K", "F32"}
    except (ValueError, KeyError):
        return False


def inspect(root):
    """Modo, motivo y tamaños. No lee pesos ni ejecuta código del modelo."""
    root = Path(root)
    if root.is_file() and root.suffix == ".gguf" and not own(root, root):
        return general(root)
    if not root.exists():
        raise ValueError(f"No existe la carpeta {root}")
    index = root / "model_index.json"
    if index.exists():
        name = json.loads(index.read_text(encoding="utf-8")).get("_class_name", "")
        if name == "WanPipeline":
            return dict(mode="video", reason="Wan: cada paso recorre todos los bloques")
        if name == "QwenImagePipeline":
            return dict(mode="imagen", reason="Qwen-Image: 20.000 millones de parámetros por paso, leídos por capas")
        if "TripoSG" in name:
            return dict(mode="3d", reason="TripoSG: cada paso recorre todos los bloques")
        raise ValueError(f"No hay modo para {name or 'este conjunto de modelos'}")
    if list(root.rglob("*i2v_high_noise_14B*.safetensors")):
        return dict(mode="video-imagen", reason="Wan 2.2 A14B a partir de una imagen: 14.000 millones de parámetros por paso")
    if list(root.rglob("*t2v_high_noise_14B*.safetensors")):
        return dict(mode="video-grande", reason="Wan 2.2 A14B: 14.000 millones de parámetros por paso, leídos por capas")
    part = root / "transformer/config.json"
    if part.exists() and json.loads(part.read_text(encoding="utf-8")).get("_class_name") == "QwenImageTransformer2DModel":
        return dict(mode="imagen", reason="Qwen-Image: 20.000 millones de parámetros por paso, leídos por capas")
    if (root / "image_encoder_dinov2").is_dir() and (root / "transformer").is_dir():
        return dict(mode="3d", reason="TripoSG: cada paso recorre todos los bloques")
    if folders := sorted(root.glob("hunyuan3d-dit*")):
        if not any(list(f.glob("*.safetensors")) and (f / "config.yaml").exists() for f in folders):
            raise ValueError(f"Faltan los pesos en {folders[0]}")
        return dict(mode="3d", photos=True, reason="Hunyuan3D-2mv: cada paso recorre todos los bloques")
    if not (root / "config.json").exists() and any(p.suffix in (".onnx", ".ort") for p in root.glob("*")):
        return sonido.card(root)
    weights = gguf_file(root)
    if weights and not own(root, weights):
        return general(weights)
    if not (papers(root) / "config.json").exists():
        raise ValueError(f"{root} no tiene config.json")
    cfg = read_config(root)
    files = Checkpoint(root)
    total = sum(files.size(k) for k in files.info)
    packed = bool(files.facts)
    files.close()
    kind = cfg.get("model_type")
    if kind == "whisper":
        if not (root / "tokenizer.json").exists():
            raise ValueError("Falta tokenizer.json")
        return dict(mode="oido", reason="Whisper: pasa la voz a texto en el núcleo propio", total_gb=round(total / 1e9, 1))
    if kind == "qwen3_5" and packed:
        try:
            family(cfg)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{kind} tiene ficha, pero no admite esta variante: {exc}") from exc
        return dict(mode="enjambre", reason="Pesos de tres valores: caben en la RAM y en la tarjeta", total_gb=round(total / 1e9, 1), per_token_gb=round(total / 1e9, 2))
    if kind == "unlimited_ocr":
        return dict(mode="lector", reason="Unlimited-OCR: lee el texto de imágenes y PDF escaneados")
    if kind in FAMILIES and kind != "qwen3_5":  # sin comprimir es un modelo denso más
        try:
            card = family(cfg)
            table = card.expert_table(files.info, 0)
        except ValueError as exc:
            raise ValueError(f"{kind} tiene ficha, pero no admite esta variante: {exc}") from exc
        expert = sum(n for _, _, n in table[0])
        return dict(
            mode="enjambre",
            reason=f"{kind}: {card.experts} expertos por capa y solo {card.top} por palabra",
            total_gb=round(total / 1e9, 1),
            per_token_gb=round(expert * card.top * card.layers / 1e9, 2),
        )
    made = cfg.get("architectures") or []
    if made and not any(str(a).endswith(("ForCausalLM", "LMHeadModel")) for a in made):  # voz, imagen, búsqueda…
        raise ValueError(f"{kind or made[0]} no es un modelo de texto que converse, y KiboEngine todavía no lo ejecuta")
    if cfg.get("quantization_config"):
        raise ValueError("Pesos cuantizados sin ficha propia: el modo universal solo admite BF16, F16 o F32")
    return dict(
        mode="universal",
        reason=f"{kind} no tiene ficha: se ejecuta por bloques con PyTorch",
        total_gb=round(total / 1e9, 1),
        per_token_gb=round(total / 1e9, 2),
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        p = argparse.ArgumentParser(prog="kiboengine run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("model", type=Path)
        p.add_argument("--plan", action="store_true", help="Solo dice qué modo usaría")
        p.parse_args(argv)
        p.error("El modelo va primero: kiboengine run MODELO [opciones]")
    root, rest = argv[0], argv[1:]
    try:
        plan = inspect(root)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Modo {plan['mode']}. {plan['reason']}.", flush=True)
    if "per_token_gb" in plan:
        print(f"Pesos: {plan['total_gb']} GB. Cada palabra usa {plan['per_token_gb']} GB, y lo que no esté en memoria se lee del SSD.", flush=True)
    if "--plan" in rest:
        return plan
    mode = plan["mode"]
    if mode == "enjambre":
        if any(x.split("=")[0] == "--prompt" for x in rest):
            from .swarm import main as go
        else:
            from .swarm_chat import main as go
        return go([root, *rest])
    if mode == "general":
        from .general import main as go

        return go([root, *rest])
    if mode == "lector":
        from .ocr import main as go

        return go([root, *rest])
    if mode == "universal":
        from .universal import Unsupported
        from .universal import main as go

        try:
            return go([root, *rest])
        except Unsupported as exc:
            raise SystemExit(f"Este modelo no se puede ejecutar todavía. {exc}") from exc
    if mode == "3d":
        from .shape.cli import main as go
    elif mode == "imagen":
        from .image.qwen import main as go
    elif mode in ("video-grande", "video-imagen"):
        from .video.large import main as go
    else:
        from .video.cli import main as go
    return go([*rest, "--model", root])


if __name__ == "__main__":
    main()
