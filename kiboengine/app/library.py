"""Modelos instalados, catálogo y comprobación de modelos de Hugging Face. No carga PyTorch."""

import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import unquote

from .. import general, sonido
from ..core.gguf import layout
from ..core.store import LINK
from ..families import FAMILIES, family
from ..run import inspect

GB = 1e9
MARK = ".descarga.json"  # existe mientras la descarga no ha terminado
WAN5 = "Wan2.2-TI2V-5B-Diffusers"
WAN14 = "Wan2.2-T2V-A14B"
WAN_IMAGE = "Wan2.2-I2V-A14B"
TEXT_FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "LICENSE*", "README.md", "USAGE_POLICY"]
TEXT_SKIP = ["original/*", "metal/*", "onnx/*", "consolidated*"]


def text(name, repo, gb, note, **plan):
    source = dict(repo=repo, allow=TEXT_FILES, ignore=TEXT_SKIP)
    return dict(id=repo.split("/")[1], name=name, kind="texto", gb=gb, license="Apache 2.0", note=note, sources=[source], mode="enjambre", total_gb=gb, **plan)


def dense(name, repo, gb, note, use="conversar", license="Apache 2.0", **plan):
    """Entrada comprobada en vivo al descargar: si su autor la cambia o la restringe, se dice antes de empezar."""
    plan = dict(dict(mode="universal", per_token_gb=gb), **plan)
    return {**text(name, repo, gb, note), **plan, "use": use, "license": license, "check": True}


# Tamaños y licencias, de las páginas de cada modelo en Hugging Face. Las familias, en tests/test_universal.py.
QWEN_MOE = dict(mode="enjambre", per_token_gb=3.62, shared_gb=3.1)
SHELF = [
    dense("Qwen3 30B Instruct", "Qwen/Qwen3-30B-A3B-Instruct-2507", 61.1, "De expertos. Conversa y redacta bien en español.", **QWEN_MOE),
    dense("Qwen3 30B con razonamiento", "Qwen/Qwen3-30B-A3B", 61.1, "De expertos. Puede pensar antes de responder.", "razonar", **QWEN_MOE),
    dense("Qwen3 Coder 30B", "Qwen/Qwen3-Coder-30B-A3B-Instruct", 61.1, "De expertos. El más capaz de la lista para programar.", "programar", **QWEN_MOE),
    dense("Qwen3 14B", "Qwen/Qwen3-14B", 29.5, "Conversa y razona en muchos idiomas."),
    dense("Phi-4 14B", "microsoft/phi-4", 29.3, "Matemáticas y ciencia, sobre todo en inglés.", "razonar", "MIT"),
    dense("Mistral Nemo 12B", "mistralai/Mistral-Nemo-Instruct-2407", 24.5, "Conversa en nueve idiomas, español incluido."),
    dense("Qwen3 8B", "Qwen/Qwen3-8B", 16.4, "Conversa y razona en muchos idiomas."),
    dense("DeepSeek R1 8B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", 16.4, "Razona paso a paso antes de responder.", "razonar", "MIT"),
    dense("Granite 3.3 8B", "ibm-granite/granite-3.3-8b-instruct", 16.3, "De IBM. Resume, clasifica y redacta."),
    dense("Olmo 3 7B", "allenai/Olmo-3-7B-Instruct", 14.6, "Con datos y entrenamiento públicos. Mejor en inglés."),
    dense("Mistral 7B", "mistralai/Mistral-7B-Instruct-v0.3", 14.5, "Un clásico para conversar. Mejor en inglés."),
    dense("Qwen3 4B Instruct", "Qwen/Qwen3-4B-Instruct-2507", 8.0, "Responde directo, sin pensar en voz alta."),
    dense("Qwen3 4B", "Qwen/Qwen3-4B", 8.0, "Pequeño y capaz. Puede razonar antes de responder."),
    dense("SmolLM3 3B", "HuggingFaceTB/SmolLM3-3B", 6.2, "Pequeño, con buen español."),
    dense("Granite 3.3 2B", "ibm-granite/granite-3.3-2b-instruct", 5.1, "De IBM. Ligero, para tareas sencillas."),
    dense("Qwen3 1.7B", "Qwen/Qwen3-1.7B", 4.1, "Muy ligero. Respuestas sencillas."),
    dense("Qwen3 0.6B", "Qwen/Qwen3-0.6B", 1.5, "El más pequeño. Para probar o para equipos muy justos."),
    dense("Qwen2.5 Coder 14B", "Qwen/Qwen2.5-Coder-14B-Instruct", 29.5, "Escribe y corrige código.", "programar"),
    dense("Qwen2.5 Coder 7B", "Qwen/Qwen2.5-Coder-7B-Instruct", 15.2, "Escribe y corrige código.", "programar"),
    dense("Qwen2.5 Coder 1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct", 3.1, "Ligero, para completar código.", "programar"),
]


def packed(name, weights, origin, gb, note, **plan):
    """Expertos en GGUF de 4 bits: leen del disco la cuarta parte que en BF16. El texto y la plantilla, de la página de su autor."""
    card = text(name, weights, gb, note, per_token_gb=1.05, shared_gb=0.9, **plan)
    file = weights.split("/")[1].removesuffix("-GGUF") + "-Q4_K_M.gguf"
    return {**card, "sources": [dict(repo=weights, allow=[file]), dict(repo=origin, allow=["*.json", "*.jinja", "*.txt", "LICENSE*", "README.md"], ignore=["*.index.json"])]}


def heard(name, repo, gb, note, license):
    sources = [dict(repo=repo, allow=["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "README.md"])]
    return dict(id=repo.split("/")[1], name=name, kind="audio", mode="oido", gb=gb, total_gb=gb, license=license, note=note, sources=sources)


def onnx(name, repo, gb, note, license, mode, **more):
    """Audio en ONNX, para sherpa-onnx. No se descargan los diccionarios de otros programas ni los audios de prueba."""
    sources = [dict(repo=repo, allow=["*.onnx", "*.ort", "*.json", "*.txt", "*.bin", "*.model", "tokenizer/*", "LICENSE*", "MODEL_CARD", "README.md"], ignore=["espeak-ng-data/*", "dict/*", "test_wavs/*"])]
    return dict(id=repo.split("/")[1], name=name, kind="audio", mode=mode, engine="sonido", gb=gb, total_gb=gb, license=license, note=note, sources=sources, **more)


DRAWING = "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"
GEMMA = "google/gemma-4-26B-A4B-it-qat-q4_0"
CATALOG = [
    text("gpt-oss 120B", "openai/gpt-oss-120b", 65.3, "El más capaz. Razona antes de responder.", per_token_gb=1.9, shared_gb=3.2),
    {
        **text("Qwen 3.6 35B, 4 bits", "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", 23.2, "De expertos. Razona, programa, conversa en muchos idiomas y ve imágenes.", per_token_gb=0.65, shared_gb=1.9),
        "id": "Qwen_Qwen3.6-35B-A3B-Q4_K_M",
        "sources": [dict(repo="bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", allow=["Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", "mmproj-Qwen_Qwen3.6-35B-A3B-f16.gguf", "README.md"])],
    },
    {
        **text("Gemma 4 26B", f"{GEMMA}-gguf", 15.7, "De Google. Capaz y rápido: conversa, razona en muchos idiomas y ve imágenes.", per_token_gb=0.8, shared_gb=1.6),
        "eyes_gb": 1.2,
        # Los pesos de 4 bits que publica Google, entrenados para ese formato. El texto que los acompaña está en la otra página.
        "sources": [
            dict(repo=f"{GEMMA}-gguf", allow=["gemma-4-26B_q4_0-it.gguf", "gemma-4-26B-it-mmproj.gguf"]),
            dict(repo=f"{GEMMA}-unquantized", allow=["*.json", "*.jinja", "README.md", "LICENSE*"], ignore=["*.index.json"]),
        ],
    },
    {
        **text("Loyal 6GB", "LoyalAI/loyal-6gb", 6.2, "Qwen3.8 27B comprimido a pesos de tres valores por Loyal AI. Primera versión: su autor sigue entrenándolo.", per_token_gb=6.2, shared_gb=6.2),
        "sources": [
            dict(repo="LoyalAI/loyal-6gb", allow=["loyal-6gb.gguf", "README.md", "LICENSE*"]),
            dict(repo="Qwen/Qwen3.8-27B", allow=["tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json", "chat_template.jinja"]),
        ],
    },
    text("gpt-oss 20B", "openai/gpt-oss-20b", 13.8, "Buen equilibrio entre calidad y velocidad.", per_token_gb=1.27, shared_gb=2.5),
    {
        **text("Unlimited-OCR", "baidu/Unlimited-OCR", 6.7, "Lee fotos, capturas y PDF escaneados, con sus tablas. Lo usan los agentes cuando está instalado."),
        **dict(kind="lector", mode="lector", license="MIT"),
    },
    heard("Whisper pequeño", "openai/whisper-small", 1.0, "Pasa voz a texto. El recomendado: acierta mucho y sigue siendo rápido.", "Apache 2.0"),
    heard("Whisper grande v3 turbo", "openai/whisper-large-v3-turbo", 1.6, "Pasa voz a texto. El mayor, unas cuatro veces más lento que el pequeño.", "MIT"),
    heard("Whisper básico", "openai/whisper-base", 0.3, "Pasa voz a texto. Muy rápido. Se equivoca más con nombres y palabras poco claras.", "Apache 2.0"),
    onnx("Parakeet v3", "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", 0.7, "Pasa voz a texto en 25 idiomas europeos. Muy rápido, y entiende bien los números y los nombres.", "CC BY 4.0", "oido"),
    onnx("Supertonic 3", "csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11", 0.1, "Lee en voz alta en 31 idiomas, con diez voces.", "OpenRAIL-M", "habla"),
    onnx("Kokoro", "csukuangfj/kokoro-multi-lang-v1_0", 0.4, "Lee en voz alta con tres voces en español y muchas en inglés. La más clara en nuestras pruebas.", "Apache 2.0", "habla"),
    onnx("Piper, español de México", "csukuangfj/vits-piper-es_MX-claude-high", 0.1, "Lee en voz alta. Muy rápida, también en equipos justos.", "Apache 2.0", "habla"),
    onnx("Piper, español de España", "csukuangfj/vits-piper-es_ES-davefx-medium", 0.1, "Lee en voz alta. Muy rápida, también en equipos justos.", "CC0", "habla"),
    packed("Qwen3 30B, 4 bits", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "Qwen/Qwen3-30B-A3B-Instruct-2507", 18.6, "De expertos, comprimido a 4 bits. Conversa y redacta bien en español."),
    packed("Qwen3 Coder 30B, 4 bits", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen/Qwen3-Coder-30B-A3B-Instruct", 18.6, "De expertos, comprimido a 4 bits. Para programar.", use="programar"),
    text("OLMoE 7B", "allenai/OLMoE-1B-7B-0924-Instruct", 13.8, "Ligero. Respuestas sencillas y mejor en inglés.", per_token_gb=1.61, shared_gb=0.7),
    dict(
        id="Qwen-Image-2512",
        name="Qwen-Image 2512",
        kind="imagen",
        gb=58.6,
        license="Apache 2.0",
        note="Imágenes a partir de una descripción. Escribe bien los textos dentro de la imagen.",
        sources=[
            dict(repo="Qwen/Qwen-Image-2512", allow=["transformer/*", "text_encoder/*", "vae/*", "tokenizer/*"]),
            dict(repo="lightx2v/Qwen-Image-2512-Lightning", allow=[DRAWING]),
        ],
    ),
    dict(
        id=WAN14,
        name="Wan 2.2 A14B",
        kind="video",
        gb=72.8,
        license="Apache 2.0",
        note="Vídeo a partir de una descripción, hasta 832×480.",
        sources=[
            dict(repo="Wan-AI/Wan2.2-T2V-A14B-Diffusers", allow=["vae/*"]),
            dict(repo="lightx2v/Wan2.2-Lightning", allow=["Wan2.2-T2V-A14B-4steps-lora-250928/*.safetensors"]),
            dict(
                repo="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                allow=["split_files/diffusion_models/wan2.2_t2v_*_noise_14B_fp16.safetensors"],
            ),
            dict(repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers", allow=["text_encoder/*", "tokenizer/*"], to=WAN5),
        ],
    ),
    dict(
        id=WAN_IMAGE,
        name="Wan 2.2 A14B desde imagen",
        kind="video",
        gb=71.6,
        license="Apache 2.0",
        note="Continúa un vídeo desde su último fotograma o anima una imagen tuya.",
        sources=[
            dict(repo="Wan-AI/Wan2.2-I2V-A14B-Diffusers", allow=["vae/*"]),
            dict(repo="lightx2v/Wan2.2-Lightning", allow=["Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/*.safetensors"]),
            dict(
                repo="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                allow=["split_files/diffusion_models/wan2.2_i2v_*_noise_14B_fp16.safetensors"],
            ),
            dict(repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers", allow=["text_encoder/*", "tokenizer/*"], to=WAN5),
        ],
    ),
    dict(
        id="TripoSG",
        name="TripoSG",
        kind="3d",
        gb=8.0,
        license="MIT",
        note="Modelo 3D a partir de una imagen.",
        sources=[dict(repo="VAST-AI/TripoSG")],
    ),
    dict(
        id="Hunyuan3D-2mv",
        name="Hunyuan3D-2mv",
        kind="3d",
        gb=5.0,
        license="Tencent, con límites",
        photos=True,
        note="La forma sale de varias fotos: de frente, por detrás y de los lados.",
        terms=(
            "Este modelo es de Tencent y tiene licencia propia. No permite usarlo en la Unión Europea, el Reino Unido ni Corea del Sur. "
            "Tampoco permite usar sus resultados para mejorar otros modelos de IA. Un producto con más de un millón de usuarios al mes "
            "necesita permiso de Tencent. El texto completo está en huggingface.co/tencent/Hunyuan3D-2mv y se guarda junto al modelo."
        ),
        sources=[dict(repo="tencent/Hunyuan3D-2mv", allow=["hunyuan3d-dit-v2-mv/*.safetensors", "hunyuan3d-dit-v2-mv/config.yaml", "config.json", "LICENSE*", "NOTICE*", "README.md"])],
    ),
]
CATALOG += SHELF
for entry in CATALOG:
    entry.setdefault("use", "conversar" if entry["kind"] == "texto" else entry["kind"])
    entry["page"] = f"https://huggingface.co/{entry['sources'][0]['repo']}"
KINDS = {"oido": "audio", "habla": "audio", "general": "texto", "lector": "lector", "enjambre": "texto", "universal": "texto", "video-grande": "video", "video-imagen": "video", "imagen": "imagen", "3d": "3d", "video": "video"}


def target(entry):
    """La carpeta con los archivos de un modelo, si está fuera de la biblioteca."""
    try:
        return Path(json.loads((entry / LINK).read_text(encoding="utf-8"))["carpeta"])
    except (OSError, ValueError, KeyError, TypeError):
        return entry


def folder_bytes(folder, links=False):
    total = 0
    for p in Path(folder).rglob("*"):
        try:
            if p.is_file() and (links or not p.is_symlink()):
                total += p.stat().st_size
        except OSError:
            pass
    return total


def missing(folder):
    """Archivos de pesos que el índice nombra y no están."""
    out = []
    for index in Path(folder).rglob("*.safetensors.index.json"):
        if ".cache" in index.parts:
            continue
        try:
            names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (OSError, ValueError, KeyError):
            return [index.name]
        out += [n for n in names if not (index.parent / n).exists()]
    return out


class Library:
    """Los modelos de este PC. Los nuevos van a ``models``; los que haya en ``others`` se siguen viendo."""

    def __init__(self, models, settings=None):
        self.usual, self.settings, self.lost = Path(models), settings and Path(settings), None
        self.known = {}  # carpeta -> (huella, ficha)
        try:
            saved = json.loads(self.settings.read_text(encoding="utf-8")) if self.settings else {}
        except (OSError, ValueError):
            saved = {}
        self.models, self.others = Path(saved.get("descargas") or models), [Path(p) for p in saved.get("otras") or ()]
        try:
            self.models.mkdir(parents=True, exist_ok=True)
        except OSError:  # un disco que hoy no está conectado
            self.lost, self.models = self.models, self.usual
            self.models.mkdir(parents=True, exist_ok=True)

    def roots(self):
        """Carpetas que se miran, sin repetir. La primera recibe las descargas."""
        out = {}
        for p in (self.models, self.usual, *self.others):
            if p.is_dir():
                out.setdefault(os.path.normcase(p.resolve()), p)
        return list(out.values())

    def path(self, name):
        """Carpeta de un modelo. Rechaza cualquier nombre que salga de la biblioteca."""
        if not re.fullmatch(r"[\w][\w.-]*", name or ""):
            raise ValueError("Nombre de modelo no válido")
        return next((r / name for r in self.roots() if (r / name).is_dir()), self.models / name)

    def real(self, name):
        """Dónde están de verdad los archivos: en la biblioteca o en otra carpeta del usuario."""
        return target(self.path(name))

    def known_places(self):
        """Los archivos y carpetas de fuera que ya se añadieron."""
        out = set()
        for link in (link for r in self.roots() for link in r.glob(f"*/{LINK}")):
            try:
                out |= {os.path.normcase(Path(v).resolve()) for v in json.loads(link.read_text(encoding="utf-8")).values()}
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        return out

    def store(self, models, others):
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps(dict(descargas=str(models), otras=[str(p) for p in others]), ensure_ascii=False, indent=1), encoding="utf-8")
        self.models, self.others, self.lost, self.known = models, others, None, {}

    def move(self, folder):
        """Cambia dónde se guardan las próximas descargas. Lo ya descargado no se toca y se sigue viendo."""
        folder = Path(str(folder).strip().strip('"')).expanduser()
        if not folder.is_absolute():
            raise ValueError("Escribe la ruta completa, por ejemplo D:\\Modelos")
        if folder == Path(folder.anchor):  # no dejar los modelos sueltos en la raíz del disco
            folder = folder / "KiboEngine" / "models"
        elif (folder / "models").is_dir():  # la carpeta de otra instalación de KiboEngine
            folder = folder / "models"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".kibo-prueba"
            probe.write_bytes(b"1")
            probe.unlink()
        except OSError as exc:
            raise ValueError(f"No se puede escribir en {folder}. Elige otra carpeta") from exc
        folder = folder.resolve()
        self.store(folder, [p for p in dict.fromkeys([self.models, *self.others]) if p.resolve() != folder])
        return folder

    def forget(self, folder):
        """Deja de mirar una carpeta anterior. No borra nada."""
        if Path(folder) == self.usual:
            raise ValueError("Esa es la carpeta principal de KiboEngine")
        self.store(self.models, [p for p in self.others if p != Path(folder)])

    def places(self):
        def count(root):
            return sum(p.is_dir() and not p.name.startswith(".") for p in root.iterdir())

        rest = [r for r in self.roots() if r.resolve() != self.models.resolve()]
        return dict(current=str(self.models), lost=str(self.lost) if self.lost else None, others=[dict(path=str(r), models=count(r), fixed=r == self.usual) for r in rest if count(r)])

    def describe(self, entry):
        folder = target(entry)
        there = folder.is_dir()
        stamp = str(entry), there, tuple(
            (p.name, p.stat().st_mtime_ns) for p in sorted(folder.iterdir()) if p.name != ".cache" and p.name != MARK
        ) if there else (), (folder / MARK).exists()  # fmt: skip
        if folder != entry:  # la ficha lleva el nombre con el que se añadió, no el de su carpeta
            return self.outside(entry, folder, stamp)
        if self.known.get(folder.name, (None,))[0] == stamp:
            return self.known[folder.name][1]
        listed = next((c for c in CATALOG if c["id"] == folder.name), None)
        card = dict(id=folder.name, name=listed["name"] if listed else folder.name, note=listed["note"] if listed else "")
        card["license"] = listed["license"] if listed else ""
        try:
            plan = inspect(folder)
            card.update(plan, kind=KINDS[plan["mode"]], problem=None)
            if plan["mode"] == "enjambre":
                from ..swarm import weight_sizes

                card["shared_gb"] = round(weight_sizes(folder)[1] / GB, 1)
        except (ValueError, OSError, KeyError) as exc:
            card.update(mode=None, kind=listed["kind"] if listed else "otro", problem=str(exc))
        absent = missing(folder)
        if (folder / MARK).exists():
            card["problem"] = "La descarga no ha terminado"
        elif absent and folder.name != WAN5:
            card["problem"] = f"Faltan {len(absent)} archivos de pesos"
        elif card["mode"] == "imagen" and not (folder / DRAWING).exists():
            card["problem"] = "Falta el adaptador de cuatro pasos"
        elif card["mode"] in ("video-grande", "video-imagen") and not (self.path(WAN5) / "text_encoder").is_dir():
            card["problem"] = "Falta el codificador de texto"
        elif card["mode"] == "video" or folder.name == WAN5:
            card.update(kind="video", name="Wan 2.2 5B", part=True, problem=None)
            card["note"] = "Aporta el codificador de texto a Wan 2.2 A14B. Su propio vídeo solo se genera por terminal."
        elif card["mode"] == "general" and general.engine() is None:
            card["problem"] = general.MISSING
        card["incomplete"] = (folder / MARK).exists()
        if card["incomplete"] and not listed:
            card["kind"] = "texto"
        card["gb"] = round(folder_bytes(folder) / GB, 1)
        if (folder / LINK).is_file():
            card.update(gb=card.get("total_gb", 0), linked=True, note=card["note"] or "Está en otra carpeta de este PC. Quitarlo aquí no borra el archivo.")
        if card["problem"] == general.MISSING:  # puede instalarse en cualquier momento
            return card
        self.known[folder.name] = stamp, card
        return card

    def outside(self, entry, folder, stamp):
        """Ficha de un modelo que está en otra carpeta de este PC, con sus archivos completos."""
        if self.known.get(entry.name, (None,))[0] == stamp:
            return self.known[entry.name][1]
        listed = next((c for c in CATALOG if c["id"] == entry.name), {})
        card = dict(id=entry.name, name=listed.get("name", entry.name), note="Está en otra carpeta de este PC. Quitarlo aquí no borra sus archivos.", license="", linked=True, incomplete=False, problem=None, gb=0)
        try:
            if not folder.is_dir():
                raise ValueError(f"Ya no está la carpeta {folder}")
            plan = inspect(folder)
            card.update(plan, kind=KINDS[plan["mode"]], gb=round(folder_bytes(folder, links=True) / GB, 1))
            if plan["mode"] == "enjambre":
                from ..swarm import weight_sizes

                card["shared_gb"] = round(weight_sizes(folder)[1] / GB, 1)
        except (ValueError, OSError, KeyError) as exc:
            card.update(mode=None, kind="texto", problem=str(exc))
        self.known[entry.name] = stamp, card
        return card

    def installed(self):
        out, seen = [], set()
        for folder in sorted((p for r in self.roots() for p in r.iterdir()), key=lambda p: p.name):
            if folder.name in seen:
                continue
            signs = ("config.json", "model_index.json", MARK, LINK, "text_encoder", "split_files")
            if folder.is_dir() and (any((folder / s).exists() for s in signs) or any(any(folder.glob(p)) for p in ("hunyuan3d-dit*", "*.gguf", "*/*.gguf", "*.onnx", "*.ort"))):
                seen.add(folder.name)
                out.append(self.describe(folder))
        return out

    def ready(self, name, *modes):
        folder = self.path(name)
        if not folder.is_dir():
            raise ValueError(f"{name} no está instalado")
        card = self.describe(folder)
        if card["problem"]:
            raise ValueError(f"{card['name']}: {card['problem']}")
        if card["mode"] not in modes:
            raise ValueError(f"{card['name']} no sirve para esto")
        return target(folder), card

    def link(self, card):
        """Añade un modelo que ya está en este PC, sin copiarlo."""
        folder = self.models / self.path(card["id"]).name
        folder.mkdir()
        where = dict(archivo=card["local"]) if card.get("local") else dict(carpeta=card["folder"])
        (folder / LINK).write_text(json.dumps(where, ensure_ascii=False), encoding="utf-8")

    def reader(self):
        """La carpeta del modelo que lee imágenes, si está instalado y completo."""
        return next((self.real(c["id"]) for c in self.installed() if c["mode"] == "lector" and not c["problem"]), None)

    def continuer(self):
        """Modelo que arranca desde una imagen, si está instalado y completo."""
        card = next((c for c in self.installed() if c["mode"] == "video-imagen" and not c["problem"]), None)
        if card is None:
            raise ValueError("Para seguir la misma toma o partir de una imagen hace falta «Wan 2.2 A14B desde imagen». Descárgalo en Biblioteca")
        return self.real(card["id"]), card

    def remove(self, name):
        folder = self.path(name)
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"{name} no está instalado")
        if name == WAN5 and any(self.path(n).is_dir() for n in (WAN14, WAN_IMAGE)):
            raise ValueError("Wan 2.2 A14B usa este codificador de texto. Borra antes Wan 2.2 A14B")
        shutil.rmtree(folder)
        self.known.pop(name, None)


def repo_name(value):
    value = re.sub(r"^https?://(www\.)?(huggingface\.co|hf\.co)/", "", value.strip()).split("?")[0].strip("/")
    value = "/".join(value.split("/")[:2])
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value) or ".." in value:
        raise ValueError("Escribe el nombre como aparece en Hugging Face, por ejemplo Qwen/Qwen3-4B")
    return value


ELSE = "su versión GGUF: búscala en Hugging Face con el nombre del modelo y «GGUF»"
# Compresiones que se eligen solas, de más a menos calidad. Las de 3 bits o menos, solo si no cabe otra cosa.
QUALITY = "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "Q3_K_L", "Q3_K_M", "IQ3_M", "IQ3_XXS", "Q2_K"
OWN = re.compile(r"-Q(4_K_[MS]|5_K_[MS]|6_K)$", re.IGNORECASE)  # formatos que también ejecuta el motor propio


def versions(files):
    """Las versiones de un modelo en una página: {nombre: ([archivos], GB)}. Una versión puede ir en varias partes."""
    out = {}
    for name, size in sorted(files.items()):
        base = name.split("/")[-1]
        if not base.lower().endswith(".gguf") or re.search(r"mmproj|imatrix", base, re.IGNORECASE):
            continue
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", base[:-5])
        entry = out.setdefault(stem, ([], 0))
        out[stem] = [*entry[0], name], entry[1] + size / GB
    return out


def suited(options, room):
    """La versión que conviene: Q4_K_M, una mejor si sobra sitio y una menor si no cabe en ``room`` GB."""
    ranked = [(QUALITY.index(q), n) for n in options for q in QUALITY if re.search(rf"(^|[-._]){q}$", n, re.IGNORECASE)]
    if not ranked:
        return min(options, key=lambda n: (options[n][1] > room, abs(options[n][1] - room)))
    usual = QUALITY.index("Q4_K_M")
    small = [r for r in ranked if r[0] < usual and options[r[1]][1] < room / 3]
    fits = [r for r in ranked if r[0] >= usual and options[r[1]][1] <= room]
    lower = [r for r in ranked if r[0] >= usual]
    return min(small or fits or ([max(lower)] if lower else [max(ranked)]))[1]


def comma(n):
    return f"{n:.1f}".replace(".", ",")


def gguf_card(name, facts, gb):
    """Ficha de un GGUF antes de tenerlo en la biblioteca."""
    word = facts["word"] / GB
    advice = f"Familia {facts['arch']}. " + (
        f"De expertos: cada palabra usa {comma(word)} de sus {comma(gb)} GB." if facts["experts"] else "Usa todos sus pesos en cada palabra. Va bien si cabe entre la RAM y la tarjeta."
    )
    clean = re.sub(r"[^\w.-]", "-", name).strip(".-") or "modelo"
    return dict(id=clean, name=clean, kind="texto", mode="general", gb=round(gb, 1), total_gb=round(gb, 1), per_token_gb=round(word, 2), shared_gb=round(min(2.0, 0.4 + facts["token_bytes"] * 4096 / GB), 1), note="", license="", advice=advice)


def local_file(value):
    """La ruta, si lo que se pegó es un archivo de este PC."""
    value = value.strip().strip('"')
    path = Path(value).expanduser()
    return path if value.lower().endswith(".gguf") and path.is_absolute() and "://" not in value else None


def consult_local(path):
    if not path.is_file():
        raise ValueError(f"No encuentro el archivo {path}")
    m = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", path.name)
    if m:  # se puede señalar cualquiera de sus partes
        path = path.with_name(f"{m[1]}-00001-of-{m[2]}.gguf")
    facts = general.study(path)
    card = gguf_card(m[1] if m else path.stem, facts, sum(p.stat().st_size for p in general.parts(path)) / GB)
    return {**card, "license": "archivo de este PC", "local": os.path.abspath(path)}


def consult_gguf(repo, info, files, wanted=None):
    """Un modelo en GGUF de Hugging Face. Lee solo la cabecera del archivo elegido."""
    import psutil
    from huggingface_hub import HfFileSystem

    from ..tuning import read_gpu

    options = versions(files)
    if not options:
        raise ValueError("No tiene ningún modelo de texto en GGUF")
    chosen = next((n for n, (names, _) in options.items() if wanted in (n, *names)), None) if wanted else None
    if wanted and not chosen:
        raise ValueError(f"No está {wanted} en esa página")
    room = max(2.0, psutil.virtual_memory().total / GB - 5 + max(0, ((read_gpu() or {}).get("total") or 0) - 1))
    chosen = chosen or suited(options, room)
    names, gb = options[chosen]
    facts, sizes = None, {}
    for name in names:
        with HfFileSystem().open(f"{repo}/{name}", "rb", block_size=4 * 2**20) as f:
            data, found = layout(name, f, files[name])
        facts = facts or data
        sizes.update(found)
    facts = general.study(None, facts, sizes)
    card, data = gguf_card(chosen, facts, gb), info.card_data or {}
    card.update(license=data.get("license") or "sin indicar", repo=repo, file=chosen, page=f"https://huggingface.co/{repo}", choices=[dict(file=n, gb=round(g, 1)) for n, (_, g) in sorted(options.items(), key=lambda x: x[1][1])])
    # La pieza que ve imágenes, si la publican. La de 16 bits es la habitual.
    looks = sorted((n for n in files if n.lower().endswith(".gguf") and "mmproj" in n.lower() and "/" not in n), key=lambda n: ("f16" not in n.lower() or "bf16" in n.lower(), files[n]))[:1]
    if looks:
        more = files[looks[0]] / GB
        card.update(gb=round(card["gb"] + more, 1), total_gb=round(card["total_gb"] + more, 1), sees=True, advice=card["advice"] + " Ve imágenes.")
    card["sources"] = [dict(repo=repo, allow=[*names, *looks, "LICENSE*", "README.md"])]
    if facts["arch"] == "qwen3moe" and OWN.search(chosen) and len(names) == 1:
        card["sources"] += original(data.get("base_model"))
        if len(card["sources"]) > 1:
            card["mode"] = "enjambre"
    return card


def consult_onnx(repo, info, files):
    """Un modelo de audio en ONNX de Hugging Face. Lee solo la ficha que lleva dentro."""
    from huggingface_hub import HfFileSystem

    def read(name):
        with HfFileSystem().open(f"{repo}/{name}", "rb", block_size=2**20) as f:
            return sonido.facts(f)

    near = [n for n in files if n.count("/") == 0 or n.startswith("tokenizer/")]
    what = sonido.study(near, read)
    if what["family"] == "vits" and not near.count(what["files"]["model"]) == sum(n.endswith(".onnx") for n in near):
        raise ValueError("Esa página tiene varias voces. Descarga una sola carpeta y búscala con «Buscar en este PC»")
    card = onnx(repo.split("/")[1], repo, round(sum(files[n] for n in near) / GB, 2), "", (info.card_data or {}).get("license") or "sin indicar", what["way"])
    card["advice"] = ("Pasa la voz a texto." if what["way"] == "oido" else "Lee textos en voz alta.") + (" Necesita una muestra de la voz." if what.get("sample") else "")
    return {**card, "repo": repo, "use": "audio", "page": f"https://huggingface.co/{repo}"}


def original(base):
    """La configuración y el tokenizador del modelo original, con los que trabaja el motor propio."""
    from huggingface_hub import HfApi

    base = base[0] if isinstance(base, list) and base else base
    try:
        names = {s.rfilename for s in HfApi().model_info(base).siblings} if base else set()
    except Exception:  # noqa: BLE001 - sin ella se usa el modo general
        return []
    if not {"config.json", "tokenizer.json"} <= names:
        return []
    return [dict(repo=base, allow=["*.json", "*.jinja", "*.txt"], ignore=["*.index.json"])]


def judge(cfg, names):
    """Modo que usaría un modelo de texto a partir de su config.json, o un error que explica por qué no."""
    kind = cfg.get("model_type")
    if not any(n.endswith(".safetensors") for n in names):
        raise ValueError("Sus pesos no están en GGUF ni en SafeTensors, los dos formatos que KiboEngine sabe leer")
    if kind == "unlimited_ocr":
        return "lector"
    if kind in FAMILIES and kind != "qwen3_5":
        try:
            family(cfg)
        except ValueError as exc:
            raise ValueError(f"Esta variante de {kind} no está admitida: {exc}") from exc
        if cfg.get("quantization_config") and kind != "gpt_oss":
            raise ValueError(f"Es una versión cuantizada. Usa la original en BF16 o {ELSE}")
        return "enjambre"
    if cfg.get("quantization_config"):
        raise ValueError(f"Es una versión cuantizada. Usa la original en BF16, F16 o F32, o {ELSE}")
    if cfg.get("auto_map"):
        raise ValueError(f"Necesita ejecutar código incluido en el modelo, y KiboEngine no lo hace por seguridad. Usa {ELSE}")
    if any(cfg.get(k) for k in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")):
        raise ValueError(f"Es un modelo de expertos de una familia que aún no tiene ficha ({kind}). Usa {ELSE}")
    if not any(str(a).endswith(("ForCausalLM", "LMHeadModel")) for a in cfg.get("architectures") or []):
        raise ValueError("No es un modelo de texto")
    return "universal"


def consult(value, wanted=None):
    """Mira si un modelo se puede usar, antes de descargarlo: una página de Hugging Face o un archivo GGUF de este PC."""
    if path := local_file(value):
        return consult_local(path)
    import tempfile
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    repo = repo_name(value)
    if m := re.search(r"/(?:blob|resolve)/[^/]+/([^?#]+\.gguf)", value):  # enlace a un archivo concreto
        wanted = wanted or unquote(m[1])
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        files = {s.rfilename: s.size or 0 for s in info.siblings}
        if wanted or not any(n.endswith(".safetensors") for n in files) and any(n.endswith(".gguf") for n in files):
            return consult_gguf(repo, info, files, wanted)
        if any(n.endswith((".onnx", ".ort")) for n in files) and not any(n.endswith(".safetensors") for n in files):
            return consult_onnx(repo, info, files)
        if "config.json" not in files:
            raise ValueError("No tiene config.json: no es un modelo que se pueda ejecutar aquí. Si es de audio, busca su versión para sherpa-onnx")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = json.loads(Path(hf_hub_download(repo, "config.json", local_dir=tmp)).read_text(encoding="utf-8"))
    except GatedRepoError as exc:
        raise ValueError("Su autor pide aceptar una licencia en Hugging Face. Todavía no se puede descargar desde aquí") from exc
    except RepositoryNotFoundError as exc:
        raise ValueError(f"No existe {repo} en Hugging Face, o es privado") from exc
    except HfHubHTTPError as exc:
        raise ValueError(f"Hugging Face no respondió bien: {exc}") from exc
    used = [n for n in files if any(fnmatch(n, p) for p in TEXT_FILES) and not any(fnmatch(n, p) for p in TEXT_SKIP)]
    mode = judge(cfg, used)
    size = sum(files[n] for n in used) / GB
    card = text(repo.split("/")[1], repo, round(size, 1), "")
    card["license"] = (info.card_data or {}).get("license") or "sin indicar" if info.card_data else "sin indicar"
    card.update(mode=mode, kind=KINDS[mode], repo=repo, per_token_gb=card["gb"])
    if mode == "enjambre":
        card["per_token_gb"] = None
        if inner := cfg.get("moe_intermediate_size") or (cfg.get("intermediate_size") if cfg["model_type"] == "olmoe" else None):
            each = 6 * cfg["hidden_size"] * inner * cfg["num_hidden_layers"] / GB  # tres matrices de 16 bits por experto
            count = cfg.get("num_experts") or cfg.get("num_local_experts")
            card["per_token_gb"] = round(each * cfg.get("num_experts_per_tok", 8), 2)
            card["shared_gb"] = round(max(0.0, size - each * count), 1)
    card["advice"] = "Lee el texto de imágenes. Lo usan los agentes." if mode == "lector" else (
        "Modelo de expertos: solo lee los que usa cada palabra."
        if mode == "enjambre"
        else "Modelo denso: usa todos sus pesos en cada palabra. Si no cabe en la memoria irá lento."
    )
    return card
