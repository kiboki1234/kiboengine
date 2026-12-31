"""Imágenes en las conversaciones.

Muchos modelos de texto se publican con una segunda pieza, un GGUF «mmproj», que convierte una imagen en algo que el modelo
entiende.

- Con Gemma 4 y Qwen 3.6 lo hace todo el motor propio: calcula la vista (``gemma_vision.py`` y ``qwen_vision.py``) y lee el resultado en el sitio de las palabras: ``Sight``.
- Con los demás modelos, la primera imagen de una conversación abre el modelo entero en llama.cpp: ``Seeing``.
"""

import base64
import gc
import hashlib
import io
import json
import re
import time
import uuid
from pathlib import Path

from .core.store import gguf_file
from .gemma_vision import GemmaVision
from .qwen_vision import QwenVision

SIDE, MOST = 1600, 8  # píxeles del lado mayor y cuántas imágenes caben en un mensaje
START = "data:image/"
SHORT = re.compile("OutOfDeviceMemory|mtmd chunk|failed to allocate", re.IGNORECASE)  # a la tarjeta le faltó memoria


# Por modelo: con qué mira y las marcas que rodean una imagen en el texto.
VIEWS = {"gemma4_text": (GemmaVision, ("<|image>", "<image|>")), "qwen3_5_moe_text": (QwenVision, ("<|vision_start|>", "<|vision_end|>"))}


class Blind(RuntimeError):
    """No se pudo mirar la imagen."""


def eyes(root):
    """La pieza que ve imágenes, si está junto al modelo."""
    try:
        path = gguf_file(root)
    except (ValueError, OSError):
        return None
    if path is None:
        return None
    if Path(root).is_file() or path.parent != Path(root):  # puede ser una carpeta con varios modelos: no se sabe de cuál es
        others = {p.name.split("-00")[0] for p in path.parent.glob("*.gguf") if "mmproj" not in p.name.lower()}
        if len(others) > 1:
            return None
    found = sorted(path.parent.glob("*mmproj*.gguf"), key=lambda p: ("f16" not in p.name.lower(), p.stat().st_size))
    return found[0] if found else None


def own(root):
    """La pieza que ve, si el motor propio puede leer sus imágenes, o None."""
    try:
        from .papers import papers

        config = json.loads((papers(root) / "config.json").read_text(encoding="utf-8"))
        text = config.get("text_config") or config
        if text.get("model_type") not in VIEWS or not text.get("num_experts"):
            return None
        path, piece = gguf_file(root), eyes(root)
        if path is None or piece is None:
            return None
        sight = VIEWS[text["model_type"]][0].read(piece)
    except (ValueError, OSError, AttributeError, KeyError, TypeError):
        return None
    return piece if sight and sight["out"] == text["hidden_size"] else None


def picture(source):
    """Una imagen lista para enviar: archivo, bytes, imagen de Pillow o ``data:image/…``. Se gira y se reduce si hace falta."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ImportError("Para usar imágenes instala Pillow: pip install pillow") from None
    try:
        if isinstance(source, str) and source.startswith("data:"):
            source = base64.b64decode(source.split(",", 1)[1], validate=True)
        elif isinstance(source, str) and "://" in source:
            raise ValueError("Las imágenes de internet no se descargan solas. Guárdala antes y pasa su ruta")
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser()
            if not path.is_file():
                raise ValueError(f"No existe la imagen {source}")
            source = path.read_bytes()
        image = source if isinstance(source, Image.Image) else Image.open(io.BytesIO(source))
        if image.width * image.height > 60e6:
            raise ValueError("La imagen es demasiado grande")
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:  # lo transparente, en blanco
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        image = image.convert("RGB")
        image.thumbnail((SIDE, SIDE), Image.LANCZOS)
    except (ValueError, ImportError):
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow lanza muchos tipos
        raise ValueError("No se pudo leer la imagen. Usa PNG, JPG o WebP") from exc
    out = io.BytesIO()
    image.save(out, "JPEG", quality=92, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def split(content):
    """Texto e imágenes de un mensaje escrito por partes, como en la API de OpenAI."""
    texts, images = [], []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif kind == "image_url":
            link = part.get("image_url")
            link = link.get("url") if isinstance(link, dict) else link
            if not isinstance(link, str) or not link.startswith(START):  # nunca una ruta ni una dirección: esto llega de otros programas
                raise ValueError("Envía la imagen dentro del mensaje, como data:image/…;base64,…")
            images.append(picture(link))
        else:
            raise ValueError("Cada parte de «content» debe ser de tipo text o image_url")
    return "\n".join(texts), images


class Picture:
    """Lo que devuelve una herramienta que enseña una imagen al modelo."""

    def __init__(self, source, text):
        self.data, self.text = picture(source), text


class Sight:
    """Lo que ve el motor propio. Convierte cada imagen en casillas y las pone en el sitio que le toca del texto."""

    REST = 120  # segundos sin imágenes tras los que la tarjeta recupera su memoria

    def __init__(self, model, tok, found, tell):
        self.model, self.tok, self.tell = model, tok, tell
        self.mark, self.images, self.known = f"KIBO-IMAGEN-{uuid.uuid4().hex}-", [], {}
        view, marks = VIEWS["gemma4_text" if QwenVision.read(found) is None else "qwen3_5_moe_text"]
        self.eyes, self.used, self.took = view(model, found), 0, 0  # took: segundos en mirar la última
        self.edges = [tok.token_to_id(n) for n in marks]
        if None in self.edges:
            raise ValueError("El vocabulario del modelo no tiene las marcas de imagen")

    def place(self, messages):
        """Los mensajes con una señal donde va cada imagen: delante de su texto, como en la plantilla de Gemma."""
        out, self.images = [], []
        for m in messages:
            marks = ""
            for image in m.get("images") or ():
                marks += f"{self.mark}{len(self.images)}."
                self.images.append(image)
            out.append(dict(m, content=marks + (m.get("content") or "").strip()) if marks else m)
        return out

    def encode(self, text, words):
        """Los números del texto, con las casillas de cada imagen en lugar de su señal."""
        parts = re.split(re.escape(self.mark) + r"(\d+)\.", text)
        out = words(parts[0])
        for i, after in zip(parts[1::2], parts[2::2], strict=True):
            out = [*out, self.edges[0], *self.cells(self.images[int(i)]), self.edges[1], *words(after)]
        return out

    def cells(self, image):
        name = hashlib.sha256(image.encode()).digest()
        if name not in self.known:
            self.tell(eyes=True)
            from PIL import Image

            begin = time.monotonic()
            seen = self.look(Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[1]))).convert("RGB"))
            self.known[name] = self.model.show(name, seen, self.eyes.grid)
            self.took = time.monotonic() - begin
        self.used = time.monotonic()
        return self.known[name]

    def look(self, image):
        try:
            return self.eyes.look(image)
        except (ValueError, OSError, MemoryError) as exc:
            raise Blind(str(exc) or "error") from exc

    @property
    def on_card(self):
        return bool(self.eyes.bench)

    def forget(self):
        """Suelta las imágenes que no están en la conversación de ahora."""
        names = {hashlib.sha256(i.encode()).digest() for i in self.images}
        self.known = {n: ids for n, ids in self.known.items() if n in names}
        self.model.keep_sights([ids[0] for ids in self.known.values()])

    def idle(self):
        if self.eyes.bench and time.monotonic() - self.used > self.REST:
            self.eyes.rest()

    def close(self):
        self.eyes.close()


class Seeing:
    """Un modelo que cambia de motor cuando la conversación trae imágenes. Por lo demás se usa como ``SwarmChat`` o ``GeneralChat``."""

    OWN = {"make", "root", "options", "tell", "chat", "looking", "usual_general", "blind"}

    def __init__(self, make, root, context, tell, pace, gentle=True, ready=False):
        self.make, self.root, self.options, self.tell = make, root, (context, tell, pace, gentle), tell
        self.chat, self.looking, self.usual_general = None, False, False
        self.blind = ""  # por qué el motor propio no pudo mirar una imagen
        if ready and (found := eyes(root)):  # se va a usar con imágenes: no hace falta abrir antes el motor de siempre
            from .general import GeneralChat

            self.chat, self.looking = GeneralChat(root, context, tell, pace, gentle, found), True
        else:
            self.chat = make()

    def __getattr__(self, name):
        if name in self.OWN:  # todavía sin crear
            raise AttributeError(name)
        return getattr(self.chat, name)

    def __setattr__(self, name, value):
        if name in self.OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.chat, name, value)

    def look(self, wanted):
        from .general import GeneralChat

        if wanted and not self.blind and getattr(self.chat, "sight", None):
            return  # las lee el motor propio
        if wanted == self.looking or (self.looking and hasattr(self.chat, "process") and self.usual_general):
            return
        found = eyes(self.root)
        if wanted and not found:
            raise ValueError("Este modelo no puede ver imágenes. Si su autor publica la pieza que las lee (mmproj), añádela en Biblioteca o ponla junto al modelo. Gemma 4 26B la tiene")
        self.tell(eyes=wanted)
        context, tell, pace, gentle = self.options
        self.usual_general = hasattr(self.chat, "process")
        old, self.chat = self.chat, None
        old.close()
        del old
        gc.collect()
        try:
            self.chat = GeneralChat(self.root, context, tell, pace, gentle, found) if wanted else self.make()
            self.looking = wanted
        except BaseException:
            self.chat, self.looking = self.make(), False
            raise

    def together(self, pictures):
        """Si el motor propio puede atender varias preguntas en cada pasada."""
        if self.looking or self.blind or (pictures and not getattr(self.chat, "sight", None)):
            return False
        return hasattr(self.chat, "batch") and hasattr(self.chat.model, "lane")

    def answer(self, messages, *rest, **more):
        self.look(any(m.get("images") for m in messages))
        said = False
        try:
            for piece in self.chat.answer(messages, *rest, **more):
                said = True
                yield piece
            return
        except Blind as exc:
            if said or self.blind:
                raise
            self.blind = str(exc) or "error"
            self.look(True)
            yield from self.chat.answer(messages, *rest, **more)
            return
        except RuntimeError as exc:
            # Otro programa puede haber ocupado la tarjeta. Se repite con esa pieza en el procesador: más lento, pero responde.
            if said or not self.looking or not getattr(self.chat, "setup", {}).get("eyes_card") or not SHORT.search(str(exc)):
                raise
        self.tell(eyes=True)
        from .general import GeneralChat

        old, self.chat = self.chat, None
        old.close()
        try:
            self.chat = GeneralChat(self.root, *self.options, eyes(self.root), False)
        except BaseException:
            self.chat, self.looking = self.make(), False
            raise
        yield from self.chat.answer(messages, *rest, **more)
