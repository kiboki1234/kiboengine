"""Imágenes en las conversaciones.

Muchos modelos de texto se publican con una segunda pieza, un GGUF «mmproj», que convierte una imagen en algo que el modelo
entiende. El motor propio no la calcula, así que la primera imagen de una conversación abre el modelo en llama.cpp con ella.
Las conversaciones sin imágenes siguen en el motor de siempre.
"""

import base64
import gc
import io
import re
from pathlib import Path

from .core.store import gguf_file

SIDE, MOST = 1600, 8  # píxeles del lado mayor y cuántas imágenes caben en un mensaje
START = "data:image/"
SHORT = re.compile("OutOfDeviceMemory|mtmd chunk|failed to allocate", re.IGNORECASE)  # a la tarjeta le faltó memoria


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


class Seeing:
    """Un modelo que cambia de motor cuando la conversación trae imágenes. Por lo demás se usa como ``SwarmChat`` o ``GeneralChat``."""

    OWN = {"make", "root", "options", "tell", "chat", "looking", "usual_general"}

    def __init__(self, make, root, context, tell, pace, gentle=True, ready=False):
        self.make, self.root, self.options, self.tell = make, root, (context, tell, pace, gentle), tell
        self.chat, self.looking, self.usual_general = None, False, False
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

    def answer(self, messages, *rest, **more):
        self.look(any(m.get("images") for m in messages))
        said = False
        try:
            for piece in self.chat.answer(messages, *rest, **more):
                said = True
                yield piece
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
