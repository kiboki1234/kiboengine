"""Copia parcial de los expertos en un segundo disco, para leer de los dos a la vez.

La aplicación la crea, la renueva y la reduce sola (``auto``). A mano:

    python -m kiboengine.core.twin models/gpt-oss-120b E:/kibo --gb 15

Se copian los expertos que más veces se han leído del disco, no los más usados: estos ya suelen estar en
la RAM. Los pesos copiados son los originales, y si la copia falta o falla se usa el primer disco.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
import zlib
from pathlib import Path

import numpy as np

SECTOR = 4096
FADE = 0.8  # peso de las sesiones anteriores al sumar una nueva
ENOUGH = 2000  # lecturas que hacen falta para saber qué conviene copiar
KEEP_FREE = 10e9  # espacio que se deja siempre libre, o un 2,5 % del disco si es más
LEAST = 1.5e9  # una copia más pequeña no compensa
DANGER = 5e9  # con menos espacio libre que este, la copia se reduce


def home():
    return Path(os.environ.get("KIBO_DATOS") or Path.home() / ".kiboengine")


def key(root):
    return hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]


def history(root):
    return home() / "lecturas" / f"{key(root)}.npy"


def remember(model):
    """Guarda las lecturas de esta sesión sumadas a las anteriores. Que falle no debe molestar a nadie."""
    if getattr(model, "reads", None) is None or not model.reads.any():
        return
    try:
        path = history(model.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if model.past is None:
            old = np.load(path) if path.exists() else np.zeros_like(model.reads)
            model.past = old * FADE if old.shape == model.reads.shape else np.zeros_like(model.reads)
        total = model.past + model.reads
        part = path.with_suffix(".tmp.npy")
        np.save(part, total)
        os.replace(part, path)
    except (OSError, ValueError):
        pass


# ----- Registro: dónde está la copia de cada modelo ---------------------------------------------------


def listing():
    """{clave del modelo: carpeta}, y en ``ajustes`` las preferencias y las velocidades medidas."""
    try:
        return json.loads((home() / "copias.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def enlist(change):
    known = listing()
    change(known)
    home().mkdir(parents=True, exist_ok=True)
    part = home() / "copias.tmp"
    part.write_text(json.dumps(known, indent=1), encoding="utf-8")
    os.replace(part, home() / "copias.json")


def settings():
    return listing().get("ajustes", {})


def adjust(**values):
    enlist(lambda known: known.setdefault("ajustes", {}).update(values))


def copies():
    """[(clave, carpeta, ficha)] de las copias que existen."""
    out = []
    for name, folder in listing().items():
        if name != "ajustes":
            try:
                out.append((name, Path(folder), json.loads((Path(folder) / f"{name}.json").read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                continue
    return out


def remove(name):
    """Borra una copia: solo los archivos que creó este módulo."""
    folder = listing().get(name)
    if folder:
        for end in (".json", ".bin", ".part", ".tmp"):
            (Path(folder) / f"{name}{end}").unlink(missing_ok=True)
        try:
            Path(folder).rmdir()  # solo si queda vacía
        except OSError:
            pass
        enlist(lambda known: known.pop(name, None))


# ----- La copia: un archivo de huecos iguales, uno por experto ----------------------------------------


def places(table, l, e):
    """Zonas de un experto en sectores completos: (archivo, desde, bytes)."""
    for path, offset, size in table[l][e]:
        start = offset // SECTOR * SECTOR
        yield path, start, (offset + size + SECTOR - 1) // SECTOR * SECTOR - start


def table_of(root):
    from ..families import family, read_config
    from .store import Checkpoint

    files = Checkpoint(root)
    f = family(read_config(root))
    table = [f.expert_table(files.info, l) for l in range(f.layers)]
    files.close()
    return table, max(sum(n for *_, n in places(table, l, e)) for l in range(len(table)) for e in range(len(table[l])))


def sizes(root, table):
    return {n: (Path(root) / n).stat().st_size for n in {Path(p).name for row in table for parts in row for p, *_ in parts}}


class Copy:
    """Copia de un modelo. La ficha nunca nombra un hueco a medio escribir: se puede interrumpir en cualquier momento."""

    BATCH = 8

    def __init__(self, root, folder):
        self.root, self.folder, self.name = Path(root), Path(folder), key(root)
        self.table, self.slot = table_of(root)
        self.files = sizes(root, self.table)
        self.data, self.card = self.folder / f"{self.name}.bin", self.folder / f"{self.name}.json"
        self.held = []
        try:
            info = json.loads(self.card.read_text(encoding="utf-8"))
            if info.get("version") == 2 and info["files"] == self.files and info["slot"] == self.slot:
                self.held = info["held"]
        except (OSError, ValueError):
            pass

    def save(self):
        part = self.card.with_suffix(".tmp")
        content = dict(version=2, root=str(self.root.resolve()), slot=self.slot, files=self.files, held=self.held, made=time.strftime("%Y-%m-%d"))
        part.write_text(json.dumps(content), encoding="utf-8")
        os.replace(part, self.card)

    def pick(self, reads, count):
        """Qué experto va en cada hueco. Uno ya copiado solo deja su sitio a otro que se lea bastante más."""
        size = reads.shape[1]
        order = [divmod(int(i), size) for i in np.argsort(-reads.ravel(), kind="stable")[:count] if reads.ravel()[i] > 0]
        now = {tuple(x[:2]): i for i, x in enumerate(self.held) if x}
        stay = sorted((k for k in now if k not in set(order)), key=lambda k: -reads[k])
        fresh = [k for k in order if k not in now]
        chosen = [k for k in order if k in now] + fresh
        while stay and fresh and reads[stay[0]] * 1.3 >= reads[fresh[-1]]:
            chosen[chosen.index(fresh.pop())] = stay.pop(0)
        out = [None] * len(chosen)
        rest = []
        for k in chosen:
            if k in now and now[k] < len(out):
                out[now[k]] = k
            else:
                rest.append(k)
        for i, k in enumerate(out):
            if k is None:
                out[i] = rest.pop()
        return out

    def update(self, reads, room, say=print, stop=lambda: False):
        """Deja la copia con los expertos más leídos que quepan en ``room`` bytes. Devuelve (expertos, bytes)."""
        from .store import Reader

        want = self.pick(reads, int(room // self.slot))
        self.folder.mkdir(parents=True, exist_ok=True)
        if not self.held or not self.data.exists():
            self.card.unlink(missing_ok=True)
            self.data.unlink(missing_ok=True)
            self.held = []
        # Primero se quita de la ficha lo que va a cambiar y después se toca el archivo.
        self.held = [x if x and i < len(want) and tuple(x[:2]) == want[i] else None for i, x in enumerate(self.held[: len(want)])]
        self.held += [None] * (len(want) - len(self.held))
        todo = [i for i, x in enumerate(self.held) if x is None]
        old = self.data.stat().st_size if self.data.exists() else 0
        free = shutil.disk_usage(self.folder).free
        if len(want) * self.slot - old > free - 1e9:
            raise ValueError(f"Hacen falta {(len(want) * self.slot - old + 1e9) / 1e9:.1f} GB libres en ese disco")
        self.save()
        enlist(lambda known: known.update({self.name: str(self.folder.resolve())}))
        if not self.data.exists():
            self.data.touch()
        if old > len(want) * self.slot:
            os.truncate(self.data, len(want) * self.slot)
        with Reader(self.root, 4, 1) as source:
            for a in range(0, len(todo), self.BATCH):
                if stop():
                    return self.count()
                fresh = []
                with self.data.open("r+b") as out:
                    for i in todo[a : a + self.BATCH]:
                        l, e = want[i]
                        parts = source.pull([(p, start, self.within(p, start, size)) for p, start, size in places(self.table, l, e)])
                        block = np.zeros(self.slot, np.uint8)
                        at = 0
                        for part, (*_, size) in zip(parts, places(self.table, l, e), strict=True):
                            block[at : at + len(part)] = part
                            at += size
                        out.seek(i * self.slot)
                        out.write(block)
                        fresh.append((i, [l, e, zlib.crc32(block)]))
                    out.flush()
                    os.fsync(out.fileno())
                for i, x in fresh:
                    self.held[i] = x
                self.save()
                say(f"{min(a + self.BATCH, len(todo))} de {len(todo)}")
        self.check([i for i in todo if self.held[i]])
        return self.count()

    def within(self, path, start, size):
        """El último sector puede pasar del final del archivo."""
        return min(size, Path(path).stat().st_size - start)

    def check(self, slots):
        """Vuelve a leer del disco lo escrito, sin la caché del sistema, y quita lo que no coincida."""
        from .store import Reader

        bad = 0
        with Reader(self.root, 4, 1) as reader:
            for i in slots:
                (block,) = reader.pull([(self.data, i * self.slot, self.slot)])
                if zlib.crc32(block) != self.held[i][2]:
                    self.held[i], bad = None, bad + 1
        if bad:
            self.save()
            raise OSError("La copia no coincide con el original: revisa ese disco")

    def count(self):
        count = sum(x is not None for x in self.held)
        return count, count * self.slot


def make(root, folder, room, say=print):
    """Crea o renueva la copia a mano."""
    if not history(root).exists():
        raise ValueError("Conversa antes con este modelo: así se sabe qué expertos conviene copiar")
    return Copy(root, folder).update(np.load(history(root)), room, say)


def attach(model, readers=4):
    """Une la copia de este modelo al motor, si la hay y corresponde a estos archivos. Devuelve sus bytes."""
    try:
        name, root = key(model.root), Path(model.root)
        folder = Path(listing()[name])
        info, data = json.loads((folder / f"{name}.json").read_text(encoding="utf-8")), folder / f"{name}.bin"
        if any((root / n).stat().st_size != s for n, s in info["files"].items()):
            return 0
        if info.get("version") == 2:
            table, extents, total = [w["experts"] for w in model.layers], [], 0
            for i, x in enumerate(info["held"]):
                if x:
                    at = i * info["slot"]
                    for path, start, size in places(table, x[0], x[1]):
                        extents.append((Path(path).name, start, size, at))
                        at += size
                    total += info["slot"]
            last = max((i for i, x in enumerate(info["held"]) if x), default=-1)
            if last < 0 or data.stat().st_size < (last + 1) * info["slot"]:
                return 0
        else:  # el formato anterior a la 0.20
            extents, total = info["extents"], info["bytes"]
            if data.stat().st_size != total:
                return 0
        paths = {p.name: n for p, n in ((Path(p), n) for p, n in model.numbers.items())}
        twin = model.number(data)
        file, start, size, to = zip(*extents, strict=True)
        file = np.array([paths[f] for f in file], np.int32)
        start, size, to = (np.array(x, np.int64) for x in (start, size, to))
        both = np.full(len(file), twin, np.int32)
        model.lib.kibo_twin(model.engine[1], readers, len(file), *(x.ctypes.data for x in (file, both, start, size, to)))
        return total
    except (OSError, ValueError, KeyError):
        return 0


# ----- Decidir solo -----------------------------------------------------------------------------------


def shares(reads):
    """Parte de las lecturas que cubren los k expertos más leídos. Con rebaja: la próxima conversación no será igual."""
    order = np.sort(reads.ravel())[::-1]
    return np.concatenate(([0], np.cumsum(order) / max(order.sum(), 1))) * 0.8


def best_size(reads, slot, first, second, room):
    """(expertos, tiempo de disco frente a usar solo el primero) que compensa copiar. Más allá no se gana."""
    share = shares(reads)[: int(max(0, room) // slot) + 1]
    cost = np.maximum((1 - share) / first, 1 / (first + second)) * first
    count = int(np.argmax(cost <= cost.min() + 0.02))
    return count, float(cost[count])


def measure(root, table, place, name):
    """Velocidades de los dos discos, solos y juntos. Se guardan: medir escribe medio giga."""
    from . import disks

    known = settings().get("velocidades", {}).get(str(place))
    if known:
        return known
    source = max((Path(root) / n for n in sizes(root, table)), key=lambda p: p.stat().st_size)
    ready = place / f"{name}.bin"
    sample = ready if ready.exists() and ready.stat().st_size > 256 * 2**20 else disks.sample(place)
    try:
        known = [round(v, 2) for v in (disks.speed(source), disks.speed(sample), disks.together(source, sample))]
    finally:
        (place / "prueba.tmp").unlink(missing_ok=True)
    adjust(velocidades={**settings().get("velocidades", {}), str(place): known})
    return known


def auto(root, *, say=print, stop=lambda: False, candidates=None, ram=None):
    """Crea, renueva, reduce o deja como está la copia de un modelo. Devuelve {estado, texto, ...} para contarlo."""
    import psutil

    from . import disks

    root, name = Path(root), key(root)
    table, slot = table_of(root)
    total = sum(sizes(root, table).values())
    if total < (ram or psutil.virtual_memory().total) * 1.2:
        remove(name)
        return dict(estado="no", texto="Cabe en la RAM: un segundo disco no lo haría más rápido")
    old = listing().get(name)
    if old and shutil.disk_usage(old).free < DANGER:
        copy = Copy(root, old)
        room = copy.count()[1] - (KEEP_FREE - shutil.disk_usage(old).free)
        if room < LEAST:
            remove(name)
            return dict(estado="espacio", texto=f"Quité la copia: el disco {place_name(old)} se estaba llenando")
        count, size = copy.update(np.load(history(root)), room, say, stop)
        return dict(estado="lista", texto=f"Reduje la copia a {size / 1e9:.0f} GB: el disco se estaba llenando", carpeta=str(old), bytes=size)
    reads = np.load(history(root)) if history(root).exists() else None
    if reads is None or reads.shape != (len(table), len(table[0])) or reads.sum() < ENOUGH:
        return dict(estado="aprende", texto="Aún aprendo qué partes lees más. Usa el modelo un poco y lo prepararé solo")
    found = candidates if candidates is not None else disks.others(root)
    if not found:
        return dict(estado="no", texto="No hay otro SSD interno en este PC")
    short, options = [], []  # discos a los que les falta sitio, y los que ya sirven
    for place in map(Path, found):
        disk = shutil.disk_usage(next(p for p in (place, *place.parents) if p.exists()))
        mine = place / f"{name}.bin"
        room = min(disk.free + (mine.stat().st_size if mine.exists() else 0) - max(KEEP_FREE, disk.total * 0.025), total / 2)
        if disk.free < 2e9:
            short.append((best_size(reads, slot, 2, 2, total / 2)[0] * slot - room, place))
            continue
        first, second, both = measure(root, table, place, name)
        if not first or not second or both < 1.25 * max(first, second):
            continue  # el mismo disco por dentro, o uno demasiado lento
        second = min(second, both - first) if both > first else second
        ideal, least = best_size(reads, slot, first, second, total / 2)
        count, cost = best_size(reads, slot, first, second, room)
        if cost > least + 0.05:
            short.append(((ideal * slot) - room, place))
        if cost <= 0.92:
            options.append((cost, count, place, ideal, least))
    hint = f"Libera unos {np.ceil(min(short)[0] / 1e9):.0f} GB en {place_name(min(short)[1])}" if short else ""
    if not options:
        if old and (Path(old) / f"{name}.bin").exists():
            size = (Path(old) / f"{name}.bin").stat().st_size
            text = f"{size / 1e9:.0f} GB en {place_name(old)}. Se lee de los dos discos a la vez"
            return dict(estado="lista", carpeta=str(old), bytes=size, texto=text + (f". {hint} y la ampliaré solo" if hint else ""))
        if hint:
            return dict(estado="espacio", texto=f"{hint} y lo prepararé solo")
        return dict(estado="no", texto="El otro disco no haría más rápido este modelo")
    cost, count, place, *_ = min(options, key=lambda x: x[0])
    if old and Path(old).resolve() != place.resolve():
        remove(name)
    copy = Copy(root, place)
    share, held = shares(reads), [tuple(x[:2]) for x in copy.held if x]
    covered = 0.8 * sum(reads[k] for k in held) / reads.sum()
    if len(held) < 0.9 * count or len(held) > 1.1 * count or covered < share[min(count, len(share) - 1)] - 0.05:
        if not copy.held:  # la copia anterior no se puede ampliar: deja su sitio
            for end in (".json", ".bin"):
                (place / f"{name}{end}").unlink(missing_ok=True)
        copy.update(reads, count * slot, say, stop)
    count, size = copy.count()
    out = dict(estado="lista" if not stop() else "a medias", carpeta=str(place), bytes=size, ahorro=round(1 - cost, 2))
    out["texto"] = f"{size / 1e9:.0f} GB en {place_name(place)}. Se lee de los dos discos a la vez"
    if hint:
        out["texto"] += f". {hint} y la ampliaré solo"
    return out


def place_name(folder):
    folder = Path(folder)
    return f"el disco {folder.drive}" if folder.drive else str(folder.parent)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("folder", type=Path, nargs="?", help="Carpeta en el segundo disco")
    p.add_argument("--gb", type=float, help="Espacio que puede ocupar la copia")
    p.add_argument("--auto", type=Path, metavar="MODELOS", help="Mantener solo las copias de todos los modelos de esa carpeta")
    p.add_argument("--quitar", action="store_true", help="Borrar todas las copias")
    a = p.parse_args(argv)
    if a.quitar:
        for name in [n for n in listing() if n != "ajustes"]:
            remove(name)
        return
    if a.auto:
        return maintain(a.auto)
    if not (a.model and a.folder and a.gb):
        p.error("Indica el modelo, la carpeta y --gb")
    count, size = make(a.model, a.folder, int(a.gb * 1e9))
    print(f"Copiados {count} expertos, {size / 1e9:.1f} GB. KiboEngine los usará la próxima vez que cargue el modelo.")


def maintain(models):
    """Repasa todos los modelos y escribe una línea JSON por cada cambio, para la aplicación."""
    import psutil

    from ..families import family, read_config

    proc = psutil.Process()
    try:
        proc.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    except psutil.Error:
        pass

    def tell(**data):
        print(json.dumps(data, ensure_ascii=False), flush=True)

    alive = set()
    for root in sorted(p for p in Path(models).iterdir() if (p / "config.json").exists() and not (p / ".descarga.json").exists()):
        try:
            if not family(read_config(root)).experts:
                continue
        except (ValueError, KeyError, OSError):
            continue  # no es un modelo de expertos
        alive.add(key(root))
        try:
            result = auto(root, say=lambda text, root=root: tell(modelo=root.name, avance=text))
        except (ValueError, OSError) as exc:
            result = dict(estado="error", texto=str(exc))
        tell(modelo=root.name, **result)
    for name, _, info in copies():  # modelos que ya no están
        if name not in alive and info.get("root") and not Path(info["root"]).exists():
            remove(name)


if __name__ == "__main__":
    main()
