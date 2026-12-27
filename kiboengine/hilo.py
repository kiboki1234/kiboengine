"""El hilo de una conversación larga: resumirla sin perder nada de lo que se dijo.

Cuando una conversación llena la memoria del modelo, lo antiguo sale de ella y queda aquí de tres maneras:

* El texto original, entero, con un índice de palabras para encontrarlo en milésimas de segundo.
* Un grafo pequeño de lo importante: objetivo, decisiones, datos (de qué, qué relación, valor) y pendientes. Lo
  escribe el propio modelo. Un dato nuevo sobre lo mismo sustituye al anterior, así que el resumen no crece sin fin.
* Enlaces entre cada dato y los mensajes de los que salió.

El modelo sigue con las notas, los últimos mensajes y, en cada pregunta, los trozos antiguos que tengan que ver.
Todo está en un archivo SQLite de este equipo.
"""

import hashlib
import re
import sqlite3
import threading
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

KINDS = "OBJETIVO", "DECISION", "HECHO", "PENDIENTE", "NOTA"
TITLES = dict(OBJETIVO="Objetivo", DECISION="Decisiones", HECHO="Datos", PENDIENTE="Pendiente", NOTA="Notas")
PART = 700  # letras de cada trozo de un mensaje

ASK = """Ordena la conversación hasta aquí para poder seguirla más adelante sin volver a leerla.
Escribe solo líneas con uno de estos formatos, una por dato y sin nada más:
OBJETIVO | qué quiere conseguir el usuario
DECISION | qué se decidió y por qué
HECHO | de qué o de quién | qué relación | valor exacto
PENDIENTE | qué falta por hacer
RESUELTO | solo si ya se hizo algo que en las notas estaba PENDIENTE
Incluye el nombre del usuario y de su empresa, los plazos y todas las fechas. Copia sin cambios los nombres, números, fechas, rutas y órdenes. Incluye las preferencias que pidió el usuario.
No inventes nada, no repitas líneas y no pases de 40. Usa el idioma de la conversación."""

# Datos que se reconocen por su forma: (nombre, cómo son, palabras con las que se preguntan)
SHAPES = (
    ("fecha", r"\b\d{1,2}(?:º|°)? de (?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)\b"
     r"|\b\d{4}-\d\d-\d\d\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
     r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|december) \d{1,2}\b", "fecha cuando dia plazo date deadline"),
    ("hora", r"\b\d{1,2}:\d\d\b", "hora horario cuando time"),
    ("correo", r"[\w.+-]+@[\w-]+\.\w+", "correo email mail"),
    ("web", r"https?://\S+", "web enlace link url pagina direccion"),
    ("archivo", r"\b[a-z]:\\\S+|(?<!\w)/(?:[\w.-]+/)+[\w.-]+", "archivo carpeta ruta fichero file folder path"),
    ("ip", r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "ip servidor direccion server"),
    ("dinero", r"(?:[$€]\s?\d[\d.,]*|\b\d[\d.,]* ?(?:dolares|euros|pesos|usd|eur)\b)", "precio costo coste presupuesto dinero cuesta price cost budget"),
)

EMPTY = set(
    """a al algo ahora ante antes aqui asi aun cada como con cual cuando cuanto de del desde donde dos el ella ellos en entre era es esa ese eso
    esta este esto estan fue ha haber hace hacer han hasta hay la las le les lo los mas me mi mis mucho muy nada ni no nos o otra otro para pero por porque
    puede pues que quien se sea ser si sin sobre solo son su sus tambien tan te tengo tiene todo todos tu tus un una uno unos ya yo dime dijiste dije
    explica explicame quiero puedes recuerdas recuerda habia habiamos era eran the a an and are as at be by can did do does for from had has have how i in is it its me my
    not of on or our please that the their there this to was we were what when where which who why will with you your tell said""".split()
)  # fmt: skip


def plain(text):
    """Minúsculas y sin tildes."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def words(text):
    found = re.findall(r"[^\W_]+(?:[.\-][^\W_]+)*", plain(text))
    return [w for w in dict.fromkeys(found) if w not in EMPTY and (len(w) > 2 or any(c.isdigit() for c in w))]


def root_of(word):
    """Principio de la palabra, para que «servidores» encuentre «servidor»."""
    return word if len(word) < 6 or any(c.isdigit() for c in word) else word[: max(5, len(word) - 2)]


def shapes(text):
    """Qué clases de dato hay en un texto."""
    text = plain(text)
    return {name for name, how, _ in SHAPES if re.search(how, text)}


def skeleton(text):
    """El texto sin sus cifras: «192.168.10.45» y «192.168.10.80» son el mismo dato con otro valor."""
    return re.sub(r"\d[\d.,:]*", "#", plain(text)).strip(" .")


def pieces(text):
    """Trozos de unas ``PART`` letras, cortados por párrafos o frases."""
    out, now = [], ""
    for part in re.split(r"(?<=\n)|(?<=[.!?]\s)", text):
        while len(part) > PART:
            if now:
                out.append(now)
                now = ""
            out.append(part[:PART])
            part = part[PART:]
        if len(now) + len(part) > PART:
            out.append(now)
            now = ""
        now += part
    out.append(now)
    return [p.strip() for p in out if p.strip()]


def stamp(messages):
    h = hashlib.sha256()
    for m in messages:
        for part in (m["role"], m["content"].strip()):
            h.update(len(part.encode()).to_bytes(8, "little") + part.encode())
    return h.hexdigest()


def read_notes(text):
    """[(clase, partes)] de lo que escribió el modelo. Tolera viñetas, negritas y tildes."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^[\s>*\-•\d.)]*", "", line.replace("**", "").replace("`", "")).strip().strip("|").strip()
        kind, _, rest = line.partition("|")
        if not rest:
            kind, _, rest = line.partition(":")
        kind = plain(kind).strip().upper().removesuffix("S").replace("DECISIONE", "DECISION")
        kind = dict(DATO="HECHO", PREFERENCIA="HECHO", GOAL="OBJETIVO", FACT="HECHO", TODO="PENDIENTE").get(kind, kind)
        parts = [p.strip() for p in rest.split("|") if p.strip()]
        if kind in (*KINDS, "RESUELTO") and parts:
            out.append((kind, parts))
    return out


class Hilo:
    def __init__(self, path):
        self.path, self.lock = Path(path), threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.open() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS talk (id TEXT PRIMARY KEY, covered INT, stamp TEXT, used REAL);
                CREATE TABLE IF NOT EXISTS fact (id INTEGER PRIMARY KEY, talk TEXT, kind TEXT, subject TEXT, relation TEXT, value TEXT,
                    key TEXT, born INT, gone INT);
                CREATE INDEX IF NOT EXISTS fact_talk ON fact (talk, key);
                CREATE TABLE IF NOT EXISTS tie (talk TEXT, fact INT, piece INT);
                CREATE INDEX IF NOT EXISTS tie_fact ON tie (fact);
                CREATE VIRTUAL TABLE IF NOT EXISTS piece USING fts5 (text, talk UNINDEXED, pos UNINDEXED, role UNINDEXED,
                    tokenize = "unicode61 remove_diacritics 2");
                """
            )
            try:
                db.execute("INSERT INTO piece (piece, rank) VALUES ('secure-delete', 1)")
            except sqlite3.OperationalError:
                pass  # SQLite anterior a 3.42: basta con reordenar el índice al borrar

    @contextmanager
    def open(self):
        """Una conexión por operación: el servidor y el modelo son procesos distintos."""
        with self.lock:
            db = sqlite3.connect(self.path, timeout=15)
            try:
                db.execute("PRAGMA secure_delete = ON")  # lo borrado no queda en el archivo
                with db:
                    yield db
            finally:
                db.close()

    # --- Guardar

    def covered(self, talk, messages):
        """Cuántos mensajes de esta conversación ya están resumidos. Si cambió lo anterior, se empieza de nuevo."""
        with self.open() as db:
            row = db.execute("SELECT covered, stamp FROM talk WHERE id = ?", (talk,)).fetchone()
        if row is None:
            return 0
        if row[0] <= len(messages) and stamp(messages[: row[0]]) == row[1]:
            return row[0]
        self.forget(talk)
        return 0

    def learn(self, talk, messages, end, text):
        """``messages[:end]`` queda resumido con las notas ``text``."""
        notes = read_notes(text) or [("NOTA", [text.strip()[:1500]])]
        with self.open() as db:
            row = db.execute("SELECT covered FROM talk WHERE id = ?", (talk,)).fetchone()
            for pos in range(row[0] if row else 0, end):
                m = messages[pos]
                for part in pieces(m["content"]):
                    db.execute("INSERT INTO piece (text, talk, pos, role) VALUES (?, ?, ?, ?)", (part, talk, pos, m["role"]))
            for kind, parts in notes:
                self.place(db, talk, kind, parts, end)
            self.rescue(db, talk, messages[row[0] if row else 0 : end], end)
            db.execute("INSERT OR REPLACE INTO talk VALUES (?, ?, ?, ?)", (talk, end, stamp(messages[:end]), time.time()))

    def rescue(self, db, talk, said, now):
        """Fechas, rutas, importes… que dio el usuario y el modelo no apuntó. Solo de las clases que faltan del todo en
        las notas: si hay otro dato de la misma clase, este puede ser el valor antiguo."""
        have = set()
        for (text,) in db.execute("SELECT subject || ' ' || relation || ' ' || value FROM fact WHERE talk = ? AND gone IS NULL", (talk,)):
            have |= shapes(text)
        last = {}
        for m in said:
            if m["role"] == "user":
                for part in re.split(r"(?<=[.!?])\s+|\n", m["content"]):
                    for name in shapes(part) - have:
                        # Solo la parte de la frase que lo dice: el resto puede traer datos que después cambiaron.
                        some = [p for p in re.split(r"[,;] | y | and ", part) if name in shapes(p)]
                        last[name] = (some[-1] if some and len(some[-1].split()) > 3 else part).strip()[:300]
        for text in dict.fromkeys(last.values()):
            self.place(db, talk, "NOTA", [f"El usuario dijo: «{text}»"], now)

    def place(self, db, talk, kind, parts, now):
        """Coloca un dato en el grafo. Si ya había otro sobre lo mismo, lo sustituye."""
        subject, relation, value = "", "", (", " if kind == "PENDIENTE" else " | ").join(parts)
        if kind == "HECHO" and len(parts) > 1:
            subject, relation, value = parts[0], parts[1] if len(parts) > 2 else "", " | ".join(parts[2:] or parts[1:])
        if kind == "RESUELTO":
            done = set(map(root_of, words(value)))
            rows = db.execute("SELECT id, value FROM fact WHERE talk = ? AND kind = 'PENDIENTE' AND gone IS NULL", (talk,)).fetchall()
            for i, text in rows:
                have = set(map(root_of, words(text)))
                if have and len(have & done) >= 0.6 * min(len(have), len(done) or 1) and len(have & done) > 0:
                    db.execute("UPDATE fact SET gone = ? WHERE id = ?", (now, i))
            return
        if kind == "OBJETIVO":
            key = "objetivo"
        elif subject and relation:
            key = "hecho " + " ".join(sorted(words(subject)) or [plain(subject)]) + " > " + " ".join(sorted(words(relation)) or [plain(relation)])
        else:
            key = f"{kind} " + " ".join(sorted(words(f"{subject} {value}")))
        old = db.execute("SELECT id, value FROM fact WHERE talk = ? AND key = ? AND gone IS NULL", (talk, key)).fetchall()
        if any(plain(v) == plain(value) for _, v in old):
            return
        if kind == "HECHO" and subject and not relation:  # sin relación: solo sustituye al mismo dato con otras cifras
            same = db.execute("SELECT id, subject, value FROM fact WHERE talk = ? AND kind = 'HECHO' AND relation = '' AND gone IS NULL", (talk,)).fetchall()
            old = [(i, v) for i, s, v in same if sorted(words(s)) == sorted(words(subject)) and "#" in skeleton(v) and skeleton(v) == skeleton(value)]
        for i, _ in old:
            db.execute("UPDATE fact SET gone = ? WHERE id = ?", (now, i))
        new = db.execute(
            "INSERT INTO fact (talk, kind, subject, relation, value, key, born) VALUES (?, ?, ?, ?, ?, ?, ?)", (talk, kind, subject, relation, value, key, now)
        ).lastrowid
        for piece in self.match(db, talk, words(f"{subject} {relation} {value}"), 2):
            db.execute("INSERT INTO tie VALUES (?, ?, ?)", (talk, new, piece[0]))

    # --- Recuperar

    def facts(self, talk):
        with self.open() as db:
            rows = db.execute(
                "SELECT f.id, f.kind, f.subject, f.relation, f.value, f.born, (SELECT count(*) FROM fact g WHERE g.talk = f.talk AND g.gone IS NULL "
                "AND g.subject <> '' AND lower(g.subject) = lower(f.subject)) FROM fact f WHERE f.talk = ? AND f.gone IS NULL ORDER BY f.id",
                (talk,),
            ).fetchall()
        return [dict(zip(("id", "kind", "subject", "relation", "value", "born", "links"), r, strict=True)) for r in rows]

    @staticmethod
    def line(f):
        return ": ".join(x for x in (" — ".join(x for x in (f["subject"], f["relation"]) if x), f["value"]) if x)

    def notes(self, talk, most=5000):
        """El resumen que lee el modelo. Si no cabe todo, quedan lo reciente y lo más enlazado; el resto se puede buscar."""
        facts = self.facts(talk)
        weight = dict(OBJETIVO=1e6, PENDIENTE=60, DECISION=50, NOTA=40, HECHO=0)
        used, keep = 0, set()
        for f in sorted(facts, key=lambda f: -(weight[f["kind"]] + f["born"] + 3 * f["links"])):
            size = len(self.line(f)) + 3
            if used + size <= most:
                used += size
                keep.add(f["id"])
        out = []
        for kind in KINDS:
            lines = [f"- {self.line(f)}" for f in facts if f["kind"] == kind and f["id"] in keep]
            if lines:
                out.append(f"{TITLES[kind]}:\n" + "\n".join(lines))
        return "\n".join(out)

    @staticmethod
    def match(db, talk, asked, most):
        """Trozos con esas palabras, del más parecido al menos: (id, texto, posición, quién, cuántas palabras coinciden)."""
        roots = list(dict.fromkeys(map(root_of, asked)))[:24]
        if not roots:
            return []
        wanted = {name for name, _, asks in SHAPES if set(asked) & set(asks.split())}
        query = " OR ".join('"' + r.replace('"', "") + '"*' for r in roots)
        rows = db.execute("SELECT rowid, text, pos, role FROM piece WHERE piece MATCH ? AND talk = ? ORDER BY rank LIMIT ?", (query, talk, 12 * most)).fetchall()
        out = []
        for i, text, pos, role in rows:
            have = plain(text)
            out.append((i, text, pos, role, sum(r in have for r in roots) + len(wanted & shapes(text))))
        out.sort(key=lambda r: -r[4])  # estable: a igual número de coincidencias, el orden del índice
        return out[:most]

    def search(self, talk, question, most=1800):
        """Lo antiguo que tiene que ver con la pregunta: datos del grafo que no están en las notas y trozos originales."""
        asked = words(question)
        roots = set(map(root_of, asked))
        if not roots:
            return []
        with self.open() as db:
            found = {}
            # Una pregunta con varias partes se busca entera y parte por parte.
            for part in dict.fromkeys([question, *re.split(r"[,;?]| y | e | and ", question)]):
                some = words(part)
                for r in self.match(db, talk, some, 6):
                    if r[4] >= min(2, len(some)) and (r[0] not in found or found[r[0]][4] < r[4]):
                        found[r[0]] = r
            # Por el grafo: datos que nombran lo que se pregunta y los mensajes de los que salieron.
            for f in self.facts(talk):
                name = set(map(root_of, words(f"{f['subject']} {f['relation']}")))
                whole = name | set(map(root_of, words(f["value"])))
                if name and name <= roots or len(whole & roots) >= 2:
                    for (piece,) in db.execute("SELECT piece FROM tie WHERE fact = ?", (f["id"],)):
                        row = db.execute("SELECT rowid, text, pos, role FROM piece WHERE rowid = ?", (piece,)).fetchone()
                        if row and piece not in found:
                            found[piece] = (*row, len(whole & roots))
        out, used = [], 0
        for r in sorted(found.values(), key=lambda r: -r[4]):
            if used + len(r[1]) > most:
                continue
            used += len(r[1])
            out.append(dict(pos=r[2], role=r[3], text=r[1]))
        return sorted(out, key=lambda p: p["pos"])

    # --- Borrar

    def forget(self, talk):
        with self.open() as db:
            for table, column in (("tie", "talk"), ("fact", "talk"), ("piece", "talk"), ("talk", "id")):
                db.execute(f"DELETE FROM {table} WHERE {column} = ?", (talk,))
            db.execute("INSERT INTO piece (piece) VALUES ('optimize')")  # el índice no guarda palabras de lo borrado

    def drop(self, talk, fact):
        with self.open() as db:
            db.execute("DELETE FROM tie WHERE fact = ? AND talk = ?", (fact, talk))
            db.execute("DELETE FROM fact WHERE id = ? AND talk = ?", (fact, talk))


# --- Armar lo que lee el modelo


def recent(messages, size, most):
    """Índice desde el que los mensajes se quedan enteros: los últimos que caben en ``most`` y siempre desde uno del usuario."""
    first, total = len(messages), 0
    for i in range(len(messages) - 1, -1, -1):
        total += size(messages[i]["content"]) + 8
        if total > most and first < len(messages):
            break
        if messages[i]["role"] == "user":
            first = i
    return first


def compose(hilo, talk, messages, covered):
    """(mensajes para el modelo, notas). ``messages`` no incluye las instrucciones del sistema."""
    if not covered:
        return messages, ""
    notes, view = hilo.notes(talk), [dict(m) for m in messages[covered:]]
    found = hilo.search(talk, view[-1]["content"])
    if found:
        who = dict(user="Usuario", assistant="Asistente")
        old = "\n".join(f"[{who.get(p['role'], p['role'])}, mensaje {p['pos'] + 1}] {p['text']}" for p in found)
        view[-1]["content"] += f"\n\n(Trozos anteriores de esta conversación que pueden servir, copiados tal cual:\n{old})"
    view[0]["content"] = f"(Notas de la parte anterior de esta conversación:\n{notes})\n\n{view[0]['content']}"
    return view, notes


def transcript(messages):
    return "\n\n".join(f"{'Usuario' if m['role'] == 'user' else 'Asistente'}: {m['content']}" for m in messages)
