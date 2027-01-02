"""Del español escrito a los sonidos del alfabeto fonético, con reglas propias y sin programas de otros.

Las voces de Piper y Kokoro no leen letras, sino sonidos. El español se lee casi como se escribe, así que bastan
unas reglas: qué suena cada letra según sus vecinas, dónde cae el acento y cómo se dicen números, horas y siglas.
"""

import re

UNITS = "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve".split()
TENS = "treinta cuarenta cincuenta sesenta setenta ochenta noventa".split()
HUNDREDS = "ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos".split()
LETTERS = dict(zip("abcdefghijklmnñopqrstuvwxyz", "a be ce de e efe ge hache i jota ka ele eme ene eñe o pe cu erre ese te u uve doblevé equis ye zeta".split(), strict=True))
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
SIGNS = {"%": "por ciento", "€": "euros", "$": "dólares", "£": "libras", "&": "y", "@": "arroba", "+": "más", "=": "igual a", "×": "por", "°": "grados", "º": "", "ª": "", "#": "número"}
UNIT_NAMES = {"km": "kilómetros", "kg": "kilos", "cm": "centímetros", "mm": "milímetros", "ml": "mililitros", "min": "minutos", "gb": "gigas", "mb": "megas", "kb": "kas", "tb": "teras", "ghz": "gigahercios", "mhz": "megahercios", "h": "horas", "m": "metros", "s": "segundos", "g": "gramos", "ms": "milisegundos", "w": "vatios", "l": "litros"}
SHORT = {"sr": "señor", "sra": "señora", "dr": "doctor", "dra": "doctora", "ud": "usted", "uds": "ustedes", "etc": "etcétera", "ej": "ejemplo", "pág": "página", "núm": "número", "av": "avenida", "tel": "teléfono", "aprox": "aproximadamente"}
WEAK = set("a al ante bajo con contra de del desde el en entre hacia hasta la las le les lo los me mi mis nos o os para pero por porque pues que se si sin sobre su sus te tu tus u un y e ni como cuando donde aunque mientras".split())
VOWELS = "aeiouáéíóúü"
PLAIN = str.maketrans("áéíóú", "aeiou")


def count(n):
    """Un número entero, en palabras."""
    if n < 0:
        return "menos " + count(-n)
    if n < 30:
        return UNITS[n]
    if n < 100:
        return TENS[n // 10 - 3] + (f" y {UNITS[n % 10]}" if n % 10 else "")
    if n < 1000:
        return "cien" if n == 100 else HUNDREDS[n // 100 - 1] + (f" {count(n % 100)}" if n % 100 else "")
    for size, one, many in ((10**12, "un billón", "billones"), (10**6, "un millón", "millones"), (1000, "mil", "mil")):
        if n >= size:
            high, low = divmod(n, size)
            return (one if high == 1 else f"{shorten(count(high))} {many}") + (f" {count(low)}" if low else "")


def shorten(words, after=""):
    """«Uno» delante de un nombre: un, una, veintiún, veintiuna."""
    if not re.search(r"(^|i| )uno$", words):
        return words
    if re.search(r"(?:a|as|dad|ción|sión)$", after) and not re.fullmatch(r"(?:día|mapa|problema|programa|sistema|tema|idioma|planeta|clima|diagrama|poema|dilema|esquema|sofá)s?", after):
        return words[:-1] + "a"
    return words[:-3] + ("ún" if words.endswith("veintiuno") else "un")


def number(text, after=""):
    text = text.replace(" ", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", text):
        text = text.replace(".", "")
    whole, _, rest = text.replace(".", ",").partition(",")
    if len(whole) > 15 or (len(whole) > 1 and whole[0] == "0"):  # teléfonos, códigos
        return " ".join(UNITS[int(c)] for c in whole + rest)
    said = count(int(whole))
    if not rest:
        return shorten(said, after) if after else said
    zeros = len(rest) - len(rest.lstrip("0"))
    return f"{said} coma " + " ".join(["cero"] * zeros + ([count(int(rest))] if rest.strip("0") and len(rest) < 7 else [UNITS[int(c)] for c in rest[zeros:]]))


def spell(text):
    return " ".join(LETTERS.get(c.lower(), UNITS[int(c)] if c.isdigit() else "") for c in text)


def words(text):
    """El texto con los números, las horas, los signos y las siglas dichos en palabras."""
    def hour(m):
        h, minutes = int(m[1]), int(m[2])
        return f" {shorten(count(h), 'horas') if h == 1 else count(h)}{' en punto' if not minutes else ' y ' + count(minutes)} "

    def date(m):
        day, month = int(m[1]), int(m[2])
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return m[0]
        return f" {count(day)} de {MONTHS[month - 1]} de {count(int(m[3]))} "

    text = re.sub(r"https?://(?:www\.)?([\w.-]+)\S*", lambda m: m[1].replace(".", " punto "), text)
    text = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", date, text)
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?\b", hour, text)
    text = re.sub(r"[$€£]\s?(\d[\d.,]*\d|\d)", lambda m: f"{m[1]} {SIGNS[m[0][0]]}", text)
    text = re.sub(r"(?<=\d)\s?-\s?(?=\d)", " a ", text)
    text = re.sub(r"(?<![\w])-(?=\d)", "menos ", text)
    text = re.sub(r"(\d)\s?([A-Za-z]{1,3})\b(?:/s\b)?", lambda m: f"{m[1]} {UNIT_NAMES[m[2].lower()]}{' por segundo' if m[0].endswith('/s') else ''}" if m[2].lower() in UNIT_NAMES and m[2] not in ("a", "e", "o", "y", "A", "E", "O", "Y") else m[0], text)
    text = re.sub(r"(\d+(?:\.\d{3})*(?:,\d+)?|\d+(?:\.\d+)?)(\s+([^\W\d_]+))?", lambda m: f" {number(m[1], (m[3] or '').lower())} {m[3] or ''}", text)
    text = re.sub(r"\b(" + "|".join(SHORT) + r")\.", lambda m: SHORT[m[1].lower()], text, flags=re.IGNORECASE)
    text = re.sub("[" + re.escape("".join(SIGNS)) + "]", lambda m: f" {SIGNS[m[0]]} ", text)

    def sigla(m):
        w = m[0]
        readable = re.search(f"[{VOWELS}]", w.lower()) and len(w) > 2 and re.fullmatch(r"(?:[^aeiou]{0,2}[aeiou])+[^aeiou]?", w.lower())
        return w.lower() if readable else spell(w)

    text = re.sub(r"\b[A-ZÑ]{2,6}\b", sigla, text)
    text = re.sub(r"\b[bcdfghj-np-tv-xzñ]{1,5}\b", lambda m: spell(m[0]), text, flags=re.IGNORECASE)  # sin vocales no se puede leer
    return re.sub(r"\s+", " ", text).strip()


def nuclei(word):
    """Dónde empieza el núcleo de cada sílaba. «i» y «u» sin tilde se unen a la vocal de al lado."""
    out, i = [], 0
    while i < len(word):
        if word[i] not in VOWELS and not (word[i] == "y" and (i + 1 == len(word) or word[i + 1] not in VOWELS)):
            i += 1
            continue
        end = i
        while end < len(word) and (word[end] in VOWELS or (word[end] == "y" and (end + 1 == len(word) or word[end + 1] not in VOWELS)) or (word[end] == "h" and end + 1 < len(word) and word[end + 1] in VOWELS and end > i)):
            end += 1
        group = [k for k in range(i, end) if word[k] != "h"]
        strong = [k for k in group if word[k] in "aeoáéíóú"]
        # Solo débiles: manda la última, salvo en «muy».
        out += strong or [group[-2] if len(group) > 1 and word[group[-1]] == "y" else group[-1]]
        i = end
    return out


def stressed(word, heads):
    for n, k in enumerate(heads):
        if word[k] in "áéíóú":
            return n
    if len(heads) < 2:
        return 0
    return len(heads) - 2 if word[-1] in "aeiouns" and not re.search("[^aeiou][ns]$", word) else len(heads) - 1


def sounds(word, lisp=False, before=""):
    """Los sonidos de una palabra. ``before`` es el último sonido de la anterior; ``lisp``, la zeta de España."""
    if word in WEAK:
        heads, main, every = nuclei(word), -1, set()
    else:
        heads = nuclei(word)
        main = stressed(word, heads)
        every = {n for n in range(main - 2, -1, -2)}
        if re.fullmatch(r".{4,}mente", word) and main == len(heads) - 2:  # conserva el acento del adjetivo
            base = word[:-5]
            at = nuclei(base)
            every = {stressed(base, at)}
    out, i, soft = [], 0, "θ" if lisp else "s"

    def last():
        return out[-1][-1] if out else before

    while i < len(word):
        c, nxt, rest = word[i], word[i + 1 : i + 2], word[i:]
        after = nxt.translate(PLAIN)
        if i in heads:
            n = heads.index(i)
            mark = "ˈ" if n == main else "ˌ" if n in every else ""
            v = "i" if c == "y" else c.translate(PLAIN).replace("ü", "u")
            if c == "e" and mark == "ˈ" and re.match(f"n[^{VOWELS}ny]", word[i + 1 :]):
                v = "ɛ"
            out.append(mark + v)
            glide = word[i + 1 : i + 2]
            if glide in ("i", "u", "y") and glide and i + 1 not in heads and not (i + 2 < len(word) and word[i + 2] in VOWELS):
                out.append("ʊ" if glide == "u" else "ɪ")
                i += 1
        elif c in "iuüy" and i + 1 < len(word) and c != "y" and nxt in VOWELS:
            out.append("w" if c in "uü" else "j")
        elif c in "iu":
            out.append("ʊ" if c == "u" else "ɪ")
        elif rest.startswith("ch"):
            out.append("tʃ")
            i += 1
        elif rest.startswith("ll"):
            out.append("ʝ")
            i += 1
        elif rest.startswith("rr"):
            out.append("r")
            i += 1
        elif rest.startswith("sh"):
            out.append("ʃ")
            i += 1
        elif rest.startswith("qu"):
            out.append("k")
            i += 1
        elif c == "q":
            out.append("k")
        elif c == "g" and rest[1:2] == "u" and rest[2:3] in tuple("eiéí"):
            out.append("ɡ" if last() in ("", "ŋ") else "ɣ")
            i += 1
        elif c == "g" and after in ("e", "i") or c == "j":
            out.append("x")
        elif c == "g":
            out.append("ɡ" if last() in ("", "ŋ") else "ɣ")
        elif c == "c":
            out.append(soft if after in ("e", "i") else "k")
        elif c in "zç":
            out.append(soft)
        elif c in "bv":
            out.append("b" if last() in ("", "n", "m") else "β")
        elif c == "d":
            out.append("d" if last() in ("", "n", "l") or i + 1 == len(word) else "ð")
        elif c == "r":
            out.append("r" if i == 0 or word[i - 1] in "nls" else "ɾ")
        elif c == "x":
            out.append("s" if i == 0 else "ks")
        elif c == "ñ":
            out.append("ɲ")
        elif c == "y":
            out.append("ʝ")
        elif c == "h":
            pass
        elif c == "w":
            out.append("w")
        elif c == "n" and after and after in "bvpf":
            out.append("m")
        elif c == "n" and after and (after in "kgjq" or rest[1:3] in ("ca", "co", "cu", "cr", "cl", "có", "cá", "cú")):
            out.append("ŋ")
        elif c == "s" and after == "c" and rest[2:3] in tuple("eiéí") and not lisp:
            pass
        elif c.isalpha():
            if not (out and out[-1] == c):
                out.append(c)
        i += 1
    return "".join(out)


def ipa(text, lisp=False):
    """Las frases de un texto en español, en sonidos y con su puntuación."""
    out = []
    for phrase in re.split(r"(?<=[.!?…])\s+|\n+", words(text)):
        said, before = "", ""
        for token in re.findall(r"[^\W\d_]+|[.,;:!?¿¡…—()]", phrase.lower()):
            if token[0].isalpha():
                token = "".join({"à": "a", "è": "e", "ì": "i", "ò": "o", "ù": "u", "ä": "a", "ö": "o", "ç": "s", "â": "a", "ê": "e", "ô": "o"}.get(c, c) for c in token)
                sound = sounds(token, lisp, before)
                said += (" " if said and said[-1] not in "¿¡(" else "") + sound
                before = sound[-1:]
            else:
                said, before = said + {"—": ",", "(": ",", ")": ",", "…": "."}.get(token, token), ""
        said = re.sub(r"[¿¡]", " ", said).strip(" ,")
        said = re.sub(r",+(?=[.,;:!?])|\s+(?=[.,;:!?])", "", re.sub(r"\s+", " ", said))
        if re.search(r"\w", said):
            out.append(said if said[-1] in ".!?" else said + ".")
    return out
