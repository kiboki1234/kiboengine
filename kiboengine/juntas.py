"""Varias preguntas a la vez, para leer muchas fotos o textos cortos.

En un modelo de expertos cuesta más traer cada experto que usarlo. Con las preguntas juntas, cada uno se trae una vez para
todas al leer. Y lo que tienen igual al principio, como las instrucciones, se lee una sola vez. Cada conversación conserva su propia
memoria: ninguna ve a las demás.
"""

import time

from .sights import spans

MOST = 8  # conversaciones en una tanda
SAME = 16  # desde cuántas palabras iguales compensa leerlas aparte


def shared(prompts):
    """Cuántos tokens del principio son iguales en todas. Una imagen no se parte, y a cada una le queda algo por leer."""
    if len(prompts) < 2:
        return 0
    first, most = prompts[0], min(map(len, prompts)) - 1
    n = next((i for i in range(most) if any(p[i] != first[i] for p in prompts)), most)
    for p in prompts:
        n = min(n, next((a for a, b in spans(p) if a < n < b), n))
    return n if n >= SAME else 0


def read(model, parts):
    """Lee los tokens de cada conversación, en las tandas que quepan. Devuelve el último estado de cada una."""
    each = max(64, model.stretch() // len(parts))
    pieces = []
    for own, tokens in parts:
        cuts = [*model.cuts(tokens, range(0, max(0, len(tokens) - 2) // each * each + 1, each)), len(tokens)]
        pieces.append([(own, tokens[a:b]) for a, b in zip(cuts, cuts[1:], strict=False) if b > a])
    out = [None] * len(parts)
    for turn in range(max(map(len, pieces))):
        now = [(i, some[turn]) for i, some in enumerate(pieces) if turn < len(some)]
        for (i, _), state in zip(now, model.together([part for _, part in now]), strict=True):
            out[i] = state
    model.pool.clear()
    return out


def how_many(model, tokens):
    """Cuántas conversaciones de ``tokens`` conviene leer juntas: su memoria no pasa de un 1/32 de la RAM del equipo."""
    import psutil

    each = max(1, model.memory_bytes(tokens + 64))
    return max(1, min(MOST, psutil.virtual_memory().total // 32 // each))


def answer(model, prompts, limit, stops, picks=None, halted=lambda: False):
    """Tokens que responde el modelo a cada una de ``prompts``. ``picks``: cómo se elige la palabra en cada una; si falta, la más probable.

    Se leen juntas y se escriben una tras otra: escribir varias a la vez apenas ahorra, porque manda la atención de cada una.
    """
    same, lanes, out = shared(prompts), [], [[] for _ in prompts]
    base = None
    begin = time.perf_counter()

    def choose(who, states):
        words = [picks[i](model.scores(x[None])) for i, x in zip(who, states, strict=True)] if picks else model.words_after(states)
        for i, word in zip(who, words, strict=True):
            out[i].append(int(word))

    more = lambda i: out[i][-1] not in stops and len(out[i]) < limit and lanes[i].pos < model.context and not halted()  # noqa: E731
    try:
        model.make_room(sum(model.memory_bytes(len(p) + 64) for p in prompts) + (model.memory_bytes(same) if same else 0))
        if same:
            base = model.lane()
            read(model, [(base, prompts[0][:same])])
        for _ in prompts:
            lanes.append(model.lane(base))
        going = list(range(len(prompts)))
        choose(going, read(model, [(own, list(p[same:])) for own, p in zip(lanes, prompts, strict=True)]))
        model.times["leer juntas"] = model.times.get("leer juntas", 0) + time.perf_counter() - begin
        begin = time.perf_counter()
        if base:
            base.memory = ()
        for i in going:
            model.turn_to(lanes[i])
            while more(i):
                choose([i], model.step_alone(lanes[i], out[i][-1]))
            lanes[i].memory = ()  # ya no hace falta: su RAM vuelve a los expertos
        model.times["escribir juntas"] = model.times.get("escribir juntas", 0) + time.perf_counter() - begin
        return out
    finally:
        model.turn_to(None)
        model.let_go([own for own in (base, *lanes) if own])
