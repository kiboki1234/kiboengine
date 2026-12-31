"""Varias preguntas a la vez, para leer muchas fotos o textos cortos.

En un modelo de expertos cuesta más traer cada experto que usarlo. Con las preguntas juntas, cada uno se trae una vez para
todas. Y lo que tienen igual al principio, como las instrucciones, se lee una sola vez. Cada conversación conserva su propia
memoria: ninguna ve a las demás.
"""

from .sights import spans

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


def answer(model, prompts, limit, stops, picks=None, halted=lambda: False):
    """Tokens que responde el modelo a cada una de ``prompts``. ``picks``: cómo se elige la palabra en cada una; si falta, la más probable."""
    same, lanes, out = shared(prompts), [], [[] for _ in prompts]
    base = None
    try:
        if same:
            base = model.lane()
            read(model, [(base, prompts[0][:same])])
        for _ in prompts:
            lanes.append(model.lane(base))
        states = read(model, [(own, list(p[same:])) for own, p in zip(lanes, prompts, strict=True)])
        going = list(range(len(prompts)))
        while going:
            words = [picks[i](model.scores(x[None])) for i, x in zip(going, states, strict=True)] if picks else model.words_after(states)
            for i, word in zip(going, words, strict=True):
                out[i].append(int(word))
            going = [i for i in going if out[i][-1] not in stops and len(out[i]) < limit and lanes[i].pos < model.context]
            if not going or halted():
                break
            states = model.together([(lanes[i], out[i][-1:]) for i in going])
        return out
    finally:
        model.let_go([own for own in (base, *lanes) if own])
