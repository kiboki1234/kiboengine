"""Cálculo exacto, fechas, plan de trabajo, notas y preguntas al usuario."""

import ast
import math
import operator
from datetime import date, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

from ..tools import tool

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
MATH = {n: getattr(math, n) for n in ("sin", "cos", "tan", "asin", "acos", "atan", "log", "log10", "log2", "exp", "radians", "degrees")}
PLAIN = dict(abs=abs, min=min, max=max, sum=lambda *x: sum(x[0] if len(x) == 1 and isinstance(x[0], list) else x), round=lambda x, n=0: round(x, int(n)))


def _value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(repr(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_value(node.left), _value(node.right))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, power = _value(node.left), _value(node.right)
        if abs(power) > 1000:
            raise ValueError("El exponente es demasiado grande")
        return base**power
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return -_value(node.operand) if isinstance(node.op, ast.USub) else _value(node.operand)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(x) for x in node.elts]
    if isinstance(node, ast.Name) and node.id in ("pi", "e"):
        return Decimal(repr(getattr(math, node.id)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args, name = [_value(x) for x in node.args], node.func.id
        if name == "sqrt":
            return args[0].sqrt()
        if name == "factorial":
            if not 0 <= args[0] <= 1000:
                raise ValueError("factorial admite de 0 a 1000")
            return Decimal(math.factorial(int(args[0])))
        if name in PLAIN:
            return PLAIN[name](*args)
        if name in MATH:
            return Decimal(repr(MATH[name](*map(float, args))))
    raise ValueError("Solo números, + - * / // % **, paréntesis y sqrt, abs, round, min, max, sum, factorial, log, exp, sin, cos, tan, pi, e")


def _calcular(expresion: str) -> str:
    """Calcula una operación y da el resultado exacto. Úsala siempre que haya que operar con números.

    expresion: por ejemplo (1250.50 + 340) * 0.12
    """
    if len(expresion) > 5000:
        raise ValueError("La operación es demasiado larga")
    try:
        tree = ast.parse(expresion.replace("^", "**").replace("×", "*").replace("÷", "/").strip(), mode="eval")
    except SyntaxError:
        raise ValueError("No se entiende la operación. Usa punto para los decimales y no separes los miles") from None
    with localcontext() as c:
        c.prec = 50
        try:
            out = _value(tree.body)
        except (ArithmeticError, TypeError, RecursionError) as exc:
            raise ValueError(f"No se puede calcular: {type(exc).__name__}") from None
        if isinstance(out, list):
            raise ValueError("El resultado debe ser un número")
        c.prec = 15 if out != out.to_integral_value() else 50
        out = +out
        return format(out.normalize(), "f") if out == 0 or -20 < out.adjusted() < 50 else f"{out:.12E}"


_calcular.__name__ = "calcular"
calcular = tool(_calcular, ask=False)

DAYS = "lunes martes miércoles jueves viernes sábado domingo".split()


def _day(text):
    text = text.strip().lower()
    if text in ("", "hoy"):
        return date.today()
    for form in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, form).date()
        except ValueError:
            pass
    raise ValueError(f"No se entiende la fecha «{text}». Escríbela como 2026-12-31")


def _calcular_fecha(desde: str = "hoy", sumar_dias: int = 0, hasta: str = "") -> str:
    """Dice la fecha y hora actuales, suma días a una fecha o cuenta los que faltan hasta otra.

    desde: fecha de partida como 2026-12-31, u hoy
    sumar_dias: días que se suman, o se restan si es negativo
    hasta: si se indica, cuenta los días que hay hasta esa fecha
    """
    start = _day(desde)
    if hasta:
        end = _day(hasta)
        return f"Del {start} al {end} hay {(end - start).days} días"
    try:
        day = start + timedelta(days=sumar_dias)
    except OverflowError:
        raise ValueError("Son demasiados días") from None
    now = f". Ahora son las {datetime.now():%H:%M}" if day == date.today() else ""
    return f"{DAYS[day.weekday()]} {day}{now}"


_calcular_fecha.__name__ = "calcular_fecha"
calcular_fecha = tool(_calcular_fecha, ask=False)


def plan():
    """Una lista de pasos que el modelo mantiene al día en tareas largas."""

    def actualizar_plan(pasos: list[str], hechos: int = 0) -> str:
        """Escribe o actualiza el plan de una tarea de varios pasos. Úsala al empezar y cada vez que termines uno.

        pasos: todos los pasos, en orden
        hechos: cuántos están terminados
        """
        return "\n".join(f"[{'x' if i < hechos else ' '}] {p}" for i, p in enumerate(pasos))

    return tool(actualizar_plan, ask=False)


def notas(carpeta):
    """Memoria entre conversaciones, en ``.kiboengine/notas.md`` dentro de la carpeta."""
    path = Path(carpeta).resolve() / ".kiboengine" / "notas.md"

    def guardar_nota(nota: str) -> str:
        """Guarda un dato que hará falta en otra conversación, como una preferencia del usuario o una decisión.

        nota: una frase completa que se entienda sola
        """
        path.parent.mkdir(exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(f"- {date.today()}: {' '.join(nota.split())}\n")
        return "Guardada"

    def leer_notas() -> str:
        """Da las notas guardadas en conversaciones anteriores."""
        return path.read_text(encoding="utf-8") if path.is_file() else "No hay notas"

    # Pide permiso: una nota influye en las conversaciones siguientes, y la idea pudo venir de una web.
    return [tool(guardar_nota, ask=True), tool(leer_notas, ask=False)]


def preguntar(responder):
    """Deja que el modelo haga una pregunta al usuario. ``responder`` recibe la pregunta y devuelve la respuesta."""

    def preguntar_al_usuario(pregunta: str) -> str:
        """Hace una pregunta al usuario y espera su respuesta. Úsala solo si falta un dato que no puedes averiguar.

        pregunta: una sola pregunta, concreta
        """
        return responder(pregunta) or "Sin respuesta"

    return tool(preguntar_al_usuario, ask=False)
