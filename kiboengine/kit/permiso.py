"""Quién decide si se ejecuta una herramienta que cambia algo."""


def permitir_todo(call):
    """Ejecuta sin preguntar. Úsala solo donde un error no importe, como una carpeta de prueba."""
    return True


def en_terminal(call, ask=input):
    """Pregunta en la terminal. Solo un «s» o «si» lo autoriza."""
    print(f"\n\n  El agente quiere usar {call.name}:")
    for key, value in (call.arguments or {}).items():
        lines = visible(str(value)).splitlines() or [""]
        print(f"    {key}: {lines[0]}" + "".join(f"\n      {x}" for x in lines[1:]))
    try:
        return ask("  ¿Lo permites? (s/n) ").strip().lower() in ("s", "si", "sí")
    except EOFError:
        return False


def visible(text):
    """Sin caracteres de control: un texto preparado no debe poder borrar o disfrazar lo que se pide autorizar."""
    return "".join(c if c in "\n\t" or c.isprintable() else f"\\x{ord(c):02x}" for c in text)
