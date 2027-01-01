__version__ = "0.34.0"
__all__ = ["Answer", "Call", "Engine", "Reply", "Run", "__version__"]


def __getattr__(name):
    if name in ("Answer", "Call", "Engine", "Reply", "Run"):  # al usarlo, para que importar el paquete no cueste nada
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
