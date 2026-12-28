__version__ = "0.26.4"
__all__ = ["Engine", "Reply", "__version__"]


def __getattr__(name):
    if name in ("Engine", "Reply"):  # al usarlo, para que importar el paquete no cueste nada
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
