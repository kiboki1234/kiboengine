from .desktop import complain, main

try:
    main()
except Exception as exc:
    complain(f"KiboEngine se cerró por un error: {type(exc).__name__}: {exc}")
    raise
