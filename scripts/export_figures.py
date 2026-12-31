"""Guarda como imágenes las figuras del informe que muestra el README.

    python scripts/export_figures.py [--browser RUTA_DE_CHROME]

Usa la misma página y los mismos datos que el apartado Investigación, en tema claro y oscuro. Necesita Playwright.
"""

import argparse
import functools
import http.server
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANTED = ("f-arch", "f-long", "f-cost", "f-now", "f-story", "f-disks", "f-writing", "f-reading", "f-compact", "f-rivals", "f-energy", "f-agents", "f-gguf", "f-voice", "f-sight", "f-qwen")
PAGE = """<!doctype html><html lang="es" {theme}><meta charset="utf-8"><link rel="stylesheet" href="/estilo.css">
<body><aside></aside><main><section class="page" id="paper"></section></main><script src="/investigacion.js"></script><script>Paper.open()</script></body></html>"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def main():
    from PIL import Image
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--browser", help="Chrome o Edge ya instalado")
    a = p.parse_args()
    out = ROOT / "imagenes/informe"
    out.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT / "kiboengine/app/web"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/figuras"
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=a.browser)
        for name, theme in (("claro", 'data-theme="claro"'), ("oscuro", "")):
            page = browser.new_page(viewport=dict(width=1300, height=1400), device_scale_factor=2)
            page.route("**/figuras", lambda route, _, body=PAGE.format(theme=theme): route.fulfill(body=body, content_type="text/html"))
            page.goto(address)
            page.wait_for_selector("#f-energy svg")
            page.evaluate("document.fonts.ready")
            page.add_style_tag(content="#paper figcaption,#paper figure details{display:none}")
            for figure in WANTED:
                page.locator(f"#{figure}").screenshot(path=out / f"{figure[2:]}-{name}.png")
        browser.close()
    for path in out.glob("*.png"):  # 128 colores bastan y pesa la tercera parte
        Image.open(path).convert("RGB").quantize(128, dither=0).save(path)
    server.shutdown()


if __name__ == "__main__":
    main()
