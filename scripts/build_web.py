"""Prepara la página web: escribe web/informe.html a partir del informe de la aplicación, y la imagen para compartir.

    python scripts/build_web.py [--browser RUTA_DE_CHROME]

El informe queda como HTML fijo, sin programa, para que los buscadores lo lean. Necesita Playwright.
"""

import argparse
import functools
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from export_figures import PAGE, Quiet

ROOT = Path(__file__).resolve().parents[1]
HEAD = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Informe de KiboEngine</title>
<meta name="claude:search" content="Informe técnico de KiboEngine: cómo ejecutar modelos de IA que no caben en la memoria leyendo los pesos desde el SSD. Incluye método, gráficos, tablas, limitaciones y referencias. Se lee como un artículo, con índice.">
<meta name="description" content="Informe técnico de KiboEngine: cómo ejecutar en un PC corriente modelos de IA que no caben en la memoria. Método, medidas, limitaciones y referencias.">
<link rel="canonical" href="https://kiboki1234.github.io/kiboengine/informe.html">
<meta property="og:title" content="Informe de KiboEngine">
<meta property="og:image" content="https://kiboki1234.github.io/kiboengine/img/portada.png">
<link rel="icon" href="icono.svg" type="image/svg+xml">
<style>
@font-face{font-family:Figtree;src:url(figtree.woff2) format("woff2");font-weight:300 900;font-display:swap}
"""
OVER = """
:root{--body:Figtree,"Segoe UI",system-ui,sans-serif;--display:var(--body)}
html,body{height:auto}html{scroll-padding-top:76px}body{display:block;font-size:16px;overflow-x:clip}main{height:auto;display:block}
.page{overflow:visible;padding:32px max(5vw,16px) 64px}#paper{max-width:none}#paper svg{max-width:100%}
.top{position:sticky;top:0;z-index:5;background:#ffb03b;color:#171717;display:flex;gap:22px;padding:12px max(5vw,18px);font-weight:600}.top a{color:inherit;text-decoration:none;white-space:nowrap}.top a:first-child{margin-right:auto;font-weight:800}.top a:hover{text-decoration:underline}
@media(max-width:560px){.top a:nth-child(2){display:none}}
</style>
"""
BAR = """</head>
<body>
<header class="top"><a href="index.html">KiboEngine</a><a href="https://github.com/kiboki1234/kiboengine">GitHub</a><a href="index.html#descargar">Descargar</a></header>
<main>
"""

SCRIPT = """
<script>
{
  const paper = document.getElementById("paper"), heads = [...paper.querySelectorAll("h2")];
  document.getElementById("paper-print").onclick = () => print();
  for (const b of paper.querySelectorAll("nav button")) b.onclick = () => heads.find(h => h.textContent.trim() === b.textContent.trim())?.scrollIntoView();
}
</script>"""


def main():
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--browser", help="Chrome o Edge ya instalado")
    a = p.parse_args()
    app, web = ROOT / "kiboengine/app/web", ROOT / "web"
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=folder)) for folder in (app, web)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    report, site = (f"http://127.0.0.1:{s.server_port}/" for s in servers)
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=a.browser)
        page = browser.new_page(viewport=dict(width=1300, height=1000))
        page.route("**/figuras", lambda route: route.fulfill(body=PAGE.format(theme='data-theme="claro"'), content_type="text/html"))
        page.goto(report + "figuras")
        page.wait_for_selector("#f-energy svg")
        paper = page.evaluate("document.getElementById('paper').outerHTML")
        page = browser.new_page(viewport=dict(width=1200, height=630))
        page.goto(site + "index.html")
        page.add_style_tag(content="header,.acts,.stage .row{display:none!important}.hero{min-height:630px;display:grid;align-items:center}")
        page.wait_for_timeout(1500)
        page.screenshot(path=web / "img/portada.png")
        browser.close()
    css = (app / "estilo.css").read_text(encoding="utf-8")
    light = re.search(r":root\[data-theme=claro\]\{(.*?)\}", css, re.S)[1]  # en la web, el tema lo decide el sistema
    css += "@media(prefers-color-scheme:light){:root:not([data-theme=dark]){" + light + "}}:root[data-theme=light]{" + light + "}"
    out = web / "informe.html"
    out.write_text(HEAD + css + OVER + BAR + re.sub(r' aria-current="[^"]*"', "", paper) + SCRIPT + "\n</main>\n</body>\n</html>\n", encoding="utf-8")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
