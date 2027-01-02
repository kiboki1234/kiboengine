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
.page{overflow:visible;padding:32px max(5vw,16px) 64px}#paper{max-width:none}#paper h1{display:block!important}#paper svg{max-width:100%}
body>header{position:sticky;top:0;z-index:5;background:#ffb03b;color:#171717}body>header .in{display:flex;align-items:center;gap:22px;padding:12px max(5vw,18px)}
body>header a{color:inherit;text-decoration:none;font-weight:600;font-size:16px;white-space:nowrap}body>header .logo{display:flex;align-items:center;gap:10px;font-weight:800;font-size:19px;margin-right:auto}body>header .logo span{width:32px;height:32px;border-radius:8px;background:#171717;display:grid;place-items:center}body>header a:not(.logo):hover{text-decoration:underline}
MENU</style>
"""
BAR = """</head>
<body>
NAV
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


def menu(front):
    """El estilo y el menú de la portada, con los enlaces puestos para la página del informe."""
    style = front[front.index("body>header nav{") : front.index("</style>", front.index("body>header nav{"))].split("\n.hero{")[0]
    style = style.replace("var(--coal)", "#171717").replace("var(--mango)", "#ffb03b")
    bar = front[front.index("<header>") : front.index("</header>") + 9]
    bar = bar.replace('href="#top"', 'href="index.html"').replace('href="#', 'href="index.html#').replace('<a href="informe.html">', '<a href="informe.html" aria-current="page">')
    return style, bar.replace("'shown');this.previousElementSibling.setAttribute('aria-expanded',false)\">", "'shown');this.previousElementSibling.setAttribute('aria-expanded',false)\"><a href=\"index.html\">Inicio</a>")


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
    style, bar = menu((web / "index.html").read_text(encoding="utf-8"))
    out.write_text(HEAD + css + OVER.replace("MENU", style) + BAR.replace("NAV", bar) + re.sub(r' aria-current="[^"]*"', "", paper) + SCRIPT + "\n</main>\n</body>\n</html>\n", encoding="utf-8")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
