"""Guarda el diagrama de arquitectura como cartel: PNG, PDF y SVG.

    python scripts/export_poster.py CARPETA [--browser RUTA_DE_CHROME]
"""

import argparse
import functools
import http.server
import threading
from pathlib import Path

from export_figures import PAGE, ROOT, Quiet

STYLE = "body{display:block!important;height:auto!important;overflow:visible!important;background:#fff!important}#poster{box-sizing:content-box;width:760px;padding:36px;background:#fff}#poster h1{font-size:30px;line-height:1.2;margin:0}#poster p{margin:6px 0 18px;font-size:14px}#poster .end{margin:14px 0 0;color:#5f5f5f}#poster figure{margin:0;padding:0;background:none;border:0;max-width:none}#poster svg{width:760px;min-width:0;display:block}"
BUILD = """version => {
    const p = document.getElementById("paper"), f = document.getElementById("f-arch");
    f.querySelectorAll("figcaption,details").forEach(n => n.remove());
    const box = document.createElement("div"); box.id = "poster";
    box.innerHTML = `<h1>Cómo funciona KiboEngine por dentro</h1><p>Arquitectura y recorrido de un token. Versión ${version}.</p>`;
    box.append(f); box.insertAdjacentHTML("beforeend", '<p class="end">La franja de color de cada caja dice dónde ocurre el trabajo. KiboTech, diciembre de 2026.</p>');
    p.replaceChildren(box); document.body.replaceChildren(p); p.style.cssText = "display:block;margin:0;padding:0;max-width:none";
}"""
# El SVG suelto lleva los estilos dentro: no depende de la hoja de la aplicación.
ALONE = """() => {
    const from = document.querySelector("#poster svg"), to = from.cloneNode(true), a = from.querySelectorAll("*"), b = to.querySelectorAll("*");
    a.forEach((n, i) => { const c = getComputedStyle(n); for (const k of ["fill", "stroke", "stroke-width", ...(n.tagName === "text" ? ["font-size", "font-weight", "font-family"] : [])]) b[i].setAttribute(k, c.getPropertyValue(k)); });
    to.setAttribute("xmlns", "http://www.w3.org/2000/svg"); return new XMLSerializer().serializeToString(to);
}"""


def main():
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path)
    p.add_argument("--browser", help="Chrome o Edge ya instalado")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    version = (ROOT / "kiboengine/__init__.py").read_text(encoding="utf-8").split('"')[1].rsplit(".", 1)[0]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT / "kiboengine/app/web"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=a.browser)
        page = browser.new_page(viewport=dict(width=832, height=1400), device_scale_factor=2.6)
        page.route("**/cartel", lambda route: route.fulfill(body=PAGE.format(theme='data-theme="claro"'), content_type="text/html"))
        page.goto(f"http://127.0.0.1:{server.server_port}/cartel")
        page.wait_for_selector("#f-energy svg")
        page.add_style_tag(content=STYLE)
        page.evaluate(BUILD, version)
        page.evaluate("document.fonts.ready")
        poster = page.locator("#poster")
        poster.screenshot(path=a.folder / "kiboengine.png")
        (a.folder / "kiboengine.svg").write_text(page.evaluate(ALONE), encoding="utf-8")
        size = poster.bounding_box()
        page.emulate_media(media="screen")
        page.pdf(path=a.folder / "kiboengine.pdf", width=f"{size['width']}px", height=f"{size['height'] + 2}px", print_background=True, page_ranges="1")
        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()
