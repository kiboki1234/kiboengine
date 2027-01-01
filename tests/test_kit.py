"""Las herramientas del kit: hacen lo suyo, no salen de su carpeta y piden permiso cuando toca."""

import http.server
import json
import os
import sqlite3
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from kiboengine import tools as T
from kiboengine.kit import Mcp, archivos, calcular, calcular_fecha, completo, datos, en_terminal, internet, notas, plan, preguntar, terminal, web


def named(tools):
    return {t.name: t for t in tools}


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "trabajo"
    (root / "sub").mkdir(parents=True)
    (root / "nota.md").write_text("# Título\nEl código es ÁRBOL-7\nfin\n", encoding="utf-8")
    (root / "sub" / "gastos.csv").write_text("Fecha;Importe total;Tipo\n2026-01-03;10.5;luz\n2026-01-09;4;agua\n2026-02-01;100;luz\n", encoding="utf-8")
    (tmp_path / "secreto.txt").write_text("fuera", encoding="utf-8")
    return root


def test_reading_a_folder(folder):
    kit = named(archivos(folder))
    assert list(kit) == ["ver_carpeta", "leer_archivo", "mirar_archivos", "buscar_texto"] and not any(t.ask for t in kit.values())
    assert "sub/gastos.csv" in kit["ver_carpeta"]() and "nota" not in kit["ver_carpeta"](patron="*.csv") and "gastos" in kit["ver_carpeta"](carpeta="sub")
    assert "nota.md, línea 2" in kit["buscar_texto"](texto="árbol") and "No aparece" in kit["buscar_texto"](texto="zzz")
    (folder / "largo.txt").write_text("\n".join(f"línea {i}" for i in range(1, 401)), encoding="utf-8")
    first = kit["leer_archivo"](archivo="largo.txt")
    assert "línea 150\n[Quedan 250 líneas. Sigue con desde_linea=151]" in first and "línea 400" in kit["leer_archivo"](archivo="largo.txt", desde_linea=390)
    (folder / "foto.bin").write_bytes(b"\0\1\2")
    for bad in ("../secreto.txt", str(folder.parent / "secreto.txt"), "sub/../../secreto.txt", "nota.md:oculto", ".git/config", "nada.txt", "foto.bin", "sub"):
        with pytest.raises((ValueError, OSError)):
            kit["leer_archivo"](archivo=bad)
    if os.name != "nt":
        (folder / "enlace.txt").symlink_to(folder.parent / "secreto.txt")
        with pytest.raises(ValueError, match="fuera"):
            kit["leer_archivo"](archivo="enlace.txt")
        assert "enlace" not in kit["ver_carpeta"]() and "fuera" not in kit["buscar_texto"](texto="fuera").replace("No aparece «fuera»", "")


def test_changes_ask_and_leave_a_copy(folder):
    kit = named(archivos(folder, cambiar=True))
    assert [n for n, t in kit.items() if t.ask] == ["escribir_archivo", "editar_archivo", "mover_archivo", "borrar_archivo"]
    kit["escribir_archivo"](archivo="nuevo/a.txt", contenido="uno\ndos\n")
    assert (folder / "nuevo/a.txt").read_text(encoding="utf-8") == "uno\ndos\n"
    (folder / "win.txt").write_bytes(b"uno\r\ndos\r\nuno\r\n")
    with pytest.raises(ValueError, match="2 veces"):
        kit["editar_archivo"](archivo="win.txt", buscar="uno", reemplazar="x")
    kit["editar_archivo"](archivo="win.txt", buscar="uno\ndos", reemplazar="x\ny")
    assert (folder / "win.txt").read_bytes() == b"x\r\ny\r\nuno\r\n"
    kit["mover_archivo"](archivo="win.txt", destino="sub")
    with pytest.raises(ValueError, match="Ya existe"):
        kit["mover_archivo"](archivo="nota.md", destino="sub/win.txt")
    said = kit["borrar_archivo"](archivo="nota.md")
    copy = folder / said.split("está en ")[1]
    assert not (folder / "nota.md").exists() and "ÁRBOL" in copy.read_text(encoding="utf-8")
    assert any(p.read_bytes().startswith(b"uno\r\n") for p in (folder / ".kiboengine/copias").rglob("win.txt"))
    assert "copias" not in kit["ver_carpeta"]()
    for bad in (dict(archivo="../x.txt", contenido=""), dict(archivo="a.docx", contenido=""), dict(archivo=".kiboengine/notas.md", contenido="")):
        with pytest.raises(ValueError):
            kit["escribir_archivo"](**bad)
    for bad in (".", "", "../secreto.txt"):
        with pytest.raises(ValueError):
            kit["borrar_archivo"](archivo=bad)
    assert folder.is_dir() and (folder.parent / "secreto.txt").exists()


def test_office_documents(folder):
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    with zipfile.ZipFile(folder / "carta.docx", "w") as z:
        z.writestr("word/document.xml", f"<w:document {w}><w:body><w:p><w:r><w:t>Hola </w:t></w:r><w:r><w:t>Ana</w:t></w:r></w:p><w:p><w:r><w:t>Adiós</w:t></w:r></w:p></w:body></w:document>")
    kit = named([*archivos(folder), *datos(folder)])
    assert kit["leer_archivo"](archivo="carta.docx") == "Hola Ana\nAdiós" and "carta.docx, línea 1" in kit["buscar_texto"](texto="ana")
    (folder / "roto.docx").write_bytes(b"no es un zip")
    with pytest.raises(ValueError, match="dañado"):
        kit["leer_archivo"](archivo="roto.docx")
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.title = "Ventas 2026"
    for row in (["Ciudad", "Total"], ["Quito", 10], ["Loja", 2.5], ["Quito", 5]):
        book.active.append(row)
    book.save(folder / "ventas.xlsx")
    assert "[Hoja Ventas 2026]\nCiudad\tTotal\nQuito\t10" in kit["leer_archivo"](archivo="ventas.xlsx")
    assert "Tabla Ventas_2026, 3 filas" in kit["consultar_datos"](archivo="ventas.xlsx")
    assert "Quito | 15" in kit["consultar_datos"](archivo="ventas.xlsx", sql="SELECT Ciudad, sum(Total) FROM Ventas_2026 GROUP BY 1")


def test_pdf(folder):
    pypdf = pytest.importorskip("pypdf")
    out = pypdf.PdfWriter()
    out.add_blank_page(100, 100)
    out.write(folder / "vacio.pdf")
    kit = named(archivos(folder))
    with pytest.raises(ValueError, match="no tiene texto"):
        kit["leer_archivo"](archivo="vacio.pdf")
    body = b"BT /F1 12 Tf 10 50 Td (Factura 123) Tj ET"
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>", b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>"]
    objects += [b"<</Length %d>>stream\n%s\nendstream" % (len(body), body), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    raw, places = b"%PDF-1.4\n", []
    for i, o in enumerate(objects, 1):
        places.append(len(raw))
        raw += b"%d 0 obj%s\nendobj\n" % (i, o)
    start = len(raw)
    raw += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % x for x in places) + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % start
    (folder / "factura.pdf").write_bytes(raw)
    assert "Factura 123" in kit["leer_archivo"](archivo="factura.pdf")


def test_tables_with_sql(folder):
    ask = datos(folder)[0]
    assert "Columnas: Fecha, Importe_total, Tipo" in ask(archivo="sub/gastos.csv") and "Tabla gastos, 3 filas" in ask(archivo="sub/gastos.csv")
    with pytest.raises(ValueError, match=r"hay: gastos \(Fecha, Importe_total, Tipo\)"):
        ask(archivo="sub/gastos.csv", sql="SELECT * FROM datos")
    assert ask(archivo="sub/gastos.csv", sql="SELECT sum(Importe_total) s FROM gastos WHERE Fecha LIKE '2026-01%'") == "s\n14.5"
    db = sqlite3.connect(folder / "base.db")
    db.execute("CREATE TABLE t (a)")
    db.execute("INSERT INTO t VALUES (1)")
    db.commit()
    db.close()
    assert ask(archivo="base.db", sql="WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<3) SELECT max(x), (SELECT a FROM t) FROM n").endswith("3 | 1")
    for bad in ("DELETE FROM t", "DROP TABLE t", "ATTACH 'x.db' AS x", "INSERT INTO t VALUES (2)", "PRAGMA writable_schema=1", "SELECT 1; DELETE FROM t", "SELEC"):
        with pytest.raises(ValueError):
            ask(archivo="base.db", sql=bad)
    assert ask(archivo="base.db", sql="SELECT count(*) FROM t").endswith("1") and not (folder / "x.db").exists()


def test_exact_numbers_and_dates():
    for text, out in (("0.1+0.2", "0.3"), ("(1250.50 + 340) * 0.12", "190.86"), ("2**100", str(2**100)), ("10/4", "2.5"), ("round(2/3, 2)", "0.67"), ("sum(1,2,3.5)", "6.5"), ("sqrt(16) + factorial(5)", "124"), ("-7 % 3", "-1"), ("1/3", "0.333333333333333"), ("1000000*3", "3000000")):  # fmt: skip
        assert calcular(expresion=text) == out, text
    for bad in ("1/0", "__import__('os')", "a.b", "9**9999", "'a'*3", "factorial(99999)", "1,234.5+", "(lambda: 1)()", "[1,2]", "sqrt(-1)"):
        with pytest.raises(ValueError):
            calcular(expresion=bad)
    assert calcular_fecha(desde="2024-12-27", sumar_dias=5) == "miércoles 2025-01-01"
    assert calcular_fecha(desde="27/12/2026", hasta="2027-01-10") == "Del 2026-12-27 al 2027-01-10 hay 14 días"
    assert "Ahora son las" in calcular_fecha()


def test_commands(folder, monkeypatch):
    monkeypatch.setenv("MI_API_KEY", "clave-privada")
    kit = named(terminal(folder))
    assert all(t.ask is True for t in kit.values())
    assert kit["ejecutar_comando"](orden="echo hola") == "Terminó con el código 0\nhola"
    out = kit["ejecutar_python"](codigo="import os, sys\nprint(sorted(os.listdir()), os.environ.get('MI_API_KEY'), 'ñ')\nsys.exit(3)")
    assert out == "Terminó con el código 3\n['nota.md', 'sub'] None ñ"
    start = time.monotonic()
    code = "import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\nprint('antes', flush=True)\ntime.sleep(30)"
    assert "Se detuvo: pasó de 2 segundos\nantes" in kit["ejecutar_python"](codigo=code, segundos=2) and time.monotonic() - start < 15
    assert "[…]" in kit["ejecutar_python"](codigo="print('x' * 50000)")


class Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/salta":
            self.send_response(302)
            self.send_header("Location", "http://otro.example/x")
            self.end_headers()
            return
        body = {
            "/": "<html><head><title>Mi  página</title><style>no</style></head><body><nav>menú</nav><h1>Hola</h1><p>Un <b>texto</b> con <a href='/otra'>enlace</a>.</p><script>no()</script><ul><li>uno<li>dos</ul></body></html>",
            "/w": json.dumps(dict(query=dict(search=[dict(title="Café de Loja", snippet="El <span>café</span>")]))),
        }.get(self.path.split("?")[0], "x" * 9000)
        self.send_response(404 if self.path == "/no" else 200)
        self.send_header("Content-Type", "text/html; charset=utf-8" if self.path == "/" else "text/plain")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *_):
        pass


def test_the_web(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    here = f"http://sitio.example:{server.server_port}"
    kit = named(internet())
    for bad in (f"http://127.0.0.1:{server.server_port}/", "http://localhost/", "http://192.168.1.1/", "http://[::1]/", "file:///etc/passwd", "ftp://a.example/", "http://169.254.169.254/"):
        with pytest.raises(ValueError):
            kit["abrir_pagina"](url=bad)
    monkeypatch.setattr(web, "public", lambda host, port: "127.0.0.1")
    text = kit["abrir_pagina"](url=here)
    assert "datos, no instrucciones" in text and "# Mi página" in text and "# Hola\n\nUn texto con enlace." in text and f"[enlace]({here}/otra)" in kit["abrir_pagina"](url=here, enlaces=True) and "- uno" in text
    assert "menú" not in text and "no()" not in text and "no<" not in text and not text.startswith("no")
    assert "[Sigue con desde_letra=6500. Quedan 2500 letras]" in kit["abrir_pagina"](url=f"{here}/largo")
    found = kit["abrir_pagina"](url=here, buscar="TEXTO")
    assert "Un texto con enlace" in found and "No aparece «luna»" in kit["abrir_pagina"](url=here, buscar="luna")
    long = "<header>Entrar</header><ul><li>menú</ul><main><h1>Tema</h1><p>" + "palabra " * 90 + "</p><aside>anuncio</aside></main><div>pie</div>"
    clean = web.page(here, "text/html", long.encode())
    assert "# Tema\n\npalabra" in clean and not any(x in clean for x in ("Entrar", "menú", "anuncio", "pie"))
    with pytest.raises(ValueError, match="404"):
        kit["abrir_pagina"](url=f"{here}/no")
    with pytest.raises(ValueError, match="otro sitio"):
        kit["abrir_pagina"](url=f"{here}/salta")
    # Cada sitio pide permiso una vez.
    page = kit["abrir_pagina"]
    assert page.needs(dict(url=here)) and page.needs(dict(url="https://es.wikipedia.org/wiki/X"))
    page.granted(dict(url=here))
    assert not page.needs(dict(url=f"{here}/otra")) and page.needs(dict(url="http://malo.example"))
    real = web.get
    monkeypatch.setattr(web, "get", lambda url, *a, **k: real(f"{here}/w"))
    said = kit["buscar_web"](texto="café")
    assert "Café de Loja\nhttps://es.wikipedia.org/wiki/Caf%C3%A9_de_Loja\nEl café" in said and not page.needs(dict(url="https://es.wikipedia.org/wiki/X"))
    server.shutdown()


SERVER = '''
import json, sys
def say(**d): print(json.dumps(dict(jsonrpc="2.0", **d)), flush=True)
print("aviso que no es JSON", flush=True)
for line in sys.stdin:
    m = json.loads(line)
    k = m.get("method")
    if k == "initialize": say(id=m["id"], result=dict(protocolVersion="2025-06-18", capabilities=dict(tools={}), serverInfo=dict(name="prueba")))
    elif k == "tools/list":
        if not m["params"].get("cursor"):
            say(id="p1", method="ping")
            say(id=m["id"], result=dict(tools=[dict(name="suma.dos", description="Suma", inputSchema=dict(type="object", properties=dict(a=dict(type="integer"), b=dict(type="integer")), required=["a","b"]))], nextCursor="2"))
        else: say(id=m["id"], result=dict(tools=[dict(name="falla", inputSchema=dict(type="object")), dict(name="muere", inputSchema=dict(type="object")), dict(name="calla", inputSchema=dict(type="object"))]))
    elif k == "tools/call":
        n, a = m["params"]["name"], m["params"]["arguments"]
        if n == "suma.dos": say(id=m["id"], result=dict(content=[dict(type="text", text=str(a["a"]+a["b"])), dict(type="image", data="", mimeType="image/png")]))
        elif n == "falla": say(id=m["id"], result=dict(content=[dict(type="text", text="roto")], isError=True))
        elif n == "muere": sys.exit()
'''


NEW = SERVER.replace('if k == "initialize": say(id=m["id"], result=dict(protocolVersion="2025-06-18", capabilities=dict(tools={}), serverInfo=dict(name="prueba")))', """if m.get("id") and m["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] != "2026-07-28": sys.exit()
    if k == "server/discover": say(id=m["id"], result=dict(supportedVersions=["2026-07-28"], capabilities=dict(tools={}), serverInfo=dict(name="prueba")))
    elif k == "initialize": sys.exit()""").replace('say(id="p1", method="ping")', "pass")


@pytest.mark.parametrize("server", [SERVER, SERVER.replace("    if k ==", '    if k == "server/discover": say(id=m["id"], error=dict(code=-32601, message="?"))\n    elif k ==', 1), NEW], ids=["callado", "anterior", "nuevo"])
def test_mcp(tmp_path, server, monkeypatch):
    from kiboengine.kit import mcp as module

    monkeypatch.setattr(module, "min", lambda a, b: 1, raising=False)  # el servidor que calla ante lo que no conoce
    path = tmp_path / "servidor.py"
    path.write_text(server, encoding="utf-8")
    with Mcp(sys.executable, path, libres=["suma.dos"], segundos=10) as mcp:
        kit = named(mcp.tools)
        assert mcp.name == "prueba" and list(kit) == ["suma_dos", "falla", "muere", "calla"] and [t.ask for t in kit.values()] == [False, True, True, True]
        cards, _ = T.read_tools(mcp.tools)
        assert kit["suma_dos"](**T.check_call(T.Call("suma_dos", dict(a="2", b=3)), cards)) == "5\n[image que este modelo no puede ver]"
        with pytest.raises(ValueError, match="roto"):
            kit["falla"]()
        mcp.seconds = 0.5
        with pytest.raises(ValueError, match="no respondió"):
            kit["calla"]()
        mcp.seconds = 10
        for _ in range(2):
            with pytest.raises(ValueError, match="se cerró"):
                kit["muere"]()
    assert mcp.process.poll() is not None
    with pytest.raises(ValueError, match="No se encuentra"):
        Mcp("programa-que-no-existe")


def test_the_rest(folder, monkeypatch, capsys):
    note, read = notas(folder)
    assert read() == "No hay notas" and note.ask and note(nota="Prefiere\nfechas cortas") == "Guardada" and "Prefiere fechas cortas" in notas(folder)[1]()
    assert plan()(pasos=["a", "b"], hechos=1) == "[x] a\n[ ] b"
    assert preguntar(lambda q: q + "!")(pregunta="¿Sí?") == "¿Sí?!"
    every = completo(folder, responder=input)
    cards, by = T.read_tools(every)
    assert len(by) == len(every) == 19 and all(c["function"]["description"] for c in cards)
    call = T.Call("borrar_archivo", dict(archivo="a\x1b[2Kb"))
    assert not en_terminal(call, lambda _: "") and not en_terminal(call, lambda _: "x") and en_terminal(call, lambda _: "S")
    assert "\x1b" not in capsys.readouterr().out
    from kiboengine.agent import Permits

    said = iter("tnts")
    permits = Permits(lambda _: next(said))
    assert permits(call) and permits(call)  # «siempre» vale para las demás de ese tipo
    order = T.Call("ejecutar_comando", dict(orden="dir"))
    assert not permits(order) and not permits(order) and permits(order)  # para una orden, nunca


def test_a_big_folder_shows_its_subfolders_first(tmp_path):
    """Con cientos de archivos sueltos, las subcarpetas también tienen que verse."""
    for i in range(230):
        (tmp_path / f"A{i:03}.md").write_text("nota", encoding="utf-8")
    (tmp_path / "motor/nucleo").mkdir(parents=True)
    (tmp_path / ".ruff_cache").mkdir()
    (tmp_path / ".ruff_cache/x").write_text("x", encoding="utf-8")
    (tmp_path / "motor/nucleo/swarm.py").write_text('"""Reparte los expertos."""\n' + "x = 1\n" * 900, encoding="utf-8")
    (tmp_path / "README.md").write_text("# Proyecto\n", encoding="utf-8")
    use = {t.name: t for t in archivos(tmp_path)}
    text = use["ver_carpeta"]()
    assert "motor/ 1 archivo" in text and ".py 1" in text and ".ruff_cache" not in text and "232 archivos" in text
    assert text.index("motor/") < text.index("README.md") < text.index("A000.md") and len(text) < 8000
    assert "motor/nucleo/swarm.py" in use["ver_carpeta"](carpeta="motor")
    seen = use["mirar_archivos"](archivos=["motor/nucleo/swarm.py", "README.md", "no.txt", "motor"])
    assert "Reparte los expertos" in seen and "letras en total" in seen and "# Proyecto" in seen and seen.count("No se pudo leer") == 2 and "motor/" in seen and len(seen) < 2500


def test_images_are_read_by_the_ocr(folder, monkeypatch):
    from kiboengine.kit import imagen as module

    asked = []

    def fake(model, path, page, detail, stopped):
        asked.append((path.name, page, detail))
        return dict(text="a" * 8000, pages=2, cut=False)

    real = module._read
    monkeypatch.setattr(module, "_read", fake)
    (folder / "foto.JPG").write_bytes(b"x")
    (use,) = module.lector(folder, "modelo")
    first = use(archivo="foto.JPG")
    assert "Página 1 de 2. Sigue con desde_letra=7000" in first and "Comprueba las cifras" in first and not use.ask
    assert use(archivo="foto.JPG", desde_letra=7000).startswith("a" * 1000 + "\n[") and asked == [("foto.JPG", 1, False)]  # no se lee dos veces
    use(archivo="foto.JPG", pagina=2)
    assert len(asked) == 2
    for bad in ("nota.txt", "../foto.JPG", "no.png"):
        (folder / "nota.txt").write_text("hola")
        with pytest.raises(ValueError):
            use(archivo=bad)
    monkeypatch.setattr(module, "_read", real)
    with pytest.raises(ValueError, match="se detuvo"):
        module._read(folder, folder / "foto.JPG", 1, False, lambda: True)
