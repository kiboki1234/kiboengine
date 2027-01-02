"use strict";
/* Informe de investigación. Las figuras se dibujan con investigacion.json, que sale de las medidas originales. */
const Paper = (() => {
  const NS = "http://www.w3.org/2000/svg", W = 760;
  const draw = (tag, props = {}, ...kids) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(props)) node.setAttribute(k, v);
    node.append(...kids);
    return node;
  };
  const text = (x, y, words, kind = "", anchor = "start") => draw("text", {x, y, class: kind, "text-anchor": anchor}, words);
  const picture = (height, name) => draw("svg", {viewBox: `0 0 ${W} ${height}`, role: "img", "aria-label": name});
  const num = (v, digits = 1, least = 0) => v.toLocaleString("es", {minimumFractionDigits: least, maximumFractionDigits: digits, useGrouping: "always"});
  const html = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };

  let tip;
  function hover(node, words) {
    node.classList.add("hot");
    node.addEventListener("pointermove", e => {
      tip.textContent = words; tip.hidden = false;
      tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10)}px`;
      tip.style.top = `${Math.max(e.clientY - tip.offsetHeight - 10, 8)}px`;
    });
    node.addEventListener("pointerleave", () => { tip.hidden = true; });
  }

  let count = 0;
  function figure(id, svg, caption, data, legend) {
    const box = document.getElementById(id), kids = [];
    if (legend) kids.push(html("div", {className: "keys"}, ...legend.map(([kind, name]) => html("span", {}, html("i", {className: kind}), name))));
    kids.push(html("div", {className: "scroll"}, svg));
    kids.push(html("figcaption", {}, html("b", {}, `Figura ${++count}. `), caption));
    if (data) kids.push(html("details", {}, html("summary", {}, "Ver los datos"), html("div", {className: "wide"}, table(html("table"), ...data))));
    box.append(...kids);
  }
  function table(node, head, rows) {
    node.append(html("thead", {}, html("tr", {}, ...head.map(h => html("th", {}, h)))),
      html("tbody", {}, ...rows.map(r => html("tr", {}, ...r.map(c => html("td", {}, String(c)))))));
    return node;
  }

  /* Barras horizontales. rows: {label, note?, parts: [{value, kind, name}], end}. */
  function bars(name, rows, {unit, max, left = 250, stacked = false, digits = 2, ticks}) {
    const thick = 18, inner = stacked ? 1 : Math.max(...rows.map(r => r.parts.length)), step = inner * (thick + 2) + (rows.some(r => r.note) ? 24 : 16);
    const top = 6, bottom = top + rows.length * step, right = 78, scale = v => v / max * (W - left - right);
    const svg = picture(bottom + 40, name);
    for (const t of ticks) {
      svg.append(draw("line", {x1: left + scale(t), x2: left + scale(t), y1: top, y2: bottom, class: t ? "grid" : "axis"}), text(left + scale(t), bottom + 17, num(t, 1), "small", "middle"));
    }
    svg.append(text(left + scale(max) / 2, bottom + 35, unit, "small", "middle"));
    rows.forEach((r, i) => {
      const y = top + i * step + 8, tall = inner * (thick + 2) - 2;
      svg.append(text(left - 12, y + tall / 2 + (r.note ? -3 : 5), r.label, "", "end"));
      if (r.note) svg.append(text(left - 12, y + tall / 2 + 13, r.note, "small", "end"));
      let from = left;
      r.parts.forEach((p, j) => {
        const wide = Math.max(scale(p.value), 1.5), at = stacked ? y : y + j * (thick + 2);
        const bar = draw("rect", {x: stacked ? from : left, y: at, width: stacked ? Math.max(wide - 2, 1) : wide, height: thick, rx: 2, class: p.kind});
        hover(bar, `${r.label}${p.name ? `, ${p.name.toLowerCase()}` : ""}: ${num(p.value, digits)} ${p.unit || unit}`);
        svg.append(bar);
        if (!stacked) svg.append(text(left + wide + 7, at + 14, p.show || num(p.value, digits)));
        from += wide;
      });
      if (stacked) svg.append(text(from + 7, y + 14, r.end));
    });
    return svg;
  }

  /* Diagramas */
  function arrow(svg, points, kind = "wire") {
    const [a, b] = points.slice(-2), turn = Math.atan2(b[1] - a[1], b[0] - a[0]), wing = d => [b[0] - 9 * Math.cos(turn + d), b[1] - 9 * Math.sin(turn + d)].join(",");
    svg.append(draw("polyline", {points: points.map(p => p.join(",")).join(" "), class: kind}), draw("polygon", {points: `${b.join(",")} ${wing(.42)} ${wing(-.42)}`, class: `${kind}-tip`}));
  }
  function box(svg, x, y, w, h, title, lines = [], kind = "box") {
    svg.append(draw("rect", {x, y, width: w, height: h, rx: 4, class: kind}));
    const start = y + h / 2 - lines.length * 8.5 + 5;
    svg.append(text(x + w / 2, start, title, "strong", "middle"));
    lines.forEach((l, i) => svg.append(text(x + w / 2, start + 18 + i * 17, l, "small", "middle")));
  }

  /* where: en qué parte del equipo ocurre. s1 GPU, s3 CPU, s2 SSD. */
  function part(svg, x, y, w, h, title, lines, ...where) {
    box(svg, x, y, w, h, title, lines);
    where.forEach((kind, i) => svg.append(draw("rect", {x, y: y + i * h / where.length, width: 5, height: h / where.length, class: kind})));
  }
  function architecture() {
    const LOWER = 206, all = picture(1050 + LOWER, "Arquitectura interna y flujo de KiboEngine");
    let s = all;
    const band = (y, h, name) => s.append(draw("rect", {x: 0, y, width: W, height: h, rx: 6, class: "core"}), text(16, y + 21, name, "strong"));
    const down = (x, from, to) => arrow(s, [[x, from], [x, to]]);

    band(0, 88, "1. Entra la pregunta, el texto o el audio");
    box(s, 16, 30, 228, 46, "Ventana de KiboEngine", ["Conversaciones, audio y modelos"]); arrow(s, [[244, 53], [266, 53]]);
    box(s, 266, 30, 228, 46, "Servidor local", ["También API al estilo de OpenAI"]); arrow(s, [[494, 53], [516, 53]]);
    box(s, 516, 30, 228, 46, "Proceso del modelo", ["Convierte el texto en tokens"]);
    down(380, 88, 112);

    band(112, 154, "2. Al cargar el modelo, una sola vez");
    [["Ficha del modelo", ["Capas, expertos y", "formato de los pesos"]], ["Medir el equipo", ["RAM, tarjeta, núcleos", "y cargador"]], ["Duelo CPU y GPU", ["Se cronometra la", "atención en las dos"]], ["Modo", ["Tranquilo, Normal", "o Ultra"]]].forEach(([t, l], i) => {
      const x = 16 + i * 186; box(s, x, 142, 170, 62, t, l); down(x + 85, 204, 220);
    });
    box(s, 16, 220, 728, 34, "Reparto: qué va a la GPU, qué se queda en la RAM y qué espera en el SSD");
    down(380, 266, 290);

    band(290, 182, "3. Quién lo ejecuta, según el modelo");
    [["Núcleo propio", ["gpt-oss, Gemma 4,", "Qwen 3 y 3.6 con", "expertos, OLMoE, Loyal,", "Whisper y el lector", "de documentos.", "También ve imágenes"], ["s3", "s1", "s2"]],
      ["llama.cpp", ["Los demás modelos de", "texto en GGUF: GLM,", "Qwen3-Next y otros.", "KiboEngine decide el", "reparto y pone un", "tope de RAM"], ["s3", "s1", "s2"]],
      ["PyTorch, por bloques", ["Texto sin comprimir,", "imágenes, vídeo y 3D.", "La tarjeta calcula un", "bloque mientras se lee", "el siguiente del SSD"], ["s1", "s3", "s2"]],
      ["sherpa-onnx", ["Lee textos en voz alta", "y escucha con otros", "modelos. KiboEngine", "corta el audio y pasa", "el español a sonidos"], ["s3"]]].forEach(([t, l, k], i) => part(s, 16 + i * 186, 320, 170, 140, t, l, ...k));
    down(101, 472, 496);
    s.append(text(119, 489, "Los pasos 4 y 5 son del núcleo propio. Los otros tres motores dan aquí su resultado", "small"));

    /* Lo que sigue se dibujó sin el paso 3: baja entero. */
    s = draw("g", {transform: `translate(0 ${LOWER})`}); all.append(s);
    band(290, 456, "4. Por cada token, capa por capa");
    s.append(text(202, 336, "Expertos leídos del SSD", "strong", "middle"), text(202, 353, "gpt-oss, Qwen 3 y 3.6 con expertos, y OLMoE", "small", "middle"));
    part(s, 16, 362, 372, 46, "Atención", ["CPU o GPU, según el duelo. Qwen 3.6, GPU"], "s3", "s1");
    down(105, 408, 426); down(298, 408, 426);
    part(s, 16, 426, 179, 64, "Selector", ["Elige 4 u 8 expertos", "para este token"], "s3");
    part(s, 209, 426, 179, 64, "Pronóstico", ["Pregunta ya al selector", "de la capa siguiente"], "s3");
    down(59, 490, 510); down(154, 490, 510); arrow(s, [[184, 490], [184, 499], [249, 499], [249, 510]]); down(344, 490, 510);
    [["En la GPU", ["Los calcula", "la tarjeta"], "s1"], ["En la RAM", ["Los calcula", "la CPU"], "s3"], ["Faltan", ["Se leen;", "luego, CPU"], "s2"], ["Probables", ["Se leen por", "si aciertan"], "s2"]].forEach(([t, l, k], i) => part(s, 16 + i * 95, 510, 87, 66, t, l, k));
    [59, 154, 249].forEach(x => down(x, 576, 594));
    part(s, 16, 594, 277, 46, "Suma en orden fijo", ["El mismo orden da los mismos bits"], "s3");
    arrow(s, [[16, 617], [7, 617], [7, 385], [16, 385]]);
    s.append(text(303, 612, "36 vueltas en", "small"), text(303, 629, "gpt-oss-120b", "small"));

    s.append(text(484, 336, "Parte fija en la GPU", "strong", "middle"), text(484, 353, "Gemma 4 26B", "small", "middle"));
    part(s, 402, 362, 164, 46, "Atención", ["En la GPU"], "s1"); down(484, 408, 426);
    part(s, 402, 426, 164, 64, "Selector", ["Elige los expertos"], "s3"); down(441, 490, 510); down(527, 490, 510);
    part(s, 402, 510, 78, 66, "Densa", ["GPU"], "s1"); part(s, 488, 510, 78, 66, "Expertos", ["CPU"], "s3"); down(441, 576, 594); down(527, 576, 594);
    part(s, 402, 594, 164, 46, "Suma", ["Y capa siguiente"], "s1");

    s.append(text(662, 336, "Tres valores", "strong", "middle"), text(662, 353, "Loyal 6GB", "small", "middle"));
    part(s, 580, 362, 164, 128, "Primeras capas", ["En la CPU, con tablas", "que resuelven tres", "pesos de una vez.", "Sin leer el disco"], "s3"); down(662, 490, 510);
    part(s, 580, 510, 164, 66, "Últimas capas", ["En la GPU, todas", "las que quepan"], "s1"); down(662, 576, 594);
    part(s, 580, 594, 164, 46, "Puntuaciones", ["También en la GPU"], "s1");
    [154, 484, 662].forEach(x => down(x, 640, 672));
    box(s, 16, 672, 728, 58, "Puntuar el vocabulario y elegir el token", ["Con pesos BF16, un resumen de un byte por peso descarta antes a los que no pueden ganar"]);
    arrow(s, [[744, 701], [753, 701], [753, 307], [738, 307]]);
    s.append(text(732, 312, "El token elegido vuelve a entrar", "small", "end"));

    arrow(s, [[350, 746], [350, 782]]); arrow(s, [[410, 782], [410, 746]]);
    s.append(text(338, 769, "Pide pesos y cálculos", "small", "end"), text(422, 769, "Devuelve resultados", "small"));
    band(782, 172, "5. Núcleo nativo en C++ y Rust, que también usan el lector y Whisper");
    [["Dos colas de lectura", ["Primero lo urgente,", "después lo probable"], "s2"], ["Lectores", ["Cuatro hilos por defecto,", "en trozos de 2 MiB"], "s2"], ["Caché de expertos", ["Sale el de menos uso reciente;", "encoge si falta RAM"], "s3"],
      ["Hilos de cálculo", ["AVX2, o NEON en ARM, sobre", "el formato original"], "s3"], ["Enlace con la GPU", ["Código propio, sin PyTorch. Usa", "los núcleos tensoriales si hay"], "s1"], ["Vigía", ["Evita que la GPU se duerma", "entre encargos cortos"], "s1"]].forEach(([t, l, k], i) => part(s, 16 + i % 3 * 248, 812 + (i > 2) * 68, 232, 62, t, l, k));
    [["SSD principal", ["Todos los pesos", "1,87 GB/s medidos"], "s2"], ["Segundo SSD, si hay", ["Copia de los expertos", "que más se leen"], "s2"], ["RAM", ["Pesos fijos, caché", "y conversación"], "s3"], ["Memoria de la GPU", ["Expertos, parte fija", "o últimas capas"], "s1"]].forEach(([t, l, k], i) => {
      const x = i * 194; arrow(s, [[x + 89, 984], [x + 89, 954]], "flow"); part(s, x, 984, 178, 64, t, l, k);
    });
    figure("f-arch", all, "Arquitectura y recorrido de un token. La franja de color de cada caja dice dónde ocurre el trabajo. Al cargar el modelo se elige uno de cuatro motores: el núcleo propio, llama.cpp para las demás familias en GGUF, PyTorch por bloques o sherpa-onnx para el resto del audio. Los pasos 4 y 5 muestran el núcleo propio, que recorre los modelos de texto por uno de tres caminos.", null, [["s3", "Procesador y RAM"], ["s1", "Tarjeta gráfica"], ["s2", "Disco"]]);
  }

  function long() {
    const s = picture(352, "Recorrido de un texto o una conversación larga"), y = 34;
    s.append(text(0, 16, "Leer", "strong"));
    part(s, 0, y, 172, 84, "Mensaje", ["Texto, pregunta y", "trozos encontrados"], "s3"); arrow(s, [[172, 76], [196, 76]]);
    part(s, 196, y, 172, 84, "Lecturas guardadas", ["Recupera los tramos", "que ya se leyeron"], "s2"); arrow(s, [[368, 76], [392, 76]]);
    part(s, 392, y, 172, 84, "Lectura por bloques", ["Solo lo nuevo, hasta", "256 tokens por tanda"], "s1"); arrow(s, [[564, 76], [588, 76]]);
    part(s, 588, y, 172, 84, "Memoria del chat", ["Hasta 32.768 tokens;", "de aquí se responde"], "s3");
    arrow(s, [[674, 118], [674, 200]]); s.append(text(664, 164, "Al llegar al 75 %", "small", "end"), text(0, 186, "Compactar", "strong"));
    part(s, 588, 200, 172, 84, "Resumir lo antiguo", ["El modelo escribe una", "línea por cada dato"], "s1", "s3");
    arrow(s, [[588, 226], [532, 226]]); arrow(s, [[588, 268], [560, 268], [560, 306], [532, 306]]);
    part(s, 296, 200, 236, 60, "Grafo de notas", ["Decisiones, datos y pendientes"], "s2");
    part(s, 296, 276, 236, 60, "Texto original", ["Entero, con índice de palabras"], "s2");
    arrow(s, [[296, 230], [172, 230]], "flow"); arrow(s, [[296, 306], [234, 306], [234, 258], [172, 258]], "flow");
    part(s, 0, 200, 172, 84, "Buscar", ["Notas y trozos que", "tratan de la pregunta"], "s3"); arrow(s, [[86, 200], [86, 118]], "flow");
    figure("f-long", s, "Qué ocurre con un texto o una conversación larga. Arriba, la lectura; abajo, lo que se hace cuando la conversación llena la memoria. La franja de color dice dónde ocurre cada cosa. Las flechas azules son lo que vuelve al modelo en la pregunta siguiente.", null, [["s3", "Procesador y RAM"], ["s1", "Tarjeta gráfica"], ["s2", "Disco"]]);
  }

  function plan() {
    const s = picture(306, "Decisión del planificador");
    box(s, 0, 100, 150, 62, "Modelo nuevo", ["config.json y pesos"]);
    const ask = (x, y, a, b) => { s.append(draw("polygon", {points: `${x},${y + 45} ${x + 88},${y} ${x + 176},${y + 45} ${x + 88},${y + 90}`, class: "box"}), text(x + 88, y + 42, a, "small", "middle"), text(x + 88, y + 58, b, "small", "middle")); };
    arrow(s, [[150, 131], [186, 131]]); ask(186, 86, "¿Es de vídeo", "o de 3D?");
    arrow(s, [[362, 131], [398, 131]]); s.append(text(380, 122, "no", "small", "middle")); ask(398, 86, "¿Expertos", "con ficha?");
    arrow(s, [[574, 131], [610, 131]]); s.append(text(592, 122, "no", "small", "middle"));
    box(s, 610, 92, 150, 78, "Universal", ["Si es denso y sin", "cuantizar"], "place");
    arrow(s, [[274, 176], [274, 220]]); s.append(text(284, 202, "sí", "small")); box(s, 174, 220, 200, 62, "Modo propio", ["Wan 2.2 o TripoSG"], "place");
    arrow(s, [[486, 176], [486, 220]]); s.append(text(496, 202, "sí", "small")); box(s, 396, 220, 180, 62, "Expertos", ["Lee solo los elegidos"], "place");
    arrow(s, [[685, 170], [685, 220]]); s.append(text(695, 202, "no", "small")); box(s, 610, 220, 150, 62, "Se rechaza", ["Con el motivo"]);
    s.append(text(0, 18, "El modo depende de cómo consulta sus pesos el modelo, no de su tamaño.", "small"));
    figure("f-plan", s, "Elección del modo. Antes de descargar se comprueba también si el equipo tiene memoria y disco suficientes. Gemma 4 26B y Loyal 6GB, que están en la biblioteca, tienen caminos propios (sección 3.6).");
  }

  function timeline() {
    const s = picture(268, "Lectura y cálculo solapados entre dos capas"), x0 = 78;
    const lane = (y, name) => s.append(text(0, y + 21, name, "strong"), draw("line", {x1: x0, x2: 760, y1: y + 40, y2: y + 40, class: "grid"}));
    const task = (x, y, w, words, kind) => s.append(draw("rect", {x, y, width: w, height: 32, rx: 3, class: kind}), text(x + w / 2, y + 21, words, "small on", "middle"));
    s.append(text(x0, 16, "Capa l", "strong"), text(430, 16, "Capa l + 1", "strong"), draw("line", {x1: 420, x2: 420, y1: 4, y2: 214, class: "mark"}));
    lane(34, "CPU"); lane(90, "GPU"); lane(146, "SSD");
    task(x0, 34, 92, "Atención", "s3"); task(174, 34, 62, "Selector", "s3"); task(240, 34, 172, "Expertos en RAM", "s1");
    task(426, 34, 92, "Atención", "s3"); task(522, 34, 62, "Selector", "s3"); task(588, 34, 172, "Expertos en RAM", "s1");
    task(240, 90, 128, "Expertos en GPU", "s1"); task(588, 90, 128, "Expertos en GPU", "s1");
    task(240, 146, 96, "Los que faltan", "s2"); task(340, 146, 178, "Probables de l + 1", "s2 light"); task(588, 146, 60, "Faltan", "s2"); task(652, 146, 108, "Probables", "s2 light");
    arrow(s, [[205, 66], [205, 162], [238, 162]]); arrow(s, [[470, 180], [470, 200], [553, 200], [553, 68]], "flow");
    s.append(text(x0, 236, "La flecha azul es la ganancia: el experto ya está en memoria cuando el selector de la capa l + 1 lo elige.", "small"), text(x0, 256, "Esquema sin escala.", "small"));
    figure("f-token", s, "Reparto del trabajo en dos capas seguidas. Mientras se calculan los expertos de una capa, el disco trae los probables de la siguiente.");
  }

  function flowVideo() {
    const s = picture(220, "Flujo de un vídeo");
    box(s, 0, 20, 140, 66, "Descripción", ["Codificador de texto"]);
    arrow(s, [[140, 53], [172, 53]]); box(s, 172, 20, 180, 66, "Red de ruido alto", ["Pasos 1 y 2", ], "place");
    arrow(s, [[352, 53], [384, 53]]); box(s, 384, 20, 180, 66, "Red de ruido bajo", ["Pasos 3 y 4"], "place");
    arrow(s, [[564, 53], [596, 53]]); box(s, 596, 20, 164, 66, "Decodificador", ["Por mosaicos"]);
    box(s, 172, 146, 392, 56, "SSD: 28,6 GB leídos en cada paso", ["Cada bloque se lee mientras se calcula el anterior"]);
    arrow(s, [[262, 146], [262, 86]], "flow"); arrow(s, [[474, 146], [474, 86]], "flow");
    figure("f-video", s, "Generación de vídeo con Wan 2.2 A14B y cuatro pasos. Ninguna de las dos redes está entera en la RAM ni en la GPU.");
  }

  /* Gráficos */
  function charts(d) {
    figure("f-cost", bars("Lectura por token", d.cost.map(m => ({label: m.label, note: `${num(m.total)} GB en disco`, parts: [{value: m.gb, kind: "s1"}]})), {unit: "GB de expertos por token, sin caché", max: 24, ticks: [0, 6, 12, 18, 24], left: 270}),
      "Bytes de expertos que necesita un token, calculados con las dimensiones de cada modelo. El tamaño en disco de Mixtral comprimido es aproximado.",
      [["Modelo", "En disco, GB", "Por token, GB"], d.cost.map(m => [m.label, num(m.total), num(m.gb, 2)])]);

    const s = picture(330, "Ahorro de lectura según el tamaño del árbol"), x = b => 70 + Math.log2(b) * 53, y = v => 150 - v * 2.6;
    for (const v of [-20, 0, 20, 40, 50]) s.append(draw("line", {x1: 70, x2: 600, y1: y(v), y2: y(v), class: v === 0 ? "axis" : v === 50 ? "mark" : "grid"}), text(60, y(v) + 5, `${v} %`.replace("-", "−"), "small", "end"));
    s.append(text(606, y(50) + 5, "Mínimo fijado", "small"));
    for (const b of [1, 4, 16, 64, 256, 1024]) s.append(text(x(b), 226, num(b), "small", "middle"));
    s.append(text(335, 250, "Candidatos en el árbol", "small", "middle"));
    d.tree.forEach((t, i) => {
      s.append(draw("polyline", {points: t.points.map(p => `${x(p[0])},${y(p[2])}`).join(" "), class: `line l${i ? 1 : 3}`}));
      for (const p of t.points) { const dot = draw(i ? "circle" : "rect", i ? {cx: x(p[0]), cy: y(p[2]), r: 5, class: "s1"} : {x: x(p[0]) - 4.5, y: y(p[2]) - 4.5, width: 9, height: 9, class: "s3"}); hover(dot, `${t.label}, ${num(p[0])} candidatos: ${num(p[1], 2)} tokens por pasada, ${num(p[2])} % de ahorro`); s.append(dot); }
      s.append(text(612, y(t.points.at(-1)[2]) + 5, t.label));
    });
    s.setAttribute("viewBox", `0 -4 ${W} 262`);
    figure("f-tree", s, "Ahorro estimado de lecturas de expertos de Mixtral al comprobar un árbol de candidatos. Por debajo de cero, el árbol lee más que ir palabra a palabra. Ocho respuestas ya generadas.",
      [["Candidatos", ...d.tree.flatMap(t => [`${t.label}, tokens por pasada`, "Ahorro, %"])], d.tree[0].points.map((p, i) => [num(p[0]), ...d.tree.flatMap(t => [num(t.points[i][1], 2, 2), num(t.points[i][2], 1, 1)])])]);

    figure("f-story", bars("Velocidad de cada versión", d.story.map(r => ({label: r.label, note: `${num(r.ram)} GiB de RAM`, parts: [{value: r.speed, kind: "s1", show: num(r.speed, 2, 2)}]})), {unit: "tokens por segundo", max: 3, ticks: [0, 1, 2, 3], left: 270}),
      "Velocidad de gpt-oss-120b en cada etapa, una ejecución por barra. Las dos primeras generan 64 tokens y las demás 128. Las seis primeras son del 22 de diciembre y las dos últimas del 25. La última usa otra pregunta de la misma longitud.",
      [["Etapa", "Tokens/s", "Leer la pregunta, s", "Total, s", "RAM, GiB", "RAM libre mínima, GiB", "Disco, GB"], d.story.map(r => [r.label, num(r.speed, 2, 2), num(r.prompt), num(r.total), num(r.ram), num(r.free), num(r.disk)])]);

    figure("f-forecasts", bars("Aciertos de cada pronóstico", d.forecasts.map(f => ({label: f.label, parts: [{value: f.covers, kind: "s1", name: "Lecturas cubiertas", unit: "%"}, {value: f.right, kind: "s3", name: "Pronósticos acertados", unit: "%"}]})), {unit: "%", max: 100, ticks: [0, 25, 50, 75, 100], digits: 0, left: 220}),
      "Cinco formas de predecir los expertos que habrá que leer, pidiendo cuatro por capa. Rutas reales de cinco respuestas de 100 tokens de gpt-oss-120b.",
      [["Pronóstico", "Lecturas que cubre, %", "Aciertos de lo que pide, %"], d.forecasts.map(f => [f.label, f.covers, f.right])], [["s1", "Lecturas pendientes que cubre"], ["s3", "Aciertos de lo que pide"]]);

    table(document.getElementById("t-look"), ["Adelanto, en orden de ejecución", "Tokens/s", "Total, s", "Leído por token, GB", "RAM, GiB"], d.look.map(r => [r.label, num(r.speed, 2, 2), num(r.total), num(r.per_token, 2, 2), num(r.ram)]));

    const panels = [["speed", "Tokens por segundo", "más es mejor", 2, 2], ["prompt", "Leer la pregunta, s", "menos es mejor", 1, 70], ["ram", "RAM del proceso, GiB", "menos es mejor", 1, 14]], v = picture(212, "KiboEngine y llama.cpp");
    d.versus.forEach((r, i) => v.append(text(188, 72 + i * 46, r.label, "", "end")));
    panels.forEach(([key, name, sense, digits, max], p) => {
      const left = 202 + p * 190, scale = n => n / max * 128;
      v.append(text(left, 18, name, "strong"), text(left, 36, sense, "small"), draw("line", {x1: left, x2: left, y1: 48, y2: 190, class: "axis"}));
      d.versus.forEach((r, i) => { const bar = draw("rect", {x: left, y: 56 + i * 46, width: scale(r[key]), height: 24, rx: 2, class: r.who === "kibo" ? "s1" : "s2"}); hover(bar, `${r.label}: ${num(r[key], digits)}`); v.append(bar, text(left + scale(r[key]) + 6, 73 + i * 46, num(r[key], digits, digits))); });
    });
    v.setAttribute("viewBox", `0 0 ${W} 196`);
    figure("f-versus", v, "gpt-oss-120b, 22 de diciembre de 2026 a las 21:26. Una ejecución de cada uno. KiboEngine genera 128 tokens y llama.cpp 119, porque su respuesta terminó antes. Es anterior al selector adelantado.",
      [["Programa", "Tokens/s", "Leer la pregunta, s", "Total, s", "RAM, GiB", "RAM libre mínima, GiB", "Disco, GB"], d.versus.map(r => [r.label, num(r.speed, 2, 2), num(r.prompt), num(r.total), num(r.ram), num(r.free), num(r.disk)])], [["s1", "KiboEngine"], ["s2", "llama.cpp"]]);

    table(document.getElementById("t-sessions"), ["Sesión", "Programa", "Tokens", "Tokens/s", "Leer la pregunta, s", "Total, s", "RAM, GiB"], d.sessions.map(r => [r.label, r.who === "kibo" ? "KiboEngine" : `llama.cpp, ${r.note}`, r.tokens, num(r.speed, 2, 2), num(r.prompt), num(r.total), num(r.ram)]));

    figure("f-context", bars("Tiempo de lectura de textos largos", d.context.map(c => ({label: c.label, parts: [{value: c.experts, kind: "s1", name: "Expertos"}, {value: c.attention, kind: "s3", name: "Atención"}], end: `${num(c.total, 0)} s`})), {unit: "segundos", max: 900, ticks: [0, 200, 400, 600, 800], stacked: true, digits: 0, left: 200}),
      "Tiempo para leer un texto con gpt-oss-120b. Entre las dos medidas hay dos cambios: procesar los tokens en tandas y usar la GPU. Una ejecución por barra.",
      [["Texto", "Expertos, s", "Atención, s", "Total, s", "RAM, GiB"], d.context.map(c => [c.label, num(c.experts), num(c.attention), num(c.total), num(c.ram)])], [["s1", "Expertos, con sus lecturas"], ["s3", "Atención"]]);

    figure("f-vtime", bars("Tiempo de cada vídeo", d.video.map(c => ({label: c.label, note: `${num(c.ram, 1, 1)} GiB de RAM, ${num(c.vram, 1, 1)} de GPU`, parts: [{value: c.text / 60, kind: "s2", name: "Texto"}, {value: c.diffusion / 60, kind: "s1", name: "Difusión"}, {value: c.decode / 60, kind: "s3", name: "Imágenes"}], end: `${num(c.total, 1, 1)} min`})), {unit: "minutos", max: 20, ticks: [0, 5, 10, 15, 20], stacked: true, digits: 1, left: 220}),
      "Tiempo total de tres vídeos con Wan 2.2 A14B, cuatro pasos y uso equilibrado del PC. Una ejecución por tamaño.",
      [["Vídeo", "Texto, s", "Difusión, s", "Imágenes, s", "Total, min", "Cada paso, s", "Espera al disco por paso, s"], d.video.map(c => [c.label, c.text, c.diffusion, c.decode, num(c.total, 1, 1), c.step.join(", "), c.wait.map(n => num(n, 1, 1)).join("; ")])], [["s2", "Codificar el texto"], ["s1", "Difusión"], ["s3", "Convertir en imágenes"]]);

    const all = d.now.models;
    figure("f-now", bars("Velocidad actual de cada modelo", all.map(m => ({label: m.label, note: `${num(m.normal.ram, 1, 1)} GiB de RAM en Normal`, parts: [["normal", "s1", "Normal"], ["ultra", "s3", "Ultra"]].filter(([k]) => m[k]).map(([k, kind, name]) => ({value: m[k].speed, kind, name, show: num(m[k].speed, 1, 1)}))})), {unit: "tokens por segundo", max: 12, ticks: [0, 3, 6, 9, 12], left: 210}),
      "Todos los modelos el 25 de diciembre de 2026 a las 22:34, con cargador y una ejecución por barra. Gemma y gpt-oss-120b solo se midieron en Normal en esa sesión.",
      [["Modelo", "Modo", "Tokens/s", "Primer token, s", "Tokens escritos", "RAM, GiB", "RAM libre mínima, GiB"], all.flatMap(m => ["normal", "ultra"].filter(k => m[k]).map(k => [m.label, k === "ultra" ? "Ultra" : "Normal", num(m[k].speed, 2, 2), num(m[k].prompt, 1, 1), m[k].tokens, num(m[k].ram, 1, 1), num(m[k].free, 1, 1)]))], [["s1", "Modo Normal"], ["s3", "Modo Ultra"]]);

    const kinds = [["before", "s2", "Versión 0.22"], ["now", "s1", "Versión 0.25"], ["saved", "s3", "Ya leído antes"]], secs = v => v >= 100 ? num(v, 0) : num(v, 1, 1);
    figure("f-reading", bars("Tiempo para leer un texto largo", d.reading.models.map(m => ({label: m.label, note: `${num(m.now.tokens)} tokens`, parts: kinds.filter(([k]) => m[k]).map(([k, kind, name]) => ({value: m[k].seconds, kind, name, show: `${secs(m[k].seconds)} s`}))})), {unit: "segundos hasta el primer token", max: 240, ticks: [0, 60, 120, 180, 240], digits: 1, left: 150}),
      "Tiempo para leer un texto de unos 4.000 tokens y dar el primero de la respuesta, el 26 de diciembre de 2026. Menos es mejor. Una ejecución por barra. OLMoE no se pudo medir con la versión 0.22, porque el texto llenaba su límite de 4.096 tokens.",
      [["Modelo", "Caso", "Segundos", "Tokens por segundo", "Atención, s", "Expertos, s", "Disco, GB", "RAM, GiB"], d.reading.models.flatMap(m => kinds.filter(([k]) => m[k]).map(([k, , name]) => [m.label, name, num(m[k].seconds, 1, 1), k === "saved" ? "—" : num(m[k].tokens / m[k].seconds, 0), num(m[k].attention, 1, 1), num(m[k].experts, 1, 1), num(m[k].disk, 0), num(m[k].ram, 1, 1)]))], kinds.map(([, kind, name]) => [kind, name]));

    const changes = {"0.22": "Punto de partida", "0.23": "Bloques en la GPU y lecturas guardadas", "0.24.0": "OLMoE en la GPU", "0.24.1": "Expertos adelantados; otro reparto de la memoria interna", "0.24.2": "Memoria interna sin choques", "0.24.3": "Atención con ventana en la GPU", "0.25": "Resto de los pasos en el núcleo nativo"};
    table(document.getElementById("t-steps"), ["Versión", "Qué cambió", ...d.reading.names, "GPU, GFLOP/s"], d.reading.steps.map(r => [r.version, changes[r.version], ...r.seconds.map(v => v ?? "—"), r.card ? num(r.card) : "—"]));

    const wrote = d.writing.rows, speeds = list => list.map(v => num(v, 2, 2)).join(" y "), mean = list => list.reduce((a, b) => a + b, 0) / list.length;
    figure("f-writing", bars("Velocidad al escribir, antes y ahora", wrote.map(r => ({label: r.label, note: `${r.prompt > 1000 ? "tras 3.000 tokens" : "pregunta corta"}, ${r.session.split(", ")[1]}`, parts: [["before", "s2", "Versión 0.22"], ["now", "s1", "Versión actual"]].map(([k, kind, name]) => ({value: mean(r[k]), kind, name, show: speeds(r[k])}))})), {unit: "tokens por segundo", max: 9, ticks: [0, 3, 6, 9], left: 230}),
      "Velocidad al escribir con la versión 0.22 y con la actual, el 27 de diciembre de 2026. Donde hay dos ejecuciones, la barra es su media y los números, cada una. Cada grupo es de una misma sesión.",
      [["Modelo", "Sesión", "Tokens leídos", "Tokens escritos", "Versión 0.22, tokens/s", "Versión actual, tokens/s"], wrote.map(r => [r.label, r.session, num(r.prompt), r.tokens, speeds(r.before), speeds(r.now)])], [["s2", "Versión 0.22"], ["s1", "Versión actual"]]);

    figure("f-compact", bars("Tokens antes y después de compactar", d.compact.map(c => ({label: c.label, parts: [{value: c.before, kind: "s2", name: "Conversación"}, {value: c.after, kind: "s1", name: "Notas"}]})), {unit: "tokens", max: 1200, ticks: [0, 300, 600, 900, 1200], digits: 0, left: 150}),
      "Lo que el modelo tiene que releer antes y después de compactar la parte antigua de una conversación.", null, [["s2", "Conversación original"], ["s1", "Notas del grafo"]]);
    table(document.getElementById("t-compact"), ["Modelo", "Tokens antes", "Tokens después", "Notas", "Tiempo en compactar, s", "Datos bien respondidos", "Datos anticuados", "Tiempo de cada respuesta, s"], d.compact.map(c => [c.label, num(c.before), num(c.after), c.lines, c.seconds, `${c.right} de ${c.total}`, c.stale, `${Math.min(...c.answers)} a ${Math.max(...c.answers)}`]));

    const agent = d.agents.rows, agentName = r => r.kind === "chat" ? "pregunta corta" : "conversación de un agente", rate = list => list.map(v => num(v.speed, 2, 2)).join(" y ");
    figure("f-agents", bars("Velocidad al escribir, antes y después de corregir los fallos", agent.map(r => ({label: r.label, note: agentName(r), parts: [["before", "s2", "Antes"], ["now", "s1", "Corregida"]].map(([k, kind, name]) => ({value: mean(r[k].map(v => v.speed)), kind, name, show: rate(r[k])}))})), {unit: "tokens por segundo", max: 9, ticks: [0, 3, 6, 9], left: 230}),
      "Velocidad al escribir antes y después de los cambios, el 28 de diciembre de 2026, en la misma sesión. Donde hay dos ejecuciones, la barra es su media y los números, cada una.",
      [["Modelo", "Prueba", "Versión", "Tokens/s", "Expertos leídos del disco por token", "Expertos servidos por la GPU por token", "Leído por token, GB"], agent.flatMap(r => [["Antes", r.before], ["Corregida", r.now]].flatMap(([name, list]) => list.map(v => [r.label, agentName(r), name, num(v.speed, 2, 2), num(v.missing, 1, 1), num(v.card, 1, 1), num(v.gb, 2, 2)])))], [["s2", "Antes"], ["s1", "Corregida"]]);
    const gemma = agent.find(r => r.kind === "agent" && r.label.startsWith("Gemma"));
    table(document.getElementById("t-places"), ["Versión", ...gemma.now[0].places.map((_, i) => `Turno ${i + 1}`)], [["Antes, primera", ...gemma.before[0].places], ["Antes, segunda", ...gemma.before[1].places], ["Corregida, las dos", ...gemma.now[0].places]]);
    table(document.getElementById("t-tasks"), ["Tarea", "gpt-oss-20b, s", "Gemma 4 26B, s"], [...d.agents.tasks.map(t => [t.label, ...t.seconds.map((s, i) => num(s, 0) + (t.ok[i] ? "" : ", mal"))]), ["Total", ...[0, 1].map(i => num(d.agents.tasks.reduce((s, t) => s + t.seconds[i], 0), 0))]]);

    const pair = d.now.disks;
    figure("f-disks", bars("Un disco y dos discos", pair.map(p => ({label: p.label, note: `${num(p.second, 0)} GB del segundo disco`, parts: [{value: p.one.speed, kind: "s2", name: "Un disco", show: num(p.one.speed, 2, 2)}, {value: p.two.speed, kind: "s1", name: "Dos discos", show: num(p.two.speed, 2, 2)}]})), {unit: "tokens por segundo", max: 3, ticks: [0, 1, 2, 3], left: 230}),
      "gpt-oss-120b leyendo de uno y de dos SSD, con la misma pregunta dentro de cada pareja. Una ejecución por barra.",
      [["Sesión y modo", "Discos", "Tokens/s", "Primer token, s", "Total, s", "Leído en total, GB"], pair.flatMap(p => [[p.label, "Uno", num(p.one.speed, 2, 2), num(p.one.prompt, 1, 1), num(p.one.total, 1, 1), p.one.disk], [p.label, "Dos", num(p.two.speed, 2, 2), num(p.two.prompt, 1, 1), num(p.two.total, 1, 1), p.two.disk]])], [["s2", "Un disco"], ["s1", "Dos discos"]]);

    const duel = [...d.now.gemma.map(r => ["Gemma 4 26B", r]), ...d.now.ternary.map(r => ["Loyal 6GB", r])];
    figure("f-rivals", bars("Modelos que caben en memoria", duel.map(([model, r]) => ({label: r.label, note: model, parts: [{value: r.speed, kind: r.who === "kibo" ? "s1" : "s2", show: num(r.speed, 1, 1)}]})), {unit: "tokens por segundo", max: 12, ticks: [0, 3, 6, 9, 12], left: 210}),
      "KiboEngine y llama.cpp con el mismo archivo, la misma pregunta y el mismo equipo. Gemma se midió a las 18:20 y Loyal a las 22:34 del 25 de diciembre. Una ejecución por barra.",
      [["Modelo", "Programa", "Tokens/s", "Primer token, s", "Tokens escritos", "RAM, GiB"], duel.map(([model, r]) => [model, r.label, num(r.speed, 2, 2), num(r.prompt, 1, 1), r.tokens, num(r.ram, 1, 1)])], [["s1", "KiboEngine"], ["s2", "llama.cpp"]]);

    const gguf = d.general.rows, sides = [["plain", "s2", "Sin indicaciones"], ["ours", "s1", "Con el reparto de KiboEngine"]];
    figure("f-gguf", bars("Tiempo en leer un texto y contestar", gguf.map(g => ({label: g.label, note: `${num(g.size)} GB`, parts: sides.map(([k, kind, name]) => ({value: g[k].total, kind, name, show: num(g[k].total, 0)}))})), {unit: "segundos", max: 1000, ticks: [0, 250, 500, 750, 1000], digits: 0, left: 170}),
      "Segundos en leer unos 2.800 tokens y escribir unos 100 con llama.cpp, sin indicarle el reparto y con el de KiboEngine. 28 de diciembre de 2026, una ejecución por barra. Menos es mejor.", null, [["s2", "Sin indicaciones"], ["s1", "Con el reparto de KiboEngine"]]);
    const ask = r => [num(r.first, 1, 1), num(r.speed, 1, 1), num(r.read, 0), num(r.after, 1, 1), num(r.total, 0), num(r.ram, 1, 1), num(r.video, 1, 1)];
    const asked = ["Pregunta corta: primer token, s", "Tokens/s", "Texto largo: leerlo, s", "Tokens/s después", "Leer y contestar, s", "RAM, GiB", "Vídeo, GB"];
    table(document.getElementById("t-gguf"), ["Modelo", "Reparto", ...asked], gguf.flatMap(g => sides.map(([k, , name]) => [g.label, name, ...ask(g[k])])));
    table(document.getElementById("t-engines"), ["Motor", ...asked], [["Núcleo de KiboEngine, Ultra", ...ask(d.general.qwen.own)], ["llama.cpp con el reparto de KiboEngine, Ultra", ...ask(d.general.qwen.ours)], ["llama.cpp sin indicaciones", ...ask(d.general.qwen.plain)]]);

    const heard = (program, model) => d.voice.find(v => v.program === program && v.model === model), kibo = heard("KiboEngine", "whisper-base"), rival = heard("faster-whisper", "whisper-base");
    const spoken = {corto: "Frase", medio: "Dictado", largo: "Charla"}, sized = {"whisper-base": "Whisper base", "whisper-small": "Whisper small", "whisper-large-v3-turbo": "Whisper large-v3-turbo"};
    figure("f-voice", bars("Tiempo en pasar voz a texto", kibo.audio.map((a, i) => ({label: spoken[a.name], note: `${num(a.long)} s de audio`, parts: [{value: rival.audio[i].seconds, kind: "s2", name: "faster-whisper", show: num(rival.audio[i].seconds, 2, 2)}, {value: a.seconds, kind: "s1", name: "KiboEngine", show: num(a.seconds, 2, 2)}]})), {unit: "segundos", max: 8, ticks: [0, 2, 4, 6, 8], left: 170}),
      "Segundos en pasar a texto tres audios con Whisper base, solo con el procesador y cuatro hilos. Mediana de tres pasadas, 29 de diciembre de 2026. Menos es mejor.", null, [["s2", "faster-whisper, 8 bits"], ["s1", "KiboEngine"]]);
    table(document.getElementById("t-voice"), ["Modelo", "Programa", ...kibo.audio.map(a => `${spoken[a.name]} de ${num(a.long)} s`), ...kibo.audio.map(a => `Errores, ${spoken[a.name].toLowerCase()}`), "RAM, MB"],
      d.voice.map(v => [sized[v.model], v.program, ...v.audio.map(a => num(a.seconds, 2, 2)), ...v.audio.map(a => `${a.wrong} de ${a.words}`), v.ram ? num(v.ram, 0) : "Sin medir"]));

    const photo = d.sight;
    figure("f-sight", bars("Tiempo en leer una foto y contestar", photo.read.map((r, i) => ({label: r.label, parts: [{value: r.seconds, kind: i ? "s1" : "s2", show: num(r.seconds, 1, 1)}]})), {unit: "segundos", max: 24, ticks: [0, 6, 12, 18, 24], left: 230}),
      `Segundos en mirar una foto pequeña y escribir una línea con Gemma 4 26B en modo Ultra, con el modelo ya abierto. Mediana de ${photo.count.photos} fotos, 29 y 30 de diciembre de 2026. Menos es mejor.`, null, [["s2", "llama.cpp"], ["s1", "Núcleo de KiboEngine"]]);
    table(document.getElementById("t-sight"), ["Foto, píxeles", "Casillas que lee el modelo", "Con la tarjeta, s", "Solo con el procesador, s"], photo.look.map(r => [r.size, r.cells, num(r.card, 1, 1), num(r.cpu, 1, 1)]));

    const own = d.qwen, both = [["general", "s2", "llama.cpp"], ["own", "s1", "Núcleo de KiboEngine"]];
    figure("f-qwen", bars("Tiempo en leer una imagen con Qwen 3.6", own.pictures.map(p => ({label: p.label, parts: both.map(([k, kind, name]) => ({value: p[k], kind, name, show: num(p[k], 0)}))})), {unit: "segundos", max: 220, ticks: [0, 50, 100, 150, 200], digits: 0, left: 230}),
      "Segundos en mirar una imagen y contestar una línea con Qwen 3.6 35B en modo Ultra, con el modelo ya abierto. 30 de diciembre de 2026, una ejecución de cada programa. Menos es mejor.", null, [["s2", "llama.cpp"], ["s1", "Núcleo de KiboEngine"]]);
    table(document.getElementById("t-qwen"), ["Motor, modo Ultra", "Pregunta corta: primer token, s", "Tokens/s", "Texto largo: leerlo, s", "Tokens/s después", "RAM, GiB"], both.map(([k, , name]) => { const r = own.text[k]; return [name, num(r.first, 1, 1), num(r.speed, 1, 1), num(r.read, 0), num(r.after, 1, 1), num(r.ram, 1, 1)]; }));
    table(document.getElementById("t-together"), ["Modelo", "De una en una, s por foto", "De 4 en 4", "Las que elige el motor", "RAM libre mínima: de una en una, GiB", "RAM libre mínima: las que elige, GiB"], own.together.map(r => [r.label, num(r.alone, 1, 1), num(r.four, 1, 1), `${num(r.auto, 1, 1)}, hasta ${r.most} juntas`, ...r.ram.map(v => num(v, 2, 2))]));

    figure("f-energy", bars("Energía por token", d.energy.map(e => ({label: e.label, note: `${num(e.speed, 2, 2)} tokens por segundo`, parts: [{value: e.base, kind: "s2", name: "Lo que gastaría en reposo"}, {value: e.extra, kind: "s1", name: "Lo que añade el modelo"}], end: `${num(e.joules, 1, 1)} J`})), {unit: "julios por token, procesador y tarjeta", max: 80, ticks: [0, 20, 40, 60, 80], stacked: true, digits: 1, left: 220}),
      "Energía del procesador y la tarjeta por cada token generado, 24 de diciembre de 2026. No incluye pantalla, memoria, disco ni pérdidas del cargador. Tres respuestas de 64 tokens por medición.",
      [["Modelo", "En disco, GB", "Tokens/s", "Procesador, W", "Tarjeta, W", "En reposo, W", "J por token", "Wh por 1.000 tokens", "Mediciones"], d.energy.map(e => [e.label, num(e.size), num(e.speed, 2, 2), num(e.cpu, 1, 1), num(e.gpu, 1, 1), num(e.idle, 1, 1), num(e.joules, 1, 1), num(e.joules / 3.6, 1, 1), e.times])], [["s2", "Lo que gastaría en reposo en ese tiempo"], ["s1", "Lo que añade el modelo"]]);
  }

  const REFS = [
    ["Shazeer, N., y otros (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.", "arXiv:1701.06538", "https://arxiv.org/abs/1701.06538", 1],
    ["OpenAI (2025). gpt-oss-120b & gpt-oss-20b Model Card.", "arXiv:2508.10925", "https://arxiv.org/abs/2508.10925", 1],
    ["Jiang, A. Q., y otros (2024). Mixtral of Experts.", "arXiv:2401.04088", "https://arxiv.org/abs/2401.04088", 1],
    ["Alizadeh, K., y otros (2023). LLM in a flash: Efficient Large Language Model Inference with Limited Memory. ACL 2024.", "arXiv:2312.11514", "https://arxiv.org/abs/2312.11514", 0],
    ["Sheng, Y., y otros (2023). FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU.", "arXiv:2303.06865", "https://arxiv.org/abs/2303.06865", 1],
    ["Kamahori, K., y otros (2024). Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models. ICLR 2025.", "arXiv:2402.07033", "https://arxiv.org/abs/2402.07033", 1],
    ["Eliseev, A., y Mazur, D. (2023). Fast Inference of Mixture-of-Experts Language Models with Offloading.", "arXiv:2312.17238", "https://arxiv.org/abs/2312.17238", 0],
    ["Fang, Z., y otros (2025). Accurate Expert Predictions in MoE Inference via Cross-Layer Gate.", "arXiv:2502.12224", "https://arxiv.org/abs/2502.12224", 1],
    ["Tang, P., y otros (2024). HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference.", "arXiv:2411.01433", "https://arxiv.org/abs/2411.01433", 1],
    ["Song, X., y otros (2024). ProMoE: Fast MoE-based LLM Serving using Proactive Caching.", "arXiv:2410.22134", "https://arxiv.org/abs/2410.22134", 1],
    ["Zhang, Y., Aggarwal, S., y Mitra, T. (2025). DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference. DATE 2025.", "arXiv:2501.10375", "https://arxiv.org/abs/2501.10375", 1],
    ["Zhu, Z., y otros (2026). DALI: A Workload-Aware Offloading Framework for Efficient MoE Inference on Local PCs.", "arXiv:2602.03495", "https://arxiv.org/abs/2602.03495", 1],
    ["Yang, K., y otros (2026). MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference.", "arXiv:2610.01950", "https://arxiv.org/abs/2610.01950", 1],
    ["JustVugg. Colibri. Programa.", "github.com/JustVugg/colibri", "https://github.com/JustVugg/colibri", 0],
    ["Liang, F., y otros (2026). SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC.", "arXiv:2609.18110", "https://arxiv.org/abs/2609.18110", 1],
    ["Lin, Y., y otros (2026). The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction.", "arXiv:2609.18063", "https://arxiv.org/abs/2609.18063", 1],
    ["Shahi, H. M. F. H. (2026). Zorlo: Running Large Mixture-of-Experts Models on Low-RAM PCs by Streaming Experts from the SSD. Zenodo.", "scholarbro.com", "https://scholarbro.com/p/489538-zorlo-running-large-mixture-of-experts-models-on-low-ram-pcs-by-strea", 1],
    ["arancool3000. ExpertStream. Programa.", "github.com/arancool3000/expertstream", "https://github.com/arancool3000/expertstream", 0],
    ["Ma, S., y otros (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.", "arXiv:2402.17764", "https://arxiv.org/abs/2402.17764", 1],
    ["Wang, J., y otros (2025). Bitnet.cpp: Efficient Edge Inference for Ternary LLMs.", "arXiv:2502.11880", "https://arxiv.org/abs/2502.11880", 1],
    ["Ashkboos, S., y otros (2024). QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs.", "arXiv:2404.00456", "https://arxiv.org/abs/2404.00456", 1],
    ["Loyal AI (2026). Loyal 6GB. Ficha del modelo.", "huggingface.co/LoyalAI/loyal-6gb", "https://huggingface.co/LoyalAI/loyal-6gb", 0],
    ["Hareram (2026). nurostream. Programa.", "github.com/hareramray/nurostream", "https://github.com/hareramray/nurostream", 0],
    ["Miao, H., y Lin, F. X. (2021). Enabling Large Neural Networks on Tiny Microcontrollers with Swapping.", "arXiv:2101.08744", "https://arxiv.org/abs/2101.08744", 1],
    ["Mclean, J. (2026). Running a 100M-parameter model on a $50 microcontroller, off its SD card.", "dev.to", "https://dev.to/justinmclean/running-a-100m-parameter-model-on-a-50-microcontroller-off-its-sd-card-4pgh", 0],
    ["Li, H., Chan, T. N., Yiu, M. L., y Mamoulis, N. (2017). FEXIPRO: Fast and Exact Inner Product Retrieval in Recommender Systems. SIGMOD 2017.", "comp.polyu.edu.hk", "https://www.comp.polyu.edu.hk/~csmlyiu/conf/SIGMOD17_fexipro.pdf", 1],
    ["Liu, D., Yu, Y., y Lengerich, B. (2025). CSV-Decode: Certifiable Sub-Vocabulary Decoding for Efficient Large Language Model Inference.", "arXiv:2511.21702", "https://arxiv.org/abs/2511.21702", 1],
    ["Google DeepMind (2026). Gemma 4 26B A4B, entrenado para 4 bits. Ficha del modelo.", "huggingface.co/google", "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized", 0],
    ["Yang, S., Kautz, J., y Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule. ICLR 2025.", "arXiv:2412.06464", "https://arxiv.org/abs/2412.06464", 1],
    ["Rouhani, B. D., y otros (2023). Microscaling Data Formats for Deep Learning.", "arXiv:2310.10537", "https://arxiv.org/abs/2310.10537", 1],
    ["Muennighoff, N., y otros (2024). OLMoE: Open Mixture-of-Experts Language Models.", "arXiv:2409.02060", "https://arxiv.org/abs/2409.02060", 1],
    ["Yang, A., y otros (2025). Qwen3 Technical Report.", "arXiv:2505.09388", "https://arxiv.org/abs/2505.09388", 1],
    ["Team Wan (2025). Wan: Open and Advanced Large-Scale Video Generative Models.", "arXiv:2503.20314", "https://arxiv.org/abs/2503.20314", 1],
    ["Li, Y., y otros (2025). TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models.", "arXiv:2502.06608", "https://arxiv.org/abs/2502.06608", 1],
    ["ggml-org. llama.cpp. Programa.", "github.com/ggml-org/llama.cpp", "https://github.com/ggml-org/llama.cpp", 0],
    ["SIMD Everywhere. SIMDe. Programa.", "github.com/simd-everywhere/simde", "https://github.com/simd-everywhere/simde", 0],
    ["Kyung, K., Yun, S., y Ahn, J. H. (2025). SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency.", "arXiv:2508.06978", "https://arxiv.org/abs/2508.06978", 1],
    ["Song, Y., Song, Y., Pfister, T., y Yoon, J. (2026). PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing. COLM 2026.", "arXiv:2604.05018", "https://arxiv.org/abs/2604.05018", 1],
    ["Zhang, T., y otros (2025). 70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11). NeurIPS 2025.", "arXiv:2504.11651", "https://arxiv.org/abs/2504.11651", 1],
    ["Svirschevski, R., y otros (2024). SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices.", "arXiv:2406.02532", "https://arxiv.org/abs/2406.02532", 1],
    ["Chen, Z., y otros (2024). Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding.", "arXiv:2402.12374", "https://arxiv.org/abs/2402.12374", 1],
    ["Kayyam, A. (2026). Sticky Routing: Training MoE Models for Memory-Efficient Inference.", "arXiv:2607.08780", "https://arxiv.org/abs/2607.08780", 1],
    ["Zhang, X., y otros (2026). CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE.", "arXiv:2611.28550", "https://arxiv.org/abs/2611.28550", 1],
    ["ModelTC. Wan2.2-Lightning. Adaptadores de cuatro pasos.", "github.com/ModelTC/Wan2.2-Lightning", "https://github.com/ModelTC/Wan2.2-Lightning", 0],
    ["Gao, B., y otros (2024). Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention. USENIX ATC 2024.", "arXiv:2403.19708", "https://arxiv.org/abs/2403.19708", 1],
    ["Shkolnikov, Y. P. (2026). Agent Memory Below the Prompt: Persistent Q4 KV Cache for Multi-Agent LLM Inference on Edge Devices.", "arXiv:2603.04428", "https://arxiv.org/abs/2603.04428", 1],
    ["Packer, C., y otros (2023). MemGPT: Towards LLMs as Operating Systems.", "arXiv:2310.08560", "https://arxiv.org/abs/2310.08560", 1],
    ["Rasmussen, P., y otros (2025). Zep: A Temporal Knowledge Graph Architecture for Agent Memory.", "arXiv:2501.13956", "https://arxiv.org/abs/2501.13956", 1],
    ["Wu, C., y otros (2025). Qwen-Image Technical Report.", "arXiv:2508.02324", "https://arxiv.org/abs/2508.02324", 1],
    ["Radford, A., y otros (2022). Robust Speech Recognition via Large-Scale Weak Supervision. ICML 2023.", "arXiv:2212.04356", "https://arxiv.org/abs/2212.04356", 1],
    ["FUTO (2024). whisper-acft: Finetuning Whisper for dynamic audio context robustness. Programa y modelos.", "github.com/futo-org/whisper-acft", "https://github.com/futo-org/whisper-acft", 1],
    ["Wang, R., Xu, Z., y Lin, F. X. (2024). WhisperFlow: Speech Foundation Models in Real Time.", "arXiv:2412.11272", "https://arxiv.org/abs/2412.11272", 1],
    ["Lee, H., y otros (2026). NPUsper: Eliminating Redundant Computation for Real-Time Whisper on Mobile NPUs.", "arXiv:2607.01108", "https://arxiv.org/abs/2607.01108", 1],
    ["SYSTRAN. faster-whisper. Programa.", "github.com/SYSTRAN/faster-whisper", "https://github.com/SYSTRAN/faster-whisper", 0],
    ["Z.ai. GLM-4.7-Flash, en GGUF de Unsloth. Archivo usado.", "huggingface.co/unsloth/GLM-4.7-Flash-GGUF", "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF", 0],
    ["Qwen. Qwen3.6-35B-A3B, en GGUF de bartowski. Archivo usado.", "huggingface.co/bartowski", "https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", 0],
    ["Qwen. Qwen3-Next-80B-A3B-Instruct, en GGUF. Archivo usado.", "huggingface.co/Qwen", "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF", 0],
    ["niko1221. Strata. Programa.", "github.com/niko1221/strata", "https://github.com/niko1221/strata", 0]];

  function print() {
    const name = document.title, shut = [...document.querySelectorAll("#paper details:not([open])")];
    document.title = "KiboEngine - Informe de investigacion";
    for (const d of shut) d.open = true;
    window.print();
    for (const d of shut) d.open = false;
    document.title = name;
  }

  let ready;
  async function open() {
    const root = document.getElementById("paper");
    try {
      const [page, data] = await Promise.all(["/investigacion.html", "/investigacion.json"].map(p => fetch(p).then(r => { if (!r.ok) throw Error(); return r; })));
      const words = await page.text(), numbers = await data.json();
      root.innerHTML = words;  // archivo propio de la aplicación, sin datos del usuario
      tip = html("div", {id: "paper-tip", hidden: true}); root.append(tip);
      count = 0;
      const places = [...root.querySelectorAll("figure")].map(f => f.id);
      architecture(); long(); plan(); timeline(); flowVideo(); charts(numbers);
      places.forEach((id, i) => { document.querySelector(`#${id} figcaption b`).textContent = `Figura ${i + 1}. `; });
      const jump = to => to.scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
      for (const a of root.querySelectorAll("a[data-fig]")) {
        const to = document.getElementById(a.dataset.fig);
        a.textContent = `figura ${places.indexOf(a.dataset.fig) + 1}`; a.href = `#${a.dataset.fig}`;
        a.onclick = e => { e.preventDefault(); jump(to); };
      }
      root.querySelector("#refs").append(...REFS.map(([t, name, url, brief], i) => html("li", {id: `r${i + 1}`}, `${t} `, html("a", {href: url, target: "_blank", rel: "noopener"}, name), brief ? " (resumen)" : "")));
      root.querySelector("#paper-index").append(...[...root.querySelectorAll("article > section")].map(s => { const b = html("button", {type: "button"}, s.querySelector("h2").textContent); b.onclick = () => jump(s); return b; }));
      for (const a of root.querySelectorAll('a[href^="#r"]')) a.onclick = e => { e.preventDefault(); jump(root.querySelector(a.getAttribute("href"))); };
      root.querySelector("#paper-print").onclick = print;
    } catch { root.textContent = "No se pudo abrir el informe. Cierra KiboEngine del todo y vuelve a abrirlo."; ready = null; }
  }
  return {open: () => ready ||= open()};
})();
