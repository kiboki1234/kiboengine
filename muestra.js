"use strict";
// Recorrido por la aplicación, resultados y animación del núcleo.
{
const $ = id => document.getElementById(id), calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const seen = (node, act, options = {}) => new IntersectionObserver(all => act(all.at(-1).isIntersecting), options).observe(node);
const press = (group, act) => [...group.children].forEach((b, i, all) => b.onclick = () => { all.forEach(o => o.setAttribute("aria-pressed", o === b)); act(i); });

/* Recorrido */
{
  const reel = $("reel"), slides = [...reel.children], films = slides.map(s => s.querySelector("video")), play = $("reel-play");
  let now = -1, auto = !calm, near = false, still;
  const tabs = slides.map((s, i) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = s.querySelector("h3").textContent; b.append(document.createElement("i"));
    b.onclick = () => go(i); $("tabs").append(b); return b;
  });
  const go = i => reel.scrollTo({left: slides[i].offsetLeft - reel.offsetLeft - (reel.clientWidth - slides[i].offsetWidth) / 2, behavior: calm ? "auto" : "smooth"});
  const run = () => films.forEach((f, i) => { if (i === now && near && auto) f.play().catch(() => {}); else f.pause(); });
  const pick = i => {
    if (i === now) return;
    now = i; slides.forEach((s, k) => s.classList.toggle("on", k === i));
    tabs.forEach((b, k) => { b.setAttribute("aria-current", k === i); b.lastChild.style.transform = ""; });
    const row = $("tabs"), b = tabs[i]; row.scrollTo({left: b.offsetLeft - row.offsetLeft - (row.clientWidth - b.offsetWidth) / 2, behavior: calm ? "auto" : "smooth"});
    films[i].currentTime = 0; films[(i + 1) % films.length].preload = near ? "auto" : "none"; run();
  };
  const middle = () => { const x = reel.scrollLeft + reel.clientWidth / 2; return slides.reduce((best, s, i) => { const d = Math.abs(s.offsetLeft - reel.offsetLeft + s.offsetWidth / 2 - x); return d < best[0] ? [d, i] : best; }, [1e9, 0])[1]; };
  reel.addEventListener("scroll", () => { clearTimeout(still); still = setTimeout(() => pick(middle()), 90); }, {passive: true});
  reel.onkeydown = e => { const d = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (d) { e.preventDefault(); go((now + d + slides.length) % slides.length); } };
  films.forEach((f, i) => {
    f.controls = false; f.onclick = () => i === now ? play.click() : go(i);
    f.ontimeupdate = () => { if (i === now && f.duration) tabs[i].lastChild.style.transform = `scaleX(${f.currentTime / f.duration})`; };
    f.onended = () => { if (i === now && auto) setTimeout(() => i === now && auto && go((i + 1) % slides.length), 700); };
  });
  const label = () => play.textContent = auto ? "Pausar" : "Reproducir";
  play.onclick = () => { auto = !auto; label(); if (auto && films[now].ended) films[now].currentTime = 0; run(); };
  label(); seen(reel, v => { near = v; if (now < 0) pick(0); run(); }, {threshold: .35}); pick(0);
}

/* Objetos 3D */
{
  const canvas = $("solid"), say = $("solid-say"), box = canvas.parentElement;
  const things = [
    {file: "3d/dragon.bin", skin: "3d/dragon.webp", from: "3d/dragon-foto.jpg", alt: "Imagen de partida: un dragón rosa de dibujos", label: "Dragón de dibujos en 3D. Gira con las flechas del teclado.", turn: .45, text: "TripoSG tardó <b>187 segundos</b>, con el color incluido. La parte de atrás la inventa y suele salir peor."},
    {file: "3d/casa.bin", from: "3d/casa-foto.jpg", alt: "Imagen de partida: una casa de madera con tejado rojo", label: "Casa en 3D, sin color. Gira con las flechas del teclado.", turn: .6, text: "TripoSG tardó <b>222 segundos</b>. Aquí solo se le pidió la forma, por eso no tiene color."},
  ];
  const VERT = "attribute vec3 p,n;attribute vec2 t;uniform mat4 m;uniform mat3 r;varying vec3 vn;varying vec2 vt;void main(){gl_Position=m*vec4(p,1.);vn=r*n;vt=t;}";
  const FRAG = "precision mediump float;varying vec3 vn;varying vec2 vt;uniform sampler2D s;uniform float k;void main(){vec3 n=normalize(vn);float d=.62+.44*max(dot(n,normalize(vec3(.4,.7,.8))),0.)+.12*max(dot(n,normalize(vec3(-.8,.1,.3))),0.);vec3 c=mix(vec3(.80,.76,.70)*(d*1.5-.68),texture2D(s,vt).rgb*min(d,1.08),k);gl_FragColor=vec4(c,1.);}";
  let gl, program, now = -1, turn = .45, tilt = .12, far = 2.5, spin = !calm, on = false, frame = 0, last = 0, held = false;
  const at = (name, kind = "Uniform") => gl[`get${kind}Location`](program, name);
  const start = () => {
    gl = canvas.getContext("webgl", {antialias: true, alpha: true}); if (!gl) throw Error();
    program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(program, s); }
    gl.linkProgram(program); gl.useProgram(program); gl.enable(gl.DEPTH_TEST);
  };
  const load = async thing => {
    const [data, skin] = await Promise.all([fetch(thing.file).then(a => { if (!a.ok) throw Error(); return a.arrayBuffer(); }), thing.skin && new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = thing.skin; })]);
    const v = new DataView(data), many = v.getUint32(4, true), count = v.getUint32(8, true), low = [0, 1, 2].map(k => v.getFloat32(12 + 4 * k, true)), high = [0, 1, 2].map(k => v.getFloat32(24 + 4 * k, true));
    let o = 36; const raw = new Uint16Array(data, o, many * 3), p = new Float32Array(many * 3); o += many * 6;
    for (let i = 0; i < p.length; i++) p[i] = low[i % 3] + raw[i] / 65535 * (high[i % 3] - low[i % 3]);
    const t = new Uint16Array(data, o, many * 2); o += many * 4;
    const n = new Int8Array(data, o, many * 3); o += many * 3 + many * 3 % 2;
    const i = new Uint16Array(data, o, count), put = (kind, what) => { const b = gl.createBuffer(); gl.bindBuffer(kind, b); gl.bufferData(kind, what, gl.STATIC_DRAW); return b; };
    Object.assign(thing, {count, mid: low.map((x, k) => (x + high[k]) / 2), size: Math.hypot(...low.map((x, k) => (high[k] - x) / 2)), p: put(gl.ARRAY_BUFFER, p), t: put(gl.ARRAY_BUFFER, t), n: put(gl.ARRAY_BUFFER, n), i: put(gl.ELEMENT_ARRAY_BUFFER, i)});
    thing.image = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, thing.image);
    if (skin) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, skin); else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array(3));
    for (const [k, x] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, x);
  };
  const draw = time => {
    frame = 0; const a = things[now]; if (!a?.count) return;
    if (spin && !held && on) turn += Math.min(50, time - last || 16) * .00045; last = time;
    const q = Math.min(2, devicePixelRatio), w = canvas.clientWidth * q | 0, h = canvas.clientHeight * q | 0;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    for (const [name, buffer, n, type, norm] of [["p", a.p, 3, gl.FLOAT, false], ["t", a.t, 2, gl.UNSIGNED_SHORT, true], ["n", a.n, 3, gl.BYTE, true]]) { const l = at(name, "Attrib"); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, type, norm, 0, 0); }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, a.i); gl.bindTexture(gl.TEXTURE_2D, a.image); gl.uniform1f(at("k"), a.skin ? 1 : 0);
    const cy = Math.cos(turn), sy = Math.sin(turn), cx = Math.cos(tilt), sx = Math.sin(tilt), r = [cy, sx * sy, -cx * sy, 0, cx, sx, sy, -sx * cy, cx * cy];
    const s = 1 / a.size, f = 2.4 * Math.min(1, w / h), near = .05, end = 20, z = (end + near) / (near - end), y = 2 * end * near / (near - end);
    const g = [0, 1, 2].map(k => -(r[k] * a.mid[0] + r[3 + k] * a.mid[1] + r[6 + k] * a.mid[2]) * s), m = [], depth = g[2] - far;
    for (let c = 0; c < 3; c++) m.push(f * h / w * r[3 * c] * s, f * r[3 * c + 1] * s, z * r[3 * c + 2] * s, -r[3 * c + 2] * s);
    m.push(f * h / w * g[0], f * g[1], z * depth + y, -depth);
    gl.uniformMatrix4fv(at("m"), false, m); gl.uniformMatrix3fv(at("r"), false, r); gl.drawElements(gl.TRIANGLES, a.count, gl.UNSIGNED_SHORT, 0);
    if (spin && !held && on) again();
  };
  const again = () => { frame ||= requestAnimationFrame(draw); };
  const show = async i => {
    const a = things[i]; now = i; turn = a.turn; canvas.setAttribute("aria-label", a.label); $("about").innerHTML = a.text; $("from").src = a.from; $("from").alt = a.alt;
    if (!on && !gl) return;
    try { if (!gl) start(); if (!a.count) { say.textContent = "Cargando"; await (a.wait ||= load(a)); } say.textContent = "Arrastra para girarlo"; again(); }
    catch { say.textContent = "Este navegador no pudo mostrar el objeto en 3D"; }
  };
  canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); held = true; spin = false; };
  canvas.onpointermove = e => { if (!held) return; turn += e.movementX * .009; if (e.pointerType === "mouse") tilt = Math.max(-1.4, Math.min(1.4, tilt + e.movementY * .009)); again(); };
  canvas.onpointerup = canvas.onpointercancel = () => { held = false; };
  const zoom = k => { far = Math.max(1.5, Math.min(5, far * k)); again(); };
  $("near").onclick = () => zoom(.84); $("far").onclick = () => zoom(1.19);
  canvas.onkeydown = e => { const d = {ArrowLeft: [-.16, 0], ArrowRight: [.16, 0], ArrowUp: [0, -.12], ArrowDown: [0, .12]}[e.key]; if (!d) return; e.preventDefault(); spin = false; turn += d[0]; tilt = Math.max(-1.4, Math.min(1.4, tilt + d[1])); again(); };
  press($("solids"), show); addEventListener("resize", again); show(0);
  seen(box, v => { on = v; if (v) things[now].count ? again() : show(now); }, {rootMargin: "300px"});
}

/* Vídeos */
{
  const film = $("film"), clips = [["tren", "Un tren cruza un puente de piedra en los Alpes. Wan 2.2 A14B creó estos 5 segundos en <b>19 minutos</b>, con 2,8 GiB de RAM."], ["cohete", "«Cohete hiperrealista llegando a la luna con una toma viendo a la tierra». Wan 2.2 A14B creó dos escenas, 10 segundos en total, en <b>38 minutos</b>."]];
  const show = (i, start) => { const [name, text] = clips[i]; $("film-say").innerHTML = text; if (!start) return; film.poster = `img/${name}.jpg`; film.src = `img/${name}.mp4`; film.play().catch(() => {}); };
  show(0); press($("films"), i => show(i, true));
  let first = true; if (!calm) seen(film, v => { if (v && first) { first = false; film.play().catch(() => {}); } else if (!v) film.pause(); }, {threshold: .5});
}

/* Texto y agente */
if (!calm) {
  const box = $("typed"), full = box.textContent, lines = [...$("trace").children];
  const text = document.createTextNode(""), mark = document.createElement("i"), rest = document.createElement("span"); rest.className = "rest"; rest.setAttribute("aria-hidden", "true"); rest.textContent = full;
  box.setAttribute("aria-label", full); box.replaceChildren(text, mark, rest);
  let begun = 0;
  const step = time => { begun ||= time; const n = Math.min(full.length, (time - begun) * 37 / 1000 | 0); text.data = full.slice(0, n); rest.textContent = full.slice(n); if (n < full.length) requestAnimationFrame(step); else mark.remove(); };
  let typing = false; seen(box, v => { if (v && !typing) { typing = true; requestAnimationFrame(step); } }, {threshold: .3});
  lines.forEach(l => l.classList.add("wait"));
  let going = false; seen($("trace"), v => { if (v && !going) { going = true; lines.forEach((l, i) => setTimeout(() => l.classList.remove("wait"), 500 + i * 1300)); } }, {threshold: .4});
}

/* Núcleo: todo depende del instante t, así se puede saltar a cualquier punto */
{
  const canvas = $("core"), c = canvas.getContext("2d"), beats = [...$("beats").querySelectorAll("button")], play = $("core-play"), line = $("core-text");
  const COLOR = {gpu: "#5aa9f5", ram: "#4ccb90", ssd: "#ffb03b"}, WORDS = ["La", "Luna", "es", "un", "satélite", "natural"];
  let wide, high, L, N, at = 0, before = 0, on = false, playing = !calm, frame = 0, plan, size, mark = "";
  const ease = x => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); }, part = (x, a, b) => Math.max(0, Math.min(1, (x - a) / (b - a)));
  const mixer = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

  // Qué expertos elige cada palabra en cada capa y dónde están
  const build = () => {
    plan = WORDS.map((_, w) => Array.from({length: L}, (_, l) => {
      const next = mixer(97 * w + 13 * l + 5), free = Array.from({length: N}, (_, i) => i), take = () => free.splice(next() * free.length | 0, 1)[0];
      const from = l === 0 ? ["gpu", "ram", "ssd", "ssd"] : next() < .35 ? ["gpu", "ram", "early", "ssd"] : ["gpu", "ram", "early", "early"];
      return from.map((home, k) => ({e: take(), home, k, cell: next()}));
    }));
    const t = []; let now = 0;
    WORDS.forEach((_, w) => {
      const first = w === 0, IN = first ? 1.9 : .5, OUT = first ? 1.9 : .9; t.push({w, kind: "in", a: now, b: now += IN});
      for (let l = 0; l < L; l++) t.push({w, l, kind: "layer", a: now, b: now += first ? (l ? 1.9 : 9) : .62});
      t.push({w, kind: "out", a: now, b: now += OUT});
    });
    plan.time = t; plan.end = now + 1.6;
  };
  const fit = () => {
    const q = Math.min(2, devicePixelRatio); wide = canvas.clientWidth; high = canvas.clientHeight; canvas.width = wide * q; canvas.height = high * q; c.setTransform(q, 0, 0, q, 0, 0);
    const small = wide < 640, l = small ? 4 : 6, n = small ? 8 : 10; if (l !== L) { L = l; N = n; build(); }
    const top = 44, deep = high * (small ? .6 : .62), side = small ? 34 : 128, r = small ? 9 : 11.5;
    const x = k => side + (wide - 2 * side) * (k + .5) / L, y = e => top + (deep - top) * (e + .5) / N;
    // Tres cajas: la tarjeta, la RAM y el SSD, con casillas
    const gap = small ? 12 : 22, room = wide - 2 * gap, part = small ? [.2, .32, .48] : [.16, .28, .56], boxTop = deep + (small ? 66 : 62), boxHigh = high - boxTop - 2, cell = small ? 11 : 14, step = cell + (small ? 4 : 5);
    let left = 0; const boxes = ["gpu", "ram", "ssd"].map((name, i) => {
      const w = room * part[i], pad = small ? 9 : 14, cols = Math.floor((w - 2 * pad + step - cell) / step), rows = Math.floor((boxHigh - 2 * pad + step - cell) / step), b = {name, x: left, y: boxTop, w, h: boxHigh, cols, rows, px: left + (w - cols * step + step - cell) / 2, py: boxTop + (boxHigh - rows * step + step - cell) / 2}; left += w + gap; return b;
    });
    size = {small, x, y, r, side, top, deep, cell, step, boxes: Object.fromEntries(boxes.map(b => [b.name, b]))};
  };
  const slot = (home, n) => { const b = size.boxes[home], k = Math.floor(n * b.cols * b.rows); return [b.px + k % b.cols * size.step + size.cell / 2, b.py + Math.floor(k / b.cols) * size.step + size.cell / 2]; };
  const dot = (x, y, r, fill) => { c.beginPath(); c.arc(x, y, r, 0, 7); c.fillStyle = fill; c.fill(); };
  const block = (x, y, s, fill, alpha = 1) => { c.globalAlpha = alpha; c.fillStyle = fill; c.beginPath(); c.roundRect(x - s / 2, y - s / 2, s, s, s * .24); c.fill(); c.globalAlpha = 1; };
  const travel = (a, b, k) => { const u = 1 - k, mx = (a[0] + b[0]) / 2, my = Math.min(a[1], b[1]) + Math.abs(a[1] - b[1]) * .55, p = (u2, v) => [u * u * a[0] + 2 * u * k * mx + k * k * b[0], u * u * a[1] + 2 * u * k * my + k * k * b[1]]; return p(); };
  const move = (a, b, k, color) => { if (k <= 0 || k >= 1) return; for (let i = 4; i; i--) { const p = travel(a, b, ease(Math.max(0, k - i * .035))); block(...p, size.cell * (1 - i * .13), color, .32 - i * .06); } block(...travel(a, b, ease(k)), size.cell + 2, color); };
  const word = (text, x, y, lit, align = "center") => { c.font = `700 ${size.small ? 15 : 19}px Figtree,sans-serif`; c.textAlign = align; c.textBaseline = "middle"; c.fillStyle = lit ? "#ffb03b" : "#f1f1f1"; c.fillText(text, x, y); };

  const draw = () => {
    c.clearRect(0, 0, wide, high); const {x, y, r, boxes, small, side, top, deep} = size;
    const t = at % plan.end, k = plan.time.findIndex(s => t < s.b), s = plan.time[k < 0 ? plan.time.length - 1 : k], u = k < 0 ? 1 : part(t, s.a, s.b), W = plan[s.w], here = s.kind === "in" ? -1 : s.kind === "out" ? L : s.l, slow = s.w === 0, mid = (top + deep) / 2;
    const inX = small ? 2 : 0, doneWords = WORDS.slice(0, s.w), entry = s.w ? WORDS[s.w - 1] : "¿Qué es la Luna?";
    // Conexiones de fondo
    c.strokeStyle = "#2b2b2b"; c.lineWidth = 1; c.beginPath();
    for (let l = 0; l < L - 1; l++) for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) { c.moveTo(x(l) + r, y(a)); c.lineTo(x(l + 1) - r, y(b)); }
    for (let a = 0; a < N; a++) { c.moveTo(side - (small ? 22 : 8), mid); c.lineTo(x(0) - r, y(a)); c.moveTo(x(L - 1) + r, y(a)); c.lineTo(wide - side + (small ? 22 : 8), mid); }
    c.stroke();
    // Cuándo queda calculado cada experto elegido, de 0 a 1 dentro de su capa
    const ready = m => m.home === "gpu" ? .3 : m.home === "ram" ? .38 : m.home === "early" ? .44 : .6 + .1 * (m.k - 2);
    const state = (l, m) => l < here ? 1 : l > here ? 0 : part(u, ready(m), ready(m) + .07);
    // Señales: de la entrada a la primera capa, de capa a capa y a la salida
    const link = (ax, ay, bx, by, grow, glow) => { if (grow <= 0) return; c.strokeStyle = `rgba(255,176,59,${glow})`; c.lineWidth = small ? 1.3 : 1.8; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ax + (bx - ax) * grow, ay + (by - ay) * grow); c.stroke(); };
    for (let l = 0; l <= L; l++) {
      if (l > here) break;
      const grow = l === 0 ? (here > 0 ? 1 : here < 0 ? 0 : part(u, 0, .12)) : l < here ? 1 : part(u, 0, l === L ? .45 : .12), glow = here - l > 1 ? .3 : .6;
      const a = l ? W[l - 1].map(m => [x(l - 1) + r, y(m.e)]) : [[side - (small ? 22 : 8), mid]], b = l < L ? W[l].map(m => [x(l) - r, y(m.e)]) : [[wide - side + (small ? 22 : 8), mid]];
      for (const p of a) for (const q of b) link(...p, ...q, ease(grow), glow);
    }
    // Cajas de memoria
    const name = {gpu: small ? "Tarjeta" : "Tarjeta gráfica", ram: "RAM", ssd: small ? "SSD" : "SSD, con el modelo entero"}, tone = {gpu: "#28435c", ram: "#275540", ssd: "#5d4522"};
    for (const b of Object.values(boxes)) {
      c.fillStyle = "#212121"; c.beginPath(); c.roundRect(b.x, b.y, b.w, b.h, small ? 10 : 14); c.fill();
      for (let i = 0; i < b.cols * b.rows; i++) block(b.px + i % b.cols * size.step + size.cell / 2, b.py + Math.floor(i / b.cols) * size.step + size.cell / 2, size.cell, tone[b.name]);
      c.font = `600 ${small ? 14 : 16}px Figtree,sans-serif`; c.textAlign = "left"; c.textBaseline = "alphabetic"; c.fillStyle = COLOR[b.name]; c.fillText(name[b.name], b.x + 2, b.y - 11);
    }
    // Expertos
    for (let l = 0; l < L; l++) for (let e = 0; e < N; e++) { dot(x(l), y(e), r, "#171717"); c.strokeStyle = l === here ? "#7d7d7d" : "#4d4d4d"; c.lineWidth = 1.6; c.stroke(); }
    for (let l = 0; l < L; l++) for (const m of W[l]) {
      const color = COLOR[m.home === "early" ? "ram" : m.home], chosen = l < here ? 1 : l === here ? part(u, .1, .17) : 0, done = state(l, m), px = x(l), py = y(m.e);
      if (chosen > 0) { dot(px, py, r, "#171717"); c.strokeStyle = "#fff"; c.globalAlpha = l < here ? .25 : chosen; c.lineWidth = 2.6; c.stroke(); c.globalAlpha = 1; }
      if (done > 0) { dot(px, py, r * (.4 + .6 * ease(done)) * (1 + .22 * Math.sin(Math.PI * done)), color); }
    }
    // Viajes de la capa actual y de la siguiente
    if (here >= 0 && here < L) {
      for (const m of W[here]) {
        const to = [x(here), y(m.e)], r1 = ready(m), home = m.home === "early" ? "ram" : m.home, cell = slot(home, m.cell);
        if (u > .1 && u < r1 + .04) block(...cell, size.cell + 3, COLOR[home]);
        if (m.home === "ssd") { const rest = slot("ram", m.cell); move(cell, rest, part(u, r1 - .26, r1 - .1), COLOR.ssd); if (u >= r1 - .1) block(...rest, size.cell + 2, COLOR.ssd); move(rest, to, part(u, r1 - .1, r1), COLOR.ssd); }
        else move(cell, to, part(u, r1 - .14, r1), COLOR[home]);
      }
      if (here + 1 < L) for (const m of W[here + 1]) if (m.home === "early") {
        const from = slot("ssd", m.cell), to = slot("ram", m.cell), g = part(u, .72 + .05 * (m.k - 2), .93), see = part(u, .7, .74);
        if (see > 0) { c.setLineDash([3, 4]); c.strokeStyle = COLOR.ssd; c.lineWidth = 2; c.globalAlpha = see; c.beginPath(); c.arc(x(here + 1), y(m.e), r + 3, 0, 7); c.stroke(); c.setLineDash([]); c.globalAlpha = 1; block(...from, size.cell + 3, COLOR.ssd); }
        move(from, to, g, COLOR.ssd); if (g >= 1) block(...to, size.cell + 2, COLOR.ram);
      }
    }
    // Números de capa, entrada y salida
    c.font = `500 ${small ? 13 : 15}px Figtree,sans-serif`; c.textAlign = "center"; c.textBaseline = "middle";
    for (let l = 0; l < L; l++) { c.fillStyle = l === here ? "#fff" : "#9d9d9d"; c.fillText(small ? (l === L - 1 ? "36" : `${l + 1}`) : `Capa ${l === L - 1 ? 36 : l + 1}`, x(l), 18); }
    c.fillStyle = "#9d9d9d"; c.fillText("···", (x(L - 2) + x(L - 1)) / 2, 18);
    if (!small) {
      const words = entry.split(" "), rows = words.length > 2 ? ["¿Qué es", "la Luna?"] : [entry]; rows.forEach((w, i) => word(w, inX, mid + (i - (rows.length - 1) / 2) * 25, s.kind === "in", "left"));
      if (s.kind === "out" && u > .45) word(WORDS[s.w], wide, mid, true, "right");
    } else { dot(8, mid, 5, s.kind === "in" ? "#ffb03b" : "#777"); dot(wide - 8, mid, 5, s.kind === "out" && u > .45 ? "#ffb03b" : "#777"); }
    // Texto y pasos
    const out = s.kind === "out" && u > .45 ? WORDS[s.w] : "", html = `<span>¿Qué es la Luna?</span> ${doneWords.join(" ")} ${out ? `<b>${out}</b>` : ""}`;
    if (html !== mark) line.innerHTML = mark = html;
    const beat = s.kind === "in" ? 0 : s.kind === "out" ? 5 : !slow ? -1 : u < .17 ? 1 : u < .44 && here === 0 ? 2 : u < .45 ? 2 : u < .71 ? (here === 0 || W[here].some(m => m.home === "ssd") ? 3 : 2) : here < L - 1 ? 4 : 3;
    beats.forEach((b, i) => i === beat ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"));
  };
  const tick = time => { frame = 0; if (playing && on) { at += Math.min(.05, (time - before) / 1000 || 0); before = time; draw(); again(); } };
  const again = () => { if (!frame) frame = requestAnimationFrame(tick); };
  const label = () => play.textContent = playing ? "Pausar" : "Reproducir";
  play.onclick = () => { playing = !playing; before = performance.now(); label(); again(); };
  beats.forEach((b, i) => b.onclick = () => { const first = plan.time[1], long = first.b - first.a, out = plan.time.find(s => s.kind === "out"); at = [0, first.a, first.a + .17 * long, first.a + .44 * long, first.a + .7 * long, out.a][i] + (playing ? .01 : [.9, .16 * long, .15 * long, .2 * long, .16 * long, 1.4][i]); before = performance.now(); draw(); });
  new ResizeObserver(() => { fit(); draw(); }).observe(canvas); fit(); if (calm) at = plan.time[1].a + 5.2; draw(); label(); document.fonts?.ready.then(draw);
  seen(canvas, v => { on = v; before = performance.now(); if (v) again(); }, {threshold: .15});
}
}
