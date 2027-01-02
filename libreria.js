"use strict";
// Tarjetas de la librería: el código se escribe y la acción reproduce una prueba real.
{
const $ = id => document.getElementById(id), calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const make = (tag, kind = "", text = "") => { const n = document.createElement(tag); if (kind) n.className = kind; n.textContent = text; return n; };
const safe = t => t.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const es = (v, d) => v.toFixed(d).replace(".", ",").replace(/\B(?=(\d{3})+(?!\d))/g, ".");
const gone = Symbol();

/* Luces del fondo: los puntos de la portada, con tres focos que se mueven despacio */
let boost = 0;
{
  const canvas = $("lights"), c = canvas.getContext("2d"), LAMPS = [[255, 176, 59], [76, 203, 144], [70, 150, 245]];
  let on = false, last = 0, w, h;
  const draw = time => {
    const t = time / 1000, step = 28, reach = Math.max(260, Math.min(430, w * .36)), at = [[.2 + .16 * Math.sin(t * .17), .3 + .2 * Math.cos(t * .21)], [.55 + .2 * Math.cos(t * .13), .78 + .14 * Math.sin(t * .19)], [.85 + .1 * Math.sin(t * .15 + 2), .32 + .24 * Math.cos(t * .12 + 1)]].map(([x, y]) => [x * w, y * h]);
    c.clearRect(0, 0, w, h);
    for (let y = step / 2; y < h; y += step) for (let x = step / 2; x < w; x += step) {
      let best = 0, lamp = 0; at.forEach(([a, b], i) => { const d = 1 - Math.hypot(x - a, y - b) / reach; if (d > best) { best = d; lamp = i; } });
      const k = best * best * (3 - 2 * best), twinkle = .75 + .25 * Math.sin(t * 1.3 + x * .7 + y * 1.9), [r, g, b] = LAMPS[lamp];
      c.fillStyle = k > .02 ? `rgba(${r},${g},${b},${Math.min(.95, .1 + k * .85 * twinkle * (1 + boost * .35))})` : "rgba(255,255,255,.08)";
      c.beginPath(); c.arc(x, y, 2 + k * 8.5, 0, 7); c.fill();
    }
  };
  const fit = () => { w = canvas.clientWidth; h = canvas.clientHeight; canvas.width = w; canvas.height = h; draw(last || 4000); };
  const loop = time => { if (!on) return; if (time - last > 48) { last = time; boost *= .95; draw(time); } requestAnimationFrame(loop); };
  new ResizeObserver(fit).observe(canvas); fit();
  if (!calm) new IntersectionObserver(all => { const was = on; on = all.at(-1).isIntersecting; if (on && !was) requestAnimationFrame(loop); }).observe($("libreria"));
}

/* Código con color */
const WORDS = /("""[\s\S]*?"""|"[^"]*")|\b(from|import|with|as|for|in|def|return)\b|\b([A-Za-z_]\w*)(?=\()/g;
const paint = code => { const out = []; let at = 0; for (const m of code.matchAll(WORDS)) { if (m.index > at) out.push(["", code.slice(at, m.index)]); out.push([m[1] ? "s" : m[2] ? "k" : "f", m[0]]); at = m.index + m[0].length; } out.push(["", code.slice(at)]); return out; };
const show = (box, tokens, n) => {
  let left = n, html = "", rest = "";
  for (const [kind, text] of tokens) { const a = text.slice(0, Math.max(0, left)), b = text.slice(a.length); left -= text.length; if (a) html += kind ? `<span class="${kind}">${safe(a)}</span>` : safe(a); rest += b; }
  box.innerHTML = rest ? `${html}<i class="c"></i><span class="n">${safe(rest)}</span>` : html;
};

/* Acciones. «u» da esperas que se cortan si la tarjeta vuelve a empezar */
const add = (box, ...nodes) => { box.append(...nodes); return nodes[0]; };
const appear = async (u, box, node) => { node.classList.add("off"); add(box, node); await u.wait(30); node.classList.remove("off"); return node; };
const PRICES = ["1.70", "1.50", "1.00", "0.80", "3.70", "1.10", "1.80", "0.85", "1.70", "1.10", "1.30", "0.75", "1.10", "2.05", "0.80", "0.90", "0.75", null, "13", null];
const ALONE = [8, 19.4, 29.2, 38.5, 47.6, 58.8, 69.2, 78.2, 89.6, 103, 115.5, 129.8, 143.9, 156.6, 170.6, 184.9, 199.4, 209.9, 219.9, 229.3];
const JOINT = i => i < 6 ? 34.5 : i < 12 ? 75 : i < 18 ? 120.7 : 135.6;
const WAVE = [0, .17, .92, 1, .48, .54, .77, .76, .19, .08, 0, 0, .78, .72, .41, .56, .75, .82, .63, .74, .77, .88, .15, .79, .85, .74, .47, .65, .34, .41, .35, .55, .23, .45, .28, .26, .26, .52, .26, .12, .1, 0, 0, .77, .9, .5, .47, .52, .36, .64, .57, .57, .57, .67, .54, .9, .41, .49, .23, .3, .45, .57, .53, .19, .36, .32, .15, .03, 0, 0, 0, 0];
const sound = new Audio(); sound.preload = "none"; sound.src = "lib/aviso.mp3";

const ACTS = {
  async charla(box, u) {
    for (const [ask, say] of [["¿Cuál es la capital de Ecuador?", "La capital de Ecuador es Quito."], ["¿Y la de Perú?", "La capital de Perú es Lima."]]) {
      await appear(u, box, make("p", "bub me", ask)); await u.wait(600);
      const line = add(box, make("p", "bub")); await u.type(line, say, 24); await u.wait(500);
    }
  },
  async funcion(box, u) {
    const grid = add(box, make("div", "calls"));
    for (const [what, price, top] of [["café", 9.4], ["cacao", 12.5, true]]) {
      const code = make("code"), lane = make("div", "lane"), bar = make("i", top ? "top" : ""), text = make("b"); lane.append(bar, text); grid.append(code, lane);
      await u.type(code, `precio("${what}")`, 26); await u.wait(350); bar.style.width = `${price / 12.5 * 52}%`; await u.count(text, price, 700, v => `${es(v, 1)} $`); await u.wait(250);
    }
    const line = add(box, make("p", "say2")); await u.type(line, "El cacao cuesta más por kilo. El café cuesta 9.4 dólares por kilo y el cacao cuesta 12.5 dólares por kilo.", 55);
  },
  async foto(box, u) {
    const look = add(box, make("div", "look")), pic = make("div", "pic"), img = make("img"), ray = make("i", "ray"), line = make("p", "say2"); img.src = "lib/ventas.webp"; img.alt = "Gráfico de ventas: enero 120, febrero 310 y marzo 245"; img.width = 800; img.height = 512; line.style.margin = 0;
    pic.append(img, ray); look.append(pic, line); await u.wait(300);
    if (!u.fast) { for (let i = 0; i < 2; i++) await u.stop(ray.animate([{left: "-40%"}, {left: "105%"}], {duration: 1000, easing: "ease-in-out"}).finished); }
    await appear(u, pic, make("i", "box")); await u.type(line, "Febrero vendió más con 310 unidades.", 26);
  },
  async tabla(box, u) {
    const one = add(box, make("div", "sql")); await u.type(one, "SELECT SUM(monto) … WHERE mes='enero'", 60); await u.wait(400); one.classList.add("bad"); one.textContent += "\n"; add(one, make("div", "", "No existe la columna «monto». Hay: fecha, concepto, importe")); await u.wait(1100);
    const two = add(box, make("div", "sql")); await u.type(two, "SELECT SUM(importe) … WHERE strftime('%m', fecha)='01'", 60); await u.wait(300);
    const cells = add(box, make("div", "cells")), sum = add(box, make("div", "sum", "0,00")); let total = 0;
    const days = Array.from({length: 31}, () => add(cells, make("i")));
    for (let i = 0; i < 31; i++) { total += 7.35 + 1.17 * (i + 12); days[i].classList.add("on"); sum.textContent = es(total, 2); await u.wait(55); }
  },
  async permiso(box, u) {
    const doc = add(box, make("div", "doc")), old = make("span", "", "850"), head = make("b", "", "contrato-bodega.txt");
    doc.append(head, "Arrendador: Inmobiliaria Los Ceibos", make("br"), "Canon mensual: ", old, " dólares", make("br"), "Vencimiento: 30 de junio de 2027"); await u.wait(900);
    const bar = await appear(u, box, make("div", "may")), ask = make("span", "", "¿Cambiar 850 por 900?"), yes = make("button", "", "Permitir"), no = make("button", "", "No permitir"); yes.type = no.type = "button"; bar.append(ask, yes, no);
    yes.onclick = () => { const was = make("del", "", "850"), now = make("ins", "", "900"); old.replaceChildren(was, " ", now); bar.replaceChildren(make("span", "", "Cambiado contrato-bodega.txt, 1 vez. Guarda una copia del original.")); setTimeout(() => was.remove(), 1500); };
    no.onclick = () => bar.replaceChildren(make("span", "", "No autorizado. El archivo queda como estaba."));
  },
  async codigo(box, u) {
    const sieve = add(box, make("div", "sieve")), canvas = make("canvas"), side = make("div"), big = make("b", "", "0"), c = canvas.getContext("2d"); canvas.width = canvas.height = 200; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "Los números del 1 al 10.000, con los primos encendidos");
    side.append(big, make("span", "", "números primos entre 1 y 10.000")); sieve.append(canvas, side);
    const prime = n => { if (n < 2) return false; for (let i = 2; i * i <= n; i++) if (n % i === 0) return false; return true; }; let found = 0;
    for (let n = 1; n <= 10000; n++) { const p = prime(n), i = n - 1; found += p; c.fillStyle = p ? "#ffb03b" : "#333"; c.fillRect(i % 100 * 2, (i / 100 | 0) * 2, 2, 2); if (n % 50 === 0) { big.textContent = es(found, 0); await u.wait(13); } }
  },
  async tanda(box, u) {
    const race = add(box, make("div", "race")), row = (name, kind) => { const top = make("div"), time = make("b", "", "0 s"), tags = make("div", `tags ${kind}`); top.append(make("span", "", name), time); race.append(top, tags); return [time, PRICES.map(() => add(tags, make("i")))]; };
    const [t1, a] = row("Juntas, con batch", ""), [t2, b] = row("De una en una", "one"), end = 229.3;
    await u.run(7000, k => { const t = k * end; t1.textContent = `${Math.round(Math.min(t, 135.6))} s`; t2.textContent = `${Math.round(t)} s`; PRICES.forEach((p, i) => { if (t >= JOINT(i) && !a[i].className) { a[i].className = "on"; a[i].textContent = p || "—"; } if (t >= ALONE[i]) b[i].className = "on"; }); });
    await appear(u, race, make("span", "", "Dejó en blanco las dos que no se leían."));
  },
  async web(box, u) {
    const call = add(box, make("div", "sql")); await u.type(call, "buscar_web(\"Loja Ecuador Wikipedia\")", 50); await u.wait(400);
    const page = make("div", "page"), mark = make("mark", "", "fundada el 8 de diciembre de 1548"); const title = make("strong", "", "Loja (Ecuador)"); title.append(make("small", "", "es.wikipedia.org")); page.append(title, "Fue ", mark, ", por Alonso de Mercadillo."); await appear(u, box, page); await u.wait(600); mark.className = "on"; await u.wait(900);
    await u.type(add(box, make("p", "say2")), "La ciudad de Loja, en Ecuador, fue fundada el 8 de diciembre de 1548.", 45);
  },
  async voz(box, u) {
    const wave = add(box, make("div", "wave")), bars = WAVE.map(v => { const i = add(wave, make("i")); i.style.height = `${Math.max(5, v * 100)}%`; return i; }); wave.setAttribute("aria-hidden", "true");
    const line = make("p"), bar = make("div", "may"), play = make("button", "", "Escuchar la voz"); play.type = "button"; bar.append(play); box.append(line, bar);
    const fill = k => bars.forEach((b, i) => b.classList.toggle("on", i < k * bars.length));
    const tick = () => { if (!play.isConnected) return sound.pause(); fill(sound.currentTime / (sound.duration || 7.92)); if (!sound.paused) requestAnimationFrame(tick); };
    play.onclick = () => { if (!sound.paused) return sound.pause(); sound.play().then(() => { u.done = true; tick(); }).catch(() => play.textContent = "No se pudo reproducir"); };
    sound.onplay = () => play.textContent = "Parar"; sound.onpause = () => play.textContent = "Escuchar la voz";
    const text = "Buenos días. El pedido de la bodega llega el martes a las 10 y 30. Marta se encarga de renovar el seguro del camión.";
    await u.run(3800, k => { if (!u.done) fill(k); line.textContent = text.slice(0, Math.round(k * text.length)); });
  },
};

/* Cada tarjeta escribe, ejecuta y queda con su resultado */
const cards = [...document.querySelectorAll("#libreria [data-act]")].map(node => {
  const code = node.querySelector("code"), full = code.textContent, tokens = paint(full), box = node.querySelector(".stage2"), button = node.querySelector(".run");
  const card = {node, turn: 0, ran: false, seen: false}; button.hidden = false;
  card.go = async fast => {
    const turn = ++card.turn; card.ran = true; const check = () => { if (turn !== card.turn) throw gone; };
    const u = {fast, stop: async p => { await p; check(); }, wait: async ms => { if (!fast) await new Promise(r => setTimeout(r, ms)); check(); },
      run: (ms, step) => fast ? (step(1), Promise.resolve()) : new Promise((ok, no) => { let begun; const f = t => { begun ??= t; if (turn !== card.turn) return no(gone); const k = Math.min(1, (t - begun) / ms); step(k); k < 1 ? requestAnimationFrame(f) : ok(); }; requestAnimationFrame(f); }),
      type: (line, text, rate) => u.run(text.length / rate * 1000, k => line.textContent = text.slice(0, Math.round(k * text.length))),
      count: (line, end, ms, as) => u.run(ms, k => line.textContent = as(end * (1 - (1 - k) ** 3)))};
    try {
      box.replaceChildren(); button.disabled = true; button.textContent = "Escribiendo"; node.classList.add("going");
      await u.run(Math.min(4200, full.length / 75 * 1000), k => show(code, tokens, Math.round(k * full.length)));
      await u.wait(250); button.textContent = "Ejecutando"; boost = 1; await ACTS[node.dataset.act](box, u);
    } catch (e) { if (e !== gone) throw e; return; }
    node.classList.remove("going"); button.disabled = false; button.textContent = "Ejecutar";
  };
  button.onclick = () => card.go(false);
  node.onpointermove = e => { const r = node.getBoundingClientRect(); node.style.setProperty("--mx", `${e.clientX - r.left}px`); node.style.setProperty("--my", `${e.clientY - r.top}px`); };
  if (calm) card.go(true); else show(code, tokens, 0), box.replaceChildren();
  return card;
});
// De una en una, en orden, solo las que están a la vista
let busy = false;
const next = async () => { if (busy || calm) return; const card = cards.find(c => c.seen && !c.ran); if (!card) return; busy = true; try { await card.go(false); } finally { busy = false; } next(); };
const eye = new IntersectionObserver(all => { all.forEach(e => cards.find(c => c.node === e.target).seen = e.isIntersecting); next(); }, {threshold: .45});
cards.forEach(c => eye.observe(c.node));

const pip = $("pip"); pip.hidden = !navigator.clipboard; pip.onclick = () => navigator.clipboard.writeText("pip install kiboengine").then(() => { pip.textContent = "Copiado"; setTimeout(() => pip.textContent = "Copiar", 1600); }, () => {});
}
