"use strict";
const $ = s => document.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.filter(k => k !== null && k !== undefined));
  return node;
};
const call = async (path, body, method) => {
  let answer;
  try {
    answer = await fetch(path, body === undefined ? {method: method || "GET"} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  } catch { throw Error("KiboEngine se ha cerrado. Vuelve a abrirlo"); }
  const data = await answer.json();
  if (!answer.ok) throw Error(data.error || "No se pudo completar");
  return data;
};
const number = (v, digits = 1) => v.toLocaleString("es", {maximumFractionDigits: digits});
const duration = s => {
  if (s < 60) return `${Math.max(1, Math.round(s))} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  const h = Math.floor(s / 3600), m = Math.round(s % 3600 / 60);
  return m ? `${h} h ${m} min` : `${h} h`;
};
const confirmed = (text, action) => new Promise(done => {
  const box = $("#confirm");
  box.querySelector("p").textContent = text;
  box.querySelector(".stop").textContent = action;
  box.returnValue = "no";
  box.onclose = () => done(box.returnValue === "yes");
  box.showModal();
});
const store = {get: k => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* solo es una comodidad */ } }};

let opened = false, state = null, models = {installed: [], catalog: []}, page = "", talk = null, answering = null;

/* Tema */
const light = () => document.documentElement.dataset.theme === "claro";
const nameTheme = () => { $("#theme").title = $("#theme").ariaLabel = light() ? "Usar tema oscuro" : "Usar tema claro"; };
const setTheme = name => {
  if (name === "claro") document.documentElement.dataset.theme = "claro"; else delete document.documentElement.dataset.theme;
  store.set("tema", name); nameTheme(); $("#set-theme").value = name;
};
$("#theme").onclick = () => setTheme(light() ? "oscuro" : "claro");
nameTheme();

/* Módulos. Cada uno tiene su submenú: [opción, nombre, página, parte o tipo de modelo]. */
const create = (id, works, kind) => [["crear", "Crear", id], ["galeria", works, id], ["modelos", "Modelos", "models", kind]];
const MODULES = {
  text: [["conversar", "Conversar", "chat"], ["modelos", "Modelos", "models", "texto"]],
  agent: [["tarea", "Tareas", "agent"]],
  image: create("image", "Tus imágenes", "imagen"),
  video: create("video", "Tus vídeos", "video"),
  audio: [["transcribir", "Voz a texto", "audio"], ["leer", "Texto a voz", "speech"], ["modelos", "Modelos", "models", "audio"]],
  shape: create("shape", "Tus modelos 3D", "3d"),
  models: [["mios", "Mis modelos", "models", ""], ["anadir", "Añadir modelos", "models", ""]],
  pc: [["equipo", "Equipo", "pc"], ["medir", "Medir velocidad", "pc"], ["micro", "Experimental", "lab"]],
  paper: [["informe", "Informe", "paper"]],
  settings: [["general", "General", "settings"], ["voz", "Voz y micrófono", "settings"], ["carpetas", "Carpetas", "settings"], ["motor", "Motor", "settings"], ["datos", "Datos y espacio", "settings"]],
};
const lately = {};
let shelfKind = "";
function go(module, tab) {
  if (!MODULES[module]) module = "text";
  const list = MODULES[module], [option, , id, kind] = list.find(t => t[0] === (tab || lately[module])) || list[0];
  lately[module] = option; page = id;
  for (const p of document.querySelectorAll(".page")) { p.hidden = p.id !== id; if (p.id === id) p.dataset.tab = option; }
  for (const p of document.querySelectorAll(`#${id} [data-part]`)) p.hidden = p.dataset.part !== option;
  if (module === "settings" && option === "motor") openTune();
  Settings.open(id === "settings" ? option : "");
  for (const b of document.querySelectorAll("aside nav button")) b.dataset.go === module ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current");
  $("#tabs").hidden = list.length < 2;
  $("#tabs").replaceChildren(...list.map(([key, name]) => {
    const b = el("button", {textContent: name, onclick: () => go(module, key)});
    if (key === option) b.setAttribute("aria-current", "page");
    return b;
  }));
  $("#talks").hidden = module !== "text" && module !== "agent";
  $("#new-talk span").textContent = module === "agent" ? "Nueva tarea" : "Nueva conversación";
  if (opened && (module === "text" || module === "agent")) listTalks();
  store.set("page", `${module}/${option}`);
  if (id === "models") {
    shelfKind = kind;
    for (const v of document.querySelectorAll("#models > [data-view]")) v.hidden = v.dataset.view !== (module === "models" ? option : "mios");
    drawModels();
  }
  if (opened && (id === "models" || id === "pc" || id === "lab" || id === "settings")) refreshModels();
  if (id === "paper") Paper.open();
  if (id === "chat") $("#prompt").focus();
  if (id === "agent") Agent.open();
}
for (const b of document.querySelectorAll("aside nav button")) b.onclick = () => go(b.dataset.go);

/* Texto con formato. Todo se crea como nodos: nada de lo que diga un modelo se interpreta como HTML. */
function inline(text) {
  const out = document.createDocumentFragment(), rule = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*)/g;
  let last = 0;
  for (const m of text.matchAll(rule)) {
    out.append(text.slice(last, m.index));
    const t = m[0];
    out.append(t[0] === "`" ? el("code", {textContent: t.slice(1, -1)}) : t.startsWith("**") ? el("strong", {textContent: t.slice(2, -2)}) : el("em", {textContent: t.slice(1, -1)}));
    last = m.index + t.length;
  }
  out.append(text.slice(last));
  return out;
}
function rich(text) {
  const out = document.createDocumentFragment(), lines = text.split("\n");
  let i = 0;
  const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if ((m = line.match(/^\s*```/))) {
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      i++;
      out.append(el("pre", {}, el("code", {textContent: code.join("\n")})));
    } else if ((m = line.match(/^#{1,6}\s+(.*)/))) {
      out.append(el("h3", {}, inline(m[1]))); i++;
    } else if (line.includes("|") && /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1] || "")) {
      const table = el("table", {}, el("tr", {}, ...cells(line).map(c => el("th", {}, inline(c)))));
      i += 2;
      while (i < lines.length && lines[i].includes("|")) table.append(el("tr", {}, ...cells(lines[i++]).map(c => el("td", {}, inline(c)))));
      out.append(table);
    } else if ((m = line.match(/^\s*([-*•]|\d+[.)])\s+/))) {
      const ordered = /\d/.test(m[1]), list = el(ordered ? "ol" : "ul"), rule = ordered ? /^\s*\d+[.)]\s+/ : /^\s*[-*•]\s+/;
      if (ordered) list.start = parseInt(m[1]);
      while (i < lines.length && (rule.test(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && list.lastChild))) {
        if (rule.test(lines[i])) list.append(el("li", {}, inline(lines[i].replace(rule, ""))));
        else list.lastChild.append(el("br"), inline(lines[i].trim()));
        i++;
      }
      out.append(list);
    } else if (!line.trim()) i++;
    else {
      const part = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,6}\s|[-*•]\s|\d+[.)]\s)/.test(lines[i])) part.push(lines[i++]);
      if (!part.length) part.push(lines[i++]);
      out.append(el("p", {}, inline(part.join("\n"))));
    }
  }
  return out;
}

/* Conversaciones */
const fresh = () => ({id: crypto.randomUUID().replaceAll("-", ""), title: "", model: null, messages: []});
async function listTalks() {
  const agents = page === "agent", all = await call(agents ? "/api/agentes" : "/api/conversaciones");
  if (agents !== (page === "agent")) return;
  const today = new Date().setHours(0, 0, 0, 0) / 1000, day = 86400, groups = [["Hoy", today], ["Ayer", today - day], ["Últimos 7 días", today - 6 * day], ["Antes", -Infinity]];
  const row = t => {
    const open = el("button", {textContent: t.title, title: t.title, onclick: async () => {
      if (agents) return Agent.load(t.id);
      if (answering) return go("text", "conversar");
      talk = {id: t.id, ...await call(`/api/conversaciones/${t.id}`)};
      if (talk.model && [...$("#chat-model").options].some(o => o.value === talk.model)) $("#chat-model").value = talk.model;
      drawTalk(); listTalks(); go("text", "conversar");
    }});
    const drop = el("button", {textContent: "×", title: agents ? "Borrar tarea" : "Borrar conversación", ariaLabel: `Borrar ${t.title}`, onclick: async () => {
      if (agents ? Agent.busy(t.id) : answering && talk.id === t.id) return;
      if (!await confirmed(`Se borrará «${t.title}». No se puede recuperar.`, "Borrar")) return;
      await call(`/api/${agents ? "agentes" : "conversaciones"}/${t.id}`, undefined, "DELETE");
      if (agents) Agent.gone(t.id);
      if (talk.id === t.id) { talk = fresh(); drawTalk(); }
      listTalks();
    }});
    return el("li", {className: t.id === (agents ? Agent.id() : talk.id) ? "now" : ""}, open, drop);
  };
  $("#talks div").replaceChildren(...groups.flatMap(([name, from], i) => {
    const mine = all.filter(t => t.time >= from && (!i || t.time < groups[i - 1][1]));
    return mine.length ? [el("h2", {textContent: name}), el("ul", {}, ...mine.map(row))] : [];
  }));
}
const save = () => call(`/api/conversaciones/${talk.id}`, {title: talk.title, model: talk.model, messages: talk.messages, covered: talk.covered}).then(listTalks);
function thinking(text) {
  return text ? el("details", {}, el("summary", {textContent: "Ver razonamiento"}), el("div", {textContent: text})) : null;
}
function drawTalk() {
  const box = $("#thread");
  if (!talk.messages.length) {
    const any = $("#chat-model").options.length;
    box.replaceChildren(el("div", {className: "empty"}, el("img", {src: "/icono.svg?v=2", alt: ""}), el("h2", {textContent: any ? "¿Qué quieres saber?" : "Aún no tienes un modelo de texto"}),
      any ? el("p", {className: "hint", textContent: "Todo se calcula en este PC. Los mensajes no salen de él."})
        : el("button", {className: "main", textContent: "Elegir un modelo", onclick: () => go("text", "modelos")})));
    return;
  }
  box.replaceChildren(...talk.messages.map(m => m.role === "user" ? el("div", {className: "me"}, Pictures.show(m.images), m.content)
    : el("div", {className: "it"}, thinking(m.think), rich(m.content), m.note ? el("small", {textContent: m.note}) : null, Habla.button(m.content))));
  if (talk.covered) box.prepend(remembered());
  box.scrollTop = box.scrollHeight;
}
/* Lo que el modelo recuerda del principio de un chat largo */
function remembered() {
  const box = el("div"), node = el("details", {className: "remember"}, el("summary", {textContent: "Lo que el modelo recuerda de la parte resumida"}), box), id = talk.id;
  const load = async () => {
    const facts = await call(`/api/memoria/${id}`), kinds = [...new Set(facts.map(f => f.kind))];
    box.replaceChildren(el("p", {className: "hint", textContent: "El modelo lo escribió al resumir. Los mensajes siguen enteros aquí y puede buscar en ellos. Quita lo que esté mal."}),
      ...kinds.flatMap(k => [el("h3", {textContent: k}), el("ul", {}, ...facts.filter(f => f.kind === k).map(f => el("li", {}, f.text, " ",
        el("button", {className: "quiet", textContent: "Quitar", onclick: async e => { e.target.disabled = true; await call(`/api/memoria/${id}/${f.id}`, undefined, "DELETE"); load(); }}))))]));
  };
  node.ontoggle = () => { if (node.open) load().catch(e => { box.textContent = e.message; }); };
  return node;
}
$("#new-talk").onclick = () => { if (page === "agent") return Agent.fresh(); if (answering) return go("text", "conversar"); talk = fresh(); drawTalk(); listTalks(); go("text", "conversar"); };

let chatPics = null;  // se crea cuando ya existe Pictures
async function ask(text, images = []) {
  const model = $("#chat-model").value;
  if (!model) return go("text", "modelos");
  talk.model = model;
  talk.title ||= text.replace(/\s+/g, " ").slice(0, 60) || "Imagen";
  talk.messages.push({role: "user", content: text, ...(images.length ? {images} : {})});
  drawTalk();
  const box = $("#thread"), note = el("p", {className: "wait", textContent: "Preparando…"}), body = el("div"), thought = el("div");
  const details = el("details", {hidden: true}, el("summary", {textContent: "Ver razonamiento"}), thought);
  box.append(el("div", {className: "it"}, details, body, note));
  box.scrollTop = box.scrollHeight;
  answering = {}; buttons();
  let ordering = false, said = "", think = "", end = null, error = null, drawing = false;
  const begin = performance.now();
  const paint = () => {
    drawing = false;
    const near = box.scrollHeight - box.scrollTop - box.clientHeight < 90;
    if (think) { details.hidden = false; thought.textContent = think; }
    body.replaceChildren(rich(said));
    if (near) box.scrollTop = box.scrollHeight;
  };
  const clock = setInterval(() => { if (!said) note.textContent = `${note.dataset.text || "Preparando"}… ${duration((performance.now() - begin) / 1000)}`; }, 500);
  try {
    const answer = await fetch("/api/chat", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model, effort: $("#effort").value, pace: $("#pace").value, talk: talk.id, messages: talk.messages.map(({role, content, images}) => ({role, content, images}))})});
    if (!answer.ok) throw Error((await answer.json()).error);
    const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      const parts = (rest + value).split("\n\n");
      rest = parts.pop();
      for (const p of parts) {
        const d = JSON.parse(p.slice(6));
        if (d.loading) note.dataset.text = "Cargando el modelo";
        else if (d.eyes) note.dataset.text = "Abriendo la parte que ve imágenes";
        else if (d.ordering !== undefined) { ordering = d.ordering; note.dataset.text = ordering ? "Resumiendo lo antiguo para seguir" : "Leyendo tu mensaje"; }
        else if (ordering) {}
        else if (d.reading !== undefined) note.dataset.text = `Leyendo tu mensaje, ${d.reading} %`;
        else if (d.waiting && !think) note.dataset.text = "Leyendo tu mensaje";
        if (d.think) { think += d.think; note.dataset.text = "Pensando"; }
        if (d.text) { said += d.text; note.textContent = ""; }
        if (d.done) end = d.done;
        if (d.error) error = d.error;
        if ((d.think || d.text) && !drawing) { drawing = true; requestAnimationFrame(paint); }
      }
    }
    if (!end && !error) error = "La respuesta se cortó";
  } catch (e) { error = e.message; }
  clearInterval(clock);
  paint();
  if (said || end) {
    const info = end && end.speed ? `${answering.stopped ? "Detenida. " : ""}${end.tokens} tokens, ${number(end.speed, 2)} por segundo` : "";
    talk.messages.push({role: "assistant", content: said, think, note: info});
    if (end?.covered) { talk.messages.at(-1).note += `${info && ". "}Los primeros ${end.covered} mensajes están resumidos`; talk.covered = end.covered; }
    else if (end && end.covered === undefined && end.used > .9 * end.context) talk.messages.at(-1).note += ". Queda poca memoria en esta conversación: empieza otra pronto";
    await save().catch(() => {});
    note.className = ""; note.replaceChildren(el("small", {textContent: talk.messages.at(-1).note})); drawTalk();
  } else {
    talk.messages.pop();
    $("#prompt").value ||= text; chatPics.put(images);
  }
  if (error) { note.className = "error"; note.textContent = error; }
  answering = null; buttons(); poll();
}
function buttons() {
  $("#send").hidden = !!answering; $("#halt").hidden = !answering;
  $("#chat-model").disabled = $("#pace").disabled = !!answering;
}
const grow = () => { const p = $("#prompt"); p.style.height = "auto"; p.style.height = p.scrollHeight + 2 + "px"; };
$("#prompt").oninput = grow;
$("#prompt").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#ask").requestSubmit(); } };
$("#ask").onsubmit = e => {
  e.preventDefault();
  const text = $("#prompt").value.trim();
  if (!text && !chatPics.any() || answering || !chatPics.check()) return;
  $("#prompt").value = ""; grow();
  ask(text, chatPics.take());
};
$("#halt").onclick = () => { if (answering) answering.stopped = true; call("/api/chat/parar", {}); };
$("#release").onclick = () => call("/api/chat/soltar", {}).then(poll);
$("#chat-model").onchange = e => { store.set("model", e.target.value); chatPics.check(); };
$("#effort").onchange = e => store.set("effort", e.target.value);
$("#pace").onchange = e => store.set("pace", e.target.value);

/* Vídeo */
const continuer = () => models.installed.find(m => m.mode === "video-imagen" && !m.problem);
function linkChoice(value) {
  const can = !!continuer();
  const pick = el("select", {ariaLabel: "Cómo empieza"}, el("option", {value: "sigue", textContent: can ? "Sigue la misma toma" : "Sigue la misma toma (falta un modelo)", disabled: !can}), el("option", {value: "corte", textContent: "Corta a otra toma"}));
  pick.value = can ? value || "sigue" : "corte";
  return pick;
}
let startImage = null;
$("#start-image").onchange = e => {
  const file = e.target.files[0], label = $("#start span");
  startImage = null; label.textContent = "Empezar desde una imagen (opcional)";
  if (!file) return;
  if (!continuer()) { label.textContent = "Para esto falta «Wan 2.2 A14B desde imagen». Está en Biblioteca, en Añadir modelos"; e.target.value = ""; return; }
  const reader = new FileReader();
  reader.onload = () => { startImage = reader.result.split(",")[1]; label.textContent = `Empieza desde ${file.name}`; };
  reader.readAsDataURL(file);
};
const links = () => [startImage ? "imagen" : "corte", ...[...document.querySelectorAll("#scenes select")].map(s => s.value)];
function drawScenes(texts, joined = []) {
  $("#scenes").replaceChildren(...texts.map((t, i) => {
    const area = el("textarea", {value: t, ariaLabel: `Descripción de la escena ${i + 1}`, placeholder: "A small wooden boat crosses a misty mountain lake at dawn, slow aerial shot, soft golden light"});
    return el("div", {className: "scene"}, texts.length > 1 ? el("div", {}, `Escena ${i + 1}`, i ? linkChoice(joined[i]) : null, el("button", {type: "button", className: "quiet", textContent: "Quitar", onclick: () => { const l = links(); drawScenes(scenes().filter((_, k) => k !== i), l.filter((_, k) => k !== i)); }})) : null, area);
  }));
  guess();
}
const scenes = () => [...document.querySelectorAll("#scenes textarea")].map(t => t.value);
// El modelo genera hasta 5 segundos de una vez. Una toma más larga se encadena: cada tramo arranca donde acaba el anterior.
const length = () => { const v = +$("#video-frames").value; return v > 81 ? {frames: 81, pieces: v / 81} : {frames: v, pieces: 1}; };
function guess() {
  // Medido en una RTX 3050 Ti: segundos de difusión, más texto y conversión a imágenes.
  const table = {17: 24, 33: 82, 49: 125, 65: 180, 81: 240}, area = {"480x272": .327, "640x640": 1.026}[$("#video-size").value] || 1;
  const {frames, pieces} = length(), count = scenes().length * pieces, joined = count - links().filter(l => l === "corte").length;
  const step = Math.max(26, table[frames] * area ** 1.4);
  const one = 4 * step + 45 + 1.9 * frames * area, total = one * count + Math.max(0, joined) * 1.5 * frames * area;
  $("#video-guess").dataset.one = one;
  // Con vídeos ya hechos en este PC, se corrige con lo que tardaron de verdad.
  const past = (state?.jobs || []).filter(j => j.kind === "video" && j.status === "listo" && j.options.guess).map(j => j.seconds / j.options.guess).sort((a, b) => a - b);
  const factor = past.length ? past[past.length >> 1] : 1;
  $("#video-guess").textContent = `Tardará unos ${duration(total * factor)}${past.length ? ", según tus vídeos anteriores" : " con una RTX 3050 Ti. Tras tu primer vídeo se ajustará a este PC"}. Puedes cerrar la ventana: seguirá trabajando.${pieces < 2 ? "" : !continuer() ? " Para tomas de más de 5 segundos falta «Wan 2.2 A14B desde imagen», en Modelos." : ` Son ${pieces} tramos encadenados por escena. Si lo detienes, continúa donde quedó. Cuanto más larga es la toma, más pueden cambiar los colores y los detalles.`}`;
}
$("#add-scene").onclick = () => { drawScenes([...scenes(), ""], links()); $("#scenes .scene:last-child textarea").focus(); };
$("#video-size").onchange = $("#video-frames").onchange = guess;

/* Selector de modelo de vídeo y 3D: los instalados y, aparte, los del catálogo que aún no se han descargado. */
const PICK = {imagen: {box: "#image-model", fits: m => m.kind === "imagen"}, video: {box: "#video-model", fits: m => m.mode === "video-grande" || !m.mode && m.id === "Wan2.2-T2V-A14B"}, "3d": {box: "#shape-model", fits: m => m.kind === "3d"}, audio: {box: "#audio-model", fits: m => m.kind === "audio" && m.mode !== "habla"}, habla: {box: "#voice-model", fits: m => m.mode === "habla"}};
const options = kind => [...models.installed, ...models.catalog].filter(m => PICK[kind].fits(m) && !m.part);
const picked = kind => options(kind).find(m => m.id === $(`${PICK[kind].box} select`).value);
const here = m => models.installed.some(i => i.id === m.id);
function ready(kind) {
  const m = picked(kind);
  if (!m) throw Error("Falta un modelo. Descárgalo en Biblioteca");
  if (!here(m)) throw Error(`${m.name} aún no está descargado. Pulsa Descargar junto al nombre o elige otro`);
  if (m.problem) throw Error(state?.downloads[m.id] ? `${m.name} todavía se está descargando` : `${m.name}: ${m.problem}`);
  return m;
}
const download = m => async () => { if (!m.terms || await confirmed(m.terms, "Acepto y descargar")) await attempt(() => call("/api/modelos/descargar", {id: m.id}))(); };
function drawPicker(kind) {
  const all = options(kind), select = $(`${PICK[kind].box} select`), wanted = select.value || store.get(`model-${kind}`);
  const group = (label, list) => list.length ? el("optgroup", {label}, ...list.map(m => el("option", {value: m.id, textContent: here(m) ? m.name : `${m.name}, ${number(m.gb)} GB`}))) : null;
  const usable = all.filter(m => here(m) && !m.problem);
  select.replaceChildren(...[group("Instalados", usable), group("Sin terminar", all.filter(m => here(m) && m.problem)), group("Para descargar", all.filter(m => !here(m)))].filter(Boolean));
  const first = usable[0] || all[0];
  if (all.some(m => m.id === wanted)) select.value = wanted; else if (first) select.value = first.id;
  drawPicked(kind);
}
function drawPicked(kind) {
  const m = picked(kind), box = $(PICK[kind].box), text = box.querySelector(".hint"), button = box.querySelector("button");
  if (kind === "3d") shapeTexts();
  if (!m) return;
  if (kind === "habla") Habla.fill(m);
  const live = state?.downloads[m.id], failed = state?.download_errors[m.id];
  text.textContent = live ? `${live.waiting ? "Esperando la conexión" : "Descargando"}: ${number(live.gb)} de ${number(live.total_gb)} GB${live.left_s ? `, faltan unos ${duration(live.left_s)}` : ""}. Mientras, puedes usar otro.`
    : failed || (here(m) && m.problem) || (m.level === "no" ? m.reason : m.note);
  button.hidden = !!live || (here(m) ? !m.incomplete : m.level === "no");
  button.textContent = here(m) ? "Continuar la descarga" : `Descargar, ${number(m.gb)} GB`;
  button.onclick = download(m);
}
for (const kind in PICK) $(`${PICK[kind].box} select`).onchange = e => { store.set(`model-${kind}`, e.target.value); drawPicked(kind); };
function drawMachine() {
  const pc = models.machine;
  if (!pc) return;
  const fact = (name, value, extra) => el("div", {}, el("dt", {textContent: name}), el("dd", {}, value, extra));
  const c = pc.chosen, v = pc.card_speed;
  $("#facts").replaceChildren(fact("Procesador", pc.cpu), fact("RAM", `${number(state ? state.ram.total : pc.ram_gb, 0)} GB`),
    fact("Tarjeta gráfica", pc.gpu ? `${pc.gpu}, ${number(pc.vram_gb, 0)} GB` : "Sin NVIDIA: se usa el procesador"),
    state?.gpu?.driver ? fact("Controlador de NVIDIA", state.gpu.driver) : "",
    fact("Disco, velocidad de lectura", pc.disk_gb_s ? `${number(pc.disk_gb_s)} GB/s` : "Sin medir"),
    v ? fact("Envío de datos a la tarjeta", `${number(v.subir)} GB/s`) : "",
    pc.measured && c ? fact("Ajustes elegidos", chosen(c)) : "");
  First.card(); First.picks($("#picks"), $("#picks > div"));
}
const chosen = c => `Hasta ${number(c.ram_expertos)} GB de RAM para el modelo, ${c.hilos} núcleos, ${c.lecturas} lecturas a la vez${c.tarjeta ? " y la tarjeta gráfica" : ""}`;
async function submit(form, work) {
  const button = form.querySelector("button.main:not([type=button])"), error = form.querySelector(".error");
  button.disabled = true; error.textContent = "";
  try { await work(); } catch (e) { error.textContent = e.message; }
  button.disabled = false; poll();
}
$("#video-form").onsubmit = e => {
  e.preventDefault();
  submit(e.target, async () => {
    const joined = links(), texts = scenes().map((t, i) => [t.trim(), joined[i]]).filter(t => t[0])
      .flatMap(([t, link]) => Array.from({length: length().pieces}, (_, k) => [t, k ? "sigue" : link]));
    const model = ready("video");
    await call("/api/video", {model: model.id, scenes: texts.map(t => t[0]), links: texts.map(t => t[1]), image: startImage, size: $("#video-size").value, frames: length().frames, pace: $("#video-pace").value, seed: $("#video-seed").value.trim(), guess: $("#video-guess").dataset.one * texts.length});
  });
};

/* Imagen */
function guessImage() {
  const area = o => o.width * o.height, [width, height] = $("#image-size").value.split("x").map(Number);
  const past = (state?.jobs || []).filter(j => j.kind === "imagen" && j.status === "listo").map(j => j.seconds / area(j.options)).sort((a, b) => a - b);
  $("#image-guess").textContent = `${past.length ? `Tardará unos ${duration(past[past.length >> 1] * width * height)}, según tus imágenes anteriores.` : "Tardará varios minutos. Tras tu primera imagen verás aquí una estimación para este PC."} Puedes cerrar la ventana: seguirá trabajando.`;
}
$("#image-size").onchange = guessImage;
$("#image-form").onsubmit = e => {
  e.preventDefault();
  submit(e.target, async () => {
    const model = ready("imagen");
    await call("/api/imagen", {model: model.id, prompt: $("#image-prompt").value, size: $("#image-size").value, pace: $("#image-pace").value, seed: $("#image-seed").value.trim()});
  });
};

/* 3D */
let picture = null;
function pick(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    picture = {name: file.name.replace(/\.\w+$/, ""), data: reader.result.split(",")[1]};
    $("#picked").src = reader.result; $("#picked").hidden = false; $("#drop span").textContent = file.name;
  };
  reader.readAsDataURL(file);
}
$("#shape-photo").onchange = e => pick(e.target.files[0]);
const sides = {};
for (const input of document.querySelectorAll("#sides input")) {
  const side = input.dataset.side, box = input.parentElement, image = box.querySelector("img"), label = box.querySelector("span"), name = label.textContent;
  const clear = () => { delete sides[side]; image.hidden = true; input.value = ""; label.textContent = name; };
  input.onclick = e => { if (sides[side]) { e.preventDefault(); clear(); } };  // con foto puesta, otro clic la quita
  input.onchange = () => {
    const file = input.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => { sides[side] = reader.result.split(",")[1]; image.src = reader.result; image.hidden = false; label.textContent = `${name}. Quitar`; };
    reader.readAsDataURL(file);
  };
}
for (const name of ["dragover", "dragleave", "drop"]) $("#drop").addEventListener(name, e => {
  e.preventDefault(); $("#drop").classList.toggle("over", name === "dragover");
  if (name === "drop") pick(e.dataTransfer.files[0]);
});
function shapeTexts() {
  const many = picked("3d")?.photos;
  $("#sides-title").textContent = many ? "Más fotos, para la forma y el color" : "Más fotos, para el color";
  $("#sides-use").textContent = many ? "Son opcionales, pero este modelo da forma con todas: cuantas más pongas, menos tiene que inventar."
    : "Son opcionales, y la de detrás es la que más ayuda. La forma sale solo de la foto de frente. Sin las demás, el color de lo que no se ve se deduce de lo que lo rodea.";
}
$("#shape-form").onsubmit = e => {
  e.preventDefault();
  submit(e.target, async () => {
    const model = ready("3d");
    if (!picture) throw Error("Elige primero una imagen");
    await call("/api/3d", {model: model.id, image: picture.data, name: picture.name, resolution: +$("#shape-detail").value, color: $("#shape-color").checked, sides: $("#shape-color").checked || model.photos ? sides : {}, pace: $("#shape-pace").value});
  });
};
let closeViewer = null;
async function view(id) {
  const box = $("#viewer"), text = box.querySelector(".hint");
  text.textContent = "Cargando el modelo…"; box.showModal();
  try { closeViewer = await Viewer.show(box.querySelector("canvas"), `/creaciones/${id}/modelo.glb`); text.textContent = "Arrastra para girar. Rueda para acercar."; }
  catch (e) { text.textContent = e.message; }
}
$("#viewer .close").onclick = () => $("#viewer").close();
$("#viewer").onclose = () => { closeViewer?.(); closeViewer = null; };

/* Trabajos: cada tarjeta se redibuja solo si cambió de estado, para no cortar un vídeo en reproducción. */
const act = (id, what) => () => call(`/api/trabajos/${id}/${what}`, {}).then(poll).catch(e => alert(e.message));
const drop = job => async () => {
  if (await confirmed(`Se borrará «${job.title}» con todos sus archivos. No se puede recuperar.`, "Borrar")) call(`/api/trabajos/${job.id}`, undefined, "DELETE").then(poll).catch(e => alert(e.message));
};
function undoScene(job) {
  const o = job.options, last = o.scenes?.length || 0;
  return last < 2 ? null : el("button", {className: "quiet", textContent: "Quitar la última escena", onclick: async () => {
    if (await confirmed(`Se borrará la escena ${last}: «${o.scenes.at(-1).slice(0, 90)}».`, "Quitar")) act(job.id, "quitar")();
  }});
}
function nextScene(job) {
  const box = el("div"), o = job.options, last = o.scenes.length;
  const open = el("button", {className: "main", textContent: "Continuar este vídeo", onclick: () => {
    const area = el("textarea", {value: "", ariaLabel: "Qué pasa a continuación", placeholder: "Qué pasa a continuación"}), link = linkChoice("sigue"), error = el("p", {className: "error"}), tip = el("p", {className: "hint"});
    const explain = () => {
      tip.textContent = link.value === "sigue" ? "Empieza en el último fotograma: el mismo protagonista y el mismo lugar. Describe solo lo que ocurre ahora."
        : `Otra toma, sin relación con la imagen anterior. Repite cómo es el protagonista con las mismas palabras.${continuer() ? "" : " Para seguir la misma toma hace falta «Wan 2.2 A14B desde imagen», en Modelos."}`;
      if (link.value === "corte" && !area.value) area.value = o.scenes.at(-1);
      if (link.value === "sigue" && area.value === o.scenes.at(-1)) area.value = "";
    };
    link.onchange = explain; explain();
    const go = el("button", {className: "main", textContent: "Generar escena", onclick: async () => {
      go.disabled = true; error.textContent = "";
      try { await call(`/api/trabajos/${job.id}/escenas`, {scenes: [area.value], links: [link.value], guess: (o.guess || 0) / last}); await poll(); }
      catch (e) { error.textContent = e.message; go.disabled = false; }
    }});
    box.replaceChildren(el("div", {className: "next"}, el("div", {className: "row"}, el("strong", {textContent: `Escena ${last + 1}`}), link), area, tip,
      el("div", {className: "row"}, go, el("button", {className: "quiet", textContent: "Cancelar", onclick: () => box.replaceChildren(buttons)})), error));
    area.focus();
  }});
  const undo = undoScene(job);
  const buttons = el("div", {className: "row"}, open, undo);
  box.append(buttons);
  return box;
}
function drawWork(job) {
  const path = `/creaciones/${job.id}/`, o = job.options, node = el("article", {className: "work"}, el("h3", {textContent: job.title}));
  const quiet = (text, onclick) => el("button", {className: "quiet", textContent: text, onclick});
  const facts = job.kind === "imagen" ? `${o.width}×${o.height}, semilla ${o.seed}` : job.kind === "video" ? `${o.width}×${o.height}, ${number(o.scenes.length * (o.frames - 1) / 16, 0)} s${o.scenes.length > 1 ? ` en ${o.scenes.length} tramos` : ""}, semilla ${o.seed}` : `${[...models.installed, ...models.catalog].find(m => m.id === o.model)?.name || o.model}, detalle ${o.resolution === 512 ? "alto" : "medio"}, ${o.sides?.length ? `${o.sides.length + 1} fotos` : "1 foto"}, semilla ${o.seed}`;
  if (job.status === "listo") {
    if (job.kind === "video") node.append(el("video", {src: `${path}video.mp4?${o.scenes.length}`, poster: path + "portada.png", controls: true, loop: true, preload: "none"}));
    else if (job.kind === "imagen") node.append(el("a", {href: path + "imagen.png", target: "_blank"}, el("img", {src: path + "imagen.png", alt: job.title})));
    else node.append(el("img", {src: path + "vista.png", alt: `Vista de ${job.title}`, onclick: () => view(job.id)}));
    const file = {video: "video.mp4", imagen: "imagen.png"}[job.kind] || "modelo.glb";
    if (job.note) node.append(el("p", {className: "note", textContent: `${job.note}.`}));
    node.append(el("p", {textContent: `${facts}. Hecho en ${duration(job.seconds)}`}),
      el("div", {className: "row"}, job.kind === "3d" ? quiet("Girar en 3D", () => view(job.id)) : null,
        el("a", {href: path + file, download: `${job.title.replace(/[^\p{L}\d]+/gu, " ").trim().slice(0, 50) || "kibo"}${file.slice(file.indexOf("."))}`}, quiet("Descargar", null)),
        quiet("Abrir carpeta", act(job.id, "carpeta")), quiet("Borrar", drop(job))));
    if (job.kind === "video") node.append(nextScene(job));
  } else if (job.status === "en marcha" || job.status === "en cola") {
    if (job.files.includes("video.mp4")) node.append(el("video", {src: path + "video.mp4", poster: path + "portada.png", controls: true, loop: true, preload: "none"}));
    node.append(el("progress", {max: 1}), el("p", {className: "live"}), el("p", {textContent: facts}), el("div", {className: "row"}, quiet(job.status === "en cola" ? "Quitar de la cola" : "Detener", act(job.id, "parar"))));
  } else {
    if (job.files.includes("video.mp4")) node.append(el("video", {src: path + "video.mp4", poster: path + "portada.png", controls: true, loop: true, preload: "none"}));
    node.append(el("p", {className: job.error ? "error" : "", textContent: job.error || "Detenido"}), el("p", {textContent: facts}),
      el("div", {className: "row"}, quiet(job.kind === "3d" ? "Volver a intentarlo" : "Continuar donde quedó", act(job.id, "continuar")), undoScene(job), quiet("Borrar", drop(job))));
  }
  return node;
}
function drawWorks(kind, box) {
  const jobs = state.jobs.filter(j => j.kind === kind), old = new Map([...box.children].map(n => [n.dataset.key, n]));
  const nodes = jobs.map(j => {
    const key = `${j.id} ${j.status} ${j.options.scenes?.length || 0} ${!!continuer()} ${j.error || ""}`, node = old.get(key) || drawWork(j);
    node.dataset.key = key;
    if (j.status === "en marcha") {
      node.querySelector("progress").value = j.progress;
      node.querySelector(".live").textContent = `${j.stage}. Lleva ${duration(j.elapsed_s)}${j.left_s ? `, faltan unos ${duration(j.left_s)}` : ""}`;
    } else if (j.status === "en cola") { node.querySelector("progress").value = 0; node.querySelector(".live").textContent = "En cola"; }
    return node;
  });
  if (!nodes.length) nodes.push(el("p", {className: "hint", textContent: `Aquí aparecerán tus ${{video: "vídeos", imagen: "imágenes"}[kind] || "modelos 3D"}.`}));
  if (nodes.length !== box.children.length || nodes.some((n, i) => n !== box.children[i])) box.replaceChildren(...nodes);
}

/* Biblioteca */
const KIND = {texto: "Texto", lector: "Lee imágenes", imagen: "Imagen", video: "Vídeo", "3d": "3D", audio: "Audio", otro: "Sin modo"};
function speed(s, known) { const how = known ? "según tus últimas respuestas" : "estimado"; return s ? (s < 1 ? `Unas ${number(1 / s, 1)} palabras por segundo, ${how}` : `Una palabra cada ${number(s, 1)} s, ${how}`) : ""; }
function scale(gb, most) {
  const ram = state ? state.ram.total * 1.0737 : 16, top = Math.max(most, ram) * 1.02;
  const bar = el("div", {className: "bar"}), line = el("div", {className: "limit"});
  bar.style.width = `${100 * gb / top}%`; bar.style.setProperty("--fit", `${Math.min(100, 100 * ram / gb)}%`); line.style.left = `${100 * ram / top}%`;
  const text = gb > ram ? `${number(gb)} GB, ${number(gb / ram)} veces tu RAM` : `${number(gb)} GB`;
  return el("div", {className: "scale"}, bar, line, el("small", {textContent: text}));
}
function row(m, most, ...actions) {
  const info = [KIND[m.kind], m.license].filter(Boolean).join(", ");
  const best = models.best === m.id ? el("span", {className: "best", textContent: "Recomendado aquí"}) : null;
  return el("article", {className: "model"}, el("div", {}, el("h3", {}, m.name, best), el("p", {textContent: m.note || info}), m.note ? el("p", {}, info, m.page ? ". " : "", m.page ? el("a", {href: m.page, target: "_blank", rel: "noopener noreferrer", textContent: "Ver su página"}) : null) : null,
    m.seconds_per_word ? el("p", {textContent: speed(m.seconds_per_word, m.known)}) : null, m.problem ? el("p", {className: "error", textContent: m.problem}) : null,
    m.reason && !m.part && !m.problem ? el("p", {className: m.level === "no" ? "error" : "slow", textContent: m.reason}) : null),
  scale(m.gb, most), el("div", {className: "row"}, ...actions));
}
async function refreshModels() {
  models = await call("/api/modelos");
  const chosen = $("#chat-model").value || store.get("model"), texts = models.installed.filter(m => m.kind === "texto" && !m.problem);
  const options = () => texts.map(m => el("option", {value: m.id, textContent: m.name})), tried = $("#bench-model").value;
  $("#chat-model").replaceChildren(...options()); $("#bench-model").replaceChildren(...options()); Agent.models(texts);
  $("#chat-model").hidden = !texts.length;
  const giant = texts.filter(m => m.id.startsWith("gpt-oss")).sort((a, b) => a.gb - b.gb), picked = $("#micro-model").value;
  $("#micro-model").replaceChildren(...giant.map(m => el("option", {value: m.id, textContent: m.name})));
  if (giant.some(m => m.id === picked)) $("#micro-model").value = picked;
  if (texts.some(m => m.id === (tried || chosen))) $("#bench-model").value = tried || chosen;
  if (texts.some(m => m.id === chosen)) $("#chat-model").value = chosen;
  drawModels(); drawMachine(); Settings.fill(); chatPics.check(); Agent.check();
  if (!$("#scenes").contains(document.activeElement)) drawScenes(scenes().length ? scenes() : [""], links());
}
const attempt = work => async () => { try { await work(); } catch (e) { alert(e.message); } await poll(); await refreshModels(); };
const HOME = {texto: ["text", "conversar"], imagen: ["image", "crear"], video: ["video", "crear"], "3d": ["shape", "crear"], audio: ["audio", "transcribir"], habla: ["audio", "leer"]};
function use(m) {  // abre el módulo del modelo con él ya elegido
  if (m.kind === "texto") { $("#chat-model").value = m.id; store.set("model", m.id); }
  const kind = m.mode === "habla" ? "habla" : m.kind;
  if (kind !== "texto") { $(`${PICK[kind].box} select`).value = m.id; store.set(`model-${kind}`, m.id); drawPicked(kind); }
  go(...HOME[kind]);
}
function mineRow(m, most) {
  const live = state?.downloads[m.id], problem = live ? null : state?.download_errors[m.id] || m.problem, remove = attempt(() => call(`/api/modelos/${m.id}`, undefined, "DELETE"));
  const note = live ? "Descargando" : m.linked ? "Está en otra carpeta de este PC" : m.note;
  const usable = !live && !problem && !m.part && m.level !== "no" && (m.kind === "texto" || PICK[m.mode === "habla" ? "habla" : m.kind]?.fits(m));
  const action = live ? el("button", {className: "quiet", textContent: "Pausar", onclick: attempt(() => call("/api/modelos/pausar", {id: m.id}))})
    : m.incomplete ? el("button", {className: "main", textContent: "Continuar", onclick: attempt(() => call("/api/modelos/descargar", {id: m.id}))})
    : usable ? el("button", {className: "main", textContent: "Usar", ariaLabel: `Usar ${m.name}`, onclick: () => use(m)}) : null;
  const eyes = usable && m.eyes_gb && !m.sees && !m.linked ? el("button", {className: "quiet", textContent: `Añadir visión, ${number(m.eyes_gb)} GB`, title: "Descarga la parte que le permite ver imágenes", onclick: attempt(() => call("/api/modelos/descargar", {id: m.id}))}) : null;
  const more = el("details", {className: "more"}, el("summary", {ariaLabel: `Más opciones de ${m.name}`, title: "Más opciones"}, "⋯"), el("div", {},
    m.page ? el("a", {href: m.page, target: "_blank", rel: "noopener noreferrer", textContent: `Ver su página${m.license ? ` (${m.license})` : ""}`}) : null,
    m.linked ? el("button", {textContent: "Quitar de la lista", onclick: async () => { if (await confirmed(`${m.name} dejará de verse en KiboEngine. Sus archivos se quedan donde están.`, "Quitar")) await remove(); }})
    : el("button", {textContent: `Borrar y liberar ${number(m.gb)} GB`, onclick: async () => { if (await confirmed(`Se borrará ${m.name} y se liberarán ${number(m.gb)} GB. Para usarlo otra vez habrá que descargarlo.`, "Borrar")) await remove(); }})));
  const node = el("article", {className: "model mine"}, el("div", {}, el("h3", {}, m.name, models.best === m.id ? el("span", {className: "best", textContent: "Recomendado aquí"}) : null), note ? el("p", {textContent: note}) : null, m.sees ? el("p", {textContent: "Puede ver imágenes"}) : null,
    problem ? el("p", {className: "error", textContent: problem}) : m.level !== "bien" && m.reason && !m.part && !live ? el("p", {className: m.level === "no" ? "error" : "", textContent: m.reason}) : null,
    m.seconds_per_word && !live && !problem ? el("p", {textContent: speed(m.seconds_per_word)}) : null),
  scale(m.gb, most), el("div", {className: "row"}, action, eyes, more));
  if (live) { node.dataset.download = m.id; node.append(el("progress", {max: 1}), el("p", {className: "live"})); }
  return node;
}
document.addEventListener("click", e => { for (const d of document.querySelectorAll("details.more[open]")) if (!d.contains(e.target) || e.target.closest(".more > div")) d.open = false; });
document.addEventListener("keydown", e => { if (e.key === "Escape") for (const d of document.querySelectorAll("details.more[open]")) { d.open = false; d.firstChild.focus(); } });
function drawModels() {
  const mine = models.installed.filter(m => !shelfKind || m.kind === shelfKind), most = Math.max(0, ...mine.map(m => m.gb));
  $("#scale-text").textContent = state && mine.length ? `La línea naranja marca los ${number(state.ram.total)} GB de RAM de este PC. Lo que pasa de ella se lee del SSD mientras el modelo trabaja.` : "";
  $("#models-title").textContent = shelfKind ? `Mis modelos de ${{texto: "texto", imagen: "imágenes", video: "vídeo", "3d": "3D", lector: "lectura", audio: "voz"}[shelfKind]}` : "Mis modelos";
  const kinds = [["texto", "Texto"], ["lector", "Lectura de documentos"], ["imagen", "Imágenes"], ["video", "Vídeo"], ["3d", "3D"], ["audio", "Audio"], ["otro", "Otros"]].map(([k, title]) => [title, mine.filter(m => (KIND[m.kind] ? m.kind : "otro") === k)]).filter(g => g[1].length);
  $("#library").replaceChildren(...kinds.flatMap(([title, list]) => [kinds.length > 1 ? el("h3", {className: "shelf", textContent: title}) : null, ...list.map(m => mineRow(m, most))]).filter(Boolean));
  if (!mine.length) $("#library").append(el("p", {className: "hint", textContent: "Todavía no tienes ninguno. En «Añadir modelos» puedes buscar los que ya estén en este PC o descargar uno."}));
  drawShelf(); drawPlaces();
  drawDownloads(); for (const kind in PICK) drawPicker(kind);
}
$("#add-models").onclick = () => { $("#shelf-text").value = ""; $("#shelf-use").value = shelfKind; go("models", "anadir"); };
function drawPlaces() {
  const p = models.places;
  if (!p) return;
  $("#places-now").replaceChildren(el("strong", {textContent: p.current}), state ? `${number(state.disk_free_gb, 0)} GB libres en ese disco` : "");
  $("#places-old").replaceChildren(...(p.lost ? [el("p", {className: "error", textContent: `No encuentro ${p.lost}. ¿Está conectado ese disco? Mientras tanto se usa la carpeta principal.`})] : []),
    ...(p.others.length ? [el("h2", {textContent: "También se ven los modelos de"})] : []),
    ...p.others.map(o => el("div", {className: "place"}, el("p", {}, el("strong", {textContent: o.path}), o.models === 1 ? "1 modelo" : `${o.models} modelos`),
      o.fixed ? null : el("button", {type: "button", className: "quiet", textContent: "Dejar de mirar", onclick: async () => { if (await confirmed(`KiboEngine dejará de mostrar los modelos de ${o.path}. No se borra nada.`, "Dejar de mirar")) await attempt(() => call("/api/carpetas", {forget: o.path}))(); }}))));
}
const places = {typing: null, timer: 0};
async function choose(button, path, extra) {  // abre la ventana de Windows; si no se puede, deja escribir la ruta
  const search = path === "/api/buscar", error = $(search ? "#search-error" : "#places-error"), form = $("#places-type"), buttons = ["#places-change", "#search-all", "#search-pick"].map($);
  error.textContent = ""; form.hidden = true;
  for (const b of buttons) b.disabled = true;
  try { await call(path, extra); }
  catch (e) {
    error.textContent = e.message;
    if (e.message.includes("Escribe la ruta")) { places.typing = {button, path, extra}; error.after(form); form.hidden = false; form.querySelector("input").focus(); }
  }
  for (const b of buttons) b.disabled = false;
  await poll();
  if (search) watchSearch(); else await refreshModels();
}
$("#places-change").onclick = e => choose(e.target, "/api/carpetas", {});
$("#search-all").onclick = e => choose(e.target, "/api/buscar", {});
$("#search-pick").onclick = e => choose(e.target, "/api/buscar", {pick: true});
$("#search-stop").onclick = () => call("/api/buscar", {stop: true}).catch(() => {});
$("#places-type").onsubmit = e => { e.preventDefault(); const {button, path, extra} = places.typing; choose(button, path, {...extra, folder: $("#places-type input").value}); };
async function watchSearch() {
  clearTimeout(places.timer);
  let s;
  try { s = await call("/api/buscar"); } catch { return; }
  const many = s.found.length, short = s.place.length > 60 ? `…${s.place.slice(-58)}` : s.place, all = $("#search-add");
  const add = ids => async e => {
    e.target.disabled = true;
    await attempt(() => call("/api/buscar/anadir", {ids}))();
    e.target.disabled = false; await watchSearch();
    if (ids.length === many && page === "models") { $("#search-live").hidden = true; go("models", "mios"); }
  };
  const most = Math.max(0, ...s.found.map(m => m.gb)), good = s.found.filter(m => m.level !== "no");
  $("#search-live").hidden = !s.running && !s.ended; $("#search-stop").hidden = !s.running;
  $("#search-live p").textContent = s.running ? `Buscando en ${short}${many ? `. Encontrados: ${many}` : ""}`
    : many ? (many === 1 ? "Encontré un modelo que aún no tienes aquí." : `Encontré ${many} modelos que aún no tienes aquí.`) : s.added ? "Añadido. Ya está en Mis modelos." : "No encontré más modelos de texto que los que ya tienes aquí.";
  all.hidden = s.running || good.length < 2; all.textContent = `Añadir los ${good.length}`; all.onclick = add(good.map(m => m.id));
  $("#search-found").replaceChildren(...s.found.sort((a, b) => b.gb - a.gb).map(m => row(m, most, el("button", {type: "button", className: "quiet", textContent: "Añadir", disabled: m.level === "no", onclick: add([m.id])}))));
  const rest = $("#search-others"), shown = s.others.slice(0, 12);
  rest.hidden = s.running || !shown.length;
  rest.textContent = `También vi modelos que KiboEngine todavía no puede usar desde ahí: ${shown.join(", ")}${s.others.length > shown.length ? ` y ${s.others.length - shown.length} más` : ""}.`;
  if (s.running) places.timer = setTimeout(watchSearch, 1000);
}
const plainText = t => t.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
function drawShelf() {
  const words = plainText($("#shelf-text").value).split(/\s+/).filter(Boolean), use = $("#shelf-use").value;
  const list = models.catalog.filter(m => (!use || m.use === use || m.kind === use) && words.every(w => plainText(`${m.name} ${m.id} ${m.note} ${m.license} ${m.use}`).includes(w)));
  const most = Math.max(0, ...models.installed.map(m => m.gb), ...models.catalog.map(m => m.gb));
  // La descarga deja 10 GB de margen. En vídeo lo calcula el servidor: los modelos comparten archivos.
  const lack = m => state && m.kind !== "video" ? Math.max(0, Math.ceil(m.gb + 10 - state.disk_free_gb)) : 0;
  const item = m => {
    const short = lack(m);
    const node = row(m, most, el("button", {className: "main", textContent: "Descargar", disabled: m.level === "no" || short > 0, onclick: async () => { await download(m)(); if (state.downloads[m.id]) go("models", "mios"); }}));
    if (short > 0 && m.level !== "no") node.firstChild.append(el("p", {className: "slow", textContent: `Libera ${short} GB en el disco para poder descargarlo`}));
    return node;
  };
  const group = (title, level) => { const some = list.filter(m => m.level === level).sort((a, b) => (lack(a) > 0) - (lack(b) > 0)); return some.length ? [el("h3", {className: "shelf", textContent: title}), ...some.map(item)] : []; };
  $("#shelf-room").textContent = state ? `Quedan ${number(state.disk_free_gb, 0)} GB libres` : "";
  $("#catalog").replaceChildren(...group("Van bien en este PC", "bien"), ...group("Funcionan, con esperas", "lento"), ...group("Este PC no llega", "no"));
  if (!list.length) $("#catalog").append(el("p", {className: "hint", textContent: words.length || use ? "Nada coincide con la búsqueda. Arriba puedes pegar el enlace de otro modelo." : "Ya tienes todos los modelos de esta lista."}));
}
$("#shelf-text").oninput = $("#shelf-use").onchange = drawShelf;
function drawDownloads() {
  for (const kind in PICK) drawPicked(kind);
  for (const node of document.querySelectorAll("[data-download]")) {
    const d = state.downloads[node.dataset.download];
    if (!d) continue;
    node.querySelector("progress").value = d.done;
    node.querySelector(".live").textContent = `${number(d.gb)} de ${number(d.total_gb)} GB, ${d.waiting ? "esperando la conexión. Continuará sola" : `${number(d.mb_s, 0)} MB/s${d.left_s ? `, faltan unos ${duration(d.left_s)}` : ""}`}`;
  }
}
$("#find").onsubmit = e => {
  e.preventDefault(); $("#found").replaceChildren();
  submit(e.target, async () => {
    const repo = $("#repo").value, show = m => {
      const pick = (m.choices || []).length > 1 ? el("select", {ariaLabel: "Versión del modelo", onchange: async () => {
        pick.disabled = true;
        try { show(await call("/api/modelos/consultar", {repo, file: pick.value})); } catch (e) { alert(e.message); pick.disabled = false; pick.value = m.file; }
      }}, ...m.choices.map(c => el("option", {value: c.file, textContent: `${c.file}, ${number(c.gb)} GB`}))) : null;
      if (pick) pick.value = m.file;
      $("#found").replaceChildren(row({...m, note: `${m.level === "no" ? "" : "Puede funcionar. "}${m.advice}`}, m.gb, el("button", {type: "button", className: "main", textContent: m.local ? "Añadir" : "Descargar", disabled: m.level === "no", onclick: async ev => {
        ev.target.disabled = true;
        await attempt(async () => { await call("/api/modelos/descargar", {repo, file: m.file}); $("#found").replaceChildren(); $("#repo").value = ""; go("models", "mios"); })();
      }})), ...(pick ? [el("p", {className: "hint", textContent: "Versiones de este modelo. He elegido la que mejor va en este PC: las más grandes responden mejor y van más lentas."}), pick] : []));
    };
    show(await call("/api/modelos/consultar", {repo}));
  });
};
$("#quit").onclick = async () => {
  const busy = state && (state.jobs.some(j => j.status === "en marcha") || Object.keys(state.downloads).length || state.graphics.installing || state.bench.running || state.micro.running);
  if (busy && !await confirmed("Hay un trabajo o una descarga en marcha y se detendrá. Los vídeos y las descargas podrán continuar al volver a abrir.", "Cerrar")) return;
  await call("/api/salir", {}).catch(() => {});
  document.body.replaceChildren(el("p", {textContent: "KiboEngine se ha cerrado. Ya puedes cerrar esta ventana."}));
  close();
};
$("#shortcut").onclick = async () => { try { const made = await call("/api/acceso-directo", {}); $("#shortcut-text").textContent = `Creado en ${made.where}`; } catch (e) { $("#shortcut-text").textContent = e.message; } };

/* Componente de vídeo y 3D */
let graphicsKey = "";
function drawGraphics() {
  const g = state.graphics, box = $("#graphics"), key = JSON.stringify([g.ready, g.better, g.installing, g.error]);
  box.hidden = g.ready && !g.better && !g.installing;
  if (box.hidden) return;
  if (key !== graphicsKey) {
    graphicsKey = key;
    const button = (text, body) => el("button", {className: body.stop ? "quiet" : "main", textContent: text, onclick: async e => { e.target.disabled = true; await attempt(() => call("/api/componente", body))(); }});
    box.replaceChildren(el("h3", {textContent: g.better ? "Tu tarjeta gráfica no se está usando para imágenes, vídeo y 3D" : "Componente de imágenes, vídeo y 3D"}),
      el("p", {textContent: g.better ? "El componente instalado es el de procesador. Instala el de tu tarjeta para ir mucho más rápido." : "Hace falta para crear imágenes, vídeos y 3D y para los modelos de texto densos. gpt-oss y OLMoE funcionan sin él."}),
      ...(g.error ? [el("p", {className: "error", textContent: g.error})] : []),
      ...(g.installing ? [el("progress"), el("p", {className: "live"}), button("Cancelar", {stop: true})] : [button(`Instalar, descarga ${number(g.download_gb)} GB`, {})]));
  }
  if (g.installing) box.querySelector(".live").textContent = `Descargando e instalando. ${number(g.got_gb)} de unos ${number(g.download_gb)} GB. Al final tarda unos minutos más`;
}

/* Segundo disco */
let twinsKey = "";
function drawTwins() {
  const t = state.twins, box = $("#twins"), rows = Object.entries(t.models).filter(([, m]) => m.estado !== "no");
  const key = JSON.stringify([t.auto, t.running, t.progress, rows]);
  if (key === twinsKey) return;
  twinsKey = key; box.hidden = false;
  const name = id => models.installed?.find(m => m.id === id)?.name || id;
  const change = auto => async e => {
    if (!auto && !await confirmed("Se borrará la copia y los modelos grandes volverán a leerse de un solo disco. Tus modelos no se tocan.", "Quitar")) return;
    e.target.disabled = true; await attempt(() => call("/api/segundo-disco", {auto}))();
  };
  box.replaceChildren(el("h3", {textContent: "Segundo disco"}),
    el("p", {textContent: t.auto ? "Los modelos que no caben en la RAM van más rápido si se leen de dos discos a la vez. KiboEngine copia solo la parte que más usas, siempre deja espacio libre y la quita si el disco se llena." : "Desactivado. Los modelos grandes se leen de un solo disco."}),
    ...rows.map(([id, m]) => el("p", {className: m.estado === "error" ? "error" : ""}, el("b", {textContent: `${name(id)}: `}), m.texto)),
    ...(t.progress ? [el("p", {className: "live", textContent: `Copiando: ${t.progress}`})] : []),
    el("button", {className: "quiet", textContent: t.auto ? "Quitar la copia y desactivar" : "Activar", onclick: change(!t.auto)}));
}

/* La primera vez: medir el equipo, ajustarse a él y recomendar modelos */
const First = (() => {
  const box = $("#first"), title = $("#first-title"), body = $("#first-body"), error = box.querySelector(".error"), row = box.querySelector(".row");
  const ROLE = {ligero: ["Ligero", "El que menos ocupa"], rapido: ["Rápido", "El que antes contesta"], equilibrado: ["Equilibrado", "Buenas respuestas con soltura"], capaz: ["Más capaz", "El que mejor responde, con más espera"]};
  let phase = "", closed = false, asked = false;
  const button = (text, main, work) => el("button", {type: "button", className: main ? "main" : "quiet", textContent: text, onclick: async e => {
    e.target.disabled = true; error.textContent = "";
    try { await work(); } catch (x) { error.textContent = x.message; e.target.disabled = false; }
  }});
  const say = (text, cls = "") => el("p", {className: cls, textContent: text});
  const send = async what => { await call("/api/primera", what); await poll(); };
  const start = async () => { asked = true; await send({}); };
  function show(name, head, parts, buttons) {
    phase = name; title.textContent = head; body.replaceChildren(...parts); row.replaceChildren(...buttons);
    if (!box.open) box.showModal();
    row.querySelector(".main")?.focus();
  }
  const warning = notes => notes.includes("bateria") ? "Lo medí con batería, y así el equipo va más lento. Con el cargador conectado, vuelve a medirlo desde «Mi PC»."
    : notes.includes("ocupado") ? "Había otros programas trabajando mientras medía. Cuando el equipo esté tranquilo, vuelve a medirlo desde «Mi PC»." : "";
  function picks(list) {
    return models.picks.map(m => {
      const [name, why] = ROLE[m.role], going = state?.downloads[m.id];
      const act = m.here ? button("Usar", true, async () => { use(m); box.close(); }) : going ? say("Descargando", "hint")
        : button(`Descargar, ${number(m.gb)} GB`, false, async () => { await download(m)(); if (state.downloads[m.id]) { box.close(); go("models", "mios"); } });
      return el("article", {className: "pick"}, el("div", {}, el("small", {textContent: `${name}. ${why}`}), el("h3", {textContent: m.name}), el("p", {textContent: m.note}), el("p", {textContent: `${speed(m.seconds_per_word, m.known)}. Ocupa ${number(m.gb)} GB`})), act);
    });
  }
  function results(notes) {
    const pc = models.machine, c = pc.chosen, warn = warning(notes);
    show("fin", "Listo. KiboEngine ya está ajustado a tu PC", [
      say(`${chosen(c)}. ${pc.disk_gb_s ? `Tu disco lee a ${number(pc.disk_gb_s)} GB por segundo. ` : ""}Puedes cambiarlo cuando quieras en Ajustes, Motor.`),
      warn ? say(warn, "slow") : "", el("h3", {className: "shelf", textContent: models.picks.length ? "Modelos que te recomiendo" : ""}), ...picks(),
      models.picks.length ? say("Las velocidades son estimaciones. Mejoran solas a medida que usas los modelos.", "hint") : say("No encontré un modelo de la lista que quepa en este equipo. Revisa el espacio libre del disco.", "hint"),
    ], [button("Empezar", true, async () => { asked = false; box.close(); })]);
  }
  async function tick() {
    const f = state.first;
    if (!opened) return;
    if (f.running && asked) {
      if (phase !== "midiendo") show("midiendo", "Midiendo tu PC", [el("progress", {max: 1}), say("", "live"), say("Tarda menos de un minuto. Es mejor no usar otros programas mientras tanto.", "hint")], [button("Detener", false, async () => { asked = false; await send({stop: true}); box.close(); })]);
      body.querySelector("progress").value = f.part; body.querySelector(".live").textContent = f.text;
      setTimeout(poll, 500);
    } else if (phase === "midiendo" && !f.running) {
      phase = "";
      if (f.error) show("error", "No se pudo medir", [say(f.error)], [button("Cerrar", true, async () => { asked = false; await send({skip: true}); box.close(); })]);
      else if (asked && !f.needed) { await refreshModels(); results(f.notes); }
      else box.close();
    } else if (f.needed && !phase && !closed) {
      show("pregunta", f.changed ? "Tu PC ha cambiado" : "Vamos a ajustar KiboEngine a tu PC", [
        say(f.changed ? "La memoria, la tarjeta o el disco no son los de la última vez. Conviene medirlos otra vez." : "En menos de un minuto mido el disco, el procesador y la tarjeta gráfica. Con eso elijo los ajustes que mejor le van y te recomiendo modelos."),
        say("Si aún no tienes modelos, uso un archivo de prueba de 1 GB que borro al terminar. Nada sale de este PC.", "hint"),
      ], [button("Ahora no", false, async () => { await send({skip: true}); box.close(); }), button("Medir mi PC", true, start)]);
    }
  }
  box.onclose = () => { phase = phase === "midiendo" ? "midiendo" : ""; closed = true; if (phase === "midiendo") { asked = false; phase = ""; } };
  return {
    tick,
    picks(whole, place) { whole.hidden = !models.machine.measured || !models.picks.length; place.replaceChildren(...picks()); },
    card() {
      const f = state?.first, note = $("#measure"), done = models.machine.measured, warn = f ? warning(f.notes) : "";
      if (!f) return;
      note.hidden = false;
      note.querySelector("p").textContent = warn || (done ? `Medido el ${new Date(`${done}T12:00`).toLocaleDateString("es", {day: "numeric", month: "long", year: "numeric"})}. Repítelo si cambias algo del equipo o si va más lento de lo normal.` : "Mide el equipo para que KiboEngine elija sus ajustes y te recomiende modelos. Tarda menos de un minuto.");
      const b = note.querySelector("button");
      b.textContent = done ? "Medir de nuevo" : "Medir mi PC"; b.className = done && !f.repeat ? "quiet" : "main"; b.onclick = attempt(start);
    },
  };
})();

/* Ajustes del motor */
let tuneValues = {}, tuneTimer = 0, tuneTurn = 0;
const knobText = (k, v) => k.key === "tarjeta" ? (v ? "Sí" : "No") : v === null ? "Automático" : `${number(v, 2)}${k.unit ? ` ${k.unit}` : ""}`;
async function openTune() {
  const list = $("#tune-model"), had = list.value || store.get("model");
  const texts = models.installed.filter(m => m.kind === "texto" && !m.problem && m.mode === "enjambre");
  list.replaceChildren(...texts.map(m => el("option", {value: m.id, textContent: m.name})));
  if (texts.some(m => m.id === had)) list.value = had;
  await loadTune({});
}
async function loadTune(extra, path = "/api/ajustes") {
  const box = $("#tune .error"), turn = ++tuneTurn;
  box.textContent = "";
  try {
    const data = await call(path, {model: $("#tune-model").value, ...extra});
    if (turn !== tuneTurn) return false;
    if (!extra.values || extra.save) { tuneValues = Object.fromEntries(data.knobs.filter(k => k.mine).map(k => [k.key, k.value])); drawKnobs(data); }
    showTune(data);
    return true;
  } catch (e) { if (turn === tuneTurn) box.textContent = e.message; return false; }
}
function drawKnobs(data) {
  $("#knobs").replaceChildren(...data.knobs.map(k => {
    const id = `knob-${k.key}`, flag = k.key === "tarjeta", start = k.value ?? k.min;
    const input = flag ? el("input", {type: "checkbox", id, checked: k.value, disabled: !k.works}) : el("input", {type: "range", id, min: k.min, max: k.max, step: k.step, value: start, disabled: !k.works});
    const shown = el("output", {htmlFor: id});
    const back = el("button", {type: "button", className: "quiet", textContent: "Automático", onclick: () => { delete tuneValues[k.key]; if (flag) input.checked = k.auto; else input.value = k.auto ?? k.min; preview(); }});
    input.oninput = () => { tuneValues[k.key] = flag ? input.checked : +input.value; preview(); };
    const node = el("section", {className: "knob"}, el("div", {className: "knob-top"}, el("label", {htmlFor: id, textContent: k.name}), shown, back), input,
      el("p", {textContent: k.what}),
      el("ul", {}, el("li", {}, el("b", {textContent: flag ? "Si la activas: " : "Si subes: "}), k.more), el("li", {}, el("b", {textContent: flag ? "Si la quitas: " : "Si bajas: "}), k.less)),
      el("p", {className: "knob-hint"}));
    node.dataset.key = k.key;
    const paint = () => { const mine = k.key in tuneValues, v = mine ? tuneValues[k.key] : k.auto; shown.textContent = `${knobText(k, v)}${mine || v === null ? "" : ", automático"}`; back.hidden = !mine; };
    const preview = () => { paint(); clearTimeout(tuneTimer); tuneTimer = setTimeout(() => loadTune({values: tuneValues}), 150); };
    paint();
    return node;
  }));
}
function showTune(data) {
  for (const k of data.knobs) {
    const p = $(`#knobs [data-key="${k.key}"] .knob-hint`);
    p.textContent = k.hint; p.classList.toggle("warn", k.warn);
  }
  const m = data.measured, box = $("#tune-effect"), a = data.after, b = data.before;
  $("#tune-measured").textContent = m.fecha ? `Medido el ${m.fecha}` : "Sin medir todavía. Tarda unos segundos y hace mejores las estimaciones";
  box.hidden = !a;
  if (a) {
    const say = x => `${number(1 / x.segundos)} tokens por segundo y ${number(x.ram_gb)} GB de RAM`, same = a.segundos === b.segundos && a.ram_gb === b.ram_gb;
    box.textContent = `Estimado al escribir: ${say(a)}. ${same ? "Es lo mismo que en automático." : `En automático: ${say(b)}.`}`;
  }
}
$("#tune-model").onchange = () => loadTune({values: tuneValues});
$("#tune-auto").onclick = async () => { if (await loadTune({values: {}, save: true})) $("#tune [role=status]").textContent = "Todo vuelve a ser automático"; };
$("#tune-measure").onclick = async e => { e.target.disabled = true; e.target.textContent = "Midiendo…"; await loadTune({}, "/api/ajustes/medir"); e.target.disabled = false; e.target.textContent = "Medir este equipo"; };
$("#tune").onsubmit = async e => { e.preventDefault(); clearTimeout(tuneTimer); if (await loadTune({values: tuneValues, save: true})) $("#tune [role=status]").textContent = "Guardado. Se usa desde el próximo mensaje"; };

/* Lecturas guardadas */
let memoKey = "";
function drawMemo() {
  const m = state.memo, box = $("#memo"), key = JSON.stringify(m);
  if (key === memoKey) return;
  memoKey = key; box.hidden = false;
  const send = body => async e => { e.target.disabled = true; await attempt(() => call("/api/lecturas", body))(); e.target.disabled = false; };
  box.replaceChildren(el("h3", {textContent: "Lecturas guardadas"}),
    el("p", {textContent: m.auto ? `Cuando un modelo de expertos ya leyó un texto largo, no lo vuelve a calcular: lo recupera del disco. Ocupa ${number(m.gb)} GB de 8 como máximo. Se queda en este PC y se borra al borrar una conversación.` : "Desactivado. Cada texto se calcula entero cada vez que hay que leerlo."}),
    ...(m.auto && m.gb ? [el("button", {className: "quiet", textContent: "Borrar lo guardado", onclick: send({clear: true})})] : []),
    el("button", {className: "quiet", textContent: m.auto ? "Borrar y desactivar" : "Activar", onclick: send({auto: !m.auto})}));
}

/* Controlador de NVIDIA */
let driverKey = "";
function drawDriver() {
  const d = state.driver, box = $("#driver"), key = JSON.stringify(d);
  if (key === driverKey) return;
  driverKey = key; box.hidden = !d;
  if (d) box.replaceChildren(el("h3", {textContent: d.title}), el("p", {textContent: d.text}), el("a", {className: "quiet", href: d.link, target: "_blank", rel: "noopener", textContent: "Abrir la página de NVIDIA"}));
}

/* Medir el PC */
let shown = null;
async function drawBench() {
  const b = state.bench, live = $("#bench-live");
  live.hidden = $("#bench-stop").hidden = !b.running;
  $("#bench .main").hidden = b.running; $("#bench-model").disabled = b.running;
  $("#bench .main").disabled = !$("#bench-model").options.length;
  if (b.running) { live.querySelector("progress").value = b.progress; live.querySelector("p").textContent = `${b.stage}. No uses el PC para otra cosa mientras tanto: cambiaría el resultado.`; }
  if (b.error) $("#bench .error").textContent = b.error;
  if (b.last === shown) return;
  shown = b.last; $("#report").hidden = !b.last;
  if (!b.last) return;
  const path = `/mediciones/${b.last}.txt`, answer = await fetch(path);
  if (!answer.ok) { $("#report").hidden = true; return; }
  $("#report pre").textContent = await answer.text();
  $("#report-file").href = path; $("#report-file").download = `KiboEngine-${b.last}.txt`; $("#report span").textContent = "";
}
$("#bench").onsubmit = async e => {
  e.preventDefault();
  $("#bench .error").textContent = "";
  try { await call("/api/medicion", {model: $("#bench-model").value}); } catch (x) { $("#bench .error").textContent = x.message; }
  poll();
};
$("#bench-stop").onclick = () => call("/api/medicion/parar", {}).then(poll);
$("#report-copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("#report pre").textContent); $("#report span").textContent = "Copiado"; }
  catch { getSelection().selectAllChildren($("#report pre")); $("#report span").textContent = "Pulsa Ctrl+C para copiarlo"; }
};
$("#version").onclick = () => go("pc", "equipo");

/* Experimental: KiboMicro */
function drawMicro() {
  const m = state.micro, none = !$("#micro-model").options.length, box = $("#micro-out"), wait = m.total + m.count - 1;
  $("#micro .main").hidden = m.running; $("#micro .main").disabled = none; $("#micro-stop").hidden = !m.running;
  for (const f of ["#micro-text", "#micro-model", "#micro-count"]) $(f).disabled = m.running;
  if (none) $("#micro .error").textContent = "Descarga antes gpt-oss 20B o 120B en Biblioteca.";
  else if (m.error) $("#micro .error").textContent = m.error;
  box.hidden = !m.model;
  if (box.hidden) return;
  const done = Math.max(0, m.read + m.made - (m.made ? 1 : 0)), bar = box.querySelector("progress"), left = m.seconds ? m.seconds * (wait - done) : 0;
  bar.hidden = !m.running; bar.value = m.total ? done / wait : 0;
  $("#micro-stage").textContent = !m.running ? (m.made ? (m.made < m.count ? "Detenido." : "Terminado.") : "") : !m.total ? "Preparando" : m.made ? `Escribiendo: ${m.made} de ${m.count}${left > 1 ? `, faltan unos ${duration(left)}` : ""}` : `Leyendo tu frase: ${m.read} de ${m.total}`;
  box.querySelector("blockquote span").textContent = m.text; box.querySelector("blockquote strong").textContent = m.said;
  const facts = [["RAM del motor", m.engine_kb && `${number(m.engine_kb, 0)} KB`], ["RAM de todo el programa", m.peak_kb && `${number(m.peak_kb / 1024)} MB`], ["Tiempo por trozo", m.seconds && `${number(m.seconds)} s`], ["Lee del disco en cada trozo", m.gb && `${number(m.gb)} GB`]];
  box.querySelector("dl").replaceChildren(...facts.filter(f => f[1]).flatMap(([k, v]) => [el("dt", {textContent: k}), el("dd", {textContent: v})]));
}
$("#micro").onsubmit = async e => {
  e.preventDefault(); $("#micro .error").textContent = "";
  try { await call("/api/experimental", {model: $("#micro-model").value, text: $("#micro-text").value, count: Number($("#micro-count").value)}); } catch (x) { $("#micro .error").textContent = x.message; }
  poll();
};
$("#micro-stop").onclick = () => call("/api/experimental/parar", {}).then(poll);

/* Uso del PC, cada segundo mientras la ventana se ve */
let quickest = 0.5e9, measuring = false;
const rate = v => v >= 1e9 ? `${number(v / 1e9)} GB/s` : `${number(v / 1e6, 0)} MB/s`;
async function measure() {
  if (document.hidden || measuring || $("#meters").hidden) return;
  measuring = true;
  try {
    const m = await call("/api/medidor"), rows = [["Procesador", `${m.cpu} %`, m.cpu], ["RAM", `${number(m.ram.used)} de ${number(m.ram.total)} GB`, 100 * m.ram.used / m.ram.total]];
    if (m.gpu) rows.push([state?.gpu?.name || "Tarjeta gráfica", `${m.gpu.load} %`, m.gpu.load], ["Memoria gráfica", `${number(m.gpu.used)} de ${number(m.gpu.total)} GB`, 100 * m.gpu.used / m.gpu.total]);
    quickest = Math.max(quickest, 1e9 * (models.machine?.disk_gb_s || 0), ...m.disks.map(d => d.read + d.write));
    for (const d of m.disks) rows.push([`Disco ${d.name}`, d.read + d.write < 1e6 ? "En reposo" : d.read >= d.write ? `Lee ${rate(d.read)}` : `Escribe ${rate(d.write)}`, 100 * (d.read + d.write) / quickest]);
    const box = $("#meters");
    if (box.children.length !== rows.length) box.replaceChildren(...rows.map(() => el("div", {className: "meter"}, el("span"), el("b"), el("i", {}, el("u")))));
    rows.forEach(([name, text, full], i) => {
      const [a, b, c] = box.children[i].children;
      a.textContent = name; b.textContent = text; c.firstChild.style.width = `${Math.min(100, full)}%`;
    });
  } catch { /* el servidor se está cerrando: lo dice poll */ }
  measuring = false;
}
document.addEventListener("visibilitychange", measure);
function fold(open) {
  $("#meters").hidden = !open; $("#fold").ariaExpanded = open;
  $("#fold").title = open ? "Ocultar" : "Mostrar procesador, RAM, tarjeta y discos";
  store.set("meters", open ? "si" : "no"); measure();
}
$("#fold").onclick = () => fold($("#meters").hidden);

/* Estado del PC */
let shape = "", version = null;
async function poll() {
  try {
    state = await call("/api/estado");
    if (version && version !== state.version) return location.reload();  // se abrió otra versión: esta página es de la anterior
    version = state.version;
  } catch (e) { $("#chat-state").textContent = e.message; return; }
  const c = state.chat, label = {cargando: "Cargando", listo: "En memoria", respondiendo: "Respondiendo", cerrado: "Cerrado"};
  $("#chat-state").textContent = c ? c.id === $("#chat-model").value ? label[c.state] : `${label[c.state]}: ${c.name}` : ""; $("#chat-state").title = c ? `${c.name}. ${c.where || ""}` : "";
  $("#release").hidden = !c || c.state !== "listo";
  const job = state.jobs.find(j => j.status === "en marcha"), load = Object.values(state.downloads)[0], box = $("#activity");
  box.hidden = !job && !load && !state.agent && !state.bench.running && !state.micro.running && !state.twins.progress;
  if (state.agent) { box.textContent = state.agent.waiting ? "Un agente espera tu permiso" : `Agente trabajando: ${state.agent.title}`; box.onclick = () => go("agent"); }
  else if (job) { box.textContent = `${job.title}: ${Math.round(100 * job.progress)} %${job.left_s ? `, faltan unos ${duration(job.left_s)}` : ""}`; box.onclick = () => go({video: "video", imagen: "image"}[job.kind] || "shape", "crear"); }
  else if (load) { box.textContent = `Descargando ${load.name}: ${Math.floor(100 * load.done)} %`; box.onclick = () => go("models", "mios"); }
  else if (state.bench.running) { box.textContent = `Midiendo el PC: ${Math.round(100 * state.bench.progress)} %`; box.onclick = () => go("pc", "medir"); }
  else if (state.micro.running) { box.textContent = "KiboMicro está escribiendo"; box.onclick = () => go("pc", "micro"); }
  else if (state.twins.progress) { box.textContent = `Preparando el segundo disco: ${state.twins.progress}`; box.onclick = () => go("settings", "datos"); }
  $("#version").textContent = `Versión ${state.version}`;
  $("#about").textContent = `KiboEngine ${state.version}. Todo se calcula en este PC.`;
  $("#pc-mark").hidden = !state.driver && !state.graphics.better;
  drawDriver(); drawBench(); drawMicro(); First.tick();
  drawGraphics(); drawTwins(); drawMemo();
  drawWorks("imagen", $("#image-works")); guessImage(); drawWorks("video", $("#video-works")); drawWorks("3d", $("#shape-works"));
  const now = JSON.stringify([Object.keys(state.downloads), state.download_errors]);
  if (now !== shape) { shape = now; await refreshModels(); } else drawDownloads();
}

(async () => {
  const step = text => { $("#splash p").textContent = text; };
  talk = fresh();
  $("#effort").value = store.get("effort") || "low";
  $("#pace").value = store.get("pace") || "normal";
  drawScenes([""]);
  step("Conectando con el motor");
  // Al abrir, el servidor puede tardar un poco más que la ventana.
  for (let i = 0; !state && i < 40; i++) { await poll(); if (!state) await new Promise(r => setTimeout(r, 500)); }
  if (state) {
    try {
      step("Revisando tus modelos"); await refreshModels();
      step("Abriendo tus conversaciones"); await listTalks();
    } catch (e) { $("#chat-state").textContent = e.message; }
  }
  drawTalk();
  fold(store.get("meters") !== "no");
  go(...(store.get("page") || "text").split("/"));
  opened = true;
  if (page === "agent") listTalks().catch(() => {});
  $("#splash").remove();
  call("/api/lista", {}).catch(() => {});  // la ventana de carga del programa ya puede cerrarse
  setInterval(measure, 1000); setInterval(poll, 2500);
})();
