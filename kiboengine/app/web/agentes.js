"use strict";
/* Agentes: la tarea se hace en el servidor y aquí se ven los pasos y se dan los permisos. */
const Agent = (() => {
  const box = $("#work");
  let task = null, running = null, places = store.get("agent-folder") || "";
  const start = () => ({id: crypto.randomUUID().replaceAll("-", ""), title: "", view: []});
  const name = path => path.replace(/[\\/]+$/, "").split(/[\\/]/).pop();

  /* Qué hace cada herramienta, en palabras. */
  const SAY = {
    ver_carpeta: a => `Mirar la carpeta${a.carpeta ? ` ${a.carpeta}` : ""}`, leer_archivo: a => `Leer ${a.archivo}`, ver_imagen: a => `Ver la imagen ${a.archivo}`, leer_imagen: a => `Leer la imagen ${a.archivo}${+a.pagina > 1 ? `, página ${a.pagina}` : ""}`, mirar_archivos: a => `Mirar ${(a.archivos || "").replace(/[[\]"]/g, "")}`, buscar_texto: a => `Buscar «${a.texto}» en los archivos`,
    escribir_archivo: a => `Escribir ${a.archivo}`, editar_archivo: a => `Cambiar ${a.archivo}`, mover_archivo: a => `Mover ${a.archivo} a ${a.destino}`, borrar_archivo: a => `Borrar ${a.archivo}`,
    consultar_datos: a => a.sql ? `Consultar ${a.archivo}` : `Mirar las tablas de ${a.archivo}`, calcular: a => `Calcular ${a.expresion}`, calcular_fecha: () => "Calcular una fecha",
    actualizar_plan: () => "Actualizar el plan", guardar_nota: () => "Guardar una nota", leer_notas: () => "Leer sus notas", preguntar_al_usuario: () => "Preguntarte",
    ejecutar_comando: () => "Ejecutar una orden", ejecutar_python: () => "Ejecutar un programa de Python", buscar_web: a => `Buscar «${a.texto}» en internet`, abrir_pagina: a => `Abrir ${a.url}`,
  };
  const LABEL = {archivo: "Archivo", pagina: "Página", detalle: "Con detalle", contenido: "Contenido", buscar: "Texto actual", reemplazar: "Texto nuevo", todas: "Todas las veces que aparece", destino: "Destino", orden: "Orden", codigo: "Programa", segundos: "Tiempo máximo, en segundos", nota: "Nota", url: "Dirección", desde_letra: "Desde la letra", enlaces: "Con enlaces"};
  const RISK = {ejecutar_comando: "Puede tocar cualquier cosa de tu PC, también fuera de la carpeta. Léela entera antes de permitirla.", ejecutar_python: "Puede tocar cualquier cosa de tu PC, también fuera de la carpeta. Léelo entero antes de permitirlo.",
    borrar_archivo: "Queda una copia en .kiboengine/copias, dentro de la carpeta.", editar_archivo: "Queda una copia del original en .kiboengine/copias.", escribir_archivo: "Si ya existe, queda una copia del original en .kiboengine/copias.", abrir_pagina: "El sitio verá tu dirección de internet y la página que pide."};
  const say = (tool, args) => { try { return (SAY[tool] || (() => tool))(args || {}).slice(0, 160); } catch { return tool; } };

  const pics = Pictures.on($("#order"), () => $("#agent-model").value, $("#agent-state-pics"));
  const step = c => {
    const node = el("li", {className: c.result === null ? "now" : c.error ? "bad" : ""}), plan = c.name === "actualizar_plan" && c.result && !c.error;
    const args = Object.entries(c.args || {}).map(([k, v]) => `${LABEL[k] || k}: ${v}`).join("\n");
    const more = el("details", {open: !!plan}, el("summary", {}, el("span", {textContent: c.error === "No autorizada" ? `${say(c.name, c.args)}. No lo permitiste` : say(c.name, c.args)})));
    if (plan) more.append(el("pre", {textContent: c.result}));
    else { if (args) more.append(el("pre", {textContent: args})); if (c.result) more.append(el("div", {textContent: "Resultado"}), el("pre", {textContent: c.result})); }
    if (c.pics) { more.open = true; more.append(Pictures.show(c.pics)); }
    node.append(more);
    return node;
  };
  /* La vista guardada y la que llega en directo se dibujan igual. */
  function paint(view, extra) {
    const out = [];
    let last = null;
    const group = () => { if (!last) out.push(last = el("div", {className: "it"})); return last; };
    for (const v of view) {
      if (v.me !== undefined) { last = null; out.push(el("div", {className: "me"}, Pictures.show(v.pics), v.me)); }
      else if (v.think !== undefined) group().append(thinking(v.think));
      else if (v.text !== undefined) { if (v.text.trim()) group().append(rich(v.text)); }
      else if (v.call) { const g = group(); if (g.lastChild?.className !== "steps") g.append(el("ul", {className: "steps"})); g.lastChild.append(step(v.call)); }
      else if (v.note) group().append(el("small", {textContent: v.note}));
    }
    if (extra) { group(); out.push(extra); }
    const near = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
    box.replaceChildren(...out);
    if (near) box.scrollTop = box.scrollHeight;
  }
  function draw() {
    if (task.view.length || running) return paint(task.view, running?.wait);
    const any = $("#agent-model").options.length, ideas = ["¿Qué hay en esta carpeta? Resúmelo.", "Busca la fecha de vencimiento en los contratos y dime de qué archivo sale.", "Suma los importes de cada mes en la tabla de gastos."];
    box.replaceChildren(el("div", {className: "empty"}, el("h2", {textContent: any ? "¿Qué quieres que haga?" : "Falta un modelo que sepa usar herramientas"}),
      el("p", {className: "hint", textContent: any ? "Trabaja en la carpeta que elijas y te pide permiso antes de cambiar algo. Una tarea suele tardar entre medio minuto y varios minutos." : "Descarga gpt-oss 20B o Gemma 4 26B."}),
      any ? el("div", {className: "ideas"}, ...ideas.map(t => el("button", {type: "button", textContent: t, onclick: () => { $("#job").value = t; grow(); $("#job").focus(); }})))
        : el("button", {className: "main", textContent: "Elegir un modelo", onclick: () => go("models", "anadir")})));
  }
  function folder(path) {
    places = path; $("#folder").value = path; $("#folder-pick").title = path;
    $("#folder-pick span").textContent = path ? name(path) || path : "Elegir carpeta";
    if (path) store.set("agent-folder", path);
  }
  function buttons() {
    $("#agent-send").hidden = !!running; $("#agent-halt").hidden = !running;
    for (const f of ["#agent-model", "#agent-pace", "#agent-effort", "#folder", "#folder-pick", "#can", "#web"]) $(f).disabled = !!running;
  }
  const grow = () => { const p = $("#job"); p.style.height = "auto"; p.style.height = p.scrollHeight + 2 + "px"; };

  /* Un permiso o una pregunta */
  function permit(q) {
    const card = el("div", {className: "permit", role: "group"}), row = el("div", {className: "row"});
    const send = async value => {
      for (const b of row.children) b.disabled = true;
      try { await call("/api/agente/responder", {n: q.n, value}); } catch (e) { row.append(e.message); }
      running && (running.asking = null); refresh();
    };
    if (q.kind === "pregunta") {
      const input = el("input", {ariaLabel: "Tu respuesta"});
      input.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); if (input.value.trim()) send(input.value.trim()); } };
      row.append(input, el("button", {type: "button", className: "main", textContent: "Responder", onclick: () => input.value.trim() && send(input.value.trim())}));
      card.append(el("h3", {textContent: q.text}), row);
      setTimeout(() => input.focus());
      return card;
    }
    card.append(el("h3", {textContent: `¿Permites esto? ${say(q.name, q.args)}`}));
    if (RISK[q.name]) card.append(el("p", {textContent: RISK[q.name]}));
    for (const [k, v] of Object.entries(q.args)) card.append(el("h4", {textContent: LABEL[k] || k}), el("pre", {textContent: v}));
    row.append(el("button", {type: "button", className: "main", textContent: "Permitir", onclick: () => send("si")}), el("button", {type: "button", className: "quiet", textContent: "No permitir", onclick: () => send("no")}));
    if (!q.once) row.append(el("button", {type: "button", className: "quiet", textContent: "Permitir siempre en esta tarea", title: `No volverá a preguntar por ${q.name} hasta que empieces otra tarea o cambies lo que puede hacer`, onclick: () => send("siempre")}));
    card.append(row);
    return card;
  }
  let drawing = false;
  function refresh() {
    if (drawing) return;
    drawing = true;
    requestAnimationFrame(() => { drawing = false; if (running && running.task === task) { paint(task.view, running.asking || running.wait); if (running.asking) box.scrollTop = box.scrollHeight; } });
  }

  async function ask(text, images) {
    const model = $("#agent-model").value, where = $("#folder").value.trim();
    if (!model) return go("models", "anadir");
    if (!where) { $("#agent-state").textContent = "Elige una carpeta"; return $("#folder-pick").focus(); }
    folder(where);
    const mine = task, before = task.view.length, wait = el("p", {className: "wait", textContent: "Preparando…"}), begin = performance.now();
    task.title ||= text.replace(/\s+/g, " ").slice(0, 60);
    task.view.push({me: text, ...(images.length ? {pics: images} : {})});
    let doing = "Preparando", end = null, error = null;
    running = {task: mine, wait, asking: null}; $("#agent-state").textContent = ""; buttons(); refresh();
    box.scrollTop = box.scrollHeight;
    const clock = setInterval(() => { wait.textContent = `${doing}… ${duration((performance.now() - begin) / 1000)}`; }, 500);
    const add = (kind, piece) => { const last = mine.view.at(-1); if (last[kind] !== undefined) last[kind] += piece; else mine.view.push({[kind]: piece}); };
    try {
      const answer = await fetch("/api/agente", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({id: mine.id, task: text, images, model, folder: where, can: $("#can").value, web: $("#web").checked, effort: $("#agent-effort").value, pace: $("#agent-pace").value})});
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
          if (d.loading) doing = "Cargando el modelo";
          else if (d.eyes) doing = "Abriendo la parte que ve imágenes";
          else if (d.reading !== undefined) doing = `Leyendo, ${d.reading} %`;
          else if (d.think) { doing = "Pensando"; add("think", d.think); }
          else if (d.text) { doing = "Escribiendo"; add("text", d.text); }
          else if (d.call) { doing = "Usando una herramienta"; mine.view.push({call: {...d.call, result: null, error: null}}); }
          else if (d.ask) { doing = "Esperando tu respuesta"; running.asking = permit(d.ask); poll(); }
          else if (d.result) { doing = "Leyendo el resultado"; running.asking = null; Object.assign(mine.view.findLast(v => v.call?.id === d.result.id).call, d.result); }
          else if (d.end) end = d.end;
          else if (d.error) error = d.error;
          if (!d.waiting) refresh();
        }
      }
      if (!end && !error) error = "La tarea se cortó";
    } catch (e) { error = e.message; }
    clearInterval(clock);
    error ||= end?.error;
    running = null; buttons();
    if (end?.saved) mine.view.push({note: end.note});
    else { mine.view.length = before; if (!before) mine.title = ""; $("#job").value ||= text; pics.put(images); grow(); }
    if (task === mine) { draw(); if (error) { box.append(el("p", {className: "error", role: "alert", textContent: error})); } box.scrollTop = box.scrollHeight; }
    if (page === "agent") listTalks();
    poll();
  }

  $("#job").oninput = grow;
  $("#job").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#order").requestSubmit(); } };
  $("#order").onsubmit = e => {
    e.preventDefault();
    const text = $("#job").value.trim();
    if (!text && !pics.any() || running || !pics.check()) return;
    if (!$("#folder").value.trim()) { $("#agent-state").textContent = "Elige una carpeta"; return $("#folder-pick").focus(); }
    $("#job").value = ""; grow(); ask(text || "¿Qué ves en la imagen?", pics.take());
  };
  $("#agent-halt").onclick = () => call("/api/agente/parar", {}).catch(() => {});
  $("#folder-pick").onclick = async e => {
    e.currentTarget.disabled = true; $("#agent-state").textContent = "";
    try { const got = await call("/api/agente/carpeta", {}); if (got.folder) folder(got.folder); } catch (x) { $("#agent-state").textContent = x.message; $("#folder").focus(); }
    $("#folder-pick").disabled = !!running;
  };
  $("#folder").onchange = e => folder(e.target.value.trim());
  $("#can").onchange = e => store.set("agent-can", e.target.value);
  $("#web").onchange = e => store.set("agent-web", e.target.checked ? "si" : "no");
  $("#agent-model").onchange = e => { store.set("agent-model", e.target.value); pics.check(); };
  $("#agent-effort").onchange = e => store.set("agent-effort", e.target.value);
  $("#agent-pace").onchange = e => store.set("pace", e.target.value);
  const choose = (id, value) => { if (value && [...$(id).options].some(o => o.value === value)) $(id).value = value; };

  task = start(); folder(places);
  choose("#can", store.get("agent-can")); choose("#agent-effort", store.get("agent-effort")); choose("#agent-pace", store.get("pace") || "normal");
  $("#web").checked = store.get("agent-web") === "si";
  return {
    check: () => pics.check(),
    id: () => task.id,
    busy: id => running?.task.id === id,
    open() { draw(); $("#job").focus(); },
    fresh() { task = running ? running.task : start(); draw(); listTalks(); $("#job").focus(); },
    async load(id) {
      if (running) task = running.task;
      else {
        task = await call(`/api/agentes/${id}`);
        folder(task.folder); choose("#can", task.can); choose("#agent-model", task.model); $("#web").checked = task.web;
      }
      draw(); box.scrollTop = box.scrollHeight; listTalks();
    },
    gone(id) { if (task.id === id) { task = start(); draw(); } },
    models(texts) {
      const able = texts.filter(m => m.tools), chosen = $("#agent-model").value || store.get("agent-model");
      $("#agent-model").replaceChildren(...able.map(m => el("option", {value: m.id, textContent: m.name})));
      $("#agent-model").hidden = !able.length; choose("#agent-model", chosen);
      if (page === "agent" && !task.view.length && !running) draw();
    },
  };
})();
