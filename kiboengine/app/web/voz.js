"use strict";
/* Voz a texto: grabar con el micrófono o elegir un archivo. El navegador lo convierte a 16 kHz y el modelo lo escribe en este PC. */
const Voz = (() => {
  const RATE = 16000, MIC = '<path d="M12 3a3 3 0 0 0-3 3v5a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21"/>', SQUARE = '<rect x="7" y="7" width="10" height="10" rx="1.5"/>';
  let recording = null, working = null;
  const clock = s => { const h = Math.floor(s / 3600), two = n => String(Math.floor(n)).padStart(2, "0"); return `${h ? `${h}:` : ""}${two(s % 3600 / 60)}:${two(s % 60)}`; };
  const usable = () => models.installed.filter(m => m.kind === "audio" && m.mode !== "habla" && !m.problem);
  const chosen = () => { const have = usable(), id = store.get("model-audio"); return have.find(m => m.id === id) || have[0]; };

  /* De cualquier formato que abra el navegador a números de 16 bits, un canal, 16 kHz. */
  async function samples(blob) {
    let sound;
    try { sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer()); }
    catch { throw Error("No se pudo abrir este archivo. Prueba con MP3, M4A, WAV, OGG o MP4"); }
    const out = new Int16Array(sound.length), all = Array.from({length: sound.numberOfChannels}, (_, i) => sound.getChannelData(i));
    for (let i = 0; i < out.length; i++) { let s = 0; for (const c of all) s += c[i]; out[i] = Math.max(-1, Math.min(1, s / all.length)) * 32767; }
    return out;
  }

  /* Envía el audio y avisa de cada trozo escrito. */
  async function hear(pcm, model, language, each) {
    if (working) throw Error("Ya se está pasando otro audio a texto");
    if (!pcm.length) throw Error("La grabación está vacía");
    working = new AbortController();
    let end = null, total = pcm.length / RATE;
    try {
      const answer = await fetch(`/api/voz?${new URLSearchParams({modelo: model.id, idioma: language})}`, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: pcm.buffer, signal: working.signal});
      if (!answer.ok) throw Error((await answer.json()).error);
      const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
      let rest = "";
      for (;;) {
        const {value, done} = await reader.read();
        if (done) break;
        const pieces = (rest + value).split("\n\n");
        rest = pieces.pop();
        for (const p of pieces) {
          const d = JSON.parse(p.slice(6));
          if (d.error) throw Error(d.error);
          if (d.note) each([], 0, d.note);
          if (d.parts) each(d.parts, d.done / total);
          if (d.end) end = d.end;
        }
      }
      if (!end) throw Error("Se cortó antes de terminar");
      return end;
    } catch (e) { if (e.name === "AbortError") throw Error("Detenido"); throw e; }
    finally { working = null; }
  }

  /* Abre el micrófono elegido. Si falla con esos ajustes, prueba con el de Windows y luego sin pedir nada especial. */
  const WHY = {
    lejos: "Esta ventana no puede usar el micrófono. Abre KiboEngine con su icono, en el mismo PC en el que está instalado",
    NotAllowedError: "No hay permiso para usar el micrófono",
    NotFoundError: "No encuentro ningún micrófono en este PC",
    NotReadableError: "Hay un micrófono, pero Windows no deja abrirlo",
  };
  async function microphone() {
    const fail = (kind, name = kind) => Object.assign(Error(WHY[kind] || `No se pudo abrir el micrófono (${name})`), {mic: kind});
    if (!navigator.mediaDevices?.getUserMedia) throw fail("lejos");
    const wish = {channelCount: 1, noiseSuppression: store.get("mic-ruido") !== "no", autoGainControl: true}, id = store.get("mic");
    let last;
    for (const audio of [...(id ? [{...wish, deviceId: {exact: id}}] : []), wish, true]) {
      try { return await navigator.mediaDevices.getUserMedia({audio}); }
      catch (e) { last = e; if (e.name === "NotAllowedError") break; }
    }
    throw fail(last.name);
  }
  /* Un fallo del micrófono lleva a la prueba, que dice cómo arreglarlo. */
  const tell = (box, e) => { box.replaceChildren(e.message, ...(e.mic ? [". ", el("button", {type: "button", className: "link", textContent: "Ver cómo arreglarlo", onclick: () => { go("settings", "voz"); Settings.explain(e); }})] : [])); };

  /* Micrófono. ``tick`` recibe los segundos grabados. Devuelve una función que termina y da el audio. */
  async function record(tick) {
    const stream = await microphone();
    const machine = new MediaRecorder(stream), chunks = [], begin = performance.now();
    machine.ondataavailable = e => chunks.push(e.data);
    machine.start(1000); tick(0);
    const timer = setInterval(() => tick((performance.now() - begin) / 1000), 500);
    return () => new Promise(done => {
      clearInterval(timer);
      machine.onstop = () => { stream.getTracks().forEach(t => t.stop()); done(new Blob(chunks, {type: machine.mimeType})); };
      machine.stop();
    });
  }

  /* El botón de dictar de Texto y de Agentes: escribe en el cuadro donde esté el cursor. */
  function dictation(button, field, note) {
    const face = on => { button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${on ? SQUARE : MIC}</svg>`; button.classList.toggle("on", on); button.ariaLabel = button.title = on ? "Terminar de dictar" : "Dictar"; };
    let stop = null;
    face(false);
    button.onclick = async () => {
      const model = chosen();
      if (!model) { note("Para dictar hace falta un modelo de voz. Elígelo aquí"); return go("audio", "transcribir"); }
      button.disabled = true;
      try {
        if (!stop) {
          if (recording) throw Error("Ya se está grabando");
          recording = stop = await record(s => note(`Te escucho, ${clock(s)}`)); face(true); button.disabled = false;
          return;
        }
        const end = stop; stop = recording = null; face(false); note("Escribiendo lo que dijiste");
        let said = "";
        await hear(await samples(await end()), model, store.get("voz-idioma") || "", parts => { said += (said ? " " : "") + parts.map(p => p[2]).join(" "); });
        if (said) {
          const a = field.selectionStart, before = field.value.slice(0, a), after = field.value.slice(field.selectionEnd), gap = before && !/\s$/.test(before) ? " " : "";
          field.value = before + gap + said + after; field.selectionStart = field.selectionEnd = (before + gap + said).length;
          field.dispatchEvent(new Event("input")); field.focus(); note("");
        } else note("No oí a nadie hablar");
      } catch (e) { stop = recording = null; face(false); note(e.message, e); }
      button.disabled = false;
    };
  }

  /* Un trozo en líneas de subtítulo. El tiempo de cada una se reparte según sus letras, así que es aproximado. */
  function lines([from, to, text]) {
    const out = [];
    for (const word of text.split(/\s+/)) {
      const last = out.at(-1);
      if (last && last.length + word.length < 80 && !(last.length > 30 && /[.?!]$/.test(last))) out[out.length - 1] += ` ${word}`; else out.push(word);
    }
    let at = from;
    const all = out.reduce((n, l) => n + l.length, 0);
    return out.map(l => { const start = at; at += (to - from) * l.length / all; return [start, at, l]; });
  }

  /* La página de Audio. */
  const list = $("#audio-works"), error = $("#audio-form .error"), main = $("#audio-record"), empty = $("#audio-empty");
  function card(title) {
    const words = el("div", {className: "heard"}), info = el("p", {textContent: "Preparando"}), bar = el("progress", {max: 1, value: 0}), parts = [];
    const text = times => parts.map(p => (times ? `[${clock(p[0])}] ` : "") + p[2]).join("\n");
    const stamp = s => `${new Date(s * 1000).toISOString().slice(11, 23).replace(".", ",")}`;
    const save = (name, body) => { const a = el("a", {href: URL.createObjectURL(new Blob([body], {type: "text/plain;charset=utf-8"})), download: `${title.replace(/\.[^.]+$/, "").replace(/[^\p{L}\p{N} ._-]/gu, "").trim() || "Audio"}.${name}`}); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4); };
    const halt = el("button", {type: "button", className: "quiet", textContent: "Detener", onclick: () => working?.abort()});
    const copy = el("button", {type: "button", className: "main", textContent: "Copiar", onclick: async () => { await navigator.clipboard.writeText(text(shown.checked)); copy.textContent = "Copiado"; setTimeout(() => { copy.textContent = "Copiar"; }, 1500); }});
    const shown = el("input", {type: "checkbox", onchange: () => words.classList.toggle("timed", shown.checked)});
    const tools = el("div", {className: "row", hidden: true}, copy, el("button", {type: "button", className: "quiet", textContent: "Guardar texto", onclick: () => save("txt", text(shown.checked))}),
      el("button", {type: "button", className: "quiet", textContent: "Guardar subtítulos", onclick: () => save("srt", parts.flatMap(lines).map((p, i) => `${i + 1}\n${stamp(p[0])} --> ${stamp(p[1])}\n${p[2]}\n`).join("\n"))}),
      el("label", {}, shown, " Ver los tiempos"), el("button", {type: "button", className: "quiet", textContent: "Quitar", onclick: () => { node.remove(); empty.hidden = !!list.querySelector("article"); }}));
    const node = el("article", {className: "work"}, el("h3", {textContent: title}), info, bar, words, el("div", {className: "row"}, halt), tools);
    empty.hidden = true; list.querySelector("article") ? list.querySelector("article").before(node) : list.append(node);
    return {
      add(more, done, note) { if (note) { info.textContent = note; return; } parts.push(...more); words.append(...more.map(p => el("p", {}, el("time", {textContent: clock(p[0])}), p[2]))); bar.value = done; info.textContent = `${Math.floor(100 * done)} %`; },
      say(t) { info.textContent = t; },
      finish(end, problem) {
        bar.remove(); halt.parentElement.remove(); tools.hidden = !parts.length;
        info.className = problem ? "error" : "";
        const quiet = end ? end.total - parts.reduce((n, p) => n + p[1] - p[0], 0) : 0;
        info.textContent = problem || (parts.length ? `${clock(end.total)} de audio, escrito en ${number(end.seconds)} s${quiet >= 5 ? `. Sin voz reconocible: ${clock(quiet)}` : ""}` : "No oí a nadie hablar");
        if (!parts.length) { tools.hidden = false; for (const b of [...tools.children].slice(0, -1)) b.hidden = true; }
      },
    };
  }
  async function turn(title, get) {
    error.textContent = "";
    let model;
    try { model = ready("audio"); if (working) throw Error("Ya se está pasando otro audio a texto. Espera a que termine"); } catch (e) { error.textContent = e.message; return; }
    const c = card(title);
    try { c.say("Abriendo el audio"); const pcm = await get(); c.say("Escuchando"); c.finish(await hear(pcm, model, $("#audio-language").value, c.add)); }
    catch (e) { c.finish(null, e.message); }
  }
  let ending = null;
  const face = s => { main.classList.toggle("on", s !== null); main.querySelector("span").textContent = s === null ? "Dictar" : `Terminar, ${clock(s)}`; main.querySelector("svg").innerHTML = s === null ? MIC : SQUARE; };
  face(null);
  main.onclick = async () => {
    error.textContent = "";
    if (ending) { const end = ending; ending = recording = null; face(null); return turn(`Dictado de las ${new Date().toLocaleTimeString("es", {hour: "2-digit", minute: "2-digit"})}`, async () => samples(await end())); }
    try { ready("audio"); if (recording) throw Error("Ya se está grabando"); main.disabled = true; recording = ending = await record(face); } catch (e) { face(null); tell(error, e); }
    main.disabled = false;
  };
  const open = file => { if (file) turn(file.name, () => samples(file)); };
  $("#audio-file").onchange = e => { open(e.target.files[0]); e.target.value = ""; };
  for (const name of ["dragover", "dragleave", "drop"]) $("#audio-drop").addEventListener(name, e => { e.preventDefault(); $("#audio-drop").classList.toggle("over", name === "dragover"); if (name === "drop") open(e.dataTransfer.files[0]); });
  $("#audio-language").value = store.get("voz-idioma") ?? "es";
  $("#audio-language").onchange = e => store.set("voz-idioma", e.target.value);
  if (store.get("voz-idioma") === null) store.set("voz-idioma", "es");
  dictation($("#speak"), $("#prompt"), (t, e) => { const s = $("#speak-note"); s.textContent = t; s.hidden = !t; if (e) tell(s, e); });
  dictation($("#agent-speak"), $("#job"), (t, e) => { const s = $("#agent-speak-note"); s.textContent = t; s.hidden = !t; if (e) tell(s, e); });
  return {clock, microphone, samples, usable, busy: () => !!recording};
})();
