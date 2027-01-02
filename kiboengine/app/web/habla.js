"use strict";
/* Texto a voz: el modelo lee en este PC y el sonido llega frase a frase, así que se empieza a oír antes de que termine. */
const Habla = (() => {
  const list = $("#speech-works"), empty = $("#speech-empty"), form = $("#speech-form"), error = form.querySelector(".error"), who = $("#speech-who select"), tongue = $("#speech-tongue select"), speed = $("#speech-speed"), sample = $("#speech-sample input");
  let working = null, shown = "", player = null;

  /* Las voces y los idiomas del modelo elegido. Primero, los que hablan español. */
  function fill(m) {
    const voices = [...m.voices || []], first = v => (v.tongue || "es").startsWith("es") ? 0 : 1, names = Object.fromEntries((m.tongues || []).map(t => [t.id, t.name]));
    const key = `${m.id}/${voices.length}`;
    $("#speech-who").hidden = voices.length < 2; $("#speech-tongue").hidden = !!voices[0]?.tongue || (m.tongues || []).length < 2; $("#speech-sample").hidden = !m.sample;
    if (key === shown) return;
    shown = key;
    const count = {};
    who.replaceChildren(...voices.sort((a, b) => first(a) - first(b)).map(v => {
      const label = v.tongue ? `${v.name}, ${(names[v.tongue] || v.tongue).toLowerCase()}` : v.name;
      count[label] = (count[label] || 0) + 1;
      return el("option", {value: v.id, textContent: count[label] > 1 ? `${label} ${count[label]}` : label});
    }));
    tongue.replaceChildren(...[...m.tongues || []].sort((a, b) => (a.id !== "es") - (b.id !== "es") || a.name.localeCompare(b.name, "es")).map(t => el("option", {value: t.id, textContent: t.name})));
    for (const [box, name] of [[who, "voz"], [tongue, "idioma"]]) { const was = store.get(`habla-${name}-${m.id}`); if (was !== null && [...box.options].some(o => o.value === was)) box.value = was; }
  }
  const remember = (box, name) => { box.onchange = () => { const m = picked("habla"); if (m) store.set(`habla-${name}-${m.id}`, box.value); }; };
  remember(who, "voz"); remember(tongue, "idioma");
  const pace = () => { const v = Number(speed.value); $("#speech-speed-note").textContent = v === 1 ? "normal" : `${number(v)}×`; };
  speed.oninput = () => { pace(); store.set("habla-velocidad", speed.value); };
  speed.value = store.get("habla-velocidad") || 1; pace();

  const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
  function base64(data) { let out = ""; for (let i = 0; i < data.length; i += 32768) out += String.fromCharCode(...data.subarray(i, i + 32768)); return btoa(out); }

  /* Lo que se va recibiendo, sonando sin cortes. */
  function speaker() {
    const sound = new AudioContext();
    let at = 0, last = null, ended = null;
    return {
      add(data, rate) {
        const numbers = new Int16Array(data.buffer), buffer = sound.createBuffer(1, numbers.length, rate), to = buffer.getChannelData(0);
        for (let i = 0; i < to.length; i++) to[i] = numbers[i] / 32768;
        last = sound.createBufferSource(); last.buffer = buffer; last.connect(sound.destination);
        at = Math.max(at, sound.currentTime + .05); last.start(at); at += buffer.duration;
      },
      finish(then) { ended = then; if (last) last.onended = () => { sound.close(); ended?.(); }; else { sound.close(); then?.(); } },
      stop() { if (sound.state !== "closed") sound.close(); const then = ended; ended = null; then?.(); },
    };
  }

  /* Pide la lectura. ``each`` recibe (sonido, frecuencia, parte hecha) y ``note``, los avisos. */
  async function read(order, each, note) {
    if (working) throw Error("Ya se está leyendo otro texto");
    const mine = working = new AbortController();
    try {
      const answer = await fetch("/api/hablar", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(order), signal: mine.signal});
      if (!answer.ok) throw Error((await answer.json()).error);
      const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
      let rest = "", end = null;
      for (;;) {
        const {value, done} = await reader.read();
        if (done) break;
        const pieces = (rest + value).split("\n\n");
        rest = pieces.pop();
        for (const p of pieces) {
          const d = JSON.parse(p.slice(6));
          if (d.error) throw Error(d.error);
          if (d.note) note(d.note);
          if (d.sound) each(bytes(d.sound), d.rate, d.done);
          if (d.end) end = d.end;
        }
      }
      if (!end) throw Error("Se cortó antes de terminar");
      return end;
    } catch (e) { if (e.name === "AbortError") throw Error("Detenido"); throw e; }
    finally { working = null; }
  }

  function wav(parts, rate) {
    const size = parts.reduce((n, p) => n + p.length, 0), head = new DataView(new ArrayBuffer(44)), put = (at, text) => [...text].forEach((c, i) => head.setUint8(at + i, c.charCodeAt(0)));
    put(0, "RIFF"); head.setUint32(4, 36 + size, true); put(8, "WAVEfmt "); head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 1, true);
    head.setUint32(24, rate, true); head.setUint32(28, rate * 2, true); head.setUint16(32, 2, true); head.setUint16(34, 16, true); put(36, "data"); head.setUint32(40, size, true);
    return new Blob([head, ...parts], {type: "audio/wav"});
  }

  async function voiceSample(m) {
    if (!m.sample) return {};
    if (!sample.files[0]) throw Error("Elige una muestra de la voz");
    const pcm = await Voz.samples(sample.files[0]);
    return {sample: base64(new Uint8Array(pcm.buffer, 0, Math.min(pcm.length, 20 * 16000) * 2))};
  }
  const choices = () => ({voice: who.value === "" ? null : Number(who.value), language: $("#speech-tongue").hidden ? null : tongue.value, speed: Number(speed.value)});

  form.onsubmit = async e => {
    e.preventDefault(); error.textContent = "";
    const text = $("#speech-text").value.trim();
    let m, extra;
    try { m = ready("habla"); if (!text) throw Error("Escribe lo que quieres escuchar"); if (working) throw Error("Ya se está leyendo otro texto. Espera a que termine o detenlo"); extra = await voiceSample(m); }
    catch (x) { error.textContent = x.message; return; }
    const line = text.replace(/\s+/g, " "), title = line.length > 70 ? `${line.slice(0, 70).replace(/\s\S*$/, "")}…` : line, info = el("p", {textContent: "Preparando"}), bar = el("progress", {max: 1, value: 0}), parts = [];
    const halt = el("button", {type: "button", className: "quiet", textContent: "Detener", onclick: () => { working?.abort(); live.stop(); }}), row = el("div", {className: "row"}, halt);
    const node = el("article", {className: "work"}, el("h3", {textContent: title}), info, bar, row), live = speaker();
    let rate = 0;
    empty.hidden = true; list.querySelector("article") ? list.querySelector("article").before(node) : list.append(node);
    let problem = "", end = null;
    try {
      end = await read({model: m.id, text, ...choices(), ...extra}, (data, r, done) => { parts.push(data); rate = r; live.add(data, r); bar.value = done; info.textContent = `${Math.floor(100 * done)} %`; }, t => { info.textContent = t; });
      live.finish();
    } catch (x) { problem = x.message; live.stop(); }
    bar.remove(); row.replaceChildren();
    info.className = problem ? "error" : "";
    info.textContent = problem || `${Voz.clock(end.total)} de audio en ${number(end.seconds)} s`;
    if (parts.length) {
      const url = URL.createObjectURL(wav(parts, rate)), audio = el("audio", {controls: true, src: url, onplay: () => live.stop()});
      row.before(audio);
      row.append(el("a", {className: "main", href: url, download: `${title.replace(/[^\p{L}\p{N} ._-]/gu, "").trim().slice(0, 50) || "Audio"}.wav`, textContent: "Guardar"}));
    }
    row.append(el("button", {type: "button", className: "quiet", textContent: "Quitar", onclick: () => { live.stop(); node.remove(); empty.hidden = !!list.querySelector("article"); }}));
  };

  /* «Escuchar» bajo cada respuesta del chat. Aparece cuando hay un modelo que habla. */
  function button(text) {
    const m = models.installed.find(x => x.mode === "habla" && !x.problem && !x.sample && x.id === store.get("model-habla")) || models.installed.find(x => x.mode === "habla" && !x.problem && !x.sample);
    if (!m || !text) return null;
    const node = el("button", {type: "button", className: "quiet listen", textContent: "Escuchar"});
    node.onclick = async () => {
      if (player) { const same = player.node === node; player.stop(); if (same) return; }
      const live = speaker(), me = player = {node, stop() { working?.abort(); live.stop(); node.textContent = "Escuchar"; if (player === me) player = null; }};
      node.textContent = "Abriendo la voz";
      try {
        const saved = store.get(`habla-voz-${m.id}`);
        await read({model: m.id, text, voice: saved === null ? null : Number(saved), language: store.get(`habla-idioma-${m.id}`), speed: Number(speed.value)}, (data, rate) => { if (player === me) { live.add(data, rate); node.textContent = "Detener"; } }, () => {});
        live.finish(() => { if (player === me) me.stop(); });
      } catch (x) { const stopped = player !== me; me.stop(); if (!stopped && x.message !== "Detenido") node.textContent = x.message; }
    };
    return node;
  }
  return {fill, button};
})();
