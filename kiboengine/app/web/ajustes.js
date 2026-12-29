"use strict";
/* Ajustes del programa. Los que ya están en otra pantalla se cambian en las dos: aquí solo se copia el control. */
const Settings = (() => {
  const LINKED = [["#set-pace", "#pace", "#agent-pace"], ["#set-model", "#chat-model"], ["#set-effort", "#effort"], ["#set-can", "#can"], ["#set-web", "#web"], ["#set-agent-effort", "#agent-effort"], ["#set-voice", "#audio-model select"], ["#set-tongue", "#audio-language"]];
  const put = (node, from) => { node[node.type === "checkbox" ? "checked" : "value"] = from[from.type === "checkbox" ? "checked" : "value"]; };
  for (const [mine, ...others] of LINKED) $(mine).onchange = e => { for (const o of others) { put($(o), e.target); $(o).dispatchEvent(new Event("change")); } };
  $("#set-theme").onchange = e => setTheme(e.target.value);
  $("#set-meters").onchange = e => fold(e.target.checked);
  $("#set-noise").onchange = e => store.set("mic-ruido", e.target.checked ? "si" : "no");
  $("#set-mic").onchange = e => store.set("mic", e.target.value);
  $("#set-voice-none button").onclick = () => go("audio", "transcribir");

  function fill() {
    for (const [mine, first] of LINKED) {
      const a = $(mine), b = $(first);
      if (a === document.activeElement) continue;
      if (b.options) a.replaceChildren(...[...b.options].map(o => el("option", {value: o.value, textContent: o.textContent})));
      put(a, b);
    }
    $("#set-theme").value = light() ? "claro" : "oscuro";
    $("#set-meters").checked = !$("#meters").hidden;
    $("#set-noise").checked = store.get("mic-ruido") !== "no";
    $("#set-model-row").hidden = !$("#set-model").options.length;
    const voices = Voz.usable().length;
    $("#set-voice-row").hidden = !voices; $("#set-voice-none").hidden = !!voices;
  }

  /* Los nombres de los micrófonos solo se saben después de dar permiso. */
  async function devices() {
    const all = (await navigator.mediaDevices?.enumerateDevices().catch(() => []) || []).filter(d => d.kind === "audioinput"), known = all.filter(d => d.label && !["default", "communications"].includes(d.deviceId)), wanted = store.get("mic") || "";
    $("#set-mic").replaceChildren(el("option", {value: "", textContent: "El que use Windows"}), ...known.map(d => el("option", {value: d.deviceId, textContent: d.label})));
    if (wanted && !known.some(d => d.deviceId === wanted)) $("#set-mic").append(el("option", {value: wanted, textContent: "El que elegiste, no conectado"}));
    $("#set-mic").value = wanted;
    $("#mic-hint").textContent = !all.length ? "No veo ninguno conectado." : known.length ? "" : "Prueba el micrófono para ver sus nombres.";
  }

  /* Qué hacer en cada fallo, de lo más probable a lo menos. */
  const REMOTE = "¿Entras por escritorio remoto? El micrófono es el del PC de allí. Para usar el tuyo, en Conexión a Escritorio remoto abre Mostrar opciones, Recursos locales, Audio remoto, Configuración, y elige «Grabar desde este equipo». Luego vuelve a conectarte.";
  const WINDOWS = "En los permisos de Windows, activa «Acceso al micrófono» y «Permitir que las aplicaciones de escritorio accedan al micrófono».";
  const FIX = {
    lejos: ["Si abriste la dirección de KiboEngine desde otro equipo o desde el móvil, el navegador bloquea el micrófono. Puedes soltar un archivo de audio en la sección Audio."],
    NotAllowedError: ["Si pulsaste Bloquear en esta ventana: abre el menú de los tres puntos de la barra de título, entra en los permisos del sitio y permite el micrófono. Después cierra KiboEngine y ábrelo otra vez.", WINDOWS],
    NotFoundError: ["Conecta un micrófono o unos auriculares que lo tengan y vuelve a probar.", REMOTE, "Mira si está desactivado en Configuración de Windows, Sistema, Sonido, Entrada."],
    NotReadableError: ["Cierra los programas que puedan estar usándolo, como Zoom, Teams, Discord o una grabadora.", WINDOWS, REMOTE, "Si es externo, desconéctalo y conéctalo de nuevo."],
    silencio: ["Comprueba que el micrófono no esté silenciado, también con el botón de los auriculares o del teclado.", "Elige otro micrófono en la lista de arriba.", "Sube el volumen de entrada en Configuración de Windows, Sistema, Sonido."],
  };
  const say = (text, kind) => {
    $("#mic-say").textContent = text; $("#mic-say").classList.toggle("error", !!kind);
    const tips = kind ? FIX[kind] || FIX.NotReadableError : [];
    $("#mic-fix").replaceChildren(...tips.map(t => el("li", {textContent: t}))); $("#mic-fix").hidden = !tips.length;
    $("#mic-windows").hidden = !tips.includes(WINDOWS) || !/Win/.test(navigator.userAgent);
  };
  const explain = e => say(`${e.message}.`, e.mic);

  let testing = null;
  async function test() {
    if (Voz.busy()) return say("Se está dictando. Termina el dictado y vuelve a probar.");
    const button = $("#mic-test"), level = $("#mic-level");
    button.disabled = true; say("Abriendo el micrófono. Si la ventana pide permiso, pulsa Permitir.");
    let stream;
    try { stream = await Voz.microphone(); } catch (e) { button.disabled = false; explain(e); return devices(); }
    const sound = new AudioContext(), ear = sound.createAnalyser(), wave = new Float32Array(1024), name = stream.getAudioTracks()[0].label;
    sound.createMediaStreamSource(stream).connect(ear); ear.fftSize = 1024;
    let peak = 0;
    const timer = setInterval(() => {
      ear.getFloatTimeDomainData(wave);
      const now = Math.max(...wave.map(Math.abs)); peak = Math.max(peak, now);
      level.firstChild.style.width = `${Math.min(100, 100 * Math.sqrt(now))}%`;
    }, 60), stop = setTimeout(() => testing?.(), 8000);
    testing = () => {
      testing = null; clearInterval(timer); clearTimeout(stop); stream.getTracks().forEach(t => t.stop()); sound.close();
      level.hidden = true; button.textContent = "Probar otra vez";
      if (peak > .02) say(`Te oigo bien con «${name}». Ya puedes dictar.`); else say(`«${name}» está abierto, pero no llega sonido.`, "silencio");
    };
    level.hidden = false; button.disabled = false; button.textContent = "Terminar"; say(`Habla ahora. Escucho con «${name}».`);
    devices();
  }
  $("#mic-test").onclick = () => testing ? testing() : test();
  $("#mic-windows").onclick = () => call("/api/microfono", {}).catch(e => say(e.message));
  navigator.mediaDevices?.addEventListener?.("devicechange", devices);

  function open(part) {
    if (part !== "voz") testing?.();
    if (part) fill();
    if (part === "voz") devices();
  }
  return {open, fill, explain};
})();
