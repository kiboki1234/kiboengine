"use strict";
/* Imágenes que acompañan a un mensaje: se eligen, se pegan o se arrastran. Se reducen aquí para que viajen y se guarden ligeras. */
const Pictures = (() => {
  const MOST = 6, SIDE = 1600;
  const show = (list, className = "pics") => list?.length ? el("div", {className}, ...list.map(src => el("img", {src, alt: "Imagen enviada", onclick: () => { const box = $("#photo"); box.querySelector("img").src = src; box.showModal(); }}))) : "";
  $("#photo").onclick = () => $("#photo").close();

  async function shrink(file) {
    let image;
    try { image = await createImageBitmap(file); } catch { throw Error(`No se pudo abrir ${file.name || "la imagen"}. Usa PNG, JPG o WebP`); }
    const k = Math.min(1, SIDE / Math.max(image.width, image.height)), canvas = el("canvas", {width: Math.max(1, Math.round(image.width * k)), height: Math.max(1, Math.round(image.height * k))}), pen = canvas.getContext("2d");
    pen.fillStyle = "#fff"; pen.fillRect(0, 0, canvas.width, canvas.height); pen.drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", .92);
  }

  function on(form, model, note) {
    let list = [];
    const strip = form.querySelector(".attached"), input = el("input", {type: "file", accept: "image/*", multiple: true, hidden: true}), button = form.querySelector(".attach");
    const say = (...what) => { note.replaceChildren(...what); note.hidden = !what.length; };
    /* Si el modelo elegido no ve imágenes, dice qué hacer. */
    const check = () => {
      const m = models.installed.find(x => x.id === model());
      if (!list.length || !m || m.sees) { if (note.dataset.eyes) { delete note.dataset.eyes; say(); } return !list.length || !!m; }
      note.dataset.eyes = "1";
      if (state?.downloads[m.id]) say("Se está descargando la parte que ve imágenes.");
      else if (m.eyes_gb) say(`A ${m.name} le falta la parte que ve imágenes. `, el("button", {type: "button", className: "link", textContent: `Descargarla, ${number(m.eyes_gb)} GB`, onclick: async e => { e.target.disabled = true; try { await call("/api/modelos/descargar", {id: m.id}); say("Se está descargando la parte que ve imágenes. Avanza en Biblioteca."); poll(); } catch (x) { say(x.message); } }}));
      else say(`${m.name} no puede ver imágenes. Elige otro modelo, como Gemma 4 26B.`);
      return false;
    };
    const draw = () => {
      strip.hidden = !list.length;
      strip.replaceChildren(...list.map((src, i) => el("span", {}, el("img", {src, alt: `Imagen ${i + 1}`}), el("button", {type: "button", textContent: "×", title: "Quitar", ariaLabel: `Quitar la imagen ${i + 1}`, onclick: () => { list.splice(i, 1); draw(); }}))));
      check();
    };
    async function add(files) {
      const good = [...files].filter(f => f.type.startsWith("image/"));
      if (!good.length) return;
      try {
        for (const f of good) { if (list.length >= MOST) { draw(); return say(`Caben hasta ${MOST} imágenes por mensaje`); } list.push(await shrink(f)); }
        draw();
      } catch (e) { draw(); say(e.message); }
    }
    button.replaceChildren(); button.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="5" width="17" height="14" rx="2.5"/><circle cx="9" cy="10" r="1.6"/><path d="M4 17l5-4.5 3.5 3 3-2.5 4.5 4"/></svg>';
    button.title = button.ariaLabel = "Añadir una imagen. También puedes pegarla o arrastrarla aquí";
    button.onclick = () => input.click();
    input.onchange = () => { add(input.files); input.value = ""; };
    form.addEventListener("paste", e => { if ([...e.clipboardData.files].some(f => f.type.startsWith("image/"))) { e.preventDefault(); add(e.clipboardData.files); } });
    const page = form.closest(".page");
    for (const name of ["dragover", "dragleave", "drop"]) page.addEventListener(name, e => {
      if (![...e.dataTransfer.types].includes("Files")) return;
      e.preventDefault(); form.classList.toggle("over", name === "dragover");
      if (name === "drop") add(e.dataTransfer.files);
    });
    return {any: () => list.length > 0, check, take() { const out = list; list = []; draw(); return out; }, put(back) { if (!list.length) { list = back || []; draw(); } }};
  }
  return {on, show};
})();
chatPics = Pictures.on($("#ask"), () => $("#chat-model").value, $("#chat-pics-note"));
