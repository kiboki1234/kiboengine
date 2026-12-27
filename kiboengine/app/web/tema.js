"use strict";
// Va antes que la página para que no parpadee con el otro tema. El oscuro es el de siempre.
try { if (localStorage.getItem("tema") === "claro") document.documentElement.dataset.theme = "claro"; } catch { /* sin memoria, oscuro */ }
