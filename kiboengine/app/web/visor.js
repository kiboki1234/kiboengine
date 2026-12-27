"use strict";
// Visor mínimo de los GLB que escribe KiboEngine: posiciones, normales, color por vértice e índices.
const Viewer = (() => {
  const VERT = `attribute vec3 p,n;attribute vec4 c;uniform mat4 m;uniform mat3 r;varying vec3 vn,vc;
  void main(){gl_Position=m*vec4(p,1.);vn=r*n;vc=c.rgb;}`;
  const FRAG = `precision mediump float;varying vec3 vn,vc;
  void main(){vec3 n=normalize(vn);float d=.5+.42*max(dot(n,normalize(vec3(.4,.7,.8))),0.)+.14*max(dot(n,normalize(vec3(-.8,.1,.3))),0.);
  gl_FragColor=vec4(pow(vc*d,vec3(1./2.2)),1.);}`;
  let frame = 0;

  function parse(buffer) {
    const view = new DataView(buffer);
    if (view.getUint32(0, true) !== 0x46546c67) throw Error("El archivo 3D no es válido");
    const size = view.getUint32(12, true);
    const scene = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, size)));
    const base = 28 + size;
    const primitive = scene.meshes[0].primitives[0];
    const types = {5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array};
    const width = {SCALAR: 1, VEC3: 3, VEC4: 4};
    const read = i => {
      const a = scene.accessors[i], b = scene.bufferViews[a.bufferView];
      const start = base + (b.byteOffset || 0), Type = types[a.componentType], n = a.count * width[a.type];
      return start % Type.BYTES_PER_ELEMENT ? new Type(buffer.slice(start, start + n * Type.BYTES_PER_ELEMENT)) : new Type(buffer, start, n);
    };
    const at = primitive.attributes, box = scene.accessors[at.POSITION];
    return {p: read(at.POSITION), n: read(at.NORMAL), c: at.COLOR_0 === undefined ? null : read(at.COLOR_0), i: read(primitive.indices), min: box.min, max: box.max};
  }

  async function show(canvas, url) {
    cancelAnimationFrame(frame);
    const answer = await fetch(url);
    if (!answer.ok) throw Error("No se encontró el modelo 3D");
    const mesh = parse(await answer.arrayBuffer());
    const gl = canvas.getContext("webgl", {antialias: true, alpha: true});
    if (!gl || !gl.getExtension("OES_element_index_uint")) throw Error("Este equipo no puede mostrar 3D en la ventana. Abre la carpeta para usar el archivo");
    const program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(program, s);
    }
    gl.linkProgram(program); gl.useProgram(program);
    const buffers = [];
    const load = (name, data, n, type, normal) => {
      const at = gl.getAttribLocation(program, name);
      if (!data) { gl.disableVertexAttribArray(at); gl.vertexAttrib4f(at, .55, .55, .55, 1); return; }
      const b = gl.createBuffer(); buffers.push(b);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, n, type, normal, 0, 0);
    };
    load("p", mesh.p, 3, gl.FLOAT, false);
    load("n", mesh.n, 3, gl.FLOAT, false);
    load("c", mesh.c, 4, gl.UNSIGNED_SHORT, true);
    const index = gl.createBuffer(); buffers.push(index);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.i, gl.STATIC_DRAW);
    const count = mesh.i.length, mid = mesh.min.map((v, k) => (v + mesh.max[k]) / 2);
    const radius = Math.hypot(...mesh.min.map((v, k) => (mesh.max[k] - v) / 2)) || 1;
    let turn = .6, tilt = .25, far = 2.7;
    const draw = () => {
      const w = canvas.clientWidth * devicePixelRatio | 0, h = canvas.clientHeight * devicePixelRatio | 0;
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
      const [cy, sy, cx, sx] = [Math.cos(turn), Math.sin(turn), Math.cos(tilt), Math.sin(tilt)];
      const r = [cy, sx * sy, -cx * sy, 0, cx, sx, sy, -sx * cy, cx * cy]; // por columnas
      const s = 1 / radius, f = 2.4, near = .05, end = 20, z = (end + near) / (near - end), y = 2 * end * near / (near - end);
      const go = [0, 1, 2].map(k => -(r[k] * mid[0] + r[3 + k] * mid[1] + r[6 + k] * mid[2]) * s);
      const m = [];
      for (let c = 0; c < 3; c++) m.push(f * h / w * r[3 * c] * s, f * r[3 * c + 1] * s, z * r[3 * c + 2] * s, -r[3 * c + 2] * s);
      const depth = go[2] - far;
      m.push(f * h / w * go[0], f * go[1], z * depth + y, -depth);
      gl.uniformMatrix4fv(gl.getUniformLocation(program, "m"), false, m);
      gl.uniformMatrix3fv(gl.getUniformLocation(program, "r"), false, r);
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
    };
    const again = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(draw); };
    canvas.onpointerdown = e => canvas.setPointerCapture(e.pointerId);
    canvas.onpointermove = e => {
      if (!e.buttons) return;
      turn += e.movementX * .009; tilt = Math.max(-1.5, Math.min(1.5, tilt + e.movementY * .009)); again();
    };
    canvas.onwheel = e => { e.preventDefault(); far = Math.max(1.3, Math.min(8, far * Math.exp(e.deltaY * .001))); again(); };
    onresize = again;
    again();
    return () => { cancelAnimationFrame(frame); onresize = null; buffers.forEach(b => gl.deleteBuffer(b)); gl.deleteProgram(program); };
  }
  return {show};
})();
