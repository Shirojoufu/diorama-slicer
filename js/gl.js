// WebGL2 viewer. The fragment shader does the per-pixel layer cutting for display:
// it thresholds the depth texture against the cut points (or reads the cleaned-up label
// texture), applies brush overrides, and draws the coloured overlay and layer outlines.

const MAX_LAYERS = 10;

const VERT = `#version 300 es
void main() {
  // one full-screen triangle
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uImg;     // RGBA8 photo
uniform sampler2D uDepth;   // R32F depth, 1 = near
uniform sampler2D uLabels;  // R8 final labels (value = layer / 255)
uniform sampler2D uOver;    // R8 brush overrides (0 = none, else layer + 1)
uniform int uMode;          // 0 layers, 1 original, 2 depth
uniform bool uLive;         // true: cut from depth on the GPU; false: use uLabels
uniform int uN;
uniform float uCuts[${MAX_LAYERS - 1}];
uniform vec3 uColors[${MAX_LAYERS}];
uniform int uActive;
uniform bool uIsolate;
uniform ivec2 uSize;
out vec4 outColor;

int labelAt(ivec2 p) {
  p = clamp(p, ivec2(0), uSize - 1);
  if (!uLive) return int(texelFetch(uLabels, p, 0).r * 255.0 + 0.5);
  int ov = int(texelFetch(uOver, p, 0).r * 255.0 + 0.5) - 1;
  if (ov >= 0) return ov;
  float d = texelFetch(uDepth, p, 0).r;
  int L = 0;
  for (int i = 0; i < ${MAX_LAYERS - 1}; i++) {
    if (i >= uN - 1) break;
    if (d >= uCuts[i]) L++;
  }
  return L;
}

void main() {
  ivec2 p = ivec2(int(gl_FragCoord.x), uSize.y - 1 - int(gl_FragCoord.y));
  vec3 img = texelFetch(uImg, p, 0).rgb;
  if (uMode == 1) { outColor = vec4(img, 1.0); return; }
  if (uMode == 2) { float d = texelFetch(uDepth, p, 0).r; outColor = vec4(vec3(d), 1.0); return; }

  int L = labelAt(p);
  bool edge = labelAt(p + ivec2(1, 0)) != L || labelAt(p + ivec2(0, 1)) != L;
  vec3 c = uColors[L];
  if (uIsolate) {
    if (L == uActive) outColor = vec4(edge ? c : img, 1.0);
    else outColor = vec4(vec3(dot(img, vec3(0.299, 0.587, 0.114)) * 0.22 + 0.04), 1.0);
  } else {
    outColor = vec4(edge ? c : mix(img, c, 0.42), 1.0);
  }
}`;

export class GLView {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    this.canvas = canvas;
    this.maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.prog = this.#program(VERT, FRAG);
    this.vao = gl.createVertexArray();
    this.u = {};
    const n = gl.getProgramParameter(this.prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const name = gl.getActiveUniform(this.prog, i).name.replace(/\[0\]$/, '');
      this.u[name] = gl.getUniformLocation(this.prog, name);
    }
    this.tex = {
      img: this.#texture(0), depth: this.#texture(1), labels: this.#texture(2), over: this.#texture(3),
    };
    gl.useProgram(this.prog);
    gl.uniform1i(this.u.uImg, 0);
    gl.uniform1i(this.u.uDepth, 1);
    gl.uniform1i(this.u.uLabels, 2);
    gl.uniform1i(this.u.uOver, 3);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.W = 0; this.H = 0;
  }

  #program(vs, fs) {
    const gl = this.gl;
    const make = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, make(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  #texture(unit) {
    const gl = this.gl, t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return { t, unit };
  }

  #upload(tex, internal, format, type, data) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + tex.unit);
    gl.bindTexture(gl.TEXTURE_2D, tex.t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, this.W, this.H, 0, format, type, data);
  }

  setSize(W, H) {
    this.W = W; this.H = H;
    this.canvas.width = W; this.canvas.height = H;
    this.gl.viewport(0, 0, W, H);
  }
  setImage(rgba) { const gl = this.gl; this.#upload(this.tex.img, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, rgba); }
  setDepth(depth) { const gl = this.gl; this.#upload(this.tex.depth, gl.R32F, gl.RED, gl.FLOAT, depth); }
  setLabels(labels) { const gl = this.gl; this.#upload(this.tex.labels, gl.R8, gl.RED, gl.UNSIGNED_BYTE, labels); }
  setOverrides(over) {
    // Int8 (-1 = none) → Uint8 (0 = none)
    const u = new Uint8Array(over.length);
    for (let i = 0; i < over.length; i++) u[i] = over[i] + 1;
    const gl = this.gl;
    this.#upload(this.tex.over, gl.R8, gl.RED, gl.UNSIGNED_BYTE, u);
  }

  /** @param {{mode:'layers'|'original'|'depth', live:boolean, cuts:number[], colors:number[][], active:number, isolate:boolean}} o */
  render(o) {
    const gl = this.gl;
    if (!this.W) return;
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.uniform1i(this.u.uMode, { layers: 0, original: 1, depth: 2 }[o.mode] ?? 0);
    gl.uniform1i(this.u.uLive, o.live ? 1 : 0);
    gl.uniform1i(this.u.uN, o.cuts.length + 1);
    const cuts = new Float32Array(MAX_LAYERS - 1); cuts.set(o.cuts);
    gl.uniform1fv(this.u.uCuts, cuts);
    const cols = new Float32Array(MAX_LAYERS * 3);
    o.colors.forEach((c, i) => cols.set([c[0] / 255, c[1] / 255, c[2] / 255], i * 3));
    gl.uniform3fv(this.u.uColors, cols);
    gl.uniform1i(this.u.uActive, o.active);
    gl.uniform1i(this.u.uIsolate, o.isolate ? 1 : 0);
    gl.uniform2i(this.u.uSize, this.W, this.H);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
