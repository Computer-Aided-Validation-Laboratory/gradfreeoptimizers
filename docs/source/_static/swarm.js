// Draws the swarm of swarm_data.js with WebGL, at the resolution of the screen.
// Same picture as make_wallpaper.py: light is added up in two textures (a sharp one and
// a coarse one for soft light), then turned into the colours of the theme.
// Lengths called "units" are pixels of a 1280 x 720 picture.
"use strict";
(() => {
const LOOP_MS = 16000, FRAMES = 320, TRAIL_FRAMES = 16, TRAIL_PARTS = 80, FADE_MS = 600;
const MAX_PIXELS = 4e6;
const canvas = document.getElementById("swarm"), root = document.documentElement;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const gl = canvas.getContext("webgl2", {alpha: false, antialias: false});
if (!gl || !gl.getExtension("EXT_color_buffer_float")) { root.classList.add("no-webgl"); return; }
canvas.addEventListener("webglcontextlost", () => root.classList.add("no-webgl"));

const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer;
const {particles, iterations, scale} = SWARM;
const positions = Float32Array.from(new Int16Array(bytes(SWARM.positions)), v => v * scale);
const glow = new Uint8Array(bytes(SWARM.glow));

const COMMON = `#version 300 es
precision highp float;
uniform vec2 size; uniform vec2 centre; uniform float unit; uniform float angle, shift;
const float DISTANCE = 4.2, ELEVATION = 0.34906585, ZOOM = 875.9;
// Units from the centre (x, y) and nearness (1 at the minimum).
vec3 project(vec3 p) {
  float x = p.x * cos(angle) - p.y * sin(angle), y = p.x * sin(angle) + p.y * cos(angle);
  float depth = y * cos(ELEVATION) - p.z * sin(ELEVATION);
  float up = y * sin(ELEVATION) + p.z * cos(ELEVATION);
  return vec3(vec2(x, up) * ZOOM / (DISTANCE + depth) - vec2(shift, 0.0), DISTANCE / (DISTANCE + depth));
}
vec4 place(vec2 units) { return vec4((centre + units * unit) / size * 2.0 - 1.0, 0.0, 1.0); }
// Bright at the minimum, dim at the fringes.
float gain(vec3 p) { return 0.36 + 1.54 * exp(-dot(p, p) / 0.5); }
float gauss(float r2, float s) { return exp(-r2 / (2.0 * s * s)) / (6.2831853 * s * s); }
`;
const FRAGMENT = `#version 300 es
precision highp float;
`;
function program(vertex, fragment) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const uniforms = new Map();
  return {p, at: name => {
    if (!uniforms.has(name)) uniforms.set(name, gl.getUniformLocation(p, name));
    return uniforms.get(name);
  }};
}

// Residue: one dot for every visited point. sigma: its radius in units.
const dust = program(COMMON + `
layout(location=0) in vec3 position; layout(location=1) in float glow;
uniform float now, sigma; uniform int particles; out float weight; out float radius;
void main() {
  vec3 q = project(position);
  float visited = clamp((now - float(gl_VertexID / particles)) * 0.5, 0.0, 1.0);
  weight = glow * visited * q.z * q.z * q.z * gain(position);
  radius = max(3.0 * sigma, 1.0 / unit);
  gl_PointSize = 2.0 * radius * unit;
  gl_Position = visited > 0.0 ? place(q.xy) : vec4(2.0, 2.0, 2.0, 1.0);
}`, FRAGMENT + `
in float weight; in float radius; uniform float sigma; out vec4 light;
void main() {
  vec2 r = (gl_PointCoord * 2.0 - 1.0) * radius;
  light = vec4(weight * exp(-dot(r, r) / (2.0 * sigma * sigma)) / (6.2831853 * sigma * sigma), 0, 0, 0);
}`);

// Trails: a thin rectangle for every part, soft across.
const trail = program(COMMON + `
layout(location=0) in vec3 from; layout(location=1) in vec3 to;
uniform int parts; out float across; out float weight;
const float HALF = 2.4;
void main() {
  vec3 a = project(from), b = project(to);
  vec2 along = b.xy - a.xy; float len = length(along);
  along = len > 1e-4 ? along / len : vec2(1.0, 0.0);
  float end = float(gl_VertexID & 1), side = float(gl_VertexID >> 1) * 2.0 - 1.0;
  float age = (float(gl_InstanceID % parts) + end) / float(parts);
  vec3 q = end > 0.5 ? b : a;
  across = side * HALF;
  weight = pow(max(1.0 - age, 0.0), 1.4) * q.z * q.z * gain(end > 0.5 ? to : from) * min(len * 20.0, 1.0);
  gl_Position = place(q.xy + vec2(-along.y, along.x) * across);
}`, FRAGMENT + `
in float across; in float weight; out vec4 light;
void main() { light = vec4(0, weight * 0.55 * exp(-across * across / (2.0 * 0.62 * 0.62)), 0, 0); }`);

// Particles. Soft: the wide light around the swarm, drawn into the coarse texture.
const heads = program(COMMON + `
layout(location=0) in vec3 position; uniform bool soft; out float weight; out float radius; out float sigma;
void main() {
  vec3 q = project(position);
  sigma = soft ? 56.0 : mix(1.15, 2.3, clamp((q.z - 0.8) / 0.5, 0.0, 1.0));
  radius = soft ? 150.0 : 11.0 * sigma;
  weight = gain(position) * (soft ? q.z * q.z : 1.0);
  gl_PointSize = 2.0 * radius * unit; gl_Position = place(q.xy);
}`, FRAGMENT + `
in float weight; in float radius; in float sigma; uniform bool soft; out vec4 light;
void main() {
  vec2 r = (gl_PointCoord * 2.0 - 1.0) * radius; float r2 = dot(r, r);
  if (r2 > radius * radius) discard;
  float core = exp(-r2 / (2.0 * sigma * sigma));
  light = soft ? vec4(0, 0, 0, weight * 64.0 * core / (6.2831853 * sigma * sigma))
               : vec4(0, 0, weight * (2.4 * core + 0.10 * exp(-r2 / (32.0 * sigma * sigma))), 0);
}`);

const finish = program(`#version 300 es
out vec2 uv;
void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; gl_Position = vec4(uv * 2.0 - 1.0, 0, 1); }`,
FRAGMENT + `
in vec2 uv; uniform sampler2D sharp, coarse; uniform float progress, strength, light; out vec4 colour;
const float STOPS[5] = float[5](0.0, 0.25, 0.55, 0.8, 1.0);
const vec3 DARK[5] = vec3[5](vec3(9,4,18), vec3(48,16,92), vec3(128,38,222), vec3(193,84,255), vec3(250,232,255));
const vec3 LIGHT[5] = vec3[5](vec3(251,249,255), vec3(229,208,255), vec3(190,122,255), vec3(160,62,255), vec3(122,22,240));
void main() {
  vec4 s = texture(sharp, uv), c = texture(coarse, uv);
  float residue = 1.0 - exp(-(4.0 * s.r + 8.0 * c.r));
  float trails = 1.0 - exp(-2.0 * s.g), dots = 1.0 - exp(-s.b);
  float ambient = (0.30 - 0.16 * progress) * (1.0 - exp(-22.0 * c.a));
  float i = 1.0 - (1.0 - ambient) * (1.0 - 0.46 * residue) * (1.0 - 0.74 * trails) * (1.0 - 0.97 * dots);
  i *= strength;
  vec3 rgb = mix(DARK[0], LIGHT[0], light);
  for (int k = 0; k < 4; k++) {
    float part = clamp((i - STOPS[k]) / (STOPS[k + 1] - STOPS[k]), 0.0, 1.0);
    if (i > STOPS[k]) rgb = mix(mix(DARK[k], DARK[k + 1], part), mix(LIGHT[k], LIGHT[k + 1], part), light);
  }
  // Noise of half a colour step hides bands in the soft light.
  float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
  colour = vec4((rgb + (i > 0.002 ? noise : 0.0)) / 255.0, 1.0);
}`);

function buffer(data, usage) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage);
  return b;
}
function attribute(index, count, type, normalized, stride, offset, divisor) {
  gl.enableVertexAttribArray(index);
  gl.vertexAttribPointer(index, count, type, normalized, stride, offset);
  gl.vertexAttribDivisor(index, divisor);
}
const PARTS = TRAIL_PARTS, POINTS = PARTS + 1;
const path = new Float32Array(particles * POINTS * 3), segments = new Float32Array(particles * PARTS * 6);
const first = new Float32Array(particles * 3);
const dustArray = gl.createVertexArray(); gl.bindVertexArray(dustArray);
buffer(positions, gl.STATIC_DRAW); attribute(0, 3, gl.FLOAT, false, 0, 0, 0);
buffer(glow, gl.STATIC_DRAW); attribute(1, 1, gl.UNSIGNED_BYTE, true, 0, 0, 0);
const trailArray = gl.createVertexArray(); gl.bindVertexArray(trailArray);
const segmentBuffer = buffer(segments, gl.DYNAMIC_DRAW);
attribute(0, 3, gl.FLOAT, false, 24, 0, 1); attribute(1, 3, gl.FLOAT, false, 24, 12, 1);
const headArray = gl.createVertexArray(); gl.bindVertexArray(headArray);
const headBuffer = buffer(first, gl.DYNAMIC_DRAW); attribute(0, 3, gl.FLOAT, false, 0, 0, 0);
const emptyArray = gl.createVertexArray();

function target() { return {texture: gl.createTexture(), frame: gl.createFramebuffer(), w: 0, h: 0}; }
const sharp = target(), coarse = target();
function resizeTarget(t, w, h) {
  t.w = w; t.h = h;
  gl.bindTexture(gl.TEXTURE_2D, t.texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.bindFramebuffer(gl.FRAMEBUFFER, t.frame);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t.texture, 0);
}
let view, top;  // Where and how bright: now, and at the top of the page.
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight, narrow = w <= 900;
  const ratio = Math.min(devicePixelRatio || 1, 2, Math.sqrt(MAX_PIXELS / (w * h)));
  canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  resizeTarget(sharp, canvas.width, canvas.height);
  const unit = (narrow ? w / 520 : Math.min(h / 720, w * 0.56 / 620)) * ratio;
  const shrink = Math.min(1, 0.6 / unit);
  resizeTarget(coarse, Math.ceil(canvas.width * shrink), Math.ceil(canvas.height * shrink));
  view = {unit, x: narrow ? 0.5 : 0.72, strength: narrow ? 0.5 : 1};
  top = {...view};
}
// With data-scroll="centre" on the canvas, scrolling down moves the swarm
// to the middle and dims it, so that the content in front of it stays readable.
function followScroll() {
  if (canvas.dataset.scroll !== "centre") return;
  // On a tall window the page ends early. The swarm must have arrived by then.
  const end = Math.max(Math.min(innerHeight * 0.7, (root.scrollHeight - innerHeight) * 0.85), 1);
  const part = Math.min(Math.max(scrollY / end, 0), 1), soft = part * part * (3 - 2 * part);
  if (!reduced.matches) view.x = top.x + (0.5 - top.x) * soft;
  view.strength = top.strength + (Math.min(0.55, top.strength) - top.strength) * soft;
}

// Iteration shown in a frame: forwards, then backwards, with soft turns.
function iterationAt(frame) {
  const phase = ((frame / FRAMES) % 1 + 1) % 1, ramp = 1 - Math.abs(2 * phase - 1);
  return (0.55 * ramp + 0.45 * (0.5 - 0.5 * Math.cos(Math.PI * ramp))) * (iterations - 1);
}
// Smooth path (Catmull-Rom) through the positions of the iterations.
function fillPaths(frame) {
  for (let a = 0; a < POINTS; a++) {
    const time = iterationAt(frame - a * TRAIL_FRAMES / PARTS), last = iterations - 1;
    const k = Math.min(Math.floor(time), last - 1), t = time - k, t2 = t * t, t3 = t2 * t, n = particles * 3;
    const o0 = Math.max(k - 1, 0) * n, o1 = k * n, o2 = (k + 1) * n, o3 = Math.min(k + 2, last) * n;
    const c0 = (-t + 2 * t2 - t3) / 2, c1 = (2 - 5 * t2 + 3 * t3) / 2, c2 = (t + 4 * t2 - 3 * t3) / 2, c3 = (t3 - t2) / 2;
    for (let i = 0; i < particles; i++) for (let c = 0; c < 3; c++) {
      const j = i * 3 + c;
      path[(i * POINTS + a) * 3 + c] = c0 * positions[o0 + j] + c1 * positions[o1 + j] + c2 * positions[o2 + j] + c3 * positions[o3 + j];
    }
  }
  for (let i = 0; i < particles; i++) {
    first.set(path.subarray(i * POINTS * 3, i * POINTS * 3 + 3), i * 3);
    for (let a = 0; a < PARTS; a++) {
      const from = (i * POINTS + a) * 3;
      segments.set(path.subarray(from, from + 6), (i * PARTS + a) * 6);
    }
  }
}
// Mean position of the particles in every iteration, smoothed over the iterations. The
// plain mean jumps around with the particles, and the whole picture would shake with it.
const SMOOTHING = 14;  // Iterations (standard deviation).
const middles = (() => {
  const last = iterations - 1, means = new Float64Array(iterations * 3), smooth = new Float64Array(iterations * 3);
  for (let j = 0; j < positions.length; j++) means[Math.floor(j / (particles * 3)) * 3 + j % 3] += positions[j] / particles;
  for (let k = 0; k < iterations; k++) {
    let total = 0;
    for (let o = -3 * SMOOTHING; o <= 3 * SMOOTHING; o++) {
      // Mirrored at both ends, because the run turns around there.
      const at = last - Math.abs(last - Math.abs(k + o)), weight = Math.exp(-o * o / (2 * SMOOTHING ** 2));
      total += weight;
      for (let c = 0; c < 3; c++) smooth[k * 3 + c] += weight * means[at * 3 + c];
    }
    for (let c = 0; c < 3; c++) smooth[k * 3 + c] /= total;
  }
  return smooth;
})();
// The camera turns around the minimum, which is not the middle of the swarm. Returns how
// far the middle of the particles is to the right of it, in units.
function calcShift(now, angle) {
  const k = Math.min(Math.floor(now), iterations - 2), t = now - k;
  const [x, y, z] = [0, 1, 2].map(c => middles[k * 3 + c] * (1 - t) + middles[k * 3 + 3 + c] * t);
  const depth = (x * Math.sin(angle) + y * Math.cos(angle)) * Math.cos(0.34906585) - z * Math.sin(0.34906585);
  return (x * Math.cos(angle) - y * Math.sin(angle)) * 875.9 / (4.2 + depth);
}
function use(p, t, angle) {
  gl.useProgram(p.p);
  gl.uniform2f(p.at("size"), t.w, t.h); gl.uniform2f(p.at("centre"), t.w * view.x, t.h / 2);
  gl.uniform1f(p.at("unit"), view.unit * t.w / canvas.width); gl.uniform1f(p.at("angle"), angle);
  gl.uniform1f(p.at("shift"), view.shift);
}
function begin(t) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, t.frame); gl.viewport(0, 0, t.w, t.h);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
}
function drawDust(t, angle, now, sigma) {
  use(dust, t, angle); gl.bindVertexArray(dustArray);
  gl.uniform1f(dust.at("now"), now); gl.uniform1f(dust.at("sigma"), sigma); gl.uniform1i(dust.at("particles"), particles);
  gl.drawArrays(gl.POINTS, 0, Math.min(Math.floor(now) + 1, iterations) * particles);
}
function drawHeads(t, angle, soft) {
  use(heads, t, angle); gl.bindVertexArray(headArray);
  gl.uniform1i(heads.at("soft"), soft); gl.drawArrays(gl.POINTS, 0, particles);
}
function draw(frame, light) {
  const now = iterationAt(frame), angle = 2 * Math.PI * frame / FRAMES;
  fillPaths(frame);
  view.shift = calcShift(now, angle);
  gl.bindBuffer(gl.ARRAY_BUFFER, segmentBuffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, segments);
  gl.bindBuffer(gl.ARRAY_BUFFER, headBuffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, first);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
  begin(coarse); drawDust(coarse, angle, now, 4.0); drawHeads(coarse, angle, 1);
  begin(sharp); drawDust(sharp, angle, now, 0.8);
  use(trail, sharp, angle); gl.bindVertexArray(trailArray); gl.uniform1i(trail.at("parts"), PARTS);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, particles * PARTS);
  drawHeads(sharp, angle, 0);
  gl.disable(gl.BLEND);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(finish.p); gl.bindVertexArray(emptyArray);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sharp.texture);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, coarse.texture);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform1i(finish.at("sharp"), 0); gl.uniform1i(finish.at("coarse"), 1);
  gl.uniform1f(finish.at("progress"), now / (iterations - 1));
  gl.uniform1f(finish.at("strength"), view.strength); gl.uniform1f(finish.at("light"), light);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

const wanted = () => root.dataset.theme === "light" ? 1 : 0;
let light = wanted(), before = 0;
function tick(ms) {
  const step = (ms - before) / FADE_MS; before = ms;
  light = reduced.matches ? wanted() : light + Math.max(-step, Math.min(step, wanted() - light));
  followScroll();
  draw(reduced.matches ? FRAMES / 4 : ms / LOOP_MS * FRAMES % FRAMES, light * light * (3 - 2 * light));
  if (!reduced.matches) requestAnimationFrame(tick);
}
const redraw = () => { if (reduced.matches) requestAnimationFrame(tick); };
addEventListener("resize", () => { resize(); redraw(); });
addEventListener("themechange", redraw);
addEventListener("scroll", redraw, {passive: true});
reduced.addEventListener("change", () => requestAnimationFrame(tick));
resize(); requestAnimationFrame(tick);
window.swarmDraw = draw;
})();
