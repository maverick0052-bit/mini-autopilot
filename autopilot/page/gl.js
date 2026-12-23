export const [W, H] = [512, 384]; // the frame size that the model uses
export const COLOURS = ["#3987e5", "#e8483b", "#72b53c"]; // road, lane lines, vehicles and people

const HEAD = `#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
const vec3 TINT[3] = vec3[](vec3(.224, .529, .898), vec3(.910, .282, .231), vec3(.447, .710, .235));
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y); }
// The most probable class: 0 road, 1 lane line, 2 vehicle or person, 3 own car, 4 not road
float top(vec4 p) { return max(max(max(p.r, p.g), max(p.b, p.a)), 1. - dot(p, vec4(1))); }
int kind(vec4 p) { float t = top(p); return p.r == t ? 0 : p.g == t ? 1 : p.b == t ? 2 : p.a == t ? 3 : 4; }
// A thin coat of paint: the road texture stays visible through it.
vec3 film(vec3 c, int k) { return mix(c, TINT[k] * (.4 + 1.2 * dot(c, vec3(.3, .6, .1))), .52); }
vec3 paint(vec3 c, sampler2D prob, vec2 at, vec2 px, vec4 show) {
  vec4 p = texture(prob, at);
  int k = kind(p);
  if (k < 3 && show[k] > .5) {
    float edge = 0.;
    for (int i = 0; i < 4; i++) edge += float(kind(texture(prob, at + px * vec2(i < 2 ? i * 2 - 1 : 0, i < 2 ? 0 : i * 2 - 5))) != k);
    c = mix(film(c, k), mix(TINT[k], vec3(1), .3), min(edge, 1.) * .8);
  }
  if (show.a > .5 && top(p) < .8) c = mix(c, vec3(.95), .8 * step(.5, fract((at.x / px.x + at.y / px.y) / 13.)));
  return c;
}
`;

/** One full-size rectangle with a fragment shader. Textures get their unit from their order in `textures`. */
export function painter(canvas, source, textures) {
  const gl = canvas.getContext("webgl2", { alpha: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error("no WebGL2");
  const program = gl.createProgram();
  const vertex = `#version 300 es
  out vec2 uv; void main(){ vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); uv = vec2(p.x, 1. - p.y); gl_Position = vec4(p * 2. - 1., 0, 1); }`;
  for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, HEAD + source]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  gl.useProgram(program);
  textures.forEach((name, unit) => {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    gl.uniform1i(gl.getUniformLocation(program, name), unit);
  });
  return {
    image(name, source, blur = false) {
      gl.activeTexture(gl.TEXTURE0 + textures.indexOf(name));
      if (source instanceof Uint8Array) return gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      if (blur) gl.generateMipmap(gl.TEXTURE_2D); // slow, so only when fog or rain needs it
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, blur ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    },
    draw(values) {
      for (const [name, v] of Object.entries(values)) {
        const at = gl.getUniformLocation(program, name);
        const list = [v].flat();
        gl[`uniform${list.length}f`](at, ...list);
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

// Light, fog and rain on the glass, added by computer. The same code makes the picture on the page and the frame for the model.
// Flat-road geometry: a point X to the side and Z ahead (in metres) lands at u = .5 + f X/Z, v = horizon + f a h/Z.
// shortcut: the lens (f = .78 of the width) and camera height (1.2 m) are those of the comma10k cameras; ask for them when distances must be exact.
const AIR = `
uniform sampler2D photo, clean;
uniform float light, fog, rain, time, horizon, shape;
vec3 look(vec2 at, float blur) { // blur is in mip levels of a frame that is 512 pixels wide
  return pow(textureLod(photo, at, max(blur + log2(float(textureSize(photo, 0).x) / 512.), 0.)).rgb, vec3(2.2)); }
vec3 soft(vec2 at, float blur) { vec2 d = exp2(blur) / vec2(512, 384) * .7;
  return (look(at + d, blur) + look(at - d, blur) + look(at + vec2(d.x, -d.y), blur) + look(at + vec2(-d.x, d.y), blur)) / 4.; }
float ahead(vec2 at) {
  float k = .78 * shape * 1.2;
  vec4 p = texture(clean, at);
  if (p.a > .5) return 0.;
  // A vehicle is as far away as its wheels.
  if (p.b > .5) for (int i = 0; i < 60; i++) { at.y += .008; if (texture(clean, at).b < .5) break; }
  return at.y > horizon + .003 ? k / (at.y - horizon) : k * 30. / (horizon - at.y + .003);
}
// Water on the glass: how far each point bends the view (xy), how much water covers it (z), and its rim (w)
vec4 water(vec2 at) {
  vec4 w = vec4(0);
  vec2 g = vec2(at.x * shape, at.y);
  for (int i = 0; i < 4; i++) {
    float n = float[](7., 15., 31., 58.)[i], fi = float(i);
    vec2 q = g * n + fi * 7.3, id = floor(q);
    float there = hash(id + fi), big = hash(id + 9.1 + fi);
    if (there > rain * float[](.3, .4, .42, .4)[i]) continue;
    float r = .1 + .3 * big * big + .05 * fi;
    vec2 d = fract(q) - .5 - (vec2(hash(id + 3.7), hash(id + 5.9)) - .5) * (1. - 2. * r);
    d.y *= d.y < 0. ? .72 : 1.; // gravity pulls the drop into a longer top
    float l = length(d) / (r * (.88 + .22 * noise(d * 2.2 / r + id)));
    // A drop is a small lens: it shows the whole view upside down, with the sky at its bottom.
    if (l < 1.) w = vec4(-d / r * vec2(.2, .3) * (.5 + .5 * l), smoothstep(1., .86, l), l);
  }
  // Drops that run down and leave a wet track
  for (int i = 0; i < 2; i++) {
    float n = i == 0 ? 11. : 19., id = floor(g.x * n) + float(i) * 40.;
    if (hash(vec2(id, 2.)) > rain * .55) continue;
    float head = fract(hash(vec2(id, 7.)) + time * (.05 + .12 * hash(vec2(id, 4.)))) * 1.3 - .1;
    float x = fract(g.x * n) - .5 - .28 * (noise(vec2(id, at.y * 9.)) - .5), up = (head - at.y) * n;
    float r = up > 0. ? .1 * exp(-up / 9.) : .17;
    float l = length(vec2(x, up > 0. ? 0. : up) / .17), t = abs(x) / r;
    if (up <= 0. && l < 1.) w = vec4(-x * 1.1, up * 1.6, smoothstep(1., .8, l), l);
    else if (up > 0. && t < 1. && r > .03) w = vec4(-x * .22, 0., smoothstep(1., .5, t) * .8, t * .8);
  }
  return w;
}
vec3 air(vec2 at) {
  vec4 w = rain > 0. ? water(at) : vec4(0);
  vec2 from = at + w.xy * w.z;
  float blur = rain > 0. ? mix(.4 + 1.6 * rain, 1.2, w.z) : -9.;
  float thick = (fog > 0. ? 3. / (500. * pow(.04, fog)) : 0.) + rain * .012;
  float f = thick > 0. ? 1. - exp(-ahead(from) * thick) : 0.;
  vec3 c = look(from, max(blur, f * fog * 2.2 - .6));
  if (f > 0.) {
    vec3 sky = look(vec2(.5, horizon * .5), 6.5);
    c = mix(c, mix(vec3(dot(sky, vec3(.3, .6, .1))), soft(from, 5.), .35) * 1.3 + .004, f);
  }
  if (w.z > 0.) c = mix(c, c * (1.08 - .5 * pow(w.w, 5.)), w.z);
  return pow(clamp(c * exp2(light), 0., 1.), vec3(1. / 2.2));
}`;

export const LAB = `${AIR}
void main() { color = vec4(air(uv), 1); }`;

export const STAGE = `${AIR}
uniform sampler2D prob;
uniform vec4 show; uniform vec2 size; uniform float split;
void main() {
  vec3 c = air(uv);
  color = vec4(uv.x < split ? c : paint(c, prob, uv, size.x / 900. / size, show), 1);
}`;

// The first screen: a real photo that covers the screen. The model paints it when the page opens.
export const HERO = `
uniform sampler2D photo, prob, letters;
uniform vec2 size, middle; uniform float split, drop;
void main() {
  float a = size.x / size.y, own = 2560. / 1704.;
  vec2 part = vec2(min(a / own, 1.), min(own / a, 1.));
  vec2 at = clamp(middle - part * middle, vec2(0), 1. - part) + uv * part;
  vec3 c = texture(photo, at).rgb;
  float grey = dot(c, vec3(.3, .6, .1));
  if (uv.x > split) c = mix(c, paint(c, prob, at, vec2(.0009, .0009 * own), vec4(1, 1, 1, 0)), smoothstep(.76, .6, uv.y));
  c = mix(c, vec3(.95), step(abs(uv.x - split) * size.x, size.x / 1000.) * smoothstep(.76, .6, uv.y) * step(uv.x, .999));
  // Letters on the lane between the cars, in the perspective of the photo
  float s = at.y - .351, z = 1. / s;
  vec2 word = vec2(((at.x - .253) / s - .29) / 1.35 + .5, (3.9 - z) / 1.8);
  if (s > 0. && word.x > 0. && word.x < 1. && word.y > 0. && word.y < 1.) {
    float worn = smoothstep(.1, .4, noise(word * vec2(150, 190)) * .7 + noise(word * vec2(18, 30)) * .5);
    c = mix(c, vec3(.9, .9, .87) * (.62 + 1.5 * grey), texture(letters, word).r * drop * mix(.45, .95, worn));
  }
  color = vec4(c + (hash(uv * size) - .5) * .008, 1);
}`;
