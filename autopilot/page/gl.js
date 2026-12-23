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
    image(name, source) {
      gl.activeTexture(gl.TEXTURE0 + textures.indexOf(name));
      if (source instanceof Uint8Array) return gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    },
    draw(values) {
      for (const [name, v] of Object.entries(values)) {
        const at = gl.getUniformLocation(program, name);
        if (v instanceof Float32Array) gl.uniform4fv(at, v);
        else { const list = [v].flat(); gl[`uniform${list.length}f`](at, ...list); }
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
uniform sampler2D prob, other;
uniform vec4 show; uniform vec2 pointer, size;
uniform float split, mode, sweep, versus;
void main() {
  vec3 lit = air(uv);
  vec2 px = size.x / 900. / size;
  float seen = 1.;
  if (mode < .5) {
    seen = step(split, uv.x);
    if (versus > .5 && seen < .5) { color = vec4(paint(lit, other, uv, px, show), 1); return; }
  } else if (mode < 1.5) {
    // A beam from the bottom of the frame (the car) to the pointer
    vec2 car = vec2(.5 * shape, 1.12), here = vec2(uv.x * shape, uv.y) - car, to = vec2(pointer.x * shape, pointer.y) - car;
    float turn = abs(atan(here.x, -here.y) - atan(to.x, -to.y));
    seen = (1. - smoothstep(.42, .54, turn)) * (1. - smoothstep(length(to) * 1.15, length(to) * 1.15 + .2, length(here)));
  }
  // New paint runs out from the car to the horizon
  seen *= 1. - smoothstep(sweep - .06, sweep, 1. - uv.y);
  vec3 painted = paint(lit, prob, uv, px, show);
  if (mode > .5 && mode < 1.5) lit *= .4;
  color = vec4(mix(lit, painted, seen), 1);
}`;

// The first screen: a real photo that covers the screen. The model paints it when the page opens.
export const HERO = `
uniform sampler2D photo, prob, letters;
uniform vec2 size, pointer, middle; uniform float sweep, wide, drop;
void main() {
  float a = size.x / size.y, own = 2560. / 1704.;
  vec2 part = vec2(min(a / own, 1.), min(own / a, 1.));
  vec2 at = clamp(middle - part * middle, vec2(0), 1. - part) + uv * part;
  vec3 c = texture(photo, at).rgb;
  float grey = dot(c, vec3(.3, .6, .1));
  vec2 car = vec2(.5 * a, 1.25), here = vec2(uv.x * a, uv.y) - car, to = vec2(pointer.x * a, pointer.y) - car;
  float turn = abs(atan(here.x, -here.y) - atan(to.x, -to.y));
  float beam = max(1. - smoothstep(.2, .34, turn), wide) * (1. - smoothstep(sweep - .1, sweep, 1. - uv.y));
  c = mix(c, paint(c, prob, at, vec2(.0009, .0009 * own), vec4(1, 1, 1, 0)), beam * smoothstep(.76, .6, uv.y));
  // Letters on the lane between the cars, in the perspective of the photo
  float s = at.y - .351, z = 1. / s;
  vec2 word = vec2(((at.x - .253) / s - .29) / 1.35 + .5, (3.9 - z) / 1.8);
  if (s > 0. && word.x > 0. && word.x < 1. && word.y > 0. && word.y < 1.) {
    float worn = smoothstep(.1, .4, noise(word * vec2(150, 190)) * .7 + noise(word * vec2(18, 30)) * .5);
    c = mix(c, vec3(.9, .9, .87) * (.62 + 1.5 * grey), texture(letters, word).r * drop * mix(.45, .95, worn));
  }
  color = vec4(c + (hash(uv * size) - .5) * .008, 1);
}`;

// The road in 3D. The road, the paint and the car colours come from the photo; the car shapes are models.
export const SCENE = `
uniform sampler2D photo, prob;
uniform vec4 show; uniform vec2 size; uniform vec3 eye, target;
uniform vec4 cars[13], skins[13]; // x, z, width, height; colour
uniform float count, horizon, shape, light;
const vec3 SKY = vec3(.165), SUN = vec3(-.42, .8, -.43);
float box(vec3 p, vec3 b, float r) { vec3 q = abs(p) - b + r; return length(max(q, 0.)) + min(max(q.x, max(q.y, q.z)), 0.) - r; }
const vec2 SHAPE[11] = vec2[](vec2(-.97, .17), vec2(-1., .34), vec2(-.98, .6), vec2(-.9, .67), vec2(-.66, .95), vec2(-.4, 1.), vec2(-.02, .97), vec2(.34, .67), vec2(.86, .55), vec2(.99, .4), vec2(.97, .17));
float len(vec4 k) { return k.w > 2.3 ? 7. : k.z < 1. ? .6 : 4.3; }
float body(vec3 p, vec4 k) { // p is from the middle of the base
  float half_ = k.z / 2., L = len(k) / 2., x = abs(p.x);
  if (k.z < 1.) return box(p - vec3(0, k.w * .5, 0), vec3(half_ * .7, k.w * .5, .22), .2);
  float wheel = max(length(vec2(p.y - .34, abs(p.z) - L * .62)) - .34, abs(x - half_ + .14) - .12);
  if (k.w > 2.3) {
    float load = box(p - vec3(0, k.w * .5 + .4, -.8), vec3(half_, k.w * .5 - .4, L - .8), .06);
    return min(wheel, min(load, min(box(p - vec3(0, .75, 0), vec3(half_ - .12, .3, L), .05), box(p - vec3(0, 1.35, L - .75), vec3(half_ - .05, .95, .72), .16))));
  }
  // The side outline of a car, extruded to its width. The roof is narrower than the doors.
  vec2 q = vec2(p.z / L, p.y / k.w), s = vec2(L, k.w);
  float d = 1e5, sign_ = 1.;
  for (int i = 0, j = 10; i < 11; j = i, i++) {
    vec2 a = SHAPE[i] * s, b = SHAPE[j] * s, e = b - a, w = vec2(p.z, p.y) - a, near = w - e * clamp(dot(w, e) / dot(e, e), 0., 1.);
    d = min(d, dot(near, near));
    bvec3 c = bvec3(p.y >= a.y, p.y < b.y, e.x * w.y > e.y * w.x);
    if (all(c) || all(not(c))) sign_ = -sign_;
  }
  d = sign_ * sqrt(d);
  float side = x - half_ + .3 * smoothstep(.58, 1., q.y) + .14 * smoothstep(.55, 1., abs(q.x));
  vec2 m = vec2(d, side) + .11;
  float shell = min(max(m.x, m.y), 0.) + length(max(m, 0.)) - .11;
  return min(wheel, max(shell * .85, .4 - length(vec2(p.y - .34, abs(p.z) - L * .62))));
}
vec3 lit(vec2 at, float blur) { return pow(clamp(pow(textureLod(photo, at, blur).rgb, vec3(2.2)) * exp2(light), 0., 1.), vec3(1. / 2.2)); }
vec3 skin(vec3 p, vec3 n, vec3 ray, vec4 k, vec3 own) {
  float half_ = k.z / 2., L = len(k) / 2., x = abs(p.x);
  vec3 c = own; float shine = .25;
  float lamp = 0.;
  if (k.z >= 1.) {
    bool truck = k.w > 2.3;
    if (length(vec2(p.y - .34, abs(p.z) - L * .62)) < .345 && x > half_ - .3) { c = vec3(.035); shine = .03; if (length(vec2(p.y - .34, abs(p.z) - L * .62)) < .2) c = vec3(.16); }
    else if (!truck && p.y > .68 * k.w && p.y < .93 * k.w && (abs(n.z) > .4 ? x < half_ - .2 : abs(p.z + .15 * L) < L * .4 && abs(p.z + .16 * L) > .04)) { c = vec3(.015); shine = .8; }
    else if (p.y < .36) c *= .3;
    if (p.z < -L + .35 && x > half_ - (truck ? .42 : .52) && abs(p.y - (truck ? .75 : .57 * k.w)) < .055) lamp = 1.;
    if (!truck && p.z < -L + .3 && x < .26 && abs(p.y - .4 * k.w) < .06) c = vec3(.5);
  }
  float sun = max(dot(n, SUN), 0.), sky = .5 + .5 * n.y, rim = pow(1. - max(dot(n, -ray), 0.), 4.);
  vec3 r = reflect(ray, n);
  c = c * (.95 * sun + .5 * sky * vec3(.9, .96, 1.05)) + shine * (.06 + .5 * rim) * mix(vec3(.18), vec3(.8, .85, .9), smoothstep(-.1, .7, r.y)) + shine * .7 * pow(max(dot(r, SUN), 0.), 50.);
  c *= clamp(1.7 * dot(lit(vec2(.5), 9.), vec3(.33)), .35, 1.); // as dark as the photo
  return mix(c * mix(.55, 1., smoothstep(0., .5, p.y)), vec3(.85, .06, .04), lamp);
}
const float WALL = 62.;
vec3 ground(vec2 g, float far) {
  vec3 dark = vec3(.135);
  // Close to the car the photo shows no road, so this is plain asphalt in the colour of the photo.
  vec3 near = lit(vec2(.5, horizon + .22), 5.);
  vec3 c = mix(dark, mix(vec3(dot(near, vec3(.3, .6, .1))), near, .3) * (.8 + .2 * noise(g * 40.)), smoothstep(5.5, 3.5, abs(g.x)) * smoothstep(-16., -4., g.y) * smoothstep(9., 5., g.y));
  if (g.y > 3.2) {
    vec2 at = vec2(.5 + .78 * g.x / g.y, horizon + .78 * shape * 1.2 / g.y);
    if (at.x > 0. && at.x < 1. && at.y < 1.) {
      int k = kind(texture(prob, at));
      float away = smoothstep(38., WALL, g.y), in_ = smoothstep(0., mix(.012, .16, away), min(at.x, 1. - at.x)) * smoothstep(0., .05, 1. - at.y);
      vec3 real = lit(at, clamp(log2(g.y / 14.), 0., 3.));
      if (k < 2) c = mix(c, show[k] > .5 ? mix(film(real, k), real, away) : real, in_);
      else if (k == 4) c = mix(c, real * mix(.75, 1., away), in_);
      else if (k == 2) c = mix(c, lit(vec2(at.x, horizon + .03), 5.) * .6, in_); // the vehicle hides this part of the road
    }
  }
  // One thin line every 10 metres
  float w = .02 + far * .0012;
  if (g.y > 5. && g.y < 55. && abs(g.x) < 9.) c += .09 * (1. - smoothstep(w, w * 2., abs(mod(g.y + 5., 10.) - 5.)));
  float shade = 1.;
  for (int i = 0; i < int(count); i++) {
    vec4 k = cars[i]; float L = len(k) / 2.;
    vec2 d = max(abs(g - vec2(k.x + .25, k.y + L + .2)) - vec2(k.z / 2. - .2, L - .2), 0.);
    shade *= 1. - .72 * exp(-dot(d, d) * 5.);
  }
  return c * shade;
}
void main() {
  vec3 front = normalize(target - eye), right = normalize(cross(vec3(0, 1, 0), front)), up = cross(front, right);
  vec2 s = (uv - .5) * vec2(size.x / size.y, -1);
  vec3 ray = normalize(front * 1.15 + right * s.x + up * s.y);
  float best = ray.y < -.001 ? -eye.y / ray.y : 1e5;
  // The far part of the photo stands like a screen behind the road.
  float wall = ray.z > 0. ? (WALL - eye.z) / ray.z : 1e5;
  vec3 c = SKY;
  if (wall < best) {
    vec3 p = eye + ray * wall;
    vec2 at = vec2(.5 + .78 * p.x / WALL, horizon - .78 * shape * (p.y - 1.2) / WALL);
    float in_ = smoothstep(0., .16, min(at.x, 1. - at.x)) * smoothstep(0., .16, at.y);
    // The vehicles stand on the road as models, so the screen shows them blurred.
    c = mix(mix(SKY, vec3(.135), smoothstep(horizon - .06, horizon, at.y)), lit(at, 4.5 * smoothstep(.02, .3, textureLod(prob, at, 0.).b)), in_);
  } else if (best < 1e4) { vec3 p = eye + ray * best; c = mix(ground(p.xz, best), SKY, p.z > 0. ? 0. : smoothstep(30., 80., length(p.xz))); }
  best = min(best, wall);
  for (int i = 0; i < int(count); i++) {
    vec4 k = cars[i]; float L = len(k) / 2.;
    vec3 from = eye - vec3(k.x, 0, k.y + L), b = vec3(k.z / 2. + .05, k.w / 2. + .05, L + .05);
    vec3 near = (-sign(ray) * b - from + vec3(0, k.w / 2., 0)) / ray, off = (sign(ray) * b - from + vec3(0, k.w / 2., 0)) / ray;
    float a = max(max(near.x, near.y), max(near.z, 0.)), z = min(min(off.x, off.y), off.z);
    if (a > z || a > best) continue;
    for (int j = 0; j < 90 && a < z; j++) {
      float d = body(from + ray * a, k);
      if (d < .005) {
        if (a > best) break;
        vec3 p = from + ray * a; vec2 e = vec2(.004, 0);
        vec3 n = normalize(vec3(body(p + e.xyy, k) - body(p - e.xyy, k), body(p + e.yxy, k) - body(p - e.yxy, k), body(p + e.yyx, k) - body(p - e.yyx, k)));
        c = mix(pow(skin(p, n, ray, k, pow(skins[i].rgb, vec3(2.2))), vec3(1. / 2.2)), SKY, smoothstep(35., 85., a) * .6);
        best = a;
        break;
      }
      a += d * .9;
    }
  }
  color = vec4(c + (hash(uv * size) - .5) * .008, 1);
}`;
