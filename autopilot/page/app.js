const $ = (id) => document.getElementById(id);
const [W, H] = [512, 384]; // the frame size that the model uses
const COLOURS = ["#3987e5", "#e8483b", "#72b53c"]; // road, lane lines, vehicles and people
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/* ---------- WebGL ---------- */

const HEAD = `#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
const vec3 ROAD = vec3(.224,.529,.898), LANE = vec3(.910,.282,.231), CAR = vec3(.447,.710,.235);
`;

/** One full-size rectangle with a fragment shader. Textures get their unit from their order in `textures`. */
function painter(canvas, source, textures) {
  const gl = canvas.getContext("webgl2", { alpha: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error("no WebGL2");
  const program = gl.createProgram();
  const vertex = `#version 300 es
  out vec2 uv; void main(){ vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); uv = vec2(p.x, 1. - p.y); gl_Position = vec4(p * 2. - 1., 0, 1); }`;
  for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, HEAD + source]]) {
    const shader = gl.createShader(kind);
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
    gl,
    image(name, source) {
      gl.activeTexture(gl.TEXTURE0 + textures.indexOf(name));
      if (source instanceof Uint8Array) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    },
    draw(values) {
      for (const [name, v] of Object.entries(values)) {
        const list = [v].flat();
        gl[`uniform${list.length}f`](gl.getUniformLocation(program, name), ...list);
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

function fit(canvas, most = 2) {
  const scale = Math.min(devicePixelRatio, most);
  const [w, h] = [Math.round(canvas.clientWidth * scale), Math.round(canvas.clientHeight * scale)];
  if (w && (canvas.width !== w || canvas.height !== h)) [canvas.width, canvas.height] = [w, h];
}

const STAGE = `
uniform sampler2D photo, prob;
uniform vec4 show; uniform vec2 pointer, size;
uniform float split, mode, light, sweep;
void main() {
  vec3 raw = texture(photo, uv).rgb;
  vec3 lit = pow(clamp(pow(raw, vec3(2.2)) * exp2(light), 0., 1.), vec3(1. / 2.2));
  vec4 p = texture(prob, uv);
  float rest = 1. - dot(p, vec4(1)), top = max(max(max(p.r, p.g), max(p.b, p.a)), rest);
  vec3 tint = vec3(0); float on = 0.;
  if (p.r == top) { tint = ROAD; on = show.r; }
  else if (p.g == top) { tint = LANE; on = show.g; }
  else if (p.b == top) { tint = CAR; on = show.b; }
  float grey = dot(lit, vec3(.3, .6, .1));
  vec3 painted = mix(lit, tint * (.72 + .55 * grey), .68 * on);
  if (show.a > .5 && top < .8) {
    float stripe = step(.5, fract((uv.x * size.x + uv.y * size.y) / (size.x * .012)));
    painted = mix(painted, vec3(.95), stripe * .85);
  }
  float seen = 1.;
  if (mode < .5) seen = step(split, uv.x);
  else if (mode < 1.5) {
    // A beam from the bottom of the frame (the car) to the pointer
    float shape = size.x / size.y;
    vec2 car = vec2(.5 * shape, 1.12), here = vec2(uv.x * shape, uv.y) - car, to = vec2(pointer.x * shape, pointer.y) - car;
    float turn = abs(atan(here.x, -here.y) - atan(to.x, -to.y));
    seen = (1. - smoothstep(.42, .54, turn)) * (1. - smoothstep(length(to) * 1.15, length(to) * 1.15 + .2, length(here)));
    lit *= .3;
  }
  // New paint runs out from the car to the horizon
  seen *= 1. - smoothstep(sweep - .06, sweep, 1. - uv.y);
  color = vec4(mix(lit, painted, seen), 1);
}`;

// Flat-road geometry: a point X to the side and Z ahead (in metres) lands at u = .5 + f X/Z, v = horizon + f a h/Z.
// shortcut: the lens (f = .78 of the width) and camera height (1.2 m) are those of the comma10k cameras; ask for them when distances must be exact.
const BIRD = `
uniform sampler2D photo, prob;
uniform vec4 show; uniform vec2 size; uniform float horizon, shape, light;
void main() {
  float z = mix(48., 3.2, uv.y), x = (uv.x - .5) * 15.;
  vec2 at = vec2(.5 + .78 * x / z, horizon + .78 * shape * 1.2 / z);
  vec3 ground = vec3(.09, .098, .102);
  if (at.x < 0. || at.x > 1. || at.y > 1.) { color = vec4(ground, 1); return; }
  vec4 p = texture(prob, at);
  float rest = 1. - dot(p, vec4(1)), top = max(max(max(p.r, p.g), max(p.b, p.a)), rest);
  // A vehicle stands up from the road, so only its base is in the right place. The road behind it is hidden.
  if (p.b == top) {
    float base = at.y;
    for (int i = 0; i < 48; i++) { vec4 q = texture(prob, vec2(at.x, base + .008)); if (q.b < .5) break; base += .008; }
    if (z - .78 * shape * 1.2 / max(base - horizon, .001) > 4.5) { color = vec4(ground, 1); return; }
  }
  vec3 raw = texture(photo, at).rgb;
  vec3 lit = pow(clamp(pow(raw, vec3(2.2)) * exp2(light), 0., 1.), vec3(1. / 2.2));
  vec3 c = mix(ground, lit, .25);
  if (p.r == top && show.r > .5) c = mix(ROAD * .8, lit, .25);
  else if (p.g == top && show.g > .5) c = LANE;
  else if (p.b == top && show.b > .5) c = CAR * .9;
  else if (p.a == top) c = ground;
  color = vec4(mix(c, ground, smoothstep(.12, 0., uv.y)), 1);
}`;

// The first screen: a night road. The pointer steers the headlights, and the beam shows the model's colours.
const NIGHT = `
uniform sampler2D letters;
uniform vec2 size, pointer; uniform float travel, bright, letterZ, HORIZON;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y); }
float focal() { return max(size.x, size.y * .72) * .62; }
vec2 ground(vec2 at) { float z = 1.25 * focal() / max((at.y - HORIZON) * size.y, .5); return vec2((at.x - .5) * size.x / focal() * z, z); }
float band(float x, float at, float half_, float blur) { return 1. - smoothstep(half_, half_ + blur, abs(x - at)); }
// Two cones from the car. The pointer turns them.
float beam(vec2 g) {
  vec2 aim = ground(vec2(pointer.x, max(pointer.y, HORIZON + .035)));
  float light = 0.;
  for (float s = -1.; s < 2.; s += 2.) {
    vec2 lamp = g - vec2(s * .7, 0), to = aim - vec2(s * .7, 0);
    float turn = abs(atan(lamp.x, lamp.y) - atan(to.x, to.y));
    light += .5 * (1. - smoothstep(.09, .20, turn)) * exp(-max(g.y - aim.y, 0.) / 16.);
  }
  return clamp(light * 1.1 + bright, 0., 1.);
}
float box(vec2 p, vec2 low, vec2 high, float soft) {
  vec2 half_ = (high - low) / 2.; float round_ = min(.1, .6 * min(half_.x, half_.y));
  return 1. - smoothstep(-soft, soft, length(max(abs(p - (low + high) / 2.) - half_ + round_, 0.)) - round_);
}
/** The back of a car or truck, X metres to the side and Z metres ahead. */
vec3 vehicle(vec3 c, float X, float Z, bool truck) {
  float scale = Z / focal(), s = scale;
  vec2 p = vec2((uv.x - .5) * size.x * scale - X, 1.25 - (uv.y - HORIZON) * size.y * scale);
  float side = abs(p.x), wide = truck ? 1.25 : .92;
  vec2 q = vec2(side, p.y);
  c *= 1. - .75 * smoothstep(1.25, .8, length(vec2(p.x / wide, (p.y + .02) / .22)));
  float wheels = box(q, vec2(wide - .42, 0.), vec2(wide - .1, .5), s);
  float cabin = truck ? box(q, vec2(-1., .85), vec2(wide, 3.7), s) : box(q, vec2(-1., .8), vec2(wide - .12 - .42 * clamp((p.y - .85) / .55, 0., 1.), 1.45), s);
  float body = max(cabin, box(q, vec2(-1., .3), vec2(truck ? wide - .15 : wide, truck ? .9 : .95), s));
  float glass = truck ? 0. : box(q, vec2(-1., .95), vec2(wide - .24 - .42 * clamp((p.y - .85) / .55, 0., 1.), 1.36), s);
  float door = truck ? box(q, vec2(-1., .98), vec2(.012, 3.55), s) : 0.;
  float lamp = box(q, vec2(wide - (truck ? .42 : .34), truck ? .62 : .66), vec2(wide - (truck ? .18 : .06), truck ? .76 : .82), s);
  float light = beam(vec2(X, Z));
  c = mix(c, vec3(.03), wheels);
  vec3 shell = mix(truck ? vec3(.27, .275, .27) : vec3(.115, .12, .122), CAR * (truck ? .95 : .85), light);
  shell *= .82 + .18 * smoothstep(0., truck ? 3.7 : 1.4, p.y);
  c = mix(c, shell, body);
  c = mix(c, mix(vec3(.05, .055, .06), CAR * .45, light), max(glass, door * .7));
  c = mix(c, vec3(.93, .16, .11), lamp);
  return c + vec3(.5, .05, .03) * .35 * exp(-length(vec2(side - wide + .25, p.y - .7)) * 5.);
}
vec3 scene() {
  if (uv.y < HORIZON) {
    float up = (HORIZON - uv.y) / HORIZON;
    vec3 sky = mix(vec3(.30, .305, .30), vec3(.09, .098, .102), pow(up, .42));
    float x = uv.x * size.x / size.y;
    float hill = .018 + .05 * noise(vec2(x * 2.2 + 3., 0.)) + .012 * noise(vec2(x * 14., 1.));
    float trees = .008 + .034 * noise(vec2(x * 9. + 8., 4.)) * smoothstep(.06, .3, abs(uv.x - .5)) + .012 * noise(vec2(x * 60., 2.));
    sky = mix(sky, vec3(.12, .127, .13), smoothstep(hill + .003, hill, up));
    sky = mix(sky, vec3(.06, .065, .068), smoothstep(trees + .003, trees, up));
    return sky;
  }
  vec2 g = ground(uv);
  float z = g.y + travel, blur = g.y / focal() * 1.6;
  float road = band(g.x, 0., 5.7, blur * 2.);
  // Paint: a dashed line left, a full line right, and the road edges
  float worn = smoothstep(.12, .45, noise(vec2(g.x * 26., z * 9.)) + .25 * noise(vec2(g.x * 90., z * 30.)));
  float dash = smoothstep(.0, .06, fract(z / 9.)) * (1. - smoothstep(.40, .46, fract(z / 9.)));
  float line = max(band(g.x, -1.95, .07, blur) * dash, band(g.x, 1.95, .07, blur));
  line = max(line, max(band(g.x, -5.35, .06, blur), band(g.x, 5.35, .06, blur))) * mix(worn, 1., smoothstep(8., 30., g.y));
  vec2 at = vec2(g.x / 2.8 + .5, (letterZ - z) / 9.5);
  float word = (at.x > 0. && at.x < 1. && at.y > 0. && at.y < 1.) ? texture(letters, at).r * mix(worn, 1., .35) : 0.;
  float light = beam(g);
  float grain = .8 + .4 * noise(vec2(g.x * 40., z * 40.)) * exp(-g.y / 9.) + .12 * noise(vec2(g.x * 1.6, z * .35));
  vec3 asphalt = vec3(.150, .157, .160) * grain, verge = vec3(.078, .084, .082) * (.7 + .6 * noise(g * vec2(3., 1.)));
  vec3 dark = mix(verge, asphalt, road) * mix(1., .75, smoothstep(3., 40., g.y));
  vec3 lit = mix(verge * 2., ROAD * (.62 + .34 * grain), road);
  vec3 c = mix(dark, lit, light * .92);
  c = mix(c, mix(vec3(.42), LANE * 1.02, light), line * road);
  c = mix(c, mix(vec3(.60, .61, .60), vec3(.96, .97, .955), light), word);
  return mix(c, vec3(.20, .207, .207), smoothstep(30., 260., g.y) * .8);
}
void main() {
  vec3 c = vehicle(scene(), -3.65, 24., true);
  c = vehicle(c, 3.6, 13., false);
  color = vec4(c + (hash(uv * size) - .5) * .012, 1);
}`;

/* ---------- First screen ---------- */

let hero;
const night = { pointer: [0.5, 0.75], aim: [0.5, 0.75], bright: 0, want: 0, extra: 0, frame: 0 };

/** Road letters are normal highway letters made about three times as long, so that a driver can read them. */
function letters() {
  const c = document.createElement("canvas");
  c.width = c.height = 1024;
  const x = c.getContext("2d");
  x.fillRect(0, 0, 1024, 1024);
  x.fillStyle = "#fff";
  x.font = "800 400px Overpass";
  x.textBaseline = "alphabetic";
  const m = x.measureText("DROP");
  const tall = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent;
  x.scale(1024 / (m.actualBoundingBoxLeft + m.actualBoundingBoxRight), 1024 / tall);
  x.fillText("DROP", m.actualBoundingBoxLeft, m.actualBoundingBoxAscent);
  return c;
}

function drawNight() {
  night.frame = 0;
  const canvas = $("road");
  if (scrollY > canvas.clientHeight) return;
  fit(canvas, 1.5);
  let moving = false;
  for (const i of [0, 1]) {
    const gap = night.aim[i] - night.pointer[i];
    night.pointer[i] += calm ? gap : gap * 0.14;
    moving ||= Math.abs(gap) > 0.001;
  }
  const gap = night.want - night.bright;
  night.bright += calm ? gap : gap * 0.12;
  moving ||= Math.abs(gap) > 0.005;
  hero.draw({ size: [canvas.width, canvas.height], pointer: night.pointer, bright: night.bright, letterZ: 14.6, HORIZON: canvas.width > canvas.height ? 0.56 : 0.64,
    travel: calm ? 0 : (scrollY / innerHeight) * 9 + night.extra });
  if (moving) wakeNight();
}
const wakeNight = () => { if (hero) night.frame ||= requestAnimationFrame(drawNight); };

/** The car drives over the letters, then the page goes to the tool. */
function driveIn() {
  if (scrollY > innerHeight * 0.5 || calm) return $("tool").scrollIntoView();
  const began = performance.now();
  const step = (now) => {
    const t = clamp((now - began) / 700, 0, 1);
    night.extra = 14 * t * t;
    wakeNight();
    if (t < 1) return requestAnimationFrame(step);
    $("tool").scrollIntoView();
    setTimeout(() => { night.extra = 0; wakeNight(); }, 900);
  };
  requestAnimationFrame(step);
}

/* ---------- The tool ---------- */

const EXAMPLES = [
  { file: "day", name: "Dry road by day", photos: 1326, road: 0.941, lane: 0.672, movable: 0.87 },
  { file: "rain", name: "Rain by day", photos: 86, road: 0.911, lane: 0.614, movable: 0.792 },
  { file: "night", name: "Dry road at night", photos: 407, road: 0.918, lane: 0.698, movable: 0.766 },
  { file: "night-rain", name: "Rain at night", photos: 45, road: 0.882, lane: 0.543, movable: 0.809 },
  { file: "tunnel", name: "Tunnel or underpass", photos: 32, road: 0.91, lane: 0.664, movable: 0.872 },
];

const small = Object.assign(document.createElement("canvas"), { width: W, height: H }).getContext("2d", { willReadFrequently: true });
small.imageSmoothingQuality = "high";
const full = document.createElement("canvas");
const video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, loop: true });
const state = { source: null, shape: 4 / 3, model: "exposure", light: 0, mode: 0, split: 0.5, show: [1, 1, 1, 0], pointer: [0.5, 0.55],
  prob: new Uint8Array(W * H * 4), horizon: 0.5, sweep: 1.1, name: "example", busy: false, again: false, load: 0, rate: 0, saving: false };
let stage, bird;

function draw() {
  fit($("bird"));
  stage.draw({ show: state.show, pointer: state.pointer, size: [full.width, full.height], split: state.split, mode: state.mode, light: state.light, sweep: state.sweep });
  bird.draw({ show: state.show, size: [1, 1], horizon: state.horizon, shape: state.shape, light: state.light });
}

const say = (text) => { if ($("status").textContent !== text) $("status").textContent = text; };

/** Take the current frame, ask the model, and show the frame and its answer together. */
async function run(sweep = false) {
  if (!state.source) return;
  if (state.busy) { state.again = true; return; }
  state.busy = true;
  const load = state.load, began = performance.now();
  try {
    full.getContext("2d").drawImage(state.source, 0, 0, full.width, full.height);
    small.drawImage(full, 0, 0, W, H);
    const frame = small.getImageData(0, 0, W, H).data;
    if (state.light) {
      const curve = Uint8Array.from({ length: 256 }, (_, v) => Math.round(Math.min(1, (v / 255) ** 2.2 * 2 ** state.light) ** (1 / 2.2) * 255));
      for (let i = 0; i < frame.length; i++) if (i % 4 < 3) frame[i] = curve[frame[i]];
    }
    const answer = await fetch(`/paint?model=${state.model}`, { method: "POST", body: frame });
    if (!answer.ok) throw new Error(await answer.text());
    const prob = new Uint8Array(await answer.arrayBuffer());
    if (load === state.load) {
      state.prob = prob;
      for (const p of [stage, bird]) { p.image("photo", full); p.image("prob", prob); }
      measure();
      const took = performance.now() - began;
      state.rate = state.rate ? state.rate * 0.9 + took * 0.1 : took;
      if (!state.saving) say(isVideo() && !video.paused ? `${Math.round(1000 / state.rate)} frames painted each second` : `Painted in ${Math.round(took)} ms`);
      if (sweep && !calm) lay(); else { state.sweep = 1.1; draw(); }
    }
  } catch (error) {
    if (load === state.load) say(error instanceof TypeError ? "The model does not answer. Close its black window, then open start_page again." : error.message);
  }
  state.busy = false;
  if (state.again) { state.again = false; run(sweep && load !== state.load); }
}

/** New paint runs from the car to the horizon, once for each new file. */
function lay() {
  const began = performance.now(), load = state.load;
  const step = (now) => {
    if (load !== state.load) return;
    const t = clamp((now - began) / 900, 0, 1);
    state.sweep = 1.1 * (1 - (1 - t) ** 2);
    draw();
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function bestAt(i) {
  const p = state.prob, rest = 255 - p[i] - p[i + 1] - p[i + 2] - p[i + 3];
  let best = 4, top = rest;
  for (let c = 0; c < 4; c++) if (p[i + c] >= top) { top = p[i + c]; best = c; }
  return [best, top / 255];
}

/** Count the painted area, and find the horizon: the highest row with some road in it. */
function measure() {
  const count = [0, 0, 0, 0];
  let first = -1;
  for (let y = 0, i = 0; y < H; y++) {
    let road = 0;
    for (let x = 0; x < W; x++, i += 4) {
      const [best, top] = bestAt(i);
      if (best < 3) count[best]++;
      if (top < 0.8) count[3]++;
      road += best < 2;
    }
    if (first < 0 && road > 6) first = y;
  }
  $("classes").querySelectorAll("output").forEach((o, c) => { o.textContent = `${((count[c] / (W * H)) * 100).toFixed(1)}%`; });
  const horizon = clamp((first < 0 ? H / 2 : first - 5) / H, 0.2, 0.75);
  state.horizon = isVideo() && !video.paused ? state.horizon * 0.9 + horizon * 0.1 : horizon;
}

const isVideo = () => state.source === video;

function show(source, width, height, name, title) {
  const scale = Math.min(1, 1600 / Math.max(width, height));
  full.width = $("view").width = Math.round(width * scale);
  full.height = $("view").height = Math.round(height * scale);
  Object.assign(state, { source, shape: width / height, name, sweep: 0, rate: 0, prob: new Uint8Array(W * H * 4) });
  $("stage").style.setProperty("--shape", state.shape);
  $("title").textContent = title;
  $("player").hidden = !isVideo();
  $("save").textContent = isVideo() ? "Save painted video" : "Save picture";
  $("tag").hidden = true;
  full.getContext("2d").drawImage(source, 0, 0, full.width, full.height);
  for (const p of [stage, bird]) { p.image("photo", full); p.image("prob", state.prob); }
  draw();
  run(true);
}

function begin() {
  if (recorder) recorder.stop();
  video.pause();
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute("src"); video.load(); }
  return ++state.load;
}

const mark = (file) => document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.file === file));

async function openExample(example) {
  const load = begin();
  mark(example.file);
  const image = new Image();
  image.src = `samples/${example.file}.jpg`;
  await image.decode();
  if (load === state.load) show(image, image.naturalWidth, image.naturalHeight, example.file, example.name);
}

async function openFile(file) {
  if (!file) return;
  const picture = file.type.startsWith("image/");
  if (!picture && !file.type.startsWith("video/")) {
    $("tool").scrollIntoView();
    return say(`${file.name} is not a photo or a video. Use JPG, PNG or MP4.`);
  }
  const load = begin(), url = URL.createObjectURL(file), name = file.name.replace(/\.[^.]+$/, "");
  mark("");
  driveIn();
  try {
    if (picture) {
      const image = new Image();
      image.src = url;
      await image.decode();
      URL.revokeObjectURL(url);
      if (load === state.load) show(image, image.naturalWidth, image.naturalHeight, name, file.name);
    } else {
      await new Promise((ready, fail) => { video.onloadeddata = ready; video.onerror = fail; video.src = url; });
      if (load !== state.load) return;
      if (!video.videoWidth) throw new Error("no picture");
      show(video, video.videoWidth, video.videoHeight, name, file.name);
      play();
    }
  } catch {
    if (load === state.load) say(`This browser cannot open ${file.name}. Convert it to ${picture ? "JPG" : "an H.264 MP4"}, then drop it again.`);
  }
}

/* Video: the model gets the newest frame as soon as the last one is ready. */
let ticking = false;
async function play() {
  await video.play().catch(() => {});
  $("play").textContent = video.paused ? "Play" : "Pause";
  if (ticking) return;
  ticking = true;
  while (isVideo() && !video.paused) {
    await Promise.all([run(), new Promise(requestAnimationFrame)]);
    clock();
  }
  ticking = false;
}
function clock() {
  const text = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  $("time").textContent = `${text(video.currentTime)} of ${text(video.duration || 0)}`;
  $("seek").value = (video.currentTime / (video.duration || 1)) * 1000;
}
$("play").onclick = () => {
  if (video.paused) return play();
  video.pause();
  $("play").textContent = "Play";
};
$("seek").oninput = (e) => { video.currentTime = (e.target.value / 1000) * video.duration; };
video.onseeked = () => { if (video.paused && isVideo()) { run(); clock(); } };

/* Save what the stage shows now. */
let recorder;
function download(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
$("save").onclick = () => {
  if (!isVideo()) { draw(); return $("view").toBlob((blob) => download(blob, `${state.name}_painted.png`)); }
  if (recorder) return recorder.stop();
  const parts = [], name = state.name;
  recorder = new MediaRecorder($("view").captureStream(30), { videoBitsPerSecond: 12e6 });
  const finish = () => recorder?.stop();
  recorder.ondataavailable = (e) => parts.push(e.data);
  recorder.onstop = () => {
    download(new Blob(parts, { type: recorder.mimeType }), `${name}_painted.${recorder.mimeType.includes("mp4") ? "mp4" : "webm"}`);
    recorder = null;
    state.saving = false;
    video.loop = true;
    video.removeEventListener("ended", finish);
    $("save").textContent = isVideo() ? "Save painted video" : "Save picture";
    $("play").textContent = video.paused ? "Play" : "Pause";
    say("Saved in your Downloads folder");
  };
  state.saving = true;
  video.loop = false;
  video.currentTime = 0;
  video.addEventListener("ended", finish);
  recorder.start(1000);
  $("save").textContent = "Stop and save";
  say("Saving. Keep this tab open until the video ends.");
  play();
};

/* Controls */
$("split").oninput = (e) => { state.split = e.target.value / 100; $("handle").style.left = `${e.target.value}%`; draw(); };
$("mode").onchange = (e) => { state.mode = +e.target.value; $("stage").dataset.mode = state.mode; draw(); };
$("models").onchange = (e) => { state.model = e.target.value; run(); };
$("classes").onchange = (e) => { state.show[e.target.value] = +e.target.checked; draw(); };
$("light").oninput = (e) => {
  state.light = +e.target.value;
  const times = 2 ** Math.abs(state.light);
  $("lightText").textContent = state.light ? `${times.toFixed(times < 10 && times % 1 ? 1 : 0)}x ${state.light < 0 ? "darker" : "brighter"}` : "As filmed";
  $("light").setAttribute("aria-valuetext", $("lightText").textContent);
  draw();
  run();
  drawChart();
};
$("stage").onpointermove = (e) => {
  const box = $("stage").getBoundingClientRect();
  const x = clamp((e.clientX - box.left) / box.width, 0, 0.9999), y = clamp((e.clientY - box.top) / box.height, 0, 0.9999);
  state.pointer = [x, y];
  if (state.mode === 1) draw();
  const [best, sure] = bestAt((Math.floor(y * H) * W + Math.floor(x * W)) * 4), tag = $("tag");
  tag.hidden = e.pointerType === "touch" || e.buttons > 0 || !state.sweep;
  tag.textContent = `${["Road", "Lane line", "Vehicle or person", "Your own car", "Not road"][best]}, ${Math.round(sure * 100)}% sure`;
  if (tag.hidden) return;
  const left = x * box.width + 16, top = y * box.height + 16;
  tag.style.translate = `${left + tag.offsetWidth > box.width ? left - tag.offsetWidth - 32 : left}px ${top + tag.offsetHeight > box.height ? top - tag.offsetHeight - 32 : top}px`;
};
$("stage").onpointerleave = () => { $("tag").hidden = true; };

/* Files: drop anywhere, choose, or paste */
let depth = 0;
const dragging = (on) => { $("drop").hidden = !on; night.want = on ? 0.9 : 0; wakeNight(); };
const hasFile = (e) => e.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (e) => { if (hasFile(e)) { depth++; dragging(true); } });
addEventListener("dragleave", (e) => { if (hasFile(e) && --depth <= 0) { depth = 0; dragging(false); } });
addEventListener("dragover", (e) => { if (hasFile(e)) { e.preventDefault(); steer(e); } });
addEventListener("drop", (e) => { if (hasFile(e)) { e.preventDefault(); depth = 0; dragging(false); openFile(e.dataTransfer.files[0]); } });
addEventListener("paste", (e) => openFile(e.clipboardData.files[0]));
document.querySelectorAll(".pick").forEach((b) => { b.onclick = () => $("file").click(); });
$("file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };

function steer(e) { night.aim = [e.clientX / innerWidth, (e.clientY + scrollY) / $("road").clientHeight]; wakeNight(); }
document.querySelector(".hero").addEventListener("pointermove", steer);
addEventListener("scroll", wakeNight, { passive: true });
addEventListener("resize", () => { wakeNight(); if (state.source) draw(); drawChart(); });

/* ---------- Scores ---------- */

$("examples").append(...EXAMPLES.map((example) => {
  const b = document.createElement("button");
  b.dataset.file = example.file;
  b.innerHTML = `<img src="samples/${example.file}.jpg" alt=""><span>${example.name}</span>`;
  b.onclick = () => openExample(example);
  return b;
}));

$("table").innerHTML = `<div class="row"><span></span><span>Road</span><span>Lane lines</span><span>Vehicles, people</span></div>`;
$("table").append(...EXAMPLES.map((example) => {
  const b = document.createElement("button");
  b.className = "row";
  const bar = (key, c) => `<span class="bar ${c} ${example.file === "night-rain" && key === "lane" ? "worst" : ""}"><b style="--v:${example[key] * 100}%"></b><em>${example[key].toFixed(2)}</em></span>`;
  b.innerHTML = `<span><strong>${example.name}</strong><small>${example.photos.toLocaleString("en")} photos</small></span>${bar("road", "road")}${bar("lane", "lane")}${bar("movable", "car")}`;
  b.onclick = () => { openExample(example); $("tool").scrollIntoView(); };
  return b;
}));

// docs/results/*.json, tunnel_shock_stops, from -4 to 3 stops
const SHOCK = {
  road: [[0.9195, 0.9324, 0.9391, 0.9426, 0.9445, 0.944, 0.9419, 0.9369], [0.8506, 0.9002, 0.9258, 0.9363, 0.9463, 0.9431, 0.9388, 0.924]],
  lane: [[0.5773, 0.6234, 0.6496, 0.6656, 0.6763, 0.6773, 0.6725, 0.643], [0.484, 0.5818, 0.637, 0.6671, 0.6849, 0.6813, 0.6696, 0.6231]],
  movable: [[0.8328, 0.8651, 0.8782, 0.8854, 0.8897, 0.888, 0.8811, 0.8645], [0.6471, 0.7881, 0.8386, 0.8663, 0.8909, 0.8835, 0.8743, 0.8407]],
};
let shock = "movable";
function drawChart() {
  const svg = $("chart"), w = svg.clientWidth, h = svg.clientHeight;
  const [final, first] = SHOCK[shock], colour = COLOURS[["road", "lane", "movable"].indexOf(shock)];
  const low = Math.floor(Math.min(...first) * 10) / 10, high = Math.ceil(Math.max(...final) * 10) / 10;
  const x = (s) => 44 + ((s + 4) / 7) * (w - 56), y = (v) => 24 + ((high - v) / (high - low)) * (h - 64);
  const at = (list, s) => { const i = Math.min(6, Math.floor(s + 4)); return list[i] + (list[i + 1] - list[i]) * (s + 4 - i); };
  const line = (list) => list.map((v, i) => `${i ? "L" : "M"}${x(i - 4)} ${y(v)}`).join("");
  const s = state.light;
  let out = "";
  for (let v = low; v < high + 0.01; v += (high - low) > 0.25 ? 0.1 : 0.05) out += `<path d="M44 ${y(v)}H${w - 12}" stroke="#f1f3f01c"/><text x="0" y="${y(v) + 5}">${v.toFixed(2)}</text>`;
  for (const [t, name, anchor] of [[-4, "16x darker", "start"], [0, "As filmed", "middle"], [3, "8x brighter", "end"]]) out += `<text x="${x(t)}" y="${h - 8}" text-anchor="${anchor}">${name}</text>`;
  out += `<path d="M${x(s)} 24V${h - 40}" stroke="#f1f3f066"/>`;
  out += `<path d="${line(first)}" fill="none" stroke="#a1a7a5" stroke-width="2" stroke-dasharray="6 5"/><path d="${line(final)}" fill="none" stroke="${colour}" stroke-width="3" stroke-linejoin="round"/>`;
  out += `<circle cx="${x(s)}" cy="${y(at(first, s))}" r="6" fill="#a1a7a5" stroke="#2e3132" stroke-width="2"/><circle cx="${x(s)}" cy="${y(at(final, s))}" r="7" fill="${colour}" stroke="#2e3132" stroke-width="2"/>`;
  out += `<text class="end" x="${x(-3.9)}" y="${y(at(final, -3.4)) - 16}">Final</text><text x="${x(-3.55)}" y="${y(at(first, -3.6)) + 26}">First try</text>`;
  svg.innerHTML = out;
  $("shockText").textContent = `${$("lightText").textContent}: the final model scores ${at(final, s).toFixed(2)}, and the first try scores ${at(first, s).toFixed(2)}.`;
}
$("shockClass").onchange = (e) => { shock = e.target.value; drawChart(); };
$("chart").onpointermove = (e) => {
  const box = $("chart").getBoundingClientRect();
  $("light").value = ((e.clientX - box.left - 44) / (box.width - 56)) * 7 - 4;
  if (+$("light").value !== state.light) $("light").dispatchEvent(new Event("input"));
};

/* ---------- Start ---------- */

drawChart();
try {
  stage = painter($("view"), STAGE, ["photo", "prob"]);
  bird = painter($("bird"), BIRD, ["photo", "prob"]);
  openExample(EXAMPLES[0]);
  fetch("/models").then((r) => r.json()).then((names) => { $("models").hidden = names.length < 2; state.model = names[0]; });
  document.fonts.load("800 400px Overpass").then(() => {
    hero = painter($("road"), NIGHT, ["letters"]);
    hero.image("letters", letters());
    hero.gl.generateMipmap(hero.gl.TEXTURE_2D);
    hero.gl.texParameteri(hero.gl.TEXTURE_2D, hero.gl.TEXTURE_MIN_FILTER, hero.gl.LINEAR_MIPMAP_LINEAR);
    wakeNight();
  });
} catch (error) {
  console.error(error);
  say("This browser cannot draw the page. Open it in a current version of Chrome, Edge or Firefox.");
}
