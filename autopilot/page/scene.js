import { painter, SCENE, W, H } from "./gl.js";

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const STEP = 4, [GW, GH] = [W / STEP, H / STEP];

/** Find each vehicle in the painted frame and estimate where it stands: [x, z, width, height] in metres. */
export function findVehicles(prob, horizon, shape) {
  const on = new Uint8Array(GW * GH), found = [];
  for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) on[y * GW + x] = prob[(y * STEP * W + x * STEP) * 4 + 2] > 127;
  for (let start = 0; start < on.length; start++) {
    if (!on[start]) continue;
    const cells = [start];
    on[start] = 0;
    let [left, right, top, base] = [GW, 0, GH, 0];
    for (let i = 0; i < cells.length; i++) { // the list grows while the fill spreads
      const x = cells[i] % GW, y = (cells[i] - x) / GW;
      left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); base = Math.max(base, y);
      for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
        const n = ny * GW + nx;
        if (nx >= 0 && nx < GW && ny >= 0 && ny < GH && on[n]) { on[n] = 0; cells.push(n); }
      }
    }
    const z = (0.78 * shape * 1.2) / ((base + 1) / GH - horizon);
    if (cells.length < 8 || z < 3 || z > 65) continue;
    const wide = ((right - left + 1) / GW) * z / 0.78, tall = ((base - top + 1) / GH) * z / (0.78 * shape);
    if (wide < 0.35 || tall < 0.7) continue;
    // One wide patch is usually several vehicles that overlap in the photo.
    const parts = clamp(Math.round(wide / 2.4), 1, 4);
    for (let i = 0; i < parts; i++) {
      const u = (left + ((right - left + 1) * (i + 0.5)) / parts) / GW, v = (top + (base - top) * 0.7) / GH;
      const lean = wide / parts < 1.1 && tall > 1.3; // a person, a bicycle or a motorcycle
      found.push({ u, v, at: [(u - 0.5) * z / 0.78, z, lean ? clamp(wide / parts, 0.5, 0.9) : clamp(wide / parts, 1.7, 2.4), lean ? clamp(tall, 1.4, 1.9) : tall > 2.4 ? clamp(tall, 2.6, 3.8) : clamp(tall, 1.4, 1.8)] });
    }
  }
  return found.sort((a, b) => a.at[1] - b.at[1]).slice(0, 12);
}

const OWN = [0, -2.7, 1.85, 1.45];
const VIEWS = { behind: { turn: 0, tilt: 0.24, far: 17, mid: 4 }, side: { turn: 0.8, tilt: 0.42, far: 29, mid: 7 }, above: { turn: 0, tilt: 1.5, far: 37, mid: 12 } };

/** The 3D view of the road. Drag it to turn it. */
export function roadScene(canvas, calm, onView) {
  const paint = painter(canvas, SCENE, ["photo", "prob"]);
  const cam = { ...VIEWS.behind }, aim = { ...VIEWS.behind };
  let vehicles = [], values = null, frame = 0;

  function draw() {
    frame = 0;
    if (!values || !canvas.clientWidth) return;
    const scale = clamp(devicePixelRatio, 1.25, 2), [w, h] = [Math.round(canvas.clientWidth * scale), Math.round(canvas.clientHeight * scale)];
    if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
    let moving = false;
    for (const key of Object.keys(cam)) {
      const gap = aim[key] - cam[key];
      cam[key] += calm ? gap : gap * 0.18;
      moving ||= Math.abs(gap) > 0.002;
    }
    const flat = Math.cos(cam.tilt) * cam.far, target = [0, 0.4, cam.mid];
    const cars = new Float32Array(52), skins = new Float32Array(52);
    cars.set(OWN); skins.set([0.62, 0.63, 0.64, 1]);
    if (values.show[2]) vehicles.forEach((v, i) => { cars.set(v.at, 4 + i * 4); skins.set(v.skin, 4 + i * 4); });
    paint.draw({ ...values, size: [w, h], target, eye: [target[0] + Math.sin(cam.turn) * flat, 0.4 + Math.sin(cam.tilt) * cam.far, target[2] - Math.cos(cam.turn) * flat],
      cars, skins, count: 1 + (values.show[2] ? vehicles.length : 0) });
    if (moving) wake();
  }
  const wake = () => { frame ||= requestAnimationFrame(draw); };

  let held = null;
  const turn = (dx, dy) => { aim.turn -= dx; aim.tilt = clamp(aim.tilt + dy, 0.08, 1.5); onView(""); wake(); };
  canvas.onpointerdown = (e) => { held = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = (e) => { if (held) { turn((e.clientX - held[0]) * 0.007, (e.clientY - held[1]) * 0.005); held = [e.clientX, e.clientY]; } };
  canvas.onpointerup = canvas.onpointercancel = () => { held = null; };
  canvas.onkeydown = (e) => {
    const move = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
    if (move) { e.preventDefault(); turn(...move); }
  };
  return {
    wake,
    view(name) { cam.turn = Math.atan2(Math.sin(cam.turn), Math.cos(cam.turn)); Object.assign(aim, VIEWS[name]); wake(); },
    set(next) { values = next; wake(); },
    /** `frame` is the 512 x 384 picture; each vehicle takes its colour from it. */
    update(photo, prob, pixels, horizon, shape, moving) {
      paint.image("photo", photo);
      paint.image("prob", prob);
      const before = vehicles;
      vehicles = findVehicles(prob, horizon, shape);
      for (const v of vehicles) {
        const i = (Math.floor(clamp(v.v, 0, 0.99) * H) * W + Math.floor(clamp(v.u, 0, 0.99) * W)) * 4;
        v.skin = [...pixels.subarray(i, i + 3)].map((c) => 0.08 + (c / 255) * 0.9).concat(1);
        // In a video, follow the same vehicle smoothly.
        const last = moving && before.find((b) => Math.hypot(b.at[0] - v.at[0], (b.at[1] - v.at[1]) / 3) < 1.6);
        if (last) { v.at = v.at.map((n, k) => last.at[k] * 0.7 + n * 0.3); v.skin = v.skin.map((n, k) => last.skin[k] * 0.85 + n * 0.15); }
      }
      return vehicles.length;
    },
  };
}
