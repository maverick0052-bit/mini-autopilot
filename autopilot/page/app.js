import { painter, HERO, LAB, STAGE, W, H, COLOURS } from "./gl.js";
import { roadScene } from "./scene.js";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const sheet = () => Object.assign(document.createElement("canvas"), { width: W, height: H }).getContext("2d", { willReadFrequently: true });
const small = sheet(), rough = sheet(); // the frame for the model: as filmed, and with light, fog and rain
small.imageSmoothingQuality = "high";

/** Send one frame to the model. The answer has four bytes for each pixel: how sure it is of each class. */
async function ask(frame, model) {
  const answer = await fetch(`/paint?model=${model}`, { method: "POST", body: frame });
  if (!answer.ok) throw new Error(await answer.text());
  return new Uint8Array(await answer.arrayBuffer());
}

/* ---------- First screen ---------- */

const night = { paint: null, pointer: [0.36, 0.5], aim: [0.36, 0.5], sweep: 0, wide: 1, drop: 0, dropping: false, steered: false, frame: 0 };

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
  const scale = Math.min(devicePixelRatio, 1.5), [w, h] = [Math.round(canvas.clientWidth * scale), Math.round(canvas.clientHeight * scale)];
  if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
  let moving = false;
  const ease = (from, to, speed) => { moving ||= Math.abs(to - from) > 0.002; return calm ? to : from + (to - from) * speed; };
  night.pointer = night.pointer.map((v, i) => ease(v, night.aim[i], 0.14));
  night.wide = ease(night.wide, night.steered && !night.dropping ? 0 : 1, 0.06);
  night.drop = ease(night.drop, night.dropping ? 1 : 0, 0.16);
  night.paint.draw({ size: [w, h], pointer: night.pointer, middle: [0.36, 0.4], sweep: night.sweep, wide: night.wide, drop: night.drop });
  if (moving) wakeNight();
}
const wakeNight = () => { if (night.paint) night.frame ||= requestAnimationFrame(drawNight); };

async function openNight() {
  const image = new Image();
  image.src = "hero.jpg";
  await Promise.all([image.decode(), document.fonts.load("800 400px Overpass")]);
  night.paint = painter($("road"), HERO, ["photo", "prob", "letters"]);
  night.paint.image("photo", image);
  night.paint.image("letters", letters());
  wakeNight();
  const own = sheet();
  own.imageSmoothingQuality = "high";
  own.drawImage(image, 0, 0, W, H);
  night.paint.image("prob", await ask(own.getImageData(0, 0, W, H).data, "exposure"));
  over(1600, (t) => { night.sweep = 1.12 * t; wakeNight(); });
  if (matchMedia("(hover: hover)").matches && !calm) setTimeout(() => { night.steered = true; wakeNight(); }, 3200);
}

/** Call `step` with 0 to 1 while the time passes. */
function over(ms, step) {
  const began = performance.now();
  const next = (now) => {
    const t = calm ? 1 : clamp((now - began) / ms, 0, 1);
    if (step(1 - (1 - t) ** 2) !== false && t < 1) requestAnimationFrame(next);
  };
  requestAnimationFrame(next);
}

/* ---------- The tool ---------- */

const EXAMPLES = [
  { file: "day", name: "Dry road by day", photos: 1326, road: 0.941, lane: 0.672, movable: 0.87 },
  { file: "rain", name: "Rain by day", photos: 86, road: 0.911, lane: 0.614, movable: 0.792 },
  { file: "night", name: "Dry road at night", photos: 407, road: 0.918, lane: 0.698, movable: 0.766 },
  { file: "night-rain", name: "Rain at night", photos: 45, road: 0.882, lane: 0.543, movable: 0.809 },
  { file: "tunnel", name: "Tunnel or underpass", photos: 32, road: 0.91, lane: 0.664, movable: 0.872 },
];

const full = document.createElement("canvas");
const video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, loop: true });
const blank = new Uint8Array(W * H * 4);
const AS_FILMED = { light: 0, fog: 0, rain: 0 };
const state = { source: null, shape: 4 / 3, air: { ...AS_FILMED }, mode: 0, versus: 0, split: 0.5, show: [1, 1, 1, 0], pointer: [0.5, 0.55],
  prob: blank, clean: null, horizon: 0.5, sweep: 1.1, name: "example", busy: false, again: false, load: 0, rate: 0, saving: false, doubt: [], unsure: 0 };
let stage, lab, scene;

const isVideo = () => state.source === video;
const running = () => isVideo() && !video.paused;
const changed = (air) => Boolean(air.light || air.fog || air.rain);
const weather = (air) => ({ ...air, time: isVideo() ? video.currentTime : 3, horizon: state.horizon, shape: state.shape });

function draw() {
  stage.draw({ ...weather(state.air), show: state.show, pointer: state.pointer, size: [full.width, full.height], split: state.split, mode: state.mode, sweep: state.sweep, versus: state.versus });
  scene.set({ show: state.show, horizon: state.horizon, shape: state.shape, light: state.air.light });
}

const say = (text) => { if ($("status").textContent !== text) $("status").textContent = text; };
const complain = (error) => say(error instanceof TypeError ? "The model does not answer. Close its black window, then open start_page again." : error.message);

/** The frame that the model gets, with the light, fog and rain that the page shows. */
function frameWith(air) {
  if (!changed(air)) return small.getImageData(0, 0, W, H).data;
  lab.draw(weather(air));
  rough.drawImage($("lab"), 0, 0);
  return rough.getImageData(0, 0, W, H).data;
}

/** Take the current frame, ask the model, and show the frame and its answer together. */
async function run(sweep = false) {
  if (!state.source) return;
  if (state.busy) { state.again = true; return; }
  state.busy = true;
  const load = state.load, began = performance.now();
  try {
    full.getContext("2d").drawImage(state.source, 0, 0, full.width, full.height);
    small.drawImage(full, 0, 0, W, H);
    if (changed(state.air)) lab.image("photo", small.canvas);
    const frame = frameWith(state.air), versus = state.versus;
    const [prob, other] = await Promise.all([ask(frame, "exposure"), versus ? ask(frame, "baseline") : null]);
    if (load === state.load) {
      state.prob = prob;
      // The fog needs the distance of each vehicle, so it uses the paint of the frame as filmed. A video uses its last frame.
      if (!state.clean || isVideo() || !changed(state.air)) {
        state.clean = prob;
        measureHorizon();
        for (const p of [stage, lab]) p.image("clean", prob);
      }
      stage.image("photo", full);
      stage.image("prob", prob);
      if (other) stage.image("other", other);
      measure(versus && other);
      const count = scene.update(full, prob, small.getImageData(0, 0, W, H).data, state.horizon, state.shape, running());
      $("found").textContent = count === 1 ? "1 vehicle" : `${count || "No"} vehicles`;
      const took = performance.now() - began;
      state.rate = state.rate ? state.rate * 0.9 + took * 0.1 : took;
      if (!state.saving) say(running() ? `${Math.round(1000 / state.rate)} frames painted each second` : `Painted in ${Math.round(took)} ms`);
      if (sweep && !calm) over(900, (t) => { if (load !== state.load) return false; state.sweep = 1.1 * t; draw(); });
      else { state.sweep = 1.1; draw(); }
    }
  } catch (error) {
    if (load === state.load) complain(error);
  }
  state.busy = false;
  if (state.again) { state.again = false; run(sweep && load !== state.load); }
}

function bestAt(p, i) {
  const rest = 255 - p[i] - p[i + 1] - p[i + 2] - p[i + 3];
  let best = 4, top = rest;
  for (let c = 0; c < 4; c++) if (p[i + c] >= top) { top = p[i + c]; best = c; }
  return [best, top / 255];
}

/** Count the painted area, and compare it with the first model when it is on the left side. */
function measure(other) {
  const count = [0, 0, 0, 0];
  let differ = 0;
  for (let i = 0; i < W * H * 4; i += 4) {
    const [best, top] = bestAt(state.prob, i);
    if (best < 3) count[best]++;
    if (top < 0.8) count[3]++;
    if (other && Math.min(best, 3) !== Math.min(bestAt(other, i)[0], 3)) differ++;
  }
  state.unsure = count[3] / (W * H);
  $("classes").querySelectorAll("output").forEach((o, c) => { o.textContent = `${((count[c] / (W * H)) * 100).toFixed(1)}%`; });
  $("versus").textContent = other ? `The two models disagree on ${((differ / (W * H)) * 100).toFixed(1)}% of this frame.` : "The first model never practised with sudden light changes.";
}

/** The horizon is the highest row with some road in it. */
function measureHorizon() {
  let first = H / 2 + 5;
  for (let y = H - 1; y >= 0; y--) {
    let road = 0;
    for (let x = 0; x < W; x++) road += bestAt(state.clean, (y * W + x) * 4)[0] < 2;
    if (road > 6) first = y;
  }
  const horizon = clamp((first - 5) / H, 0.2, 0.75);
  state.horizon = running() ? state.horizon * 0.9 + horizon * 0.1 : horizon;
}

function show(source, width, height, name, title) {
  const scale = Math.min(1, 1600 / Math.max(width, height));
  full.width = $("view").width = Math.round(width * scale);
  full.height = $("view").height = Math.round(height * scale);
  Object.assign(state, { source, shape: width / height, name, sweep: 0, rate: 0, prob: blank, clean: null, doubt: [] });
  setAir(AS_FILMED);
  $("stage").style.setProperty("--shape", state.shape);
  $("title").textContent = title;
  $("player").hidden = !isVideo();
  $("save").textContent = isVideo() ? "Save painted video" : "Save picture";
  $("tag").hidden = true;
  $("limits").textContent = "";
  full.getContext("2d").drawImage(source, 0, 0, full.width, full.height);
  stage.image("photo", full);
  for (const name of ["prob", "other", "clean"]) stage.image(name, blank);
  drawDoubt();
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
  $("tool").scrollIntoView();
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
  while (running()) {
    await Promise.all([run(), new Promise(requestAnimationFrame)]);
    if (isVideo()) clock();
  }
  ticking = false;
}
const minutes = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function clock() {
  const at = video.currentTime / (video.duration || 1);
  $("time").textContent = `${minutes(video.currentTime)} of ${minutes(video.duration || 0)}`;
  $("seek").value = at * 1000;
  if (state.sweep) state.doubt[Math.min(BARS - 1, Math.floor(at * BARS))] = { unsure: state.unsure, time: video.currentTime };
  drawDoubt();
}
const BARS = 120;
/** One bar for each part of the video: the taller the bar, the less sure the model was. */
function drawDoubt() {
  const most = Math.max(0.01, ...state.doubt.filter(Boolean).map((d) => d.unsure));
  $("doubtBars").innerHTML = state.doubt.map((d, i) => d ? `<path d="M${i + 0.12} 32v${-30 * d.unsure / most}h.76V32z" fill="${d.unsure === most ? "#f2f1ee" : "#8a8884"}"/>` : "").join("");
  $("worst").disabled = state.doubt.filter(Boolean).length < 2;
}
function pause() { video.pause(); $("play").textContent = "Play"; }
$("play").onclick = () => (video.paused ? play() : pause());
$("seek").oninput = (e) => { video.currentTime = (e.target.value / 1000) * video.duration; };
video.onseeked = async () => { if (video.paused && isVideo()) { await run(); clock(); } };
$("worst").onclick = () => {
  const least = state.doubt.filter(Boolean).reduce((a, b) => (b.unsure > a.unsure ? b : a));
  pause();
  video.currentTime = least.time;
  if (!state.show[3]) $("classes").querySelector("[value='3']").click();
};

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

/* What breaks it: each test makes one thing worse in steps, and counts the paint that stays. */
const TESTS = [
  { name: "Darker", key: "light", worst: -4, says: "Darkness" },
  { name: "Brighter", key: "light", worst: 3, says: "Bright light" },
  { name: "Fog", key: "fog", worst: 1, says: "Fog" },
  { name: "Rain", key: "rain", worst: 1, says: "Rain on the glass" },
];
$("test").onclick = async () => {
  if (state.busy || !state.source) return;
  if (isVideo()) pause();
  state.busy = true;
  $("test").disabled = true;
  const load = state.load, steps = 6, results = [];
  try {
    lab.image("photo", small.canvas);
    const filmed = await ask(frameWith(AS_FILMED), "exposure"), before = [];
    for (let i = 0; i < W * H * 4; i += 4) before.push(bestAt(filmed, i)[0]);
    const painted = before.filter((k) => k < 3).length;
    for (const test of TESTS) {
      const stays = [1];
      for (let s = 1; s <= steps && load === state.load; s++) {
        $("limitsText").textContent = `${test.says}: step ${s} of ${steps}`;
        const now = await ask(frameWith({ ...AS_FILMED, [test.key]: (test.worst * s) / steps }), "exposure");
        let same = 0;
        for (let i = 0; i < before.length; i++) if (before[i] < 3 && bestAt(now, i * 4)[0] === before[i]) same++;
        stays.push(same / (painted || 1));
      }
      results.push({ ...test, stays });
    }
    if (load === state.load) showLimits(results, painted);
  } catch (error) { complain(error); }
  state.busy = false;
  $("test").disabled = false;
  if (load !== state.load) $("limitsText").textContent = "The picture changed during the test. Test it again.";
  if (state.again || load !== state.load) { state.again = false; run(load !== state.load); }
};
function showLimits(results, painted) {
  if (!painted) { $("limitsText").textContent = "The model painted nothing in this frame, so there is nothing to test."; return; }
  const last = (r) => r.stays.at(-1), worst = results.reduce((a, b) => (last(b) < last(a) ? b : a));
  $("limitsText").textContent = last(worst) > 0.9 ? "Nothing here breaks it. More than 90% of the paint stays in each test."
    : `${worst.says} does the most damage: ${Math.round(last(worst) * 100)}% of the paint stays at full strength. Select a test to see it.`;
  $("limits").replaceChildren(...results.map((r) => {
    const b = document.createElement("button");
    const line = r.stays.map((v, i) => `${i ? "L" : "M"}${(i / (r.stays.length - 1)) * 100} ${22 - v * 20}`).join("");
    b.innerHTML = `<span>${r.name}</span><svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"><path d="M0 22H100" stroke="#ffffff33" vector-effect="non-scaling-stroke"/><path d="${line}" fill="none" stroke="#f2f1ee" stroke-width="2" vector-effect="non-scaling-stroke"/></svg><output>${Math.round(last(r) * 100)}%</output>`;
    b.onclick = () => { setAir({ ...AS_FILMED, [r.key]: r.worst }); draw(); run(); };
    return b;
  }));
}

/* Controls */
$("split").oninput = (e) => { state.split = e.target.value / 100; $("handle").style.left = `${e.target.value}%`; draw(); };
$("mode").onchange = (e) => { state.mode = +e.target.value; $("stage").dataset.mode = state.mode; draw(); };
$("left").onchange = (e) => {
  state.versus = +e.target.value;
  $("leftName").textContent = state.versus ? "First model" : "Not painted";
  $("rightName").textContent = state.versus ? "Final model" : "Painted";
  if (state.versus && state.mode) $("mode").querySelector("[value='0']").click();
  run();
};
$("classes").onchange = (e) => { state.show[e.target.value] = +e.target.checked; draw(); };
$("views").onclick = (e) => { const name = e.target.dataset.view; if (name) { scene.view(name); markView(name); } };
const markView = (name) => $("views").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === name));
$("full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : $("screen").requestFullscreen());

const TEXT = {
  light(v) { const times = 2 ** Math.abs(v); return v ? `${times.toFixed(times < 10 && times % 1 ? 1 : 0)}x ${v < 0 ? "darker" : "brighter"}` : "As filmed"; },
  fog: (v) => (v ? `You see ${Math.round((500 * 0.04 ** v) / 5) * 5} m` : "None"),
  rain: (v) => (v ? (v < 0.35 ? "Light" : v < 0.7 ? "Medium" : "Heavy") : "None"),
};
function setAir(air) {
  state.air = { ...air };
  for (const [key, v] of Object.entries(air)) {
    $(key).value = v;
    $(`${key}Text`).textContent = TEXT[key](v);
    $(key).setAttribute("aria-valuetext", TEXT[key](v));
  }
  drawChart();
}
$("weather").oninput = (e) => { setAir({ ...state.air, [e.target.id]: +e.target.value }); draw(); run(); };

addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || scrollY < innerHeight / 2) return;
  if ("123".includes(e.key)) $("mode").querySelector(`[value='${e.key - 1}']`).click();
  else if (e.key === "f" || e.key === "F") $("full").click();
  else if (e.key === " " && isVideo() && !e.target.closest("button, a, [type=checkbox], [type=radio]")) { e.preventDefault(); $("play").click(); }
});

$("stage").onpointermove = (e) => {
  const box = $("stage").getBoundingClientRect();
  const x = clamp((e.clientX - box.left) / box.width, 0, 0.9999), y = clamp((e.clientY - box.top) / box.height, 0, 0.9999);
  state.pointer = [x, y];
  if (state.mode === 1) draw();
  const [best, sure] = bestAt(state.prob, (Math.floor(y * H) * W + Math.floor(x * W)) * 4), tag = $("tag");
  tag.hidden = e.pointerType === "touch" || e.buttons > 0 || !state.sweep;
  tag.textContent = `${["Road", "Lane line", "Vehicle or person", "Your own car", "Not road"][best]}, ${Math.round(sure * 100)}% sure`;
  if (tag.hidden) return;
  const left = x * box.width + 16, top = y * box.height + 16;
  tag.style.translate = `${left + tag.offsetWidth > box.width ? left - tag.offsetWidth - 32 : left}px ${top + tag.offsetHeight > box.height ? top - tag.offsetHeight - 32 : top}px`;
};
$("stage").onpointerleave = () => { $("tag").hidden = true; };

/* Files: drop anywhere, choose, or paste */
let depth = 0;
const dragging = (on) => { $("drop").hidden = !on; night.dropping = on; document.body.classList.toggle("dropping", on); wakeNight(); };
const hasFile = (e) => e.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (e) => { if (hasFile(e)) { depth++; dragging(true); } });
addEventListener("dragleave", (e) => { if (hasFile(e) && --depth <= 0) { depth = 0; dragging(false); } });
addEventListener("dragover", (e) => { if (hasFile(e)) { e.preventDefault(); steer(e); } });
addEventListener("drop", (e) => { if (hasFile(e)) { e.preventDefault(); depth = 0; dragging(false); openFile(e.dataTransfer.files[0]); } });
addEventListener("paste", (e) => openFile(e.clipboardData.files[0]));
document.querySelectorAll(".pick").forEach((b) => { b.onclick = () => $("file").click(); });
$("file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };

function steer(e) {
  if (e.pointerType === "touch") return;
  night.aim = [e.clientX / innerWidth, (e.clientY + scrollY) / $("road").clientHeight];
  wakeNight();
}
document.querySelector(".hero").addEventListener("pointermove", steer);
addEventListener("scroll", wakeNight, { passive: true });
addEventListener("resize", () => { wakeNight(); if (state.source) draw(); drawChart(); });

/* ---------- Scores ---------- */

$("examples").append(...EXAMPLES.map((example) => {
  const b = document.createElement("button");
  b.dataset.file = example.file;
  b.title = example.name;
  b.innerHTML = `<img src="samples/${example.file}.jpg" alt="${example.name}">`;
  b.onclick = () => openExample(example);
  return b;
}));

$("table").innerHTML = `<div class="row"><span></span><span>Road</span><span>Lane lines</span><span>Vehicles, people</span></div>`;
$("table").append(...EXAMPLES.map((example) => {
  const b = document.createElement("button");
  b.className = "row";
  const bar = (key, c) => `<span class="bar ${c} ${example.file === "night-rain" && key === "lane" ? "worst" : ""}"><b style="--v:${example[key] * 100}%"></b><em>${example[key].toFixed(2)}</em></span>`;
  b.innerHTML = `<span><img src="samples/${example.file}.jpg" alt=""><strong>${example.name}</strong><small>${example.photos.toLocaleString("en")} photos</small></span>${bar("road", "road")}${bar("lane", "lane")}${bar("movable", "car")}`;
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
  const s = state.air.light;
  let out = "";
  for (let v = low; v < high + 0.01; v += (high - low) > 0.25 ? 0.1 : 0.05) out += `<path d="M44 ${y(v)}H${w - 12}" stroke="#ffffff1c"/><text x="0" y="${y(v) + 5}">${v.toFixed(2)}</text>`;
  for (const [t, name, anchor] of [[-4, "16x darker", "start"], [0, "As filmed", "middle"], [3, "8x brighter", "end"]]) out += `<text x="${x(t)}" y="${h - 8}" text-anchor="${anchor}">${name}</text>`;
  out += `<path d="M${x(s)} 24V${h - 40}" stroke="#ffffff66"/>`;
  out += `<path d="${line(first)}" fill="none" stroke="#a8a6a2" stroke-width="2" stroke-dasharray="6 5"/><path d="${line(final)}" fill="none" stroke="${colour}" stroke-width="3" stroke-linejoin="round"/>`;
  out += `<circle cx="${x(s)}" cy="${y(at(first, s))}" r="6" fill="#a8a6a2" stroke="#343434" stroke-width="2"/><circle cx="${x(s)}" cy="${y(at(final, s))}" r="7" fill="${colour}" stroke="#343434" stroke-width="2"/>`;
  out += `<text class="end" x="${x(-3.9)}" y="${y(at(final, -3.4)) - 16}">Final</text><text x="${x(-3.55)}" y="${y(at(first, -3.6)) + 26}">First model</text>`;
  svg.innerHTML = out;
  $("shockText").textContent = `${$("lightText").textContent}: the final model scores ${at(final, s).toFixed(2)}, and the first model scores ${at(first, s).toFixed(2)}.`;
}
$("shockClass").onchange = (e) => { shock = e.target.value; drawChart(); };
$("chart").onpointermove = (e) => {
  const box = $("chart").getBoundingClientRect();
  $("light").value = ((e.clientX - box.left - 44) / (box.width - 56)) * 7 - 4;
  if (+$("light").value !== state.air.light) $("light").dispatchEvent(new Event("input"));
};

/* ---------- Start ---------- */

drawChart();
try {
  stage = painter($("view"), STAGE, ["photo", "clean", "prob", "other"]);
  lab = painter($("lab"), LAB, ["photo", "clean"]);
  scene = roadScene($("scene"), calm, markView);
  openNight().catch(() => {}); // the photo stays as the background
  openExample(EXAMPLES[0]);
  fetch("/models").then((r) => r.json()).then((names) => { $("left").hidden = names.length < 2; });
} catch (error) {
  console.error(error);
  say("This browser cannot draw the page. Open it in a current version of Chrome, Edge or Firefox.");
}
