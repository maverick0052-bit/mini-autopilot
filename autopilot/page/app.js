import { painter, HERO, LAB, STAGE, W, H, COLOURS } from "./gl.js";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const sheet = () => Object.assign(document.createElement("canvas"), { width: W, height: H }).getContext("2d", { willReadFrequently: true });
const small = sheet(), rough = sheet(); // the frame for the model: as filmed, and with light, fog and rain
small.imageSmoothingQuality = "high";

let model; // the best model that the server has
/** Send one frame to the model. The answer has four bytes for each pixel: how sure it is of each class. */
async function ask(frame) {
  model ??= (await (await fetch("/models")).json())[0];
  const answer = await fetch(`/paint?model=${model}`, { method: "POST", body: frame });
  if (!answer.ok) throw new Error(await answer.text());
  return new Uint8Array(await answer.arrayBuffer());
}

/* ---------- Names on the picture ---------- */

const NAMES = ["Road", "Lane line", "Vehicle"];
const CELL = 4, [GW, GH] = [W / CELL, H / CELL];

/** For each class: how deep each cell is inside the painted area. A name goes where the area is deepest. */
function depths(prob) {
  return NAMES.map((_, k) => {
    const d = new Uint8Array(GW * GH);
    for (let y = 1; y < GH - 1; y++) for (let x = 1; x < GW - 1; x++) {
      const i = y * GW + x;
      if (prob[(y * W + x) * CELL * 4 + k] > 127) d[i] = Math.min(d[i - 1], d[i - GW], d[i - GW - 1], d[i - GW + 1]) + 1;
    }
    for (let i = GW * (GH - 1) - 2; i > GW; i--) d[i] = Math.min(d[i], Math.min(d[i + 1], d[i + GW], d[i + GW - 1], d[i + GW + 1]) + 1);
    return d;
  });
}

/** Write one name on each painted class. `toScreen` turns a place in the frame into a place in the box, both 0 to 1. `free` says if a name can be there. */
function pin(box, deep, toScreen, free) {
  if (!box.childElementCount) box.append(...NAMES.map((name) => Object.assign(document.createElement("span"), { textContent: name })));
  const [bw, bh] = [box.clientWidth, box.clientHeight], taken = [];
  for (const k of [2, 1, 0]) { // the road has the most room, so it goes last
    const chip = box.children[k];
    let best = null, most = k === 1 ? 1 : 3;
    for (let i = 0; i < GW * GH; i++) {
      if (deep[k][i] < most || !deep[k][i]) continue; // of two equal places, take the nearer one
      const [x, y] = toScreen((i % GW + 0.5) / GW, (Math.floor(i / GW) + 0.5) / GH);
      if (!free(k, x, y) || x * bw < 60 || x * bw > bw - 60 || y * bh < 48) continue;
      if (taken.some((t) => Math.abs(t[0] - x) * bw < 116 && Math.abs(t[1] - y) * bh < 48)) continue;
      most = deep[k][i];
      best = [x, y];
    }
    chip.hidden = !best;
    if (!best) continue;
    taken.push(best);
    chip.style.transform = `translate(${best[0] * bw}px, ${best[1] * bh}px) translate(-50%, calc(-100% - 8px))`;
  }
}

/* ---------- First screen ---------- */

const MIDDLE = [0.36, 0.4], SHAPE = 2560 / 1704; // the part of the photo that stays in view on each screen
const night = { paint: null, deep: null, split: 1, aim: 1, drop: 0, dropping: false, frame: 0 };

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
  const ease = (from, to, speed) => { const go = Math.abs(to - from) > 0.001; moving ||= go; return calm || !go ? to : from + (to - from) * speed; };
  night.split = ease(night.split, night.dropping ? 0 : night.aim, 0.12);
  night.drop = ease(night.drop, night.dropping ? 1 : 0, 0.16);
  night.paint.draw({ size: [w, h], middle: MIDDLE, split: night.split, drop: night.drop });
  if (night.deep) {
    const a = w / h, part = [Math.min(a / SHAPE, 1), Math.min(SHAPE / a, 1)], from = part.map((p, i) => clamp(MIDDLE[i] - p * MIDDLE[i], 0, 1 - p));
    const low = document.querySelector(".intro").offsetTop / canvas.clientHeight;
    pin($("nightPins"), night.deep, (u, v) => [(u - from[0]) / part[0], (v - from[1]) / part[1]], (k, x, y) => x > night.split + 0.02 && y < low);
  }
  if (moving) wakeNight();
}
const wakeNight = () => { if (night.paint) night.frame ||= requestAnimationFrame(drawNight); };

async function openNight() {
  const image = new Image();
  image.src = "hero.jpg";
  await Promise.all([image.decode(), document.fonts.load("800 400px Overpass")]);
  night.paint = painter($("road"), HERO, ["photo", "prob", "letters"]);
  night.paint.image("photo", image);
  night.paint.image("letters", letters(), true);
  wakeNight();
  const own = sheet();
  own.imageSmoothingQuality = "high";
  own.drawImage(image, 0, 0, W, H);
  const prob = await ask(own.getImageData(0, 0, W, H).data);
  night.paint.image("prob", prob);
  night.deep = depths(prob);
  night.aim = innerWidth < innerHeight ? 0 : 0.4;
  wakeNight();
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
const state = { source: null, shape: 4 / 3, air: "none", amount: 0.8, split: 0.4, show: [1, 1, 1, 0], prob: blank, clean: null, deep: null, horizon: 0.5,
  name: "example", busy: false, again: false, load: 0, rate: 0, saving: false, doubt: [], unsure: 0 };
let stage, lab;

const isVideo = () => state.source === video;
const running = () => isVideo() && !video.paused;
const weather = () => ({ light: state.air === "dark" ? -5 * state.amount : 0, fog: state.air === "fog" ? state.amount : 0, rain: state.air === "rain" ? state.amount : 0,
  time: isVideo() ? video.currentTime : 3, horizon: state.horizon, shape: state.shape });

function draw() { stage.draw({ ...weather(), show: state.show, size: [full.width, full.height], split: state.split }); }
function drawPins() { if (state.deep) pin($("pins"), state.deep, (u, v) => [u, v], (k, x, y) => state.show[k] && (x - state.split) * $("pins").clientWidth > 72 && y < 0.88); }

let held = 0; // a message stays for 5 seconds before the next painted frame can replace it
const write = (text) => { if ($("status").textContent !== text) $("status").textContent = text; };
const say = (text) => { held = performance.now() + 5000; write(text); };
const complain = (error) => say(error instanceof TypeError ? "The program does not answer. Close its black window, then open start_page again." : error.message);

/** Take the current frame, ask the model, and show the frame and its answer together. */
async function run(first = false) {
  if (!state.source) return;
  if (state.busy) { state.again = true; return; }
  state.busy = true;
  const load = state.load, began = performance.now(), time = video.currentTime;
  try {
    const bad = state.air !== "none";
    full.getContext("2d").drawImage(state.source, 0, 0, full.width, full.height);
    small.drawImage(state.source, 0, 0, W, H);
    // The fog needs the distance of each vehicle, so it uses the paint of the frame as filmed. A video uses its last frame.
    if (bad) {
      lab.image("photo", small.canvas, true);
      lab.draw(weather());
      rough.drawImage($("lab"), 0, 0);
    }
    const prob = await ask((bad ? rough : small).getImageData(0, 0, W, H).data);
    if (load === state.load) {
      state.prob = prob;
      state.deep = depths(prob);
      if (!bad || isVideo()) {
        state.clean = prob;
        measureHorizon();
        for (const p of [stage, lab]) p.image("clean", prob);
      }
      stage.image("photo", full, bad);
      stage.image("prob", prob);
      measure(bad);
      if (isVideo()) state.doubt[Math.min(BARS - 1, Math.floor((time / (video.duration || 1)) * BARS))] = { unsure: state.unsure, time };
      const took = performance.now() - began;
      state.rate = state.rate ? state.rate * 0.9 + took * 0.1 : took;
      if (!state.saving && performance.now() > held) write(running() ? `${Math.round(1000 / state.rate)} pictures painted each second` : "Drag the line across the picture");
      if (first && !calm) wipe(); else { draw(); drawPins(); }
      if (!running()) drawPanes();
    }
  } catch (error) {
    if (load === state.load) complain(error);
  }
  state.busy = false;
  if (state.again) { state.again = false; run(first && load !== state.load); }
}

/** A new picture starts as the camera saw it. Then the line moves back and shows the paint. */
function wipe() {
  const began = performance.now(), load = state.load;
  const step = (now) => {
    if (load !== state.load) return;
    const t = clamp((now - began) / 1100, 0, 1);
    setSplit(1 - 0.6 * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function setSplit(at) {
  state.split = at;
  $("split").value = at * 100;
  $("handle").style.left = `${at * 100}%`;
  draw();
  drawPins();
}

function bestAt(p, i) {
  const rest = 255 - p[i] - p[i + 1] - p[i + 2] - p[i + 3];
  let best = 4, top = rest;
  for (let c = 0; c < 4; c++) if (p[i + c] >= top) { top = p[i + c]; best = c; }
  return [best, top / 255];
}

/** Say how sure the model is, and how much of its paint stays in bad weather. */
function measure(bad) {
  let unsure = 0, before = 0, stays = 0;
  const all = (W * H) / 4;
  for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) { // each fourth point is enough
    const i = (y * W + x) * 4, [best, top] = bestAt(state.prob, i);
    if (top < 0.8) unsure++;
    if (bad && !isVideo()) { const was = bestAt(state.clean, i)[0]; if (was < 3) { before++; stays += was === best; } }
  }
  state.unsure = unsure / all;
  $("kept").hidden = !before;
  if (!bad) $("verdict").textContent = `Add bad weather to this ${isVideo() ? "video" : "picture"}. The computer then has to find everything again.`;
  else if (isVideo()) $("verdict").textContent = "The computer now has to find everything in the bad weather.";
  else if (!before) $("verdict").textContent = "It found nothing in this picture, so there is nothing to lose.";
  else {
    const kept = Math.round((stays / before) * 100);
    $("kept").firstChild.style.transform = `scaleX(${kept / 100})`;
    $("verdict").textContent = `It still finds ${kept}% of what it found before. ${kept > 90 ? "This does not trouble it." : kept > 75 ? "It starts to miss things." : "It fails in large parts of the picture."}`;
  }
}

/** The horizon is the highest row with some road in it. */
function measureHorizon() {
  let first = H / 2 + 5;
  for (let y = H - 1; y >= 0; y--) {
    let road = 0;
    for (let x = 0; x < W; x += 2) road += bestAt(state.clean, (y * W + x) * 4)[0] < 2;
    if (road > 3) first = y;
  }
  const horizon = clamp((first - 5) / H, 0.2, 0.75);
  state.horizon = running() ? state.horizon * 0.9 + horizon * 0.1 : horizon;
}

/** The camera picture, and one pane for each class. The rest of the picture stays faintly visible. */
function drawPanes() {
  const panes = $("panes").querySelectorAll("canvas"), photo = small.getImageData(0, 0, W, H).data;
  const parts = NAMES.map(() => new ImageData(W, H)), tints = COLOURS.map((c) => [1, 3, 5].map((at) => parseInt(c.slice(at, at + 2), 16)));
  for (let i = 0; i < photo.length; i += 4) {
    const best = bestAt(state.clean, i)[0], grey = photo[i] * 0.3 + photo[i + 1] * 0.6 + photo[i + 2] * 0.1;
    parts.forEach(({ data }, k) => {
      for (let c = 0; c < 3; c++) data[i + c] = best === k ? tints[k][c] * (0.75 + grey / 500) : 24 + grey * 0.16;
      data[i + 3] = 255;
    });
  }
  panes[0].getContext("2d").drawImage(small.canvas, 0, 0);
  parts.forEach((part, k) => panes[k + 1].getContext("2d").putImageData(part, 0, 0));
}

function show(source, width, height, name, title) {
  const scale = Math.min(1, 1280 / Math.max(width, height));
  full.width = $("view").width = Math.round(width * scale);
  full.height = $("view").height = Math.round(height * scale);
  Object.assign(state, { source, shape: width / height, name, rate: 0, prob: blank, clean: blank, deep: null, doubt: [], air: "none" });
  $("weather").querySelector("[value=none]").checked = true;
  $("much").hidden = true;
  $("stage").style.setProperty("--shape", state.shape);
  $("title").textContent = title;
  $("player").hidden = !isVideo();
  $("save").textContent = isVideo() ? "Save video" : "Save picture";
  $("pins").replaceChildren();
  full.getContext("2d").drawImage(source, 0, 0, full.width, full.height);
  stage.image("photo", full);
  for (const part of ["prob", "clean"]) stage.image(part, blank);
  drawDoubt();
  draw();
  run(true);
}

function begin() {
  if (recorder) recorder.stop();
  held = 0;
  state.saving = false;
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
/** The browser leaves the length out of a WebM file. Without it, players cannot show the length, so add it to the Info part. */
async function withLength(blob, ms) {
  const b = new Uint8Array(await blob.slice(0, 1024).arrayBuffer());
  const at = b.findIndex((_, i) => b[i] === 0x15 && b[i + 1] === 0x49 && b[i + 2] === 0xa9 && b[i + 3] === 0x66) + 4;
  if (at < 4) return blob;
  const bytes = Math.clz32(b[at]) - 23; // the size field gives its own length in its first bits
  let size = b[at] & (0xff >> bytes);
  for (let i = 1; i < bytes; i++) size = size * 256 + b[at + i];
  const add = new DataView(new ArrayBuffer(19));
  add.setUint32(0, 0x01000000);
  add.setUint32(4, size + 11);
  add.setUint16(8, 0x4489);
  add.setUint8(10, 0x88);
  add.setFloat64(11, ms);
  return new Blob([blob.slice(0, at), add, blob.slice(at + bytes)], { type: blob.type });
}
$("save").onclick = async () => {
  if (!isVideo()) { draw(); return $("view").toBlob((blob) => download(blob, `${state.name}_painted.png`)); }
  if (recorder) return recorder.stop();
  if (state.saving) return;
  const parts = [], name = state.name, load = state.load, finish = () => recorder?.stop();
  let began;
  state.saving = true;
  say("Saving. Keep this tab open until the video ends.");
  // Paint the first frame before the recording starts.
  video.pause();
  if (video.currentTime) await new Promise((ready) => { video.addEventListener("seeked", ready, { once: true }); video.currentTime = 0; setTimeout(ready, 3000); });
  while (state.busy || state.again) await new Promise(requestAnimationFrame);
  if (load === state.load) await run();
  if (load !== state.load) return;
  recorder = new MediaRecorder($("view").captureStream(30), { videoBitsPerSecond: 12e6 });
  recorder.ondataavailable = (e) => parts.push(e.data);
  recorder.onstart = () => { began = performance.now(); };
  recorder.onstop = async () => {
    const ms = performance.now() - began, type = recorder.mimeType, blob = new Blob(parts, { type }), webm = !type.includes("mp4");
    recorder = null;
    state.saving = false;
    video.loop = true;
    video.removeEventListener("ended", finish);
    $("save").textContent = isVideo() ? "Save video" : "Save picture";
    $("play").textContent = video.paused ? "Play" : "Pause";
    download(webm ? await withLength(blob, ms) : blob, `${name}_painted.${webm ? "webm" : "mp4"}`);
    say("Saved in your Downloads folder");
  };
  video.loop = false;
  video.addEventListener("ended", finish);
  recorder.start(1000);
  $("save").textContent = "Stop and save";
  play();
};

/* Controls */
$("split").oninput = (e) => setSplit(e.target.value / 100);
$("classes").onchange = (e) => { state.show[e.target.value] = +e.target.checked; draw(); drawPins(); };
$("weather").oninput = (e) => {
  if (e.target.id === "amount") state.amount = +e.target.value;
  else state.air = e.target.value;
  $("much").hidden = state.air === "none";
  run();
};
$("full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : $("screen").requestFullscreen());
new ResizeObserver(drawPins).observe($("stage"));
new IntersectionObserver(([e], me) => { if (e.isIntersecting) { $("panes").classList.remove("stacked"); me.disconnect(); } }, { threshold: 0.35 }).observe($("panes"));
if (!calm) $("panes").classList.add("stacked");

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
  if (e.pointerType === "touch" || !night.deep) return;
  night.aim = clamp(e.clientX / innerWidth, 0, 1);
  wakeNight();
}
document.querySelector(".hero").addEventListener("pointermove", steer);
addEventListener("scroll", wakeNight, { passive: true });
addEventListener("resize", wakeNight);

/* ---------- Scores ---------- */

$("examples").append(...EXAMPLES.map((example) => {
  const b = document.createElement("button");
  b.dataset.file = example.file;
  b.innerHTML = `<img src="samples/${example.file}.jpg" alt="">${example.name}`;
  b.onclick = () => openExample(example);
  return b;
}));

$("table").innerHTML = `<div class="row"><span></span><span>Road</span><span>Lane lines</span><span>Vehicles and people</span></div>`;
$("table").append(...EXAMPLES.map((example) => {
  const b = document.createElement("button");
  b.className = "row";
  const bar = (key, c) => `<span class="bar ${c} ${example.file === "night-rain" && key === "lane" ? "worst" : ""}"><b style="--v:${example[key] * 100}%"></b><em>${Math.round(example[key] * 100)}%</em></span>`;
  b.innerHTML = `<span><img src="samples/${example.file}.jpg" alt=""><strong>${example.name}</strong><small>Checked on ${example.photos.toLocaleString("en")} photos</small></span>${bar("road", "road")}${bar("lane", "lane")}${bar("movable", "car")}`;
  b.onclick = () => { openExample(example); $("tool").scrollIntoView(); };
  return b;
}));

/* ---------- Start ---------- */

try {
  stage = painter($("view"), STAGE, ["photo", "clean", "prob"]);
  lab = painter($("lab"), LAB, ["photo", "clean"]);
  openNight().catch(() => {}); // the photo stays as the background
  openExample(EXAMPLES[0]);
} catch (error) {
  console.error(error);
  say("This browser cannot draw the page. Open it in a current version of Chrome, Edge or Firefox.");
}
