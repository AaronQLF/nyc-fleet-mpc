const byId = id => document.getElementById(id);
const zones = [
  { x: 215, y: 240, id: 161, name: "Midtown Center" },
  { x: 445, y: 252, id: 162, name: "Midtown East" },
  { x: 219, y: 96, id: 163, name: "Midtown North" },
  { x: 462, y: 66, id: 237, name: "Upper East Side South" },
];
const stepMs = 2000;
const startMinutes = Number(REPLAY.start.slice(11, 13)) * 60 + Number(REPLAY.start.slice(14));
let position = 0;
let lastTime = null;
let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let frames;
let displayedStep = -1;

function svg(tag, attrs, parent) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  parent.append(el);
  return el;
}

// Use one directed arc per zone pair. A loop is a trip within one zone.
const arcs = zones.flatMap((a, i) => zones.map((b, j) => {
  const dx = b.x - a.x, dy = b.y - a.y;
  const curve = i === j
    ? `C ${a.x - 68} ${a.y + 14}, ${a.x - 43} ${a.y - 65}, ${a.x} ${a.y}`
    : `Q ${(a.x + b.x) / 2 - dy * .12} ${(a.y + b.y) / 2 + dx * .12}, ${b.x} ${b.y}`;
  const path = svg("path", { d: `M ${a.x} ${a.y} ${curve}`, class: "link" }, byId("links"));
  return { path, length: path.getTotalLength() };
}));

const counters = zones.map(zone => {
  const group = svg("g", { transform: `translate(${zone.x} ${zone.y})` }, byId("stations"));
  svg("circle", { r: 15, class: "station-ring" }, group);
  const count = svg("text", { y: 6, class: "idle-count" }, group);
  svg("text", { x: -12, y: 37, class: "zone-name" }, group).textContent = zone.name;
  svg("text", { x: -12, y: 54, class: "zone-id" }, group).textContent = `TLC ${zone.id}`;
  return count;
});

function scenario() {
  const name = byId("policy").value;
  const reactive = name === "Myopic Greedy (H=1)" || name === "ED Heuristic Rule";
  const horizon = byId("horizon");
  if (reactive && !horizon.disabled) {
    horizon.dataset.previous = horizon.value;
    horizon.value = "1";
  } else if (!reactive && horizon.disabled) {
    horizon.value = horizon.dataset.previous;
  }
  horizon.disabled = reactive;
  byId("policy-note").textContent = policyGuide[name][1];
  const key = ["fleet", "demand", "horizon"].map(id => byId(id).value).join("-");
  const totals = { requests: 0, served: 0, expired: 0, emptyCount: 0 };
  let moving = [];
  frames = REPLAY.runs[name][key].map((frame, step) => {
    moving = moving.filter(trip => trip.end > step);
    for (const kind of ["service", "empty"]) {
      frame[kind].forEach((count, od) => {
        for (let i = 0; i < count; i++) {
          moving.push({ od, kind, start: step, end: step + REPLAY.duration[od], rank: i, count });
        }
      });
    }
    for (const metric of ["requests", "served", "expired"]) totals[metric] += frame[metric];
    totals.emptyCount += frame.empty.reduce((sum, n) => sum + n, 0);
    return { idle: frame.idle, moving: [...moving], totals: { ...totals } };
  });
  byId("timeline").max = frames.length - 1;
  displayedStep = -1;
  render();
}

function render() {
  const step = Math.min(Math.floor(position), frames.length - 1);
  const frame = frames[step];
  const layer = byId("traffic");
  if (step !== displayedStep) {
    displayedStep = step;
    layer.replaceChildren();
    frame.moving.forEach(({ kind }) => {
      const empty = kind === "empty";
      svg("circle", { r: empty ? 4.8 : 4, fill: empty ? "#19343a" : "#ffca4a",
        stroke: empty ? "#88dcfa" : "#473b22", "stroke-width": empty ? 2.2 : 1 }, layer);
    });
    frame.idle.forEach((value, i) => { counters[i].textContent = value; });
    for (const [id, value] of Object.entries(frame.totals)) byId(id).textContent = value;
    byId("timeline").value = step;
    const minutes = startMinutes + step * 5;
    const clock = [Math.floor(minutes / 60), minutes % 60].map(n => String(n).padStart(2, "0")).join(":");
    byId("clock").value = clock;
    byId("timeline").setAttribute("aria-valuetext", clock);
  }
  frame.moving.forEach((trip, i) => {
    const arc = arcs[trip.od];
    const progress = (position - trip.start) / (trip.end - trip.start);
    // Fan simultaneous departures out along their shared route between stations.
    const offset = (trip.rank - (trip.count - 1) / 2) * 8 * Math.sin(progress * Math.PI);
    const distance = Math.min(arc.length, Math.max(0, progress * arc.length + offset));
    const point = arc.path.getPointAtLength(distance);
    layer.children[i].setAttribute("cx", point.x);
    layer.children[i].setAttribute("cy", point.y);
  });
  byId("play").textContent = playing ? "Pause" : position >= frames.length ? "Replay" : "Play";
}

let animationId;
function schedule(now) {
  // A single cancellable loop handles fast changes to playback and seeking.
  if (playing && lastTime !== null) {
    position = Math.min(frames.length, position + (now - lastTime) / stepMs);
    if (position === frames.length) playing = false;
    render();
  }
  lastTime = now;
  if (playing) animationId = requestAnimationFrame(schedule);
}

byId("play").addEventListener("click", () => {
  cancelAnimationFrame(animationId);
  playing = !playing;
  if (position >= frames.length) position = 0;
  lastTime = null;
  render();
  if (playing) animationId = requestAnimationFrame(schedule);
});
byId("timeline").addEventListener("input", event => {
  position = Number(event.target.value);
  lastTime = null;
  render();
});
for (const name of Object.keys(REPLAY.runs)) byId("policy").add(new Option(policyGuide[name][0], name));
byId("policy").value = "DF-GNN + Value-MPC";
for (const id of ["policy", "fleet", "demand", "horizon"]) byId(id).addEventListener("change", scenario);
document.addEventListener("visibilitychange", () => { lastTime = null; });
scenario();
if (playing) animationId = requestAnimationFrame(schedule);
