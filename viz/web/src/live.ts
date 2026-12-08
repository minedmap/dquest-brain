// Live mode (viz/web/live.html): spikes streamed from viz/live/server.py (NumPy LIF, spike-identical to Brian2 for
// identical inputs). Click a label to stimulate that group, Shift+click a neuropil to stimulate its top output
// neurons, double-click a neuron to inspect it (cell type, top partners, spike train) and stimulate it.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ActivityState } from './activity';
import { loadBrain } from './brain';
import { loadStatic, type ActivityStream } from './data';
import { makeEdges } from './edges';
import { LabelLayer } from './labels';
import { makeKeyMarkers, makeNeuronPoints } from './neurons';
import { loadSkeletons } from './skeletons';
import './style.css';
import './live.css';

const Q = new URLSearchParams(location.search);
const WS_URL = Q.get('ws') ?? `ws://${location.hostname || 'localhost'}:8787`;
const DATA = 'data/';
const LAG_MS = 15; // display lag behind the newest streamed frame

// ------------------------------------------------------------------ DOM
const app = document.getElementById('app')!;
const ui = document.createElement('div');
ui.id = 'overlay';
ui.innerHTML = `
  <div id="hud" class="panel">
    <div class="ptitle">LIVE</div>
    <div class="title">Whole-brain LIF streamed from the NumPy model</div>
    <div id="conn" class="sub">connecting to ${WS_URL} …</div>
    <div class="row"><span>sim time</span><b id="t">–</b></div>
    <div class="row"><span>speed (sim / real)</span><b id="rtf">–</b></div>
    <div class="row"><span>active (5 ms)</span><b id="active">–</b></div>
    <div class="row"><span>neurons touched</span><b id="touched">–</b></div>
    <div class="row"><span>stimuli</span><b id="stims">none</b></div>
    <div class="livectl">
      <select id="cap" title="speed cap"><option value="0.1">0.1×</option><option value="0.25">0.25×</option>
        <option value="0.5">0.5×</option><option value="1" selected>1× (real time)</option><option value="0">unlimited</option></select>
      <button id="stop">stop stimuli</button><button id="reset">reset</button>
    </div>
    <div class="small hint">click a label: stimulate group · shift+click a neuropil: stimulate it · double-click a neuron: inspect</div>
    <canvas id="psth" width="320" height="70"></canvas>
  </div>
  <div id="pick" class="panel inspector" hidden></div>
  <div id="toast" class="panel small" hidden></div>`;
app.appendChild(ui);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

// ------------------------------------------------------------------ scene
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
app.prepend(renderer.domElement);
const labels = new LabelLayer(app);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, window.innerWidth / window.innerHeight, 5, 20000);
camera.position.set(0, 120, 1450);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.6, 0.25, 0.45);
composer.addPass(bloom);
composer.addPass(new OutputPass());

const { meta, neurons, edges } = await loadStatic(DATA);
const act = new ActivityState(neurons.n);
const pts = makeNeuronPoints(meta, neurons, act.texture);
const markers = makeKeyMarkers(meta, neurons, act.texture);
const eds = makeEdges(neurons, edges, act.texture, meta.synaptic_delay_ms);
eds.setCount(60000);
eds.material.uniforms.uShowPath.value = 0;
const brain = await loadBrain(`${DATA}brain.glb`, meta);
const skel = await loadSkeletons(DATA, act.texture);
scene.add(brain.root, eds.lines, pts.points, markers.points);
if (skel) scene.add(skel.lines);
pts.material.uniforms.uPixelRatio.value = markers.material.uniforms.uPixelRatio.value = renderer.getPixelRatio();

// labels: clicking one stimulates its group
meta.key_neurons.forEach((k) => {
  const c = new THREE.Vector3();
  k.indices.forEach((i) => c.add(new THREE.Vector3().fromArray(neurons.pos, 3 * i)));
  c.divideScalar(k.indices.length);
  let best = k.indices[0], bd = Infinity;
  for (const i of k.indices) {
    const d = new THREE.Vector3().fromArray(neurons.pos, 3 * i).distanceToSquared(c);
    if (d < bd) [bd, best] = [d, i];
  }
  labels.add({ name: k.name, color: k.color, count: k.indices.length, anchor: new THREE.Vector3().fromArray(neurons.pos, 3 * best) });
});
labels.root.querySelectorAll<HTMLElement>('.nlabel').forEach((el, k) => {
  const g = meta.key_neurons[k];
  el.style.pointerEvents = 'auto';
  el.style.cursor = 'pointer';
  el.title = `stimulate ${g.name} (150 Hz, 500 ms)`;
  el.onclick = () => send({ cmd: 'stim', indices: g.indices, name: g.name, rate: 150, duration_ms: 500 });
});
labels.reserved = () => ['hud', 'pick', 'toast'].map((id) => document.getElementById(id))
  .filter((e): e is HTMLElement => !!e && !e.hidden)
  .map((e) => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });

// ------------------------------------------------------------------ live spike stream
class LiveStream {
  frames = new Map<number, Uint32Array>();
  newest = -1; // last frame index received
  manifest = { bin_ms: 1, n_frames: 1e12 } as ActivityStream['manifest'];
  ready(f: number) { return this.frames.has(f) || f <= this.newest; }
  forEach(f: number, fn: (i: number, v: number) => void): boolean {
    if (f > this.newest) return false;
    const a = this.frames.get(f);
    if (a) for (let k = 0; k < a.length; k++) fn(a[k], 1);
    return true;
  }
  add(buf: ArrayBuffer) {
    const t0 = new Float64Array(buf, 0, 1)[0];
    const n = new Uint32Array(buf, 8, 1)[0];
    const offs = new Uint32Array(buf, 12, n + 1);
    const idx = new Uint32Array(buf, 12 + 4 * (n + 1), offs[n]);
    const f0 = Math.round(t0);
    for (let f = 0; f < n; f++) if (offs[f + 1] > offs[f]) this.frames.set(f0 + f, idx.slice(offs[f], offs[f + 1]));
    this.newest = f0 + n - 1;
    for (const k of this.frames.keys()) if (k < this.newest - 2000) this.frames.delete(k);
  }
  clear() { this.frames.clear(); this.newest = -1; }
}
const stream = new LiveStream();
let simTime = 0;
let ws: WebSocket;
const send = (m: object) => ws?.readyState === 1 && ws.send(JSON.stringify(m));
let toastTimer = 0;
const toast = (msg: string) => {
  $('toast').textContent = msg;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => ($('toast').hidden = true), 2500);
};
let inspectIdx = -1;

function connect() {
  ws = new WebSocket(WS_URL);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => ($('conn').textContent = `connected · ${WS_URL}`);
  ws.onclose = () => { $('conn').textContent = `disconnected – retrying (${WS_URL}; start viz/live/server.py)`; setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) { stream.add(ev.data); return; }
    const m = JSON.parse(ev.data);
    if (m.type === 'hello') { stream.clear(); act.reset(); simTime = m.t_ms; act.appliedFrame = Math.floor(m.t_ms) - 1; send({ cmd: 'speed', value: Number(($('cap') as HTMLSelectElement).value) }); }
    else if (m.type === 'status') {
      $('rtf').textContent = `${m.rtf.toFixed(2)}× ${m.speed_cap ? `(cap ${m.speed_cap}×)` : '(uncapped)'}`;
      $('touched').textContent = m.touched.toLocaleString();
      $('stims').textContent = m.stims.length ? m.stims.map((s: { name: string; n: number; rate: number }) => `${s.name} (${s.n}, ${s.rate} Hz)`).join(', ') : 'none';
    } else if (m.type === 'reset') { stream.clear(); act.reset(); simTime = 0; }
    else if (m.type === 'stimmed') toast(`stimulating ${m.name}: ${m.n} neurons`);
    else if (m.type === 'error') toast(`server: ${m.msg}`);
    else if (m.type === 'inspect') showInspector(m);
  };
}
connect();
($('cap') as HTMLSelectElement).onchange = (e) => send({ cmd: 'speed', value: Number((e.target as HTMLSelectElement).value) });
$('stop').onclick = () => send({ cmd: 'stop' });
$('reset').onclick = () => send({ cmd: 'reset' });

// ------------------------------------------------------------------ picking
const raycaster = new THREE.Raycaster();
raycaster.params.Points = { threshold: 3 };
const ndc = (ev: MouseEvent) => new THREE.Vector2((ev.clientX / window.innerWidth) * 2 - 1, -(ev.clientY / window.innerHeight) * 2 + 1);
renderer.domElement.addEventListener('dblclick', (ev) => {
  raycaster.setFromCamera(ndc(ev), camera);
  const hit = raycaster.intersectObject(pts.points)[0];
  if (hit?.index !== undefined) { inspectIdx = hit.index; send({ cmd: 'inspect', idx: hit.index }); }
});
renderer.domElement.addEventListener('click', (ev) => {
  if (!ev.shiftKey) return;
  raycaster.setFromCamera(ndc(ev), camera);
  const meshes: THREE.Object3D[] = [];
  brain.groups.forEach((g) => g.visible && g.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o)));
  const hit = raycaster.intersectObjects(meshes, false)[0];
  const name = hit?.object.name.replace(/^np_/, '') || hit?.object.parent?.name.replace(/^np_/, '');
  if (name) send({ cmd: 'stim', neuropil: name, name: `neuropil ${name}`, rate: 120, duration_ms: 400 });
  else toast('no neuropil under the cursor (visible neuropil groups only)');
});
setInterval(() => { if (inspectIdx >= 0 && !$('pick').hidden) send({ cmd: 'inspect', idx: inspectIdx }); }, 700);

type Partner = { idx: number; type: string | null; super_class: string | null; w: number };
function showInspector(m: Record<string, any>) {
  const rows = (ps: Partner[]) => ps.map((p) => `<tr><td>${p.type ?? '–'}</td><td class="dim">${p.super_class ?? ''}</td>` +
    `<td class="${p.w < 0 ? 'inh' : 'exc'}">${p.w > 0 ? '+' : ''}${p.w}</td></tr>`).join('');
  const box = $('pick');
  box.innerHTML = `<div class="row"><b>#${m.idx} · ${m.type_783 ?? m.type_630 ?? '(no cell type)'}</b><button id="close">×</button></div>
    <div class="dim">root ${m.root_id} · ${m.super_class ?? '?'} · ${m.cell_class ?? ''} · ${m.nt ?? '?'} · ${m.side ?? ''}</div>
    <div class="dim">${m.n_in} input / ${m.n_out} output partners · ${m.syn_in} / ${m.syn_out} synapses</div>
    <button id="stimone">stimulate this neuron (200 Hz, 300 ms)</button>
    <div class="dim">spike train, last 1000 ms (${m.spikes_ms.length} spikes)</div><canvas id="train" width="330" height="26"></canvas>
    <div class="cols"><table><tr><th colspan="3">top inputs (signed synapses)</th></tr>${rows(m.top_in)}</table>
    <table><tr><th colspan="3">top outputs</th></tr>${rows(m.top_out)}</table></div>`;
  box.hidden = false;
  $('close').onclick = () => { box.hidden = true; inspectIdx = -1; };
  $('stimone').onclick = () => send({ cmd: 'stim', indices: [m.idx], name: m.type_783 ?? `#${m.idx}`, rate: 200, duration_ms: 300 });
  const c = ($('train') as HTMLCanvasElement).getContext('2d')!;
  c.fillStyle = 'rgba(255,255,255,0.06)';
  c.fillRect(0, 0, 330, 26);
  c.fillStyle = '#fde047';
  for (const t of m.spikes_ms) c.fillRect(330 * (1 - (m.t_ms - t) / 1000), 3, 1.5, 20);
}

// ------------------------------------------------------------------ loop
const psth = ($('psth') as HTMLCanvasElement).getContext('2d')!;
function drawPsth() {
  psth.clearRect(0, 0, 320, 70);
  psth.fillStyle = 'rgba(147,197,253,0.85)';
  let mx = 1;
  const counts: number[] = [];
  for (let k = 0; k < 320; k++) {
    let s = 0;
    for (let f = Math.floor(simTime) - 1000 + Math.floor((k * 1000) / 320); f < Math.floor(simTime) - 1000 + Math.floor(((k + 1) * 1000) / 320); f++) s += stream.frames.get(f)?.length ?? 0;
    counts.push(s);
    mx = Math.max(mx, s);
  }
  counts.forEach((s, k) => psth.fillRect(k, 70 - (66 * s) / mx, 1, (66 * s) / mx));
  psth.fillStyle = 'rgba(200,210,230,0.7)';
  psth.font = '10px monospace';
  psth.fillText(`spikes / 3 ms, last 1 s (max ${mx})`, 4, 10);
}
let lastHud = 0;
function tick(now: number) {
  if (stream.newest >= 0) {
    simTime = Math.max(simTime, stream.newest - LAG_MS);
    act.advanceTo(stream as unknown as ActivityStream, simTime);
  }
  for (const m of [pts.material, markers.material, eds.material, skel?.material]) if (m) m.uniforms.uTime.value = simTime;
  controls.update();
  composer.render();
  labels.update(camera, window.innerWidth, window.innerHeight);
  if (now - lastHud > 100) {
    lastHud = now;
    $('t').textContent = `${simTime.toFixed(0)} ms`;
    $('active').textContent = act.countActive(simTime).toLocaleString();
    drawPsth();
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
});
document.body.dataset.ready = '1';
// automation / testing hook
(window as unknown as { __live: object }).__live = {
  inspect: (i: number) => { inspectIdx = i; send({ cmd: 'inspect', idx: i }); },
  simTime: () => simTime,
};
