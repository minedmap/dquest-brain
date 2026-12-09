import * as THREE from 'three';
import GUI from 'lil-gui';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ActivityState } from './activity';
import { cinematicPose, planCinematic, type CinePlan } from './camera';
import { LabelLayer } from './labels';
import { loadSkeletons } from './skeletons';
import { loadBrain } from './brain';
import { ActivityStream, fetchJson, loadStatic, type ActivityIndexEntry, type Manifest } from './data';
import { makeEdges } from './edges';
import { RasterPanel } from './hud';
import { makeKeyMarkers, makeNeuronPoints, type ColorScheme } from './neurons';
import './style.css';

// ------------------------------------------------------------------ options (URL)
const Q = new URLSearchParams(location.search);
const RENDER = Q.get('render') === '1'; // deterministic frame-by-frame mode for viz/render
const DATA = 'data/';
const num = (k: string, d: number) => (Q.has(k) ? Number(Q.get(k)) : d);

const params = {
  experiment: Q.get('exp') ?? 'sugar_n30_trial0',
  playing: !RENDER,
  speed: num('speed', 0.1),
  loop: true,
  tau: num('tau', 50),
  pointSize: num('size', 2.2),
  rest: num('rest', 0.12),
  gain: num('gain', 1.0),
  hot: num('hot', 1.4),
  colorScheme: (Q.get('colors') ?? 'super_class') as ColorScheme,
  bloomStrength: num('bloom', 0.6),
  bloomRadius: num('bloomRadius', 0.25),
  bloomThreshold: num('bloomThreshold', 0.45),
  edges: num('edges', 60000),
  edgeBase: num('edgeBase', 0),
  pathBase: num('pathBase', 0.04),
  pulse: num('pulse', 0.35),
  edgeTau: num('edgeTau', 4),
  pulseSlowmo: num('slowmo', 1),
  showPaths: Q.get('paths') ?? 'stimulus',
  cap: num('cap', 0.85),            // max per-point brightness (keeps dense regions from merging into one blob)
  exposure: num('exposure', 1.0),  // ACES filmic tone mapping exposure
  morphology: Q.get('morph') !== '0',
  arborSpeed: num('arborSpeed', 40), // µm per ms of sim time (visualisation; real conduction ~1000 µm/ms)
  cinematic: Q.has('cine') ? Q.get('cine') !== '0' : true,
  shellOpacity: num('shell', 0.55),
  neuropilOpacity: num('np', 0.22),
  labels: Q.get('labels') !== '0',
  markers: Q.get('markers') !== '0',
  autoOrbit: Q.get('orbit') !== '0',
  orbitSpeed: num('orbitSpeed', 4), // deg/s of wall time
  hud: Q.get('hud') !== '0',
};

// ------------------------------------------------------------------ DOM
const app = document.getElementById('app')!;
const overlay = document.createElement('div');
overlay.id = 'overlay';
overlay.innerHTML = `
  <div id="hud" class="panel">
    <div id="paneltitle" class="ptitle" hidden></div>
    <div class="title">Drosophila whole-brain LIF · FlyWire 630</div>
    <div id="exp" class="sub"></div>
    <div class="row"><span>sim time</span><b id="t">0.0 ms</b></div>
    <div class="row"><span>active (5 ms)</span><b id="active">0</b></div>
    <div class="row"><span>stimulus</span><b id="stim">–</b></div>
    <div class="row"><span>MN9</span><b id="mn9">–</b></div>
    <div class="row small fpsrow"><span>fps</span><b id="fps">–</b></div>
    <div id="buffering" class="small warn" hidden>buffering…</div>
  </div>
  <div id="rasterBox"></div>
  <div id="legend" class="panel"></div>
  <div id="transport" class="panel">
    <button id="play" title="play / pause (space)">⏸</button>
    <select id="speed" title="playback speed (sim time / wall time)"></select>
    <input id="scrub" type="range" min="0" max="1000" step="0.1" value="0" />
    <span id="tlabel">0 / 1000 ms</span>
    <span class="views">
      <button data-view="front">front</button><button data-view="side">side</button><button data-view="top">top</button>
    </span>
  </div>
  <div id="pick" class="panel small" hidden></div>
  <div id="loading" class="panel">loading connectome…</div>`;
app.appendChild(overlay);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
if (Q.get('title')) {
  $('paneltitle').textContent = Q.get('title')!;
  $('paneltitle').hidden = false;
}

// ------------------------------------------------------------------ renderer / scene
const W = RENDER ? num('w', 1920) : window.innerWidth;
const H = RENDER ? num('h', 1080) : window.innerHeight;
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: RENDER });
renderer.setPixelRatio(RENDER ? 1 : Math.min(window.devicePixelRatio, 2));
renderer.setSize(W, H);
renderer.setClearColor(0x000000, 1); // (the composer output is sRGB-encoded: any non-zero clear colour turns navy)
renderer.toneMapping = THREE.ACESFilmicToneMapping; // applied by OutputPass: highlights roll off instead of clipping
renderer.toneMappingExposure = params.exposure;
app.prepend(renderer.domElement);
const labels = new LabelLayer(app);
if (RENDER) document.body.classList.add('render');

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, W / H, 5, 20000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = !RENDER;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, 0);
const VIEW_DIST = num('dist', 1450);
const views: Record<string, THREE.Vector3> = {
  front: new THREE.Vector3(0, 0, 1), // anterior
  side: new THREE.Vector3(1, 0, 0),
  top: new THREE.Vector3(0, 1, 0.0001),
};
function setView(v: string, dist = VIEW_DIST) {
  camera.position.copy(views[v] ?? views.front).normalize().multiplyScalar(dist);
  camera.lookAt(controls.target);
  controls.update();
}
setView(Q.get('view') ?? 'front');
// deterministic orbit: azimuth from frame number; a little elevation for depth
function orbitCamera(azDeg: number, elevDeg = 12, dist = VIEW_DIST) {
  const az = THREE.MathUtils.degToRad(azDeg), el = THREE.MathUtils.degToRad(elevDeg);
  camera.position.set(dist * Math.cos(el) * Math.sin(az), dist * Math.sin(el), dist * Math.cos(el) * Math.cos(az));
  camera.lookAt(0, 0, 0);
}

const composer = new EffectComposer(renderer);
composer.setPixelRatio(renderer.getPixelRatio());
composer.setSize(W, H);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(W, H), params.bloomStrength, params.bloomRadius, params.bloomThreshold);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// ------------------------------------------------------------------ load
const { meta, neurons, edges } = await loadStatic(DATA);
const act = new ActivityState(neurons.n);
const pts = makeNeuronPoints(meta, neurons, act.texture);
const markers = makeKeyMarkers(meta, neurons, act.texture);
const eds = makeEdges(neurons, edges, act.texture, meta.synaptic_delay_ms);
const brain = await loadBrain(`${DATA}brain.glb`, meta);
scene.add(brain.root, eds.lines, pts.points, markers.points);
eds.lines.renderOrder = 3;
pts.points.renderOrder = 4;

// key-neuron labels (anchored at the member closest to the group centroid), collision-avoided each frame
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
labels.reserved = () => ['hud', 'rasterBox', 'legend', 'transport', 'pick'].map((id) => document.getElementById(id))
  .concat([document.querySelector<HTMLElement>('.lil-gui.root')])
  .filter((e): e is HTMLElement => !!e && e.offsetParent !== null && !e.hidden)
  .map((e) => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });

// real morphology of the key circuit neurons (viz/fetch_skeletons.py)
const skel = await loadSkeletons(DATA, act.texture);
if (skel) scene.add(skel.lines);

// ------------------------------------------------------------------ activity
let index: ActivityIndexEntry[] = [];
try {
  index = await fetchJson<ActivityIndexEntry[]>(`${DATA}activity/index.json`);
} catch {
  index = [];
}
let stream: ActivityStream | null = null;
let manifest: Manifest | null = null;
let simTime = 0;
const raster = new RasterPanel($('rasterBox'));

async function loadExperiment(name: string): Promise<void> {
  const base = `${DATA}activity/${name}/`;
  manifest = await fetchJson<Manifest>(`${base}manifest.json`);
  stream = new ActivityStream(base, manifest);
  act.weight = manifest.mode === 'mean' ? 1 / manifest.n_trials : 1;
  simTime = Math.min(simTime, manifest.t_total_ms);
  stream.onChunk = () => raster.redrawBackground();
  raster.setStream(stream);
  const m = manifest;
  // windows of the same input group are merged into one entry for the header line
  const byGroup = new Map<string, typeof m.stimulus>();
  m.stimulus.forEach((s) => byGroup.set(s.group, [...(byGroup.get(s.group) ?? []), s]));
  const stimTxt = [...byGroup].map(([g, ws]) => `${groupName(g)}${ws[0].rate_hz ? ` ${ws[0].rate_hz} Hz` : ''} ` +
    (ws.length === 1 ? `${ws[0].on_ms}–${ws[0].off_ms} ms` : `${ws.length} windows`)).join(', ');
  $('exp').textContent = `${m.exp_name} · ${m.mode === 'trial' ? `trial ${m.trial}` : `mean of ${m.n_trials} trials`} · ${m.bin_ms} ms bins` +
    (stimTxt ? ` · stim: ${stimTxt}` : '');
  $<HTMLInputElement>('scrub').max = String(m.t_total_ms);
  // highlight the path edges of the stimulated group
  const groups = new Set(m.stimulus.map((s) => s.group));
  const jo = [...groups].some((g) => g.startsWith('JON'));
  eds.material.uniforms.uShowPath.value = params.showPaths === 'none' ? 0 : params.showPaths === 'all' ? 14
    : (groups.has('sugar') ? 2 : 0) | (groups.has('bitter') ? 4 : 0) | (jo ? 8 : 0);
  // cinematic camera: focus = centroid of the stimulated neurons; onset = stimulus on; spread from the data
  const stimIdx = m.stimulus.flatMap((x) => x.indices);
  const focus = new THREE.Vector3();
  stimIdx.forEach((i) => focus.add(new THREE.Vector3().fromArray(neurons.pos, 3 * i)));
  if (stimIdx.length) focus.divideScalar(stimIdx.length);
  const onset = m.stimulus.length ? Math.min(...m.stimulus.map((x) => x.on_ms)) : 0;
  cine = planCinematic(focus, onset, onset + 300, m.t_total_ms);
  const s0 = stream;
  // cineSpread (URL) fixes the spread time, e.g. to give two compared brains the same camera path
  const finishPlan = () => {
    if (s0 === stream && cine)
      cine = planCinematic(focus, onset, Q.has('cineSpread') ? num('cineSpread', 300) : spreadTime(s0, new Set(stimIdx)), m.t_total_ms);
  };
  if (RENDER) {
    await stream.loadAll();
    finishPlan();
  } else void stream.stream(Math.floor(simTime / m.bin_ms)).then(finishPlan);
  act.seek(stream, simTime);
}

/** Sim time at which the number of distinct responding (non-stimulated) neurons reaches 60 % of its final value. */
function spreadTime(s: ActivityStream, stim: Set<number>): number {
  const seen = new Set<number>(), first: number[] = [];
  for (let f = 0; f < s.manifest.n_frames; f++) {
    s.forEach(f, (i) => { if (!stim.has(i) && !seen.has(i)) { seen.add(i); first.push(f * s.manifest.bin_ms); } });
  }
  return first.length ? first[Math.floor(0.6 * (first.length - 1))] : 300;
}
let cine: CinePlan | null = null;
/** Readable names for stimulus groups (annotation-defined groups carry their selector as the id). */
function groupName(g: string): string {
  if (g === 'sugar' || g === 'bitter') return `${g} GRNs`;
  if (g.startsWith('JON')) return 'JO neurons';
  if (g.startsWith('ann:type_783=LC')) return 'LC visual (eyes)';
  return g;
}

// ------------------------------------------------------------------ uniforms sync
function syncUniforms() {
  const pr = renderer.getPixelRatio();
  const u = pts.material.uniforms;
  u.uTau.value = params.tau;
  u.uSize.value = params.pointSize;
  u.uRest.value = params.rest;
  u.uGain.value = params.gain;
  u.uHot.value = params.hot;
  u.uPixelRatio.value = pr;
  markers.material.uniforms.uTau.value = params.tau;
  markers.material.uniforms.uPixelRatio.value = pr;
  const e = eds.material.uniforms;
  e.uTau.value = params.tau;
  e.uBase.value = params.edgeBase;
  e.uPathBase.value = params.pathBase;
  e.uPulse.value = params.pulse;
  e.uEdgeTau.value = params.edgeTau;
  e.uTravel.value = meta.synaptic_delay_ms * params.pulseSlowmo;
  eds.setCount(params.edges);
  bloom.strength = params.bloomStrength;
  bloom.radius = params.bloomRadius;
  bloom.threshold = params.bloomThreshold;
  brain.shellMat.uniforms.uOpacity.value = params.shellOpacity;
  brain.groupMats.forEach((m) => (m.uniforms.uOpacity.value = params.neuropilOpacity));
  labels.visible = params.labels;
  u.uCap.value = params.cap;
  renderer.toneMappingExposure = params.exposure;
  if (skel) {
    skel.lines.visible = params.morphology;
    skel.material.uniforms.uTau.value = params.tau;
    skel.material.uniforms.uVel.value = params.arborSpeed;
  }
  markers.points.visible = params.markers;
  act.tau = params.tau;
}
syncUniforms();

function setTimeUniform(t: number) {
  pts.material.uniforms.uTime.value = t;
  markers.material.uniforms.uTime.value = t;
  eds.material.uniforms.uTime.value = t;
  if (skel) skel.material.uniforms.uTime.value = t;
}

// ------------------------------------------------------------------ GUI
const legend = $('legend');
function drawLegend() {
  const [names, colors] =
    params.colorScheme === 'super_class' ? [meta.super_classes, meta.super_colors]
      : params.colorScheme === 'neurotransmitter' ? [meta.nts, meta.nt_colors] : [[], []];
  legend.innerHTML = names.map((n, k) => `<div><i style="background:${colors[k]}"></i>${n.replace(/_/g, ' ')}</div>`).join('');
  legend.hidden = names.length === 0 || !params.hud || Q.get('legend') === '0';
}
drawLegend();

if (!RENDER) {
  const gui = new GUI({ title: 'Connectome viewer', width: 300 });
  gui.add(params, 'experiment', index.map((e) => e.name)).name('experiment').onChange((v: string) => loadExperiment(v));
  const fA = gui.addFolder('Activity');
  fA.add(params, 'tau', 5, 200, 1).name('decay τ (ms)').onChange(() => { syncUniforms(); if (stream) act.seek(stream, simTime); });
  fA.add(params, 'gain', 0.2, 4, 0.05).name('flash gain').onChange(syncUniforms);
  fA.add(params, 'hot', 0.3, 4, 0.05).name('flash brightness').onChange(syncUniforms);
  fA.add(params, 'rest', 0, 0.4, 0.005).name('rest brightness').onChange(syncUniforms);
  fA.add(params, 'pointSize', 0.5, 8, 0.1).name('point size').onChange(syncUniforms);
  fA.add(params, 'colorScheme', { 'super class': 'super_class', neurotransmitter: 'neurotransmitter', 'cell class': 'cell_class' })
    .name('colour by').onChange((v: ColorScheme) => { pts.setScheme(v); drawLegend(); });
  const fV = fA.addFolder('Visible classes');
  const vis = pts.material.uniforms.uVis.value as number[];
  meta.super_classes.forEach((c, k) => {
    const o = { [c]: true };
    fV.add(o, c).name(`${c.replace(/_/g, ' ')} (${meta.super_counts[k].toLocaleString()})`).onChange((v: boolean) => (vis[k] = v ? 1 : 0));
  });
  fV.close();
  fV.close();
  const fE = gui.addFolder('Edges & pulses');
  fE.add(params, 'edges', 0, eds.total, 1000).name(`edges drawn (of ${eds.total.toLocaleString()})`).onChange(syncUniforms);
  fE.add(params, 'edgeBase', 0, 0.05, 0.001).name('edge rest opacity').onChange(syncUniforms);
  fE.add(params, 'pathBase', 0, 0.4, 0.005).name('stim→MN9 path opacity').onChange(syncUniforms);
  fE.add(params, 'pulse', 0, 4, 0.05).name('pulse brightness').onChange(syncUniforms);
  fE.add(params, 'edgeTau', 0.5, 40, 0.5).name('edge afterglow τ (ms)').onChange(syncUniforms);
  fE.add(params, 'pulseSlowmo', 1, 30, 0.5).name('pulse slow-mo (× 1.8 ms delay)').onChange(syncUniforms);
  fE.add(params, 'showPaths', ['stimulus', 'all', 'none']).name('highlight paths')
    .onChange(() => manifest && loadExperiment(manifest.name));
  const fG = gui.addFolder('Glow & shell');
  fG.add(params, 'exposure', 0.2, 3, 0.05).name('exposure (ACES)').onChange(syncUniforms);
  fG.add(params, 'cap', 0.1, 3, 0.05).name('max point brightness').onChange(syncUniforms);
  fG.add(params, 'bloomStrength', 0, 3, 0.05).name('bloom strength').onChange(syncUniforms);
  fG.add(params, 'bloomRadius', 0, 1, 0.01).name('bloom radius').onChange(syncUniforms);
  fG.add(params, 'bloomThreshold', 0, 1, 0.01).name('bloom threshold').onChange(syncUniforms);
  fG.add(params, 'shellOpacity', 0, 1.5, 0.01).name('brain shell').onChange(syncUniforms);
  fG.add(params, 'neuropilOpacity', 0, 1, 0.01).name('neuropils').onChange(syncUniforms);
  const fN = fG.addFolder('Neuropil groups');
  brain.groups.forEach((g) => fN.add(g, 'visible').name(g.name));
  fN.close();
  const fC = gui.addFolder('Camera & labels');
  fC.add(params, 'cinematic').name('cinematic camera');
  fC.add(params, 'autoOrbit').name('auto-orbit');
  if (skel) {
    fC.add(params, 'morphology').name(`morphology (${skel.info.neurons.length} neurons)`).onChange(syncUniforms);
    fC.add(params, 'arborSpeed', 5, 400, 5).name('arbor pulse speed (µm/ms)').onChange(syncUniforms);
  }
  fC.add(params, 'orbitSpeed', 0, 30, 0.5).name('orbit speed (°/s)');
  fC.add(params, 'labels').name('labels').onChange(syncUniforms);
  fC.add(params, 'markers').name('key-neuron rings').onChange(syncUniforms);
  fC.add(params, 'hud').name('HUD').onChange((v: boolean) => { document.body.classList.toggle('nohud', !v); drawLegend(); });
  [fE, fG, fC].forEach((f) => f.close());
  if (window.innerWidth < 900) gui.close();
}

// transport
const speeds = [0.1, 0.2, 0.5, 1, 2, 5, 10];
const speedSel = $<HTMLSelectElement>('speed');
speedSel.innerHTML = speeds.map((s) => `<option value="${s}">${s}×</option>`).join('');
speedSel.value = String(speeds.includes(params.speed) ? params.speed : 0.1);
speedSel.onchange = () => (params.speed = Number(speedSel.value));
const playBtn = $<HTMLButtonElement>('play');
const setPlaying = (p: boolean) => {
  params.playing = p;
  playBtn.textContent = p ? '⏸' : '▶';
};
playBtn.onclick = () => setPlaying(!params.playing);
const scrub = $<HTMLInputElement>('scrub');
scrub.oninput = () => {
  simTime = Number(scrub.value);
  if (stream) {
    void stream.stream(Math.floor(simTime / stream.manifest.bin_ms));
    act.seek(stream, simTime);
  }
};
document.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((b) => (b.onclick = () => {
  params.autoOrbit = false;
  setView(b.dataset.view!);
}));
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && (e.target as HTMLElement).tagName !== 'INPUT') {
    setPlaying(!params.playing);
    e.preventDefault();
  }
});
let lastInteraction = -1e9;
controls.addEventListener('start', () => (lastInteraction = performance.now()));

// click to identify a neuron
const raycaster = new THREE.Raycaster();
raycaster.params.Points = { threshold: 3 };
renderer.domElement.addEventListener('dblclick', (ev) => {
  const ndc = new THREE.Vector2((ev.clientX / window.innerWidth) * 2 - 1, -(ev.clientY / window.innerHeight) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObject(pts.points)[0];
  const box = $('pick');
  if (!hit || hit.index === undefined) {
    box.hidden = true;
    return;
  }
  const i = hit.index;
  const fl = neurons.flags[i];
  box.innerHTML = `<b>#${i}</b> root ${neurons.rootIds[i]}<br>${meta.cell_types[neurons.cellType[i]] || '(no cell type)'} · ` +
    `${meta.super_classes[neurons.superClass[i]]} · ${meta.cell_classes[neurons.cellClass[i]]} · ${meta.nts[neurons.nt[i]]}` +
    (fl ? `<br><span class="warn">position ${fl & 2 ? 'estimated from synaptic partners (no annotation)' : 'estimated near same-class neurons'}</span>` : '');
  box.hidden = false;
});

// ------------------------------------------------------------------ HUD update
const mn9 = meta.key_neurons.find((k) => k.role === 'target')?.indices[0] ?? -1;
function updateHud(fps: number | null) {
  if (!manifest) return;
  const m = manifest;
  $('t').textContent = `${simTime.toFixed(1)} ms`;
  $('active').textContent = act.countActive(simTime).toLocaleString();
  // a window that ends at the end of the trial includes its last frame
  const on = m.stimulus.filter((s) => simTime >= s.on_ms && (simTime < s.off_ms || (s.off_ms >= m.t_total_ms && simTime <= s.off_ms)));
  $('stim').textContent = m.stimulus.length === 0 ? 'none'
    : on.length ? `ON (${[...new Set(on.map((s) => groupName(s.group)))].join(' + ')})` : 'OFF';
  $('stim').className = on.length ? 'on' : '';
  // MN9: time since its last spike (the flash itself is only a display afterglow)
  const since = mn9 >= 0 ? act.sinceLastSpike(mn9, simTime) : Infinity;
  const firing = since < 25;
  $('mn9').textContent = firing ? `firing (last spike ${since.toFixed(0)} ms ago)` : Number.isFinite(since) ? `quiet (${since.toFixed(0)} ms)` : 'quiet';
  $('mn9').className = firing ? 'hot' : '';
  if (fps !== null) $('fps').textContent = fps.toFixed(0);
  $('buffering').hidden = !act.buffering;
  scrub.value = String(simTime);
  $('tlabel').textContent = `${simTime.toFixed(0)} / ${m.t_total_ms} ms`;
  raster.draw(simTime, m);
}

// ------------------------------------------------------------------ loops
function renderScene() {
  composer.render();
  labels.update(camera, renderer.domElement.clientWidth || W, renderer.domElement.clientHeight || H);
}
function applyCinematic(t: number) {
  if (!cine) return;
  const pose = cinematicPose(cine, t);
  camera.position.copy(pose.position);
  controls.target.copy(pose.target);
  camera.lookAt(pose.target);
}

await loadExperiment(index.some((e) => e.name === params.experiment) ? params.experiment : (index[0]?.name ?? params.experiment));
$('loading').remove();

if (!RENDER) {
  let last = performance.now(), fpsAcc = 0, fpsN = 0, fpsShown: number | null = null, fpsT = last, fpsT0 = last;
  const tick = (now: number) => {
    const dt = Math.min(100, now - last);
    last = now;
    if (stream && manifest) {
      if (params.playing && !act.buffering) {
        simTime += dt * params.speed;
        if (simTime >= manifest.t_total_ms) {
          if (params.loop) {
            simTime = 0;
            act.seek(stream, 0);
          } else {
            simTime = manifest.t_total_ms;
            setPlaying(false);
          }
        }
      }
      act.advanceTo(stream, simTime);
      setTimeUniform(simTime);
    }
    const idle = now - lastInteraction > 4000;
    if (params.cinematic && idle) {
      controls.autoRotate = false;
      applyCinematic(simTime);
    } else {
      controls.autoRotate = params.autoOrbit && idle;
      controls.autoRotateSpeed = params.orbitSpeed / 6; // OrbitControls: 2 = 30 s per orbit at 60 fps
      controls.update(dt / 1000);
    }
    renderScene();
    fpsAcc += now - fpsT0; // real elapsed time (dt above is clamped for the simulation clock)
    fpsT0 = now;
    fpsN++;
    if (now - fpsT > 500) {
      fpsShown = (1000 * fpsN) / fpsAcc;
      fpsAcc = 0;
      fpsN = 0;
      fpsT = now;
    }
    updateHud(fpsShown);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  window.addEventListener('resize', () => {
    const w = window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    composer.setSize(w, h);
  });
}

// ------------------------------------------------------------------ deterministic render API (viz/render)
const R = {
  fps: num('fps', 60),
  t0: num('t0', 0),
  t1: num('t1', -1),
  az0: num('az0', 0),
  degPerSimMs: num('degPerSimMs', -1), // orbit tied to sim time if >= 0, else orbitSpeed deg per video second
  elev: num('elev', 12),
};
declare global {
  interface Window {
    __viz: {
      ready: boolean;
      info: () => Record<string, unknown>;
      renderFrame: (n: number) => Promise<Record<string, unknown>>;
      frames: () => number;
      bench: (n?: number) => Record<string, number>;
    };
  }
}
window.__viz = {
  ready: true,
  info: () => ({ experiment: manifest?.name, t_total_ms: manifest?.t_total_ms, n_neurons: neurons.n, edges: eds.total, render: RENDER, params, R }),
  frames: () => {
    const t1 = R.t1 >= 0 ? R.t1 : (manifest?.t_total_ms ?? 1000);
    return Math.floor(((t1 - R.t0) / 1000 / params.speed) * R.fps) + 1;
  },
  /** Time n synchronous frames (activity update + bloom composer + labels), forced to finish with a 1-px readback. */
  bench: (n = 30) => {
    const gl = renderer.getContext();
    const px = new Uint8Array(4);
    const run = (fn: () => void) => {
      fn();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      const t = performance.now();
      for (let k = 0; k < n; k++) {
        fn();
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      }
      return (performance.now() - t) / n;
    };
    const t0 = simTime;
    let k = 0;
    const full = run(() => {
      if (stream) act.advanceTo(stream, t0 + k++);
      setTimeUniform(t0 + k);
      controls.update(1 / 60);
      renderScene();
      updateHud(null);
    });
    const plain = run(() => renderer.render(scene, camera));
    return { ms_per_frame: full, fps: 1000 / full, ms_no_bloom: plain, fps_no_bloom: 1000 / plain, width: renderer.domElement.width, height: renderer.domElement.height };
  },
  renderFrame: async (n: number) => {
    if (!stream || !manifest) throw new Error('no experiment loaded');
    const t1 = R.t1 >= 0 ? R.t1 : manifest.t_total_ms;
    const t = Math.min(t1, R.t0 + (n / R.fps) * params.speed * 1000); // time from frame number only
    if (t < simTime || n === 0) act.seek(stream, t);
    simTime = t;
    act.advanceTo(stream, t);
    if (act.buffering) throw new Error(`frame ${n}: activity not loaded`);
    setTimeUniform(t);
    const videoSec = n / R.fps;
    const az = R.az0 + (R.degPerSimMs >= 0 ? R.degPerSimMs * (t - R.t0) : params.orbitSpeed * videoSec);
    if (params.cinematic) applyCinematic(t);
    else if (params.autoOrbit) orbitCamera(az, R.elev);
    renderScene();
    updateHud(null);
    await new Promise((r) => requestAnimationFrame(() => r(null)));
    return { t, az, active: act.countActive(t), ...vizState(t) };
  },
};

/** Viewer state at sim time t for automatic consistency checks (verify/visual): stimulus windows that the HUD shows
 * as ON, ms since MN9's last spike, and the screen-space centroid (px, origin top-left) of each stimulated group. */
function vizState(t: number): Record<string, unknown> {
  if (!manifest) return {};
  const m = manifest;
  const on = m.stimulus.filter((s) => t >= s.on_ms && (t < s.off_ms || (s.off_ms >= m.t_total_ms && t <= s.off_ms)));
  const since = mn9 >= 0 ? act.sinceLastSpike(mn9, t) : Infinity;
  pts.points.updateMatrixWorld();
  const v = new THREE.Vector3();
  const roi: Record<string, number[] | null> = {};
  for (const s of m.stimulus) {
    const idx = (s as unknown as { indices?: number[] }).indices ?? [];
    let sx = 0, sy = 0, k = 0;
    for (const i of idx) {
      v.fromArray(neurons.pos, 3 * i).applyMatrix4(pts.points.matrixWorld).project(camera);
      if (v.z < 1) { sx += ((v.x + 1) / 2) * W; sy += ((1 - v.y) / 2) * H; k++; }
    }
    roi[s.group] = k ? [sx / k, sy / k] : null;
  }
  return { stim_on: on.map((s) => s.group), mn9_since_ms: Number.isFinite(since) ? since : null, roi_px: roi };
}
document.body.dataset.ready = '1';
