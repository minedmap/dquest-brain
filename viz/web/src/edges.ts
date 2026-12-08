import * as THREE from 'three';
import { ACT_GLSL } from './activity';
import type { Edges, Neurons } from './data';

/**
 * Connectome edges (top-N by synapse count + shortest-path edges stimulus -> MN9) as one LineSegments draw.
 * When the presynaptic neuron spikes, a pulse runs from pre to post in uTravel ms of sim time
 * (= synaptic delay 1.8 ms x a slow-motion factor) and leaves an afterglow that decays with tau.
 * Edges are stored path-first then by synapse count, so the draw range is the performance budget.
 */
const vert = /* glsl */ `
${ACT_GLSL}
attribute float aPre;
attribute float aU;
attribute float aFlag;
attribute float aW;
varying float vU;
varying float vDt;
varying float vAmp;
varying float vFlag;
varying float vW;
uniform float uTravel;
uniform float uEdgeTau;
uniform float uBase;
uniform float uPathBase;
uniform float uShowPath;
void main() {
  vec2 a = actAt(aPre);
  vDt = a.y < -1e8 ? 1e9 : uTime - a.y;
  vAmp = a.x;
  vU = aU;
  vFlag = aFlag;
  vW = aW;
  // cull edges that would draw nothing (no pulse in flight, no resting opacity, no highlighted path): in software
  // rendering most of the frame time is otherwise spent rasterising invisible lines
  bool path = (int(aFlag + 0.5) & int(uShowPath + 0.5)) != 0;
  bool pulsing = vAmp > 0.0 && vDt >= 0.0 && vDt < uTravel + 10.0 * uEdgeTau;
  bool live = pulsing || uBase > 0.0 || (path && uPathBase > 0.0);
  gl_Position = live ? projectionMatrix * modelViewMatrix * vec4(position, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
}`;

const frag = /* glsl */ `
uniform float uEdgeTau;    // ms, afterglow of an edge once the pulse has arrived
uniform float uTravel;     // ms of sim time for the pulse to reach the postsynaptic neuron
uniform float uBase;       // resting opacity of top-N edges
uniform float uPathBase;   // resting opacity of stimulus->MN9 path edges
uniform float uPulse;      // pulse brightness
uniform float uShowPath;   // bitmask of path flags to highlight (2 sugar, 4 bitter)
uniform vec3 uExc;
uniform vec3 uInh;
uniform vec3 uPathColor;
varying float vU;
varying float vDt;
varying float vAmp;
varying float vFlag;
varying float vW;
void main() {
  int flag = int(vFlag + 0.5);
  bool path = (flag & int(uShowPath + 0.5)) != 0;
  vec3 col = vW >= 0.0 ? uExc : uInh;
  float strength = clamp(log(1.0 + abs(vW)) / 5.0, 0.25, 1.4);
  float base = path ? uPathBase : uBase * strength;
  float pulse = 0.0;
  if (vAmp > 0.0 && vDt >= 0.0 && vDt < uTravel + 10.0 * uEdgeTau) {
    float head = vDt / uTravel;              // 0 at the spike, 1 when it reaches the postsynaptic neuron
    float d = head - vU;                     // > 0: this fragment is behind the pulse front
    float comet = d >= 0.0 ? exp(-d * 2.5) : exp(d * 30.0);
    float fade = exp(-max(vDt - uTravel, 0.0) / uEdgeTau);
    pulse = comet * fade * uPulse * strength;
  }
  vec3 c = (path ? uPathColor : col) * base + mix(col, vec3(1.0), 0.35) * pulse;
  gl_FragColor = vec4(c, 1.0);
}`;

export function makeEdges(nr: Neurons, ed: Edges, act: THREE.Texture, delayMs: number) {
  const n = ed.count;
  const pos = new Float32Array(n * 6);
  const pre = new Float32Array(n * 2), u = new Float32Array(n * 2), flag = new Float32Array(n * 2), w = new Float32Array(n * 2);
  for (let k = 0; k < n; k++) {
    const a = ed.pre[k], b = ed.post[k];
    pos[6 * k] = nr.pos[3 * a];
    pos[6 * k + 1] = nr.pos[3 * a + 1];
    pos[6 * k + 2] = nr.pos[3 * a + 2];
    pos[6 * k + 3] = nr.pos[3 * b];
    pos[6 * k + 4] = nr.pos[3 * b + 1];
    pos[6 * k + 5] = nr.pos[3 * b + 2];
    pre[2 * k] = pre[2 * k + 1] = a;
    u[2 * k] = 0;
    u[2 * k + 1] = 1;
    flag[2 * k] = flag[2 * k + 1] = ed.flags[k];
    w[2 * k] = w[2 * k + 1] = ed.w[k];
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aPre', new THREE.BufferAttribute(pre, 1));
  g.setAttribute('aU', new THREE.BufferAttribute(u, 1));
  g.setAttribute('aFlag', new THREE.BufferAttribute(flag, 1));
  g.setAttribute('aW', new THREE.BufferAttribute(w, 1));
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    uniforms: {
      uAct: { value: act },
      uTime: { value: 0 },
      uTau: { value: 50 },
      uEdgeTau: { value: 4 },
      uTravel: { value: delayMs },
      uBase: { value: 0.0 },
      uPathBase: { value: 0.07 },
      uPulse: { value: 0.35 },
      uShowPath: { value: 2 },
      uExc: { value: new THREE.Color('#ffb347') },
      uInh: { value: new THREE.Color('#4da3ff') },
      uPathColor: { value: new THREE.Color('#ffe27a') },
    },
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.AdditiveBlending,
  });
  const lines = new THREE.LineSegments(g, mat);
  lines.frustumCulled = false;
  const setCount = (c: number) => g.setDrawRange(0, 2 * Math.min(n, Math.max(0, Math.round(c))));
  setCount(n);
  return { lines, material: mat, setCount, total: n };
}
