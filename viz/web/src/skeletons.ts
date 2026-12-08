import * as THREE from 'three';
import { ACT_GLSL } from './activity';
import { fetchBin, fetchJson } from './data';

/**
 * Real FlyWire-630 morphology (viz/fetch_skeletons.py) for the key neurons of the sugar -> MN9 and JO -> aDN1/aDN2
 * circuits, drawn as one glowing LineSegments. Each vertex carries its path distance from the soma along the arbor;
 * on every spike of its neuron a pulse runs out from the soma (speed uVel, a visualisation parameter: real axonal
 * conduction is ~1 µm/µs, far too fast to see) and the whole arbor glows briefly.
 */
export interface SkelNeuron {
  slot: number;
  root_id: string;
  idx: number;
  role: 'sensory' | 'interneuron' | 'motor' | 'descending';
  circuit: 'sugar' | 'groom';
  type: string | null;
  max_arbor_um: number;
}

const ROLE_COLORS: Record<string, string> = {
  sensory: '#5eead4', interneuron: '#c7d2fe', motor: '#ff4d3d', descending: '#fb923c',
};

const vert = /* glsl */ `
${ACT_GLSL}
attribute float aIdx;
attribute float aDist;
attribute vec3 aColor;
varying float vDist;
varying float vDt;
varying float vAmp;
varying vec3 vColor;
varying float vFar;
uniform float uRefDist;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vFar = clamp(uRefDist / max(-mv.z, 1.0), 0.25, 1.0);   // dim arbors when zoomed out (sub-pixel clutter)
  vec2 a = actAt(aIdx);
  vDt = (a.y < -1e8) ? 1e9 : uTime - a.y;
  vAmp = a.x;
  vDist = aDist;
  vColor = aColor;
  gl_Position = projectionMatrix * mv;
}`;

const frag = /* glsl */ `
uniform float uTau;
uniform float uVel;      // µm per ms of sim time
uniform float uWidth;    // µm, pulse width
uniform float uRest;
uniform float uPulse;
uniform float uGlow;
varying float vDist;
varying float vDt;
varying float vAmp;
varying vec3 vColor;
varying float vFar;
void main() {
  float on = (vAmp > 0.0 && vDt >= 0.0) ? 1.0 : 0.0;
  float front = vDt * uVel;
  float d = front - vDist;                           // > 0 behind the front
  float pulse = on * exp(-(d * d) / (uWidth * uWidth)) * step(-2.0 * uWidth, d);
  float glow = on * (1.0 - exp(-vAmp)) * exp(-vDt / uTau);
  vec3 c = min(vColor * (uRest + uGlow * glow) + mix(vColor, vec3(1.0), 0.2) * pulse * uPulse, vec3(0.6));
  gl_FragColor = vec4(c * vFar, 1.0);
}`;

export async function loadSkeletons(base: string, act: THREE.Texture) {
  let info: { neurons: SkelNeuron[]; n_segments: number; source: string };
  let buf: ArrayBuffer;
  try {
    [info, buf] = await Promise.all([fetchJson<typeof info>(`${base}skeletons.json`), fetchBin(`${base}skeletons.bin`)]);
  } catch {
    return null; // optional asset (viz/fetch_skeletons.py)
  }
  const f = new Float32Array(buf);
  const nv = f.length / 5;
  const pos = new Float32Array(nv * 3), dist = new Float32Array(nv), idx = new Float32Array(nv), col = new Float32Array(nv * 3);
  const colors = info.neurons.map((n) => new THREE.Color(ROLE_COLORS[n.role] ?? '#ffffff'));
  for (let k = 0; k < nv; k++) {
    pos[3 * k] = f[5 * k];
    pos[3 * k + 1] = f[5 * k + 1];
    pos[3 * k + 2] = f[5 * k + 2];
    dist[k] = f[5 * k + 3];
    const slot = f[5 * k + 4];
    idx[k] = info.neurons[slot].idx;
    const c = colors[slot];
    col.set([c.r, c.g, c.b], 3 * k);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aDist', new THREE.BufferAttribute(dist, 1));
  g.setAttribute('aIdx', new THREE.BufferAttribute(idx, 1));
  g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    uniforms: {
      uAct: { value: act }, uTime: { value: 0 }, uTau: { value: 50 },
      uVel: { value: 40 }, uWidth: { value: 14 }, uRest: { value: 0.03 }, uPulse: { value: 0.38 }, uGlow: { value: 0.06 }, uRefDist: { value: 700 },
    },
    transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
  });
  const lines = new THREE.LineSegments(g, mat);
  lines.frustumCulled = false;
  lines.renderOrder = 3.5;
  return { lines, material: mat, info };
}
