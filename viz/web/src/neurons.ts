import * as THREE from 'three';
import { ACT_GLSL } from './activity';
import type { Meta, Neurons } from './data';

export type ColorScheme = 'super_class' | 'neurotransmitter' | 'cell_class';
export const MAX_CLASSES = 16;

const vert = /* glsl */ `
${ACT_GLSL}
uniform float uSize;       // base point size (px at reference distance)
uniform float uRefDist;    // camera distance at which size == uSize
uniform float uPixelRatio;
uniform float uRest;       // resting brightness (fraction of class colour)
uniform float uGain;       // excitation -> brightness gain
uniform float uFlashSize;  // extra size while flashing
uniform float uVis[${MAX_CLASSES}];
uniform float uMinSize;
uniform float uHot;         // brightness of a fully flashing neuron
uniform float uCap;         // per-point brightness cap
attribute float aIndex;
attribute float aClass;
attribute vec3 aColor;
varying vec3 vColor;
varying float vFlash;
void main() {
  float e = excitation(actAt(aIndex));
  float flash = 1.0 - exp(-uGain * e);          // 0..1, a single spike ~0.6
  vFlash = flash;
  // resting glow in the class colour; spikes push towards a hot, near-white version of it
  vec3 hot = mix(aColor, vec3(1.0), 0.4) * uHot;
  vColor = min(aColor * uRest + hot * flash, vec3(uCap));   // per-point cap: dense regions stay resolvable
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float vis = uVis[int(aClass + 0.5)];
  // distance attenuation = LOD: far points shrink (never below uMinSize px)
  float size = uSize * (1.0 + uFlashSize * flash) * uPixelRatio * uRefDist / max(-mv.z, 1.0);
  gl_PointSize = vis > 0.5 ? max(size, uMinSize * uPixelRatio) : 0.0;
  gl_Position = vis > 0.5 ? projectionMatrix * mv : vec4(2.0, 2.0, 2.0, 1.0);
}`;

const frag = /* glsl */ `
varying vec3 vColor;
varying float vFlash;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float core = exp(-r2 * 4.0);
  gl_FragColor = vec4(vColor * core, 1.0);
}`;

export function schemeColors(meta: Meta, nr: Neurons, scheme: ColorScheme, out: Float32Array): void {
  const pal = (hex: string[]) => hex.map((h) => new THREE.Color(h)); // sRGB hex -> linear
  const [cls, cols] =
    scheme === 'super_class' ? [nr.superClass, pal(meta.super_colors)]
      : scheme === 'neurotransmitter' ? [nr.nt, pal(meta.nt_colors)]
        : [nr.cellClass, pal(meta.cell_class_colors)];
  for (let i = 0; i < nr.n; i++) {
    const c = cols[cls[i]];
    out[3 * i] = c.r;
    out[3 * i + 1] = c.g;
    out[3 * i + 2] = c.b;
  }
}

export function makeNeuronPoints(meta: Meta, nr: Neurons, act: THREE.Texture) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(nr.pos, 3));
  const idx = new Float32Array(nr.n), cls = new Float32Array(nr.n);
  for (let i = 0; i < nr.n; i++) {
    idx[i] = i;
    cls[i] = nr.superClass[i];
  }
  g.setAttribute('aIndex', new THREE.BufferAttribute(idx, 1));
  g.setAttribute('aClass', new THREE.BufferAttribute(cls, 1));
  const colors = new Float32Array(nr.n * 3);
  schemeColors(meta, nr, 'super_class', colors);
  const colorAttr = new THREE.BufferAttribute(colors, 3);
  g.setAttribute('aColor', colorAttr);
  g.computeBoundingSphere();

  const vis = new Array(MAX_CLASSES).fill(1);
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    uniforms: {
      uAct: { value: act },
      uTime: { value: 0 },
      uTau: { value: 50 },
      uSize: { value: 2.2 },
      uRefDist: { value: 1400 },
      uPixelRatio: { value: 1 },
      uRest: { value: 0.12 },
      uGain: { value: 1.0 },
      uFlashSize: { value: 0.6 },
      uMinSize: { value: 0.75 },
      uHot: { value: 1.4 },
      uCap: { value: 0.85 },
      uVis: { value: vis },
    },
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.AdditiveBlending,
  });
  const points = new THREE.Points(g, mat);
  points.frustumCulled = false;

  const setScheme = (scheme: ColorScheme) => {
    schemeColors(meta, nr, scheme, colors);
    colorAttr.needsUpdate = true;
  };
  return { points, material: mat, setScheme };
}

/** Rings around key neurons (stimulated GRNs, MN9, DNs) so they can be found at rest. */
export function makeKeyMarkers(meta: Meta, nr: Neurons, act: THREE.Texture) {
  const items: { i: number; color: THREE.Color; group: number }[] = [];
  meta.key_neurons.forEach((k, gi) => k.indices.forEach((i) => items.push({ i, color: new THREE.Color(k.color), group: gi })));
  const pos = new Float32Array(items.length * 3), idx = new Float32Array(items.length);
  const col = new Float32Array(items.length * 3), grp = new Float32Array(items.length);
  items.forEach((it, k) => {
    pos.set(nr.pos.subarray(3 * it.i, 3 * it.i + 3), 3 * k);
    idx[k] = it.i;
    col.set([it.color.r, it.color.g, it.color.b], 3 * k);
    grp[k] = it.group;
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aIndex', new THREE.BufferAttribute(idx, 1));
  g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
  g.setAttribute('aGroup', new THREE.BufferAttribute(grp, 1));
  const groupVis = new Array(MAX_CLASSES).fill(1);
  const mat = new THREE.ShaderMaterial({
    vertexShader: /* glsl */ `
      ${ACT_GLSL}
      uniform float uPixelRatio;
      uniform float uSize;
      uniform float uGroupVis[${MAX_CLASSES}];
      attribute float aIndex;
      attribute float aGroup;
      attribute vec3 aColor;
      varying vec3 vColor;
      varying float vFlash;
      void main() {
        float flash = 1.0 - exp(-excitation(actAt(aIndex)));
        vFlash = flash;
        vColor = aColor;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        float vis = uGroupVis[int(aGroup + 0.5)];
        gl_PointSize = vis > 0.5 ? uSize * uPixelRatio * (1.0 + 0.25 * flash) : 0.0;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      varying vec3 vColor;
      varying float vFlash;
      void main() {
        vec2 c = gl_PointCoord * 2.0 - 1.0;
        float r = length(c);
        float ring = smoothstep(0.62, 0.78, r) * (1.0 - smoothstep(0.86, 1.0, r));
        float dot_ = exp(-r * r * 30.0) * 0.8;
        gl_FragColor = vec4(vColor * (ring * (0.5 + 0.6 * vFlash) + dot_ * 0.3) * uOpacity, 1.0);
      }`,
    uniforms: {
      uAct: { value: act }, uTime: { value: 0 }, uTau: { value: 50 }, uPixelRatio: { value: 1 },
      uSize: { value: 11 }, uOpacity: { value: 0.55 }, uGroupVis: { value: groupVis },
    },
    transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
  });
  const points = new THREE.Points(g, mat);
  points.frustumCulled = false;
  points.renderOrder = 5;
  return { points, material: mat };
}
