import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { Meta } from './data';

const vert = /* glsl */ `
varying vec3 vN;
varying vec3 vV;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vN = normalize(normalMatrix * normal);
  vV = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}`;

// Fresnel rim: transparent face-on, glowing at grazing angles (silhouette).
const frag = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
uniform float uPower;
uniform float uFill;
varying vec3 vN;
varying vec3 vV;
void main() {
  float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), uPower);
  gl_FragColor = vec4(uColor * (uFill + f) * uOpacity, 1.0);
}`;

export function fresnelMaterial(color: string, opacity: number, power: number, fill: number) {
  return new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    uniforms: {
      uColor: { value: new THREE.Color(color) },
      uOpacity: { value: opacity },
      uPower: { value: power },
      uFill: { value: fill },
    },
    transparent: true,
    depthWrite: false,
    depthTest: false,
    side: THREE.FrontSide,
    blending: THREE.AdditiveBlending,
  });
}

export async function loadBrain(url: string, meta: Meta) {
  const gltf = await new GLTFLoader().loadAsync(url);
  const shellMat = fresnelMaterial('#7fa7d9', 0.55, 2.6, 0.015);
  const groupMats = meta.neuropil_groups.map((g) => fresnelMaterial(g.color, 0.22, 2.2, 0.02));
  const groups = meta.neuropil_groups.map((g) => {
    const o = new THREE.Group();
    o.name = g.name;
    o.visible = g.visible;
    return o;
  });
  const shell = new THREE.Group();
  const npByName = new Map(meta.neuropils.map((p) => [p.name, p.group]));
  const meshes: THREE.Mesh[] = [];
  gltf.scene.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
  });
  for (const m of meshes) {
    // node names: 'shell' or 'np_<NEUROPIL>' (trimesh may also name the mesh/primitive itself)
    const name = [m.name, m.parent?.name ?? ''].find((s) => s === 'shell' || s.startsWith('np_')) ?? m.name;
    m.geometry.computeVertexNormals();
    if (name === 'shell') {
      m.material = shellMat;
      m.renderOrder = 1;
      shell.add(m);
    } else {
      const gi = npByName.get(name.replace(/^np_/, '')) ?? meta.neuropil_groups.length - 1;
      m.material = groupMats[gi];
      m.renderOrder = 2;
      groups[gi].add(m);
    }
  }
  const root = new THREE.Group();
  root.add(shell, ...groups);
  return { root, shell, shellMat, groups, groupMats };
}
