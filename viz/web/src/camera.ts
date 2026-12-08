import * as THREE from 'three';

/**
 * Keyframed cinematic camera, a pure function of sim time (deterministic for offline renders):
 *   slow wide orbit -> dolly into the region where activity starts (centroid of the stimulated neurons) at onset ->
 *   hold while it builds -> pull back to the whole brain as activity spreads (spread time from the data: when the
 *   number of distinct responding neurons reaches `spreadFrac` of its final value) -> keep orbiting.
 */
export interface CineKey {
  t: number;
  target: THREE.Vector3;
  dist: number;
  az: number; // deg
  elev: number; // deg
}

export interface CinePlan {
  keys: CineKey[];
  onsetMs: number;
  spreadMs: number;
}

export function planCinematic(focus: THREE.Vector3, onsetMs: number, spreadMs: number, endMs: number,
  az0 = -25, wideDist = 1450, closeDist = 520): CinePlan {
  const o = new THREE.Vector3();
  const mid = focus.clone().lerp(o, 0.5);
  const zoomIn = Math.max(onsetMs + 40, Math.min(spreadMs - 60, onsetMs + 90));
  const keys: CineKey[] = [
    { t: 0, target: o, dist: wideDist, az: az0, elev: 16 },
    { t: onsetMs, target: o, dist: wideDist * 0.92, az: az0 + 8, elev: 14 },
    { t: zoomIn, target: focus, dist: closeDist, az: az0 + 22, elev: 8 },
    { t: Math.max(zoomIn + 100, spreadMs), target: focus.clone().lerp(o, 0.15), dist: closeDist * 1.05, az: az0 + 32, elev: 8 },
    { t: Math.max(zoomIn + 260, spreadMs + 220), target: mid, dist: wideDist * 0.78, az: az0 + 48, elev: 12 },
    { t: Math.max(zoomIn + 200, endMs), target: o, dist: wideDist * 0.9, az: az0 + 75, elev: 16 },
  ];
  keys.sort((a, b) => a.t - b.t);
  return { keys, onsetMs, spreadMs };
}

const smooth = (x: number) => x * x * x * (x * (6 * x - 15) + 10); // smootherstep

export function cinematicPose(plan: CinePlan, tMs: number) {
  const k = plan.keys;
  let i = 0;
  while (i < k.length - 2 && tMs > k[i + 1].t) i++;
  const a = k[i], b = k[i + 1];
  const u = smooth(THREE.MathUtils.clamp((tMs - a.t) / Math.max(1e-6, b.t - a.t), 0, 1));
  const target = a.target.clone().lerp(b.target, u);
  const dist = THREE.MathUtils.lerp(a.dist, b.dist, u);
  const az = THREE.MathUtils.degToRad(THREE.MathUtils.lerp(a.az, b.az, u));
  const el = THREE.MathUtils.degToRad(THREE.MathUtils.lerp(a.elev, b.elev, u));
  const position = new THREE.Vector3(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az))
    .multiplyScalar(dist).add(target);
  return { position, target };
}
