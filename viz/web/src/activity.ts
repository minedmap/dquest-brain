import * as THREE from 'three';
import type { ActivityStream } from './data';

export const TEX_W = 512;

/**
 * Per-neuron activity, kept in an RG float texture that the neuron and edge shaders sample:
 *   R = amplitude right after the neuron's last spike event (sum of earlier spikes, decayed)
 *   G = sim time (ms) of that last event
 * The shaders compute the current excitation as R * exp(-(t - G) / tau), so the decay is exact for any
 * frame rate and only spiking neurons are touched on the CPU.
 */
export class ActivityState {
  readonly texH: number;
  readonly data: Float32Array;
  readonly texture: THREE.DataTexture;
  appliedFrame = -1; // last frame folded into the texture
  tau = 50; // ms, must match the shader uniform
  weight = 1; // 1 / n_trials in mean mode
  buffering = false;

  constructor(readonly n: number) {
    this.texH = Math.ceil(n / TEX_W);
    this.data = new Float32Array(TEX_W * this.texH * 2);
    this.texture = new THREE.DataTexture(this.data, TEX_W, this.texH, THREE.RGFormat, THREE.FloatType);
    this.texture.minFilter = this.texture.magFilter = THREE.NearestFilter;
    this.texture.generateMipmaps = false;
    this.reset();
  }

  reset(): void {
    const d = this.data;
    for (let i = 0; i < d.length; i += 2) {
      d[i] = 0;
      d[i + 1] = -1e9;
    }
    this.appliedFrame = -1;
    this.texture.needsUpdate = true;
  }

  private applyFrame(s: ActivityStream, f: number): boolean {
    const t = f * s.manifest.bin_ms;
    const d = this.data, tau = this.tau, w = this.weight;
    return s.forEach(f, (i, v) => {
      const a = d[2 * i], t0 = d[2 * i + 1];
      d[2 * i] = (t0 > -1e8 ? a * Math.exp(-(t - t0) / tau) : 0) + v * w;
      d[2 * i + 1] = t;
    });
  }

  /** Fold every frame with start time <= tMs into the texture; stops early (buffering) at an unloaded chunk. */
  advanceTo(s: ActivityStream, tMs: number): void {
    const target = Math.min(s.manifest.n_frames - 1, Math.floor(tMs / s.manifest.bin_ms));
    this.buffering = false;
    let changed = false;
    while (this.appliedFrame < target) {
      if (!this.applyFrame(s, this.appliedFrame + 1)) {
        this.buffering = true;
        break;
      }
      this.appliedFrame++;
      changed = true;
    }
    if (changed) this.texture.needsUpdate = true;
  }

  /** Jump to tMs: clear, then replay only the window that still affects the display (8 tau). */
  seek(s: ActivityStream, tMs: number): void {
    this.reset();
    const start = Math.max(0, Math.floor((tMs - 8 * this.tau) / s.manifest.bin_ms));
    this.appliedFrame = start - 1;
    this.advanceTo(s, tMs);
  }

  /** Neurons with an event in (tMs - windowMs, tMs]. */
  countActive(tMs: number, windowMs = 5): number {
    const d = this.data;
    let c = 0;
    for (let i = 0; i < this.n; i++) {
      const dt = tMs - d[2 * i + 1];
      if (dt >= 0 && dt < windowMs) c++;
    }
    return c;
  }

  /** ms since neuron i's last spike event (Infinity if none in the replayed window). */
  sinceLastSpike(i: number, tMs: number): number {
    const t0 = this.data[2 * i + 1];
    return t0 < -1e8 || tMs < t0 ? Infinity : tMs - t0;
  }

  /** Current excitation of neuron i (same formula as the shaders). */
  excitation(i: number, tMs: number): number {
    const t0 = this.data[2 * i + 1];
    if (t0 < -1e8 || tMs < t0) return 0;
    return this.data[2 * i] * Math.exp(-(tMs - t0) / this.tau);
  }
}

/** GLSL helper shared by the neuron and edge shaders. */
export const ACT_GLSL = /* glsl */ `
uniform sampler2D uAct;
uniform float uTime;
uniform float uTau;
vec2 actAt(float idx) {
  int i = int(idx + 0.5);
  return texelFetch(uAct, ivec2(i % ${TEX_W}, i / ${TEX_W}), 0).rg;
}
float excitation(vec2 a) {
  float dt = uTime - a.y;
  return (a.y < -1e8 || dt < 0.0) ? 0.0 : a.x * exp(-dt / uTau);
}
`;
