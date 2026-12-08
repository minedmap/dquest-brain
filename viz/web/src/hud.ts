import type { ActivityStream, Manifest } from './data';

/** Mini raster (selected neurons x time) + PSTH with a playhead, drawn on a 2D canvas. */
export class RasterPanel {
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private bg: HTMLCanvasElement; // static raster + PSTH, redrawn when chunks arrive
  private rowOf = new Map<number, number>();
  private psthMax = 1;

  constructor(parent: HTMLElement, private w = 380, private h = 190) {
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'raster';
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = w * dpr;
    this.canvas.height = h * dpr;
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.ctx = this.canvas.getContext('2d')!;
    this.ctx.scale(dpr, dpr);
    this.bg = document.createElement('canvas');
    this.bg.width = this.canvas.width;
    this.bg.height = this.canvas.height;
    parent.appendChild(this.canvas);
  }

  private stream: ActivityStream | null = null;
  private stimRows = 0;

  setStream(s: ActivityStream): void {
    this.stream = s;
    const m = s.manifest;
    this.rowOf = new Map(m.raster.indices.map((i, r) => [i, r]));
    const stim = new Set(m.stimulus.flatMap((x) => x.indices));
    this.stimRows = m.raster.indices.filter((i) => stim.has(i)).length;
    const sm = smooth(m.psth, Math.max(1, Math.round(5 / m.bin_ms)));
    this.psthMax = Math.max(1, ...sm);
    this.redrawBackground();
  }

  redrawBackground(): void {
    const s = this.stream;
    if (!s) return;
    const m = s.manifest;
    const g = this.bg.getContext('2d')!;
    const dpr = this.bg.width / this.w;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    g.fillStyle = 'rgba(8,10,16,0.72)';
    g.fillRect(0, 0, this.w, this.h);
    const L = 6, R = this.w - 6, rasterTop = 16, rasterH = this.h - 80, psthTop = this.h - 44, psthH = 32;
    const x = (f: number) => L + ((R - L) * f) / m.n_frames;
    const nRows = Math.max(1, m.raster.indices.length);
    const rowH = rasterH / nRows;
    g.font = '10px ui-monospace, monospace';
    g.fillStyle = 'rgba(200,210,230,0.7)';
    g.fillText(`raster: ${nRows} neurons (stimulated first, then by latency)`, L, 11);
    // stimulus window shading
    for (const st of m.stimulus) {
      g.fillStyle = st.group === 'bitter' ? 'rgba(167,139,250,0.10)' : 'rgba(253,224,71,0.08)';
      g.fillRect(x(st.on_ms / m.bin_ms), rasterTop, x(st.off_ms / m.bin_ms) - x(st.on_ms / m.bin_ms), rasterH + 40);
    }
    if (this.stimRows) {
      g.fillStyle = 'rgba(253,224,71,0.10)';
      g.fillRect(L, rasterTop, R - L, this.stimRows * rowH);
    }
    const mn9Row = this.rowOf.get(m.raster.mn9);
    for (let f = 0; f < m.n_frames; f++) {
      if (!s.ready(f)) continue;
      s.forEach(f, (i) => {
        const r = this.rowOf.get(i);
        if (r === undefined) return;
        g.fillStyle = r === mn9Row ? '#ff3b30' : r < this.stimRows ? '#fde047' : 'rgba(170,215,255,0.85)';
        g.fillRect(x(f), rasterTop + r * rowH, Math.max(1, x(1) - x(0)), Math.max(1, rowH));
      });
    }
    // PSTH
    const sm = smooth(m.psth, Math.max(1, Math.round(5 / m.bin_ms)));
    g.beginPath();
    g.moveTo(L, psthTop + psthH);
    sm.forEach((v, f) => g.lineTo(x(f), psthTop + psthH - (psthH * v) / this.psthMax));
    g.lineTo(R, psthTop + psthH);
    g.closePath();
    g.fillStyle = 'rgba(96,165,250,0.35)';
    g.fill();
    g.strokeStyle = 'rgba(147,197,253,0.9)';
    g.stroke();
    g.fillStyle = 'rgba(200,210,230,0.7)';
    g.fillText(`PSTH (spikes/${m.bin_ms} ms${m.mode === 'mean' ? `, ${m.n_trials} trials` : ''}, 5 ms smoothing)`, L, psthTop - 3);
    g.fillText('0', L, this.h - 2);
    const tEnd = `${m.t_total_ms} ms`;
    g.fillText(tEnd, R - g.measureText(tEnd).width, this.h - 2);
  }

  draw(tMs: number, m: Manifest): void {
    const c = this.ctx;
    c.clearRect(0, 0, this.w, this.h);
    c.drawImage(this.bg, 0, 0, this.w, this.h);
    const x = 6 + ((this.w - 12) * tMs) / m.t_total_ms;
    c.strokeStyle = 'rgba(255,255,255,0.85)';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(x, 14);
    c.lineTo(x, this.h - 10);
    c.stroke();
  }
}

function smooth(a: number[], k: number): number[] {
  if (k <= 1) return a.slice();
  const out = new Array(a.length).fill(0);
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    s += a[i];
    if (i >= k) s -= a[i - k];
    out[i] = s / Math.min(i + 1, k);
  }
  return out;
}
