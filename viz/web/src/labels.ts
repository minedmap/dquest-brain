import * as THREE from 'three';

/**
 * Screen-space labels for key neurons with collision avoidance: each frame the anchors are projected, then labels
 * are placed greedily (top to bottom) at the first candidate offset that does not overlap an already placed label
 * or a reserved screen area (HUD panels), with a thin leader line back to the anchor. Semi-opaque backgrounds keep
 * the text readable over bright activity.
 */
export interface LabelSpec {
  name: string;
  color: string;
  count: number;
  anchor: THREE.Vector3;
}

interface Item {
  spec: LabelSpec;
  el: HTMLDivElement;
  line: SVGLineElement;
  dot: SVGCircleElement;
  w: number;
  h: number;
}

type Rect = { x: number; y: number; w: number; h: number };
const overlaps = (a: Rect, b: Rect, pad = 4) =>
  a.x < b.x + b.w + pad && b.x < a.x + a.w + pad && a.y < b.y + b.h + pad && b.y < a.y + a.h + pad;

export class LabelLayer {
  readonly root: HTMLDivElement;
  private svg: SVGSVGElement;
  private items: Item[] = [];
  visible = true;
  reserved: () => Rect[] = () => [];

  constructor(parent: HTMLElement) {
    this.root = document.createElement('div');
    this.root.id = 'labels';
    this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.svg.setAttribute('class', 'leaders');
    this.root.appendChild(this.svg);
    parent.appendChild(this.root);
  }

  add(spec: LabelSpec): void {
    const el = document.createElement('div');
    el.className = 'nlabel';
    el.innerHTML = `<i style="background:${spec.color}"></i>${spec.name}${spec.count > 1 ? ` <em>×${spec.count}</em>` : ''}`;
    this.root.appendChild(el);
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('stroke', spec.color);
    const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    dot.setAttribute('r', '2.5');
    dot.setAttribute('fill', spec.color);
    this.svg.append(line, dot);
    this.items.push({ spec, el, line, dot, w: 0, h: 0 });
  }

  update(camera: THREE.Camera, W: number, H: number): void {
    this.root.style.display = this.visible ? '' : 'none';
    if (!this.visible) return;
    this.svg.setAttribute('width', String(W));
    this.svg.setAttribute('height', String(H));
    const placed: Rect[] = [...this.reserved()];
    const proj = this.items.map((it) => {
      if (!it.w) {
        it.w = it.el.offsetWidth;
        it.h = it.el.offsetHeight;
      }
      const p = it.spec.anchor.clone().project(camera);
      return { it, x: ((p.x + 1) / 2) * W, y: ((1 - p.y) / 2) * H, ok: p.z < 1 && Math.abs(p.x) < 1.1 && Math.abs(p.y) < 1.1 };
    });
    proj.sort((a, b) => a.y - b.y);
    for (const { it, x, y, ok } of proj) {
      const show = ok;
      it.el.style.display = show ? '' : 'none';
      it.line.style.display = it.dot.style.display = show ? '' : 'none';
      if (!show) continue;
      let best: Rect | null = null;
      // candidates: right, left, above, below, diagonals, at growing distance
      for (const r of [22, 46, 74, 104]) {
        for (const [dx, dy] of [[1, 0], [-1, 0], [0.4, -1], [0.4, 1], [-0.6, -1], [-0.6, 1]]) {
          const cx = dx >= 0 ? x + dx * r : x + dx * r - it.w;
          const cy = y + dy * r - it.h / 2;
          const rect = { x: cx, y: cy, w: it.w, h: it.h };
          if (rect.x < 4 || rect.y < 4 || rect.x + rect.w > W - 4 || rect.y + rect.h > H - 4) continue;
          if (!placed.some((q) => overlaps(rect, q))) {
            best = rect;
            break;
          }
        }
        if (best) break;
      }
      best ??= { x: x + 22, y: y - it.h / 2, w: it.w, h: it.h };
      placed.push(best);
      it.el.style.transform = `translate(${best.x.toFixed(1)}px, ${best.y.toFixed(1)}px)`;
      const ex = best.x > x ? best.x : best.x + best.w;
      it.line.setAttribute('x1', x.toFixed(1));
      it.line.setAttribute('y1', y.toFixed(1));
      it.line.setAttribute('x2', ex.toFixed(1));
      it.line.setAttribute('y2', (best.y + best.h / 2).toFixed(1));
      it.dot.setAttribute('cx', x.toFixed(1));
      it.dot.setAttribute('cy', y.toFixed(1));
    }
  }
}
