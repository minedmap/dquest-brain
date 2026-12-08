// Loaders for the binaries written by viz/prepare_assets.py and viz/export_activity.py.

export interface KeyNeuron {
  name: string;
  role: string;
  color: string;
  indices: number[];
  root_ids: string[];
}

export interface Meta {
  n_neurons: number;
  n_edges: number;
  n_path_edges: number;
  top_edges: number;
  top_edges_min_synapses: number;
  synaptic_delay_ms: number;
  brain_bounds: [number[], number[]];
  bounds: [number[], number[]];
  super_classes: string[];
  super_colors: string[];
  super_counts: number[];
  cell_classes: string[];
  cell_class_colors: string[];
  nts: string[];
  nt_colors: string[];
  cell_types: string[];
  placement: Record<string, number>;
  paths_to_mn9: Record<string, { hops: number; edges: number; neurons: number }>;
  neuropil_groups: { name: string; color: string; visible: boolean }[];
  neuropils: { name: string; group: number; faces: number }[];
  key_neurons: KeyNeuron[];
  sources: Record<string, string>;
}

export interface Neurons {
  n: number;
  pos: Float32Array; // [n*3] µm
  superClass: Uint8Array;
  cellClass: Uint8Array;
  nt: Uint8Array;
  flags: Uint8Array; // 1 = placed near same class, 2 = placed at partner centroid
  cellType: Uint16Array;
  rootIds: BigUint64Array;
}

export interface Edges {
  count: number;
  pre: Uint32Array;
  post: Uint32Array;
  w: Float32Array; // signed synapse count
  flags: Uint8Array; // 1 top-N, 2 sugar->MN9 path, 4 bitter->MN9 path
}

export interface StimSpec {
  group: string;
  rate_hz: number | null;
  on_ms: number;
  off_ms: number;
  indices: number[];
}

export interface Manifest {
  name: string;
  exp_name: string;
  source: string;
  mode: 'trial' | 'mean';
  trial: number | null;
  n_trials: number;
  bin_ms: number;
  n_frames: number;
  t_total_ms: number;
  chunk_frames: number;
  chunks: { file: string; frame0: number; n_frames: number; nnz: number; bytes: number }[];
  psth: number[];
  total_spikes: number;
  active_neurons: number;
  max_value: number;
  stimulus: StimSpec[];
  raster: { indices: number[]; mn9: number };
}

export interface ActivityIndexEntry {
  name: string;
  mode: string;
  n_trials: number;
  exp_name: string;
  total_spikes: number;
  active_neurons: number;
  bytes: number;
}

async function fetchOk(url: string): Promise<Response> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}. Run viz/prepare_assets.py and viz/export_activity.py first.`);
  return r;
}
export const fetchJson = async <T>(url: string): Promise<T> => (await fetchOk(url)).json() as Promise<T>;
export const fetchBin = async (url: string): Promise<ArrayBuffer> => (await fetchOk(url)).arrayBuffer();

export async function loadStatic(base: string): Promise<{ meta: Meta; neurons: Neurons; edges: Edges }> {
  const [meta, pos, nm, nt, rid, eb] = await Promise.all([
    fetchJson<Meta>(`${base}meta.json`),
    fetchBin(`${base}neurons_pos.bin`),
    fetchBin(`${base}neurons_meta.bin`),
    fetchBin(`${base}neurons_type.bin`),
    fetchBin(`${base}root_ids.bin`),
    fetchBin(`${base}edges.bin`),
  ]);
  const n = meta.n_neurons;
  const m = new Uint8Array(nm);
  const superClass = new Uint8Array(n), cellClass = new Uint8Array(n), ntv = new Uint8Array(n), flags = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    superClass[i] = m[4 * i];
    cellClass[i] = m[4 * i + 1];
    ntv[i] = m[4 * i + 2];
    flags[i] = m[4 * i + 3];
  }
  const neurons: Neurons = {
    n, pos: new Float32Array(pos), superClass, cellClass, nt: ntv, flags,
    cellType: new Uint16Array(nt), rootIds: new BigUint64Array(rid),
  };
  const ef = new Float32Array(eb);
  const ne = ef.length / 4;
  const edges: Edges = {
    count: ne, pre: new Uint32Array(ne), post: new Uint32Array(ne), w: new Float32Array(ne), flags: new Uint8Array(ne),
  };
  for (let k = 0; k < ne; k++) {
    edges.pre[k] = ef[4 * k];
    edges.post[k] = ef[4 * k + 1];
    edges.w[k] = ef[4 * k + 2];
    edges.flags[k] = ef[4 * k + 3];
  }
  return { meta, neurons, edges };
}

interface Chunk {
  frame0: number;
  nFrames: number;
  offs: Uint32Array;
  idx: Uint32Array;
  val: Uint8Array;
}

/** Streams the per-frame sparse spike chunks of one export; chunks arrive in order of need. */
export class ActivityStream {
  readonly chunks: (Chunk | null)[];
  loaded = 0;
  onChunk: ((k: number) => void) | null = null;
  private pending = new Map<number, Promise<void>>();

  constructor(readonly base: string, readonly manifest: Manifest) {
    this.chunks = manifest.chunks.map(() => null);
  }

  chunkOf(frame: number): number {
    return Math.floor(frame / this.manifest.chunk_frames);
  }

  ready(frame: number): boolean {
    return this.chunks[this.chunkOf(frame)] !== null;
  }

  load(k: number): Promise<void> {
    if (k < 0 || k >= this.chunks.length || this.chunks[k]) return Promise.resolve();
    let p = this.pending.get(k);
    if (!p) {
      const c = this.manifest.chunks[k];
      p = fetchBin(`${this.base}${c.file}`).then((buf) => {
        const n = new Uint32Array(buf, 0, 1)[0];
        const offs = new Uint32Array(buf, 4, n + 1);
        const nnz = offs[n];
        const idx = new Uint32Array(buf, 4 + (n + 1) * 4, nnz);
        const val = new Uint8Array(buf, 4 + (n + 1) * 4 + nnz * 4, nnz);
        this.chunks[k] = { frame0: c.frame0, nFrames: n, offs, idx, val };
        this.loaded++;
        this.onChunk?.(k);
      });
      this.pending.set(k, p);
    }
    return p;
  }

  /** Load the chunk holding `frame` first, then the ones after it, then the rest. */
  async stream(fromFrame = 0): Promise<void> {
    const k0 = this.chunkOf(fromFrame);
    const order = [...this.chunks.keys()].sort((a, b) => ((a - k0 + 1e6) % this.chunks.length) - ((b - k0 + 1e6) % this.chunks.length));
    for (const k of order) await this.load(k);
  }

  loadAll(): Promise<void> {
    return Promise.all(this.chunks.map((_, k) => this.load(k))).then(() => undefined);
  }

  /** Calls fn(neuron, value) for every entry of `frame`; returns false if the frame is not loaded yet. */
  forEach(frame: number, fn: (i: number, v: number) => void): boolean {
    const c = this.chunks[this.chunkOf(frame)];
    if (!c) return false;
    const f = frame - c.frame0;
    for (let e = c.offs[f]; e < c.offs[f + 1]; e++) fn(c.idx[e], c.val[e]);
    return true;
  }
}
