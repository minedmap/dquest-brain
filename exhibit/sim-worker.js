/* dquest-brain exhibit: whole-brain Drosophila LIF (Shiu et al. 2024, FlyWire 630) running in the browser.
 * Port of viz/embodied/lif.py (ShiuLIF), which is spike-identical to the Brian2 model for identical inputs.
 * Same parameters and per-step order: groups -> thresholds -> synapses -> resets. Exact (linear) integration of
 *   dv/dt = (v_0 - v + g)/t_mbr,  dg/dt = -g/tau  for non-refractory neurons;
 * synaptic and Poisson input to refractory neurons is discarded; spikes arrive t_dly later.
 * Only the random numbers differ (Poisson input draws), so trials match statistically, not spike for spike. */
'use strict';
const P = { v0: -52.0, vrst: -52.0, vth: -45.0, tmbr: 20.0, tau: 5.0, trfc: 2.2, tdly: 1.8, wsyn: 0.275, fpoi: 250.0, dt: 0.1 };

function sfc32(a, b, c, d) {
  return function () {
    a |= 0; b |= 0; c |= 0; d |= 0;
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0; a = b ^ (b >>> 9); b = (c + (c << 3)) | 0; c = (c << 21) | (c >>> 11); c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
}
function rngFrom(seed) { const r = sfc32(0x9e3779b9, 0x243f6a88, 0xb7e15162, seed >>> 0); for (let i = 0; i < 20; i++) r(); return r; }

/* Decode the connectome: head = [deg Int32 N][sign Uint8 N][escIdx Int32 k][escVal Uint16 k], post = varint deltas
 * (rows sorted by pre, posts ascending in a row; first entry absolute), count = Uint8 (255 = see escape list). */
function decodeConnectome(N, E, nEsc, head, postBytes, countBytes) {
  const hb = head.buffer.slice(head.byteOffset, head.byteOffset + head.byteLength);
  const deg = new Int32Array(hb, 0, N);
  const sign = new Uint8Array(hb, 4 * N, N);
  const escIdx = new Int32Array(hb.slice(5 * N, 5 * N + 4 * nEsc));
  const escVal = new Uint16Array(hb.slice(5 * N + 4 * nEsc, 5 * N + 6 * nEsc));
  const indptr = new Int32Array(N + 1);
  for (let i = 0; i < N; i++) indptr[i + 1] = indptr[i] + deg[i];
  if (indptr[N] !== E) throw new Error('edge count mismatch');
  const post = new Int32Array(E);
  let p = 0;
  for (let i = 0; i < N; i++) {
    let prev = 0;
    for (let e = indptr[i], end = indptr[i + 1], k = 0; e < end; e++, k++) {
      let x = 0, shift = 0, b;
      do { b = postBytes[p++]; x |= (b & 127) << shift; shift += 7; } while (b & 128);
      prev = k === 0 ? x : prev + x;
      post[e] = prev;
    }
  }
  const count = new Uint16Array(E);
  for (let e = 0; e < E; e++) count[e] = countBytes[e];
  for (let k = 0; k < nEsc; k++) count[escIdx[k]] = escVal[k];
  return { indptr, post, count, sign: new Uint8Array(sign) };
}

class LIF {
  constructor(N, con, seed = 1) {
    this.N = N;
    this.indptr = con.indptr; this.postReal = con.post; this.post = con.post; this.count = con.count;
    this.wpre = new Float64Array(N);
    for (let i = 0; i < N; i++) this.wpre[i] = (con.sign[i] ? 1 : -1) * P.wsyn;
    this.ag = Math.exp(-P.dt / P.tau);
    this.av = Math.exp(-P.dt / P.tmbr);
    this.avg = P.tau / (P.tau - P.tmbr) * (this.ag - this.av);
    this.delay = Math.round(P.tdly / P.dt);
    this.rfcDefault = Math.round(P.trfc / P.dt);
    this.wpoi = P.wsyn * P.fpoi;
    this.v = new Float64Array(N); this.g = new Float64Array(N);
    this.last = new Int32Array(N); this.rfc = new Int32Array(N);
    this.touched = new Uint8Array(N); this.tl = new Int32Array(N);
    this.spkBuf = new Int32Array(N);
    this.poiRate = new Float64Array(N);     // Hz per neuron (0 = no input)
    this.poiList = new Int32Array(0);
    this.rng = rngFrom(seed);
    this.reset();
  }
  reset() {
    this.v.fill(P.v0); this.g.fill(0); this.last.fill(-1000000000); this.rfc.fill(this.rfcDefault);
    this.touched.fill(0); this.nT = 0;
    this.queue = []; for (let i = 0; i < this.delay; i++) this.queue.push(new Int32Array(0));
    this.n = 0;
    this.poiRate.fill(0); this.poiList = new Int32Array(0);
  }
  /* rfc = 0 for Poisson targets (as the model does for stimulated neurons); they keep it until reset */
  markInput(idx) { for (const i of idx) this.rfc[i] = 0; }
  setRates(rateByNeuron) {       // Map neuron -> Hz
    for (const i of this.poiList) this.poiRate[i] = 0;
    const list = [];
    for (const [i, r] of rateByNeuron) if (r > 0) { this.poiRate[i] = r; list.push(i); }
    list.sort((a, b) => a - b);
    this.poiList = Int32Array.from(list);
  }
  touch(i) { if (!this.touched[i]) { this.touched[i] = 1; this.tl[this.nT++] = i; } }
  step() {
    const n = this.n, v = this.v, g = this.g, last = this.last, rfc = this.rfc, tl = this.tl, nT = this.nT;
    const av = this.av, ag = this.ag, avg = this.avg, v0 = P.v0, vth = P.vth;
    const spk = this.spkBuf; let ns = 0;
    // groups + thresholds (touched neurons only: all others sit exactly at the rest fixed point)
    for (let k = 0; k < nT; k++) {
      const i = tl[k];
      if (n - last[i] >= rfc[i]) {
        const vi = v0 + (v[i] - v0) * av + g[i] * avg;
        v[i] = vi; g[i] *= ag;
        if (vi > vth) spk[ns++] = i;
      }
    }
    for (let k = 0; k < ns; k++) last[spk[k]] = n;
    // synapses: deliver spikes emitted `delay` steps ago; input to refractory neurons is dropped
    const slot = n % this.delay;
    const arr = this.queue[slot];
    const ip = this.indptr, post = this.post, cnt = this.count, wpre = this.wpre;
    for (let a = 0; a < arr.length; a++) {
      const pre = arr[a], w = wpre[pre];
      for (let e = ip[pre], end = ip[pre + 1]; e < end; e++) {
        const j = post[e];
        if (last[j] !== n && n - last[j] >= rfc[j]) g[j] += cnt[e] * w;
        this.touch(j);
      }
    }
    this.queue[slot] = spk.slice(0, ns);
    // Poisson input: v += w_syn * f_poi with probability rate * dt
    const pl = this.poiList, pr = this.poiRate, rng = this.rng, wpoi = this.wpoi, k1 = P.dt * 1e-3;
    for (let k = 0; k < pl.length; k++) {
      const j = pl[k];
      if (rng() < pr[j] * k1) {
        if (last[j] !== n && n - last[j] >= rfc[j]) v[j] += wpoi;
        this.touch(j);
      }
    }
    // resets
    for (let k = 0; k < ns; k++) { const i = spk[k]; v[i] = P.vrst; g[i] = 0; }
    this.n++;
    return this.queue[slot];
  }
  /* degree-preserving random rewiring (persist_sim.py rule: permute the postsynaptic column over all rows; every
   * neuron keeps its in- and out-degree, every row keeps its weight and sign). Own RNG, so not numpy's seed 1. */
  rewire(seed) {
    if (!this.postRewired || this.rewireSeed !== seed) {
      const p = Int32Array.from(this.postReal);
      const r = rngFrom(seed * 7919 + 17);
      for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = p[i]; p[i] = p[j]; p[j] = t; }
      this.postRewired = p; this.rewireSeed = seed;
    }
    this.post = this.postRewired;
  }
  real() { this.post = this.postReal; }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { LIF, P, decodeConnectome, rngFrom };
} else {
  /* ---------------------------------------------------------------- worker side */
  let lif = null, gen = 0, running = false, speed = 0.25, stims = [], nextStimId = 1, base = null;
  const post = (m, t) => self.postMessage(m, t || []);

  function b64(str) {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(str.trim());
    const bin = atob(str.trim()); const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  async function gunzip(buf) {
    if (!(buf[0] === 0x1f && buf[1] === 0x8b)) return buf;
    const ds = new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip')));
    return new Uint8Array(await ds.arrayBuffer());
  }
  /* data files are base64 text of gzip bytes (the host serves text, not raw binary) */
  async function fetchB64(url, label, expect) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(url + ': HTTP ' + res.status);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let text = '', got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      text += dec.decode(value, { stream: true }); got += value.length;
      post({ type: 'progress', label, got: Math.min(got, expect), total: expect });
    }
    text += dec.decode();
    return b64(text);
  }

  async function load(baseUrl, manifest) {
    base = baseUrl;
    const s = manifest.sizes, f = n => fetchB64(base + 'data/' + n, n, s[n]);
    const [head, pa, pb, countZ] = await Promise.all([f('conn_head.b64.txt'), f('conn_post_a.b64.txt'), f('conn_post_b.b64.txt'), f('conn_count.b64.txt')]);
    post({ type: 'progress', label: 'decode', got: 1, total: 1 });
    const postZ = new Uint8Array(pa.length + pb.length); postZ.set(pa, 0); postZ.set(pb, pa.length);
    const [h, p, c] = await Promise.all([gunzip(head), gunzip(postZ), gunzip(countZ)]);
    const con = decodeConnectome(manifest.N, manifest.E, manifest.n_esc, h, p, c);
    lif = new LIF(manifest.N, con, (Date.now() & 0xffffff) | 1);
    post({ type: 'ready', N: manifest.N, E: manifest.E });
  }

  function currentRates(tms) {
    const m = new Map();
    for (const s of stims) {
      if (tms < s.on || (s.off != null && tms >= s.off)) continue;
      for (const i of s.idx) m.set(i, (m.get(i) || 0) + s.rate);
    }
    return m;
  }

  let lastRateKey = '';
  function applyRates(tms) {
    const active = stims.filter(s => tms >= s.on && (s.off == null || tms < s.off));
    const key = active.map(s => s.id + ':' + s.rate).join(',');
    if (key !== lastRateKey) { lif.setRates(currentRates(tms)); lastRateKey = key; }
  }

  /* run: advance the model in real time x speed; send 1 ms frames of spikes */
  let wall0 = 0, sim0 = 0, timer = null, stopAt = null;
  function loop() {
    if (!running) return;
    const now = performance.now();
    const targetMs = sim0 + (now - wall0) * speed;
    let tms = lif.n * P.dt;
    const t0 = performance.now();
    const frames = [];
    while (tms < targetMs && performance.now() - t0 < 30) {
      // one 1-ms frame = 10 steps
      const fs = [];
      for (let k = 0; k < 10; k++) {
        applyRates(tms);
        const s = lif.step();
        // the step returns the spikes emitted this step (stored in the delivery queue)
        for (let q = 0; q < s.length; q++) fs.push(s[q]);
        tms = lif.n * P.dt;
      }
      frames.push({ t: tms, spikes: Int32Array.from(fs) });
      if (stopAt != null && tms >= stopAt) { running = false; break; }
    }
    if (frames.length) {
      const tot = frames.reduce((a, f) => a + f.spikes.length, 0);
      const flat = new Int32Array(tot), offs = new Int32Array(frames.length + 1), ts = new Float64Array(frames.length);
      let o = 0;
      frames.forEach((f, i) => { flat.set(f.spikes, o); o += f.spikes.length; offs[i + 1] = o; ts[i] = f.t; });
      post({ type: 'frames', gen, t: ts, offs, spikes: flat, touched: lif.nT, behind: targetMs - tms, running }, [flat.buffer, offs.buffer, ts.buffer]);
    }
    if (targetMs - tms > 300) { sim0 = tms; wall0 = performance.now(); }   // CPU can't keep up: don't pile up debt
    timer = setTimeout(loop, 0);
  }

  self.onmessage = async (ev) => {
    const m = ev.data;
    try {
      if (m.cmd === 'load') await load(m.base, m.manifest);
      else if (!lif) return;
      else if (m.cmd === 'reset') {
        running = false; clearTimeout(timer); stims = []; lastRateKey = ''; stopAt = null; gen = m.gen;
        lif.reset();
        if (m.rewired) lif.rewire(m.rewireSeed || 1); else lif.real();
        post({ type: 'reset', rewired: !!m.rewired });
      } else if (m.cmd === 'stim') {
        // {idx, rate, on (ms, relative to now if rel), dur}
        const now = lif.n * P.dt;
        const on = m.at != null ? m.at : now;
        const s = { id: nextStimId++, idx: Int32Array.from(m.idx), rate: m.rate, on, off: m.dur ? on + m.dur : null, name: m.name };
        lif.markInput(s.idx);
        stims.push(s); lastRateKey = '';
        post({ type: 'stim', id: s.id, name: s.name, on: s.on, off: s.off });
      } else if (m.cmd === 'stopStims') {
        const now = lif.n * P.dt;
        for (const s of stims) if (s.off == null || s.off > now) s.off = Math.max(now, s.on);
        lastRateKey = '';
      } else if (m.cmd === 'run') {
        speed = m.speed ?? speed; stopAt = m.until ?? null;
        if (!running) { running = true; wall0 = performance.now(); sim0 = lif.n * P.dt; loop(); }
      } else if (m.cmd === 'pause') { running = false; clearTimeout(timer); }
      else if (m.cmd === 'speed') { speed = m.speed; wall0 = performance.now(); sim0 = lif.n * P.dt; }
    } catch (e) { post({ type: 'error', msg: String(e && e.message || e) }); }
  };
}
