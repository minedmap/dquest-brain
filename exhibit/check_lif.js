// Runs the exhibit's in-browser LIF (sim-worker.js) in Node on the built data and prints the numbers that the
// repo's verify/ records: MN9 under sugar, bitter spread, persistence real vs rewired, aDN under JO input.
// usage: node --max-old-space-size=4000 exhibit/check_lif.js [sugar|bitter|persist|rewired|jo] [trials]
const fs = require('fs'), zlib = require('zlib'), path = require('path');
const { LIF, decodeConnectome } = require('./sim-worker.js');
const D = path.join(__dirname, 'data') + '/';
const M = JSON.parse(fs.readFileSync(D + 'model.json')), m = M.manifest;
const b = n => zlib.gunzipSync(Buffer.from(fs.readFileSync(D + n, 'utf8'), 'base64'));
const postZ = Buffer.concat([fs.readFileSync(D + 'conn_post_a.b64.txt', 'utf8'), fs.readFileSync(D + 'conn_post_b.b64.txt', 'utf8')]
  .map(t => Buffer.from(t, 'base64')));
const con = decodeConnectome(m.N, m.E, m.n_esc, b('conn_head.b64.txt'), zlib.gunzipSync(postZ), b('conn_count.b64.txt'));
const mode = process.argv[2] || 'sugar', trials = +process.argv[3] || 5;
const persist = mode === 'persist' || mode === 'rewired';
const grp = mode === 'bitter' ? M.bitter : mode === 'jo' ? M.jo : M.sugar;
const rate = mode === 'jo' ? 220 : persist ? 200 : 150, tOff = persist ? 500 : 1000;
const lif = new LIF(m.N, con, 12345), counts = new Float64Array(m.N), inp = new Set(grp);
for (let tr = 0; tr < trials; tr++) {
  lif.reset(); if (mode === 'rewired') lif.rewire(tr + 1); else lif.real();
  lif.markInput(grp); lif.setRates(new Map(grp.map(i => [i, rate])));
  let n9 = 0, lastDown = -1;
  for (let s = 0; s < 10000; s++) {
    if (s === tOff * 10) lif.setRates(new Map());
    for (const i of lif.step()) { counts[i]++; if (i === M.mn9) n9++; if (!inp.has(i)) lastDown = s; }
  }
  console.log(`trial ${tr}: MN9 ${n9} spikes/s` + (persist ? `, persistence ${Math.max(0, lastDown / 10 - tOff).toFixed(1)} ms` : ''));
}
let resp = 0; for (let i = 0; i < m.N; i++) if (counts[i] > 0 && !inp.has(i)) resp++;
console.log(`responding downstream neurons (union over trials): ${resp}`);
if (mode === 'jo') for (const s of ['left', 'right']) console.log('aDN1/aDN2', s, M.decoder.groom[s].map(i => (counts[i] / trials).toFixed(1) + ' Hz').join(', '));
