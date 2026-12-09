// Deterministic offline render of the connectome viewer -> mp4.
//
// Starts the Vite dev server of viz/web (unless --url is given), opens the viewer in headless Chromium in
// render mode (?render=1: sim time and camera are functions of the frame number, never of the wall clock),
// screenshots every frame and pipes the PNGs into ffmpeg (libx264, yuv420p).
//
// usage: node render.mjs [--exp sugar_n30_trial0] [--speed 0.1] [--fps 60] [--w 1920] [--h 1080]
//                        [--t0 0] [--t1 <end of trial>] [--orbit 6 (deg per video s)] [--az0 -30] [--elev 12] [--dist 1250 (µm)]
//                        [--out out/brain_only.mp4] [--frames-dir dir (also keep PNGs)] [--max-frames N]
//                        [--backend llvmpipe|swiftshader] [--url http://localhost:5173/] [--extra "k=v&k=v"]
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const HERE = dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const opt = (k, d) => {
  const i = argv.indexOf(`--${k}`);
  return i >= 0 ? argv[i + 1] : d;
};
const o = {
  exp: opt('exp', 'sugar_n30_trial0'), speed: +opt('speed', 0.1), fps: +opt('fps', 60), w: +opt('w', 1920), h: +opt('h', 1080),
  t0: +opt('t0', 0), t1: +opt('t1', -1), orbit: +opt('orbit', 6), az0: +opt('az0', -30), elev: +opt('elev', 12), dist: +opt('dist', 1250),
  out: resolve(HERE, opt('out', 'out/brain_only.mp4')), framesDir: opt('frames-dir', ''), maxFrames: +opt('max-frames', 0),
  backend: opt('backend', 'llvmpipe'), url: opt('url', ''), extra: opt('extra', ''), crf: opt('crf', '18'),
};

async function startVite() {
  const port = 5190 + Math.floor(Math.random() * 50);
  const web = resolve(HERE, '../web');
  const p = spawn(process.execPath, [resolve(web, 'node_modules/vite/bin/vite.js'), '--config', 'vite.render.config.ts', '--port', String(port), '--strictPort', '--bypass-lock'],
    { cwd: web, stdio: ['ignore', 'pipe', 'pipe'] });
  await new Promise((ok, fail) => {
    const t = setTimeout(() => fail(new Error('vite did not start')), 60000);
    const poll = setInterval(() => fetch(`http://localhost:${port}/`).then((r) => r.ok && (clearInterval(poll), clearTimeout(t), ok()), () => {}), 300);
    p.stdout.on('data', () => {});
    let err = '';
    p.stderr.on('data', (d) => (err += d));
    p.on('exit', (c) => fail(new Error(`vite exited ${c}: ${err}`)));
  });
  return { proc: p, url: `http://localhost:${port}/` };
}

const vite = o.url ? null : await startVite();
const base = o.url || vite.url;
const q = new URLSearchParams({
  render: '1', exp: o.exp, speed: String(o.speed), fps: String(o.fps), w: String(o.w), h: String(o.h), t0: String(o.t0),
  t1: String(o.t1), orbitSpeed: String(o.orbit), az0: String(o.az0), elev: String(o.elev), dist: String(o.dist),
});
const url = `${base}?${q}${o.extra ? `&${o.extra}` : ''}`;
const args = o.backend === 'swiftshader'
  ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']
  : ['--use-gl=angle', `--use-angle=${process.platform === 'darwin' ? 'metal' : 'gl'}`, '--ignore-gpu-blocklist'];
const browser = await chromium.launch({ args });
const page = await browser.newPage({ viewport: { width: o.w, height: o.h }, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
await page.goto(url);
await page.waitForSelector('body[data-ready="1"]', { timeout: 300000 });
const renderer = await page.evaluate(() => {
  const gl = document.querySelector('canvas').getContext('webgl2');
  const d = gl.getExtension('WEBGL_debug_renderer_info');
  return d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
});
let frames = await page.evaluate(() => window.__viz.frames());
if (o.maxFrames) frames = Math.min(frames, o.maxFrames);
const info = await page.evaluate(() => window.__viz.info());
console.log(`render ${o.exp}: ${frames} frames @ ${o.fps} fps, ${o.w}x${o.h}, speed ${o.speed}x, WebGL: ${renderer}`);

mkdirSync(dirname(o.out), { recursive: true });
if (o.framesDir) mkdirSync(resolve(HERE, o.framesDir), { recursive: true });
const ff = spawn('ffmpeg', ['-y', '-hide_banner', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(o.fps), '-c:v', 'png',
  '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', o.crf, '-pix_fmt', 'yuv420p', '-movflags', '+faststart', o.out],
{ stdio: ['pipe', 'inherit', 'inherit'] });
const ffDone = new Promise((ok, fail) => ff.on('exit', (c) => (c === 0 ? ok() : fail(new Error(`ffmpeg exit ${c}`)))));

const t0 = Date.now();
const log = [];
for (let n = 0; n < frames; n++) {
  const r = await page.evaluate((k) => window.__viz.renderFrame(k), n);
  const png = await page.screenshot({ type: 'png' });
  if (o.framesDir) writeFileSync(resolve(HERE, o.framesDir, `f${String(n).padStart(5, '0')}.png`), png);
  if (!ff.stdin.write(png)) await new Promise((ok) => ff.stdin.once('drain', ok));
  log.push({ n, ...r });
  if (n % 30 === 0 || n === frames - 1) {
    const s = (Date.now() - t0) / 1000;
    console.log(`  frame ${n + 1}/${frames}  t=${r.t.toFixed(1)} ms  active=${r.active}  ${(s / (n + 1)).toFixed(2)} s/frame`);
  }
}
ff.stdin.end();
await ffDone;
await browser.close();
vite?.proc.kill();
writeFileSync(o.out.replace(/\.mp4$/, '.json'), JSON.stringify({ options: o, url, renderer, info, errors, frames: log }, null, 0));
console.log(`wrote ${o.out} in ${((Date.now() - t0) / 1000).toFixed(0)} s${errors.length ? `; page errors: ${errors.slice(0, 3).join(' | ')}` : ''}`);
process.exit(errors.length ? 1 : 0);
