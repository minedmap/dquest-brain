// Viewer performance on this machine: times synchronous frames with window.__viz.bench (see main.ts).
// usage: node bench.mjs [url] [w] [h] [backend] [n]
import { chromium } from 'playwright';
const [url = 'http://localhost:5173/', w = '1600', h = '900', backend = 'llvmpipe', n = '20'] = process.argv.slice(2);
const args = backend === 'swiftshader' ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']
  : ['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'];
const browser = await chromium.launch({ args });
const page = await browser.newPage({ viewport: { width: +w, height: +h } });
await page.goto(url);
await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await page.waitForTimeout(3000);
const r = await page.evaluate((k) => window.__viz.bench(k), +n);
console.log(JSON.stringify({ url, backend, ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, Math.round(v * 10) / 10])) }));
await browser.close();
