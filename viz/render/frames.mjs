// Render selected frames of the deterministic render mode to PNGs (visual checks).
// usage: node frames.mjs "<query: exp=...&speed=0.1&...>" out/prefix 0,60,300 [w] [h]
import { chromium } from 'playwright';
const [query, prefix, list, w = '1920', h = '1080', base = 'http://localhost:5173/'] = process.argv.slice(2);
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: +w, height: +h } });
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
page.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
await page.goto(`${base}?render=1&w=${w}&h=${h}&${query}`);
await page.waitForSelector('body[data-ready="1"]', { timeout: 180000 });
for (const n of list.split(',').map(Number)) {
  const r = await page.evaluate((k) => window.__viz.renderFrame(k), n);
  await page.screenshot({ path: `${prefix}_${n}.png` });
  console.log(n, JSON.stringify(r));
}
if (errs.length) console.log('errors:', errs.slice(0, 5));
await browser.close();
