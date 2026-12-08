// Screenshot the viewer (interactive mode) after it has played for a while; prints console errors and HUD fps.
// usage: node screenshot.mjs [url] [out.png] [wait_ms] [width] [height] [backend: llvmpipe|swiftshader]
import { chromium } from 'playwright';

const [url = 'http://localhost:5173/', out = 'out/screenshot.png', wait = '6000', w = '1600', h = '900', backend = 'llvmpipe'] =
  process.argv.slice(2);
const args = backend === 'swiftshader'
  ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']
  : ['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'];
const browser = await chromium.launch({ args: [...args, ...(process.env.CHROME_ARGS ? process.env.CHROME_ARGS.split(' ') : [])] });
const page = await browser.newPage({ viewport: { width: +w, height: +h } });
const logs = [];
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && logs.push(`${m.type()}: ${m.text()}`));
page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
await page.goto(url);
await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await page.waitForTimeout(+wait);
const hud = await page.evaluate(() => ({
  t: document.getElementById('t')?.textContent, active: document.getElementById('active')?.textContent,
  fps: document.getElementById('fps')?.textContent, stim: document.getElementById('stim')?.textContent,
}));
await page.screenshot({ path: out });
console.log(JSON.stringify({ out, hud, logs: logs.slice(0, 20) }, null, 1));
await browser.close();
