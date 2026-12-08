// Drive the live page: click a group label, inspect a neuron, screenshot (needs viz/live/server.py and npm run dev).
import { chromium } from 'playwright';
const [url = 'http://localhost:5173/live.html', out = 'out/live.png', label = 'Sugar GRNs', inspect = '127193'] = process.argv.slice(2);
const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
const errs = [];
p.on('pageerror', (e) => errs.push(e.message));
await p.goto(url);
await p.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await p.waitForFunction(() => document.getElementById('conn').textContent.startsWith('connected'), null, { timeout: 60000 });
await p.waitForTimeout(3000);
await p.locator('.nlabel', { hasText: label }).first().click();
await p.waitForTimeout(8000);
await p.evaluate((i) => window.__live.inspect(Number(i)), inspect);
await p.waitForTimeout(4000);
const hud = await p.evaluate(() => ({ t: document.getElementById('t').textContent, rtf: document.getElementById('rtf').textContent,
  active: document.getElementById('active').textContent, stims: document.getElementById('stims').textContent,
  inspector: document.getElementById('pick').hidden ? null : document.getElementById('pick').innerText.slice(0, 200) }));
await p.screenshot({ path: out });
console.log(JSON.stringify({ hud, errs }, null, 1));
await b.close();
