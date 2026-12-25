// Serves web/ and guest/gles/ops.txt, runs the tests in Chrome and prints the results.
// Usage: node web/gpu/test/run.mjs [--serve] [--only text]      CHROME=<path> selects another browser, N42_WASM=<path> another build of the emulator.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../../', import.meta.url)), args = process.argv.slice(2);
const only = args.includes('--only') ? args[args.indexOf('--only') + 1] : '';
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.txt': 'text/plain' };
let done;
const report = new Promise((r) => { done = r; });
const server = createServer(async (req, res) => {
  const path = normalize(new URL(req.url, 'http://x').pathname);
  if (req.method === 'POST') { let body = ''; for await (const c of req) body += c; res.end(); done(JSON.parse(body)); return; }
  try {
    const file = path === '/ops.txt' ? join(root, 'guest/gles/ops.txt') : path === '/pkg/n42.wasm' && process.env.N42_WASM ? process.env.N42_WASM : join(root, 'web', path.endsWith('/') ? `${path}index.html` : path);
    const data = await readFile(file);
    res.writeHead(200, { 'Content-Type': types[extname(file)] ?? 'application/octet-stream', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cache-Control': 'no-store' });
    res.end(data);
  } catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(args.includes('--serve') ? 8090 : 0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/gpu/test/${only ? `?only=${encodeURIComponent(only)}` : ''}`;
if (args.includes('--serve')) console.log(url);
else {
  const profile = await mkdtemp(join(tmpdir(), 'n42-gpu-'));
  const chrome = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  const child = spawn(chrome, ['--headless=new', '--use-angle=metal', '--enable-gpu', '--no-first-run', '--no-default-browser-check', `--user-data-dir=${profile}`, url], { stdio: 'ignore' });
  const timer = setTimeout(() => done({ about: {}, results: [{ name: 'browser', ok: false, error: 'no result after 120 s' }] }), 120000);
  const { about, results } = await report;
  clearTimeout(timer); child.kill(); server.close();
  await new Promise((r) => child.once('exit', r)); await rm(profile, { recursive: true, force: true, maxRetries: 5 }).catch(() => {});
  console.log(JSON.stringify(about));
  for (const r of results) console.log(r.ok ? `ok   ${r.name}${r.extra ? ` ${JSON.stringify(r.extra)}` : ''}` : `FAIL ${r.name}: ${r.error}`);
  const failed = results.filter((r) => !r.ok).length;
  console.log(`${results.length - failed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
}
