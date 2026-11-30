#!/usr/bin/env node
// Local static server for docs/, mounted at /transformer-explained/ like
// GitHub Pages, so a wrong absolute link breaks locally too.
//
//   node tools/serve.mjs [--port 8765] [--root docs] [--host 127.0.0.1]
//
// Also exports startServer({root, port, basePath}) for tests and the checker.

import http from 'node:http';
import { createReadStream } from 'node:fs';
import { readdir, stat } from 'node:fs/promises';
import { dirname, extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export const DEFAULT_BASE_PATH = '/transformer-explained/';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.woff2': 'font/woff2',
  '.map': 'application/json; charset=utf-8',
};

const here = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_ROOT = resolve(here, '..', 'docs');

// GitHub Pages is case-sensitive but the Mac's file system is not: check every path segment against the
// real directory listing so that a wrong-case link is a 404 here too.
async function resolveExact(rootDir, rel) {
  let cur = rootDir;
  for (const part of rel.split('/')) {
    if (part === '') continue;
    if (part === '.' || part === '..') return null;
    const names = await readdir(cur).catch(() => null);
    if (!names || !names.includes(part)) return null;
    cur = join(cur, part);
  }
  return cur;
}

function normaliseBase(basePath) {
  let b = basePath || '/';
  if (!b.startsWith('/')) b = `/${b}`;
  if (!b.endsWith('/')) b += '/';
  return b;
}

/**
 * Start the server. port 0 picks a free port.
 * Resolves to { server, port, host, url, root, basePath, close() } where url
 * ends with the base path (for example http://127.0.0.1:8765/transformer-explained/).
 */
export function startServer({ root = DEFAULT_ROOT, port = 8765, basePath = DEFAULT_BASE_PATH, host = '127.0.0.1', urlHost } = {}) {
  const rootDir = resolve(root);
  const base = normaliseBase(basePath);

  async function respond(req, res) {
    try {
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405, { Allow: 'GET, HEAD' });
        return res.end('Method Not Allowed');
      }
      const url = new URL(req.url, 'http://x');
      let pathname;
      try { pathname = decodeURIComponent(url.pathname); } catch { pathname = null; }
      if (pathname === null || pathname.includes('\0')) {
        res.writeHead(400);
        return res.end('Bad Request');
      }
      if (pathname === '/') {
        res.writeHead(302, { Location: base + url.search });
        return res.end();
      }
      if (pathname + '/' === base) {
        res.writeHead(301, { Location: base + url.search });
        return res.end();
      }
      if (!pathname.startsWith(base)) return notFound(res);

      const rel = pathname.slice(base.length);
      let file = await resolveExact(rootDir, rel);
      if (!file || (file !== rootDir && !file.startsWith(rootDir + sep))) return notFound(res);
      let st = await stat(file).catch(() => null);
      if (st && st.isDirectory()) {
        if (!pathname.endsWith('/')) {
          res.writeHead(301, { Location: pathname + '/' + url.search });
          return res.end();
        }
        file = await resolveExact(file, 'index.html');
        st = file ? await stat(file).catch(() => null) : null;
      }
      if (!st || !st.isFile()) return notFound(res);

      res.writeHead(200, {
        'Content-Type': MIME[extname(file).toLowerCase()] || 'application/octet-stream',
        'Content-Length': st.size,
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
      });
      if (req.method === 'HEAD') return res.end();
      createReadStream(file).on('error', () => res.destroy()).pipe(res);
    } catch (e) {
      res.writeHead(500);
      res.end('Server error');
    }
  }

  function notFound(res) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' });
    res.end('Not found');
  }

  const server = http.createServer((req, res) => { respond(req, res); });
  return new Promise((resolvePromise, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => {
      server.off('error', reject);
      const actual = server.address().port;
      resolvePromise({
        server,
        port: actual,
        host,
        root: rootDir,
        basePath: base,
        url: `http://${urlHost || host}:${actual}${base}`,
        close: () => new Promise((r) => {
          server.close(() => r());
          server.closeAllConnections();
        }),
      });
    });
  });
}

function parseArgs(argv) {
  const o = { port: 8765, root: DEFAULT_ROOT, host: '127.0.0.1', basePath: DEFAULT_BASE_PATH };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const val = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} needs a value`);
      return argv[++i];
    };
    if (a === '--port') o.port = Number(val());
    else if (a.startsWith('--port=')) o.port = Number(a.slice(7));
    else if (a === '--root') o.root = resolve(val());
    else if (a.startsWith('--root=')) o.root = resolve(a.slice(7));
    else if (a === '--host') o.host = val();
    else if (a === '--base') o.basePath = val();
    else if (a === '-h' || a === '--help') o.help = true;
    else throw new Error(`unknown argument ${a}`);
  }
  if (!Number.isInteger(o.port) || o.port < 0 || o.port > 65535) throw new Error('--port must be 0..65535');
  return o;
}

const USAGE = `Usage: node tools/serve.mjs [--port 8765] [--root docs] [--host 127.0.0.1] [--base /transformer-explained/]
Serves --root at the base path (and redirects / to it).`;

async function main() {
  let o;
  try { o = parseArgs(process.argv.slice(2)); } catch (e) {
    console.error(`${e.message}\n${USAGE}`);
    process.exit(2);
  }
  if (o.help) { console.log(USAGE); return; }
  const s = await startServer({ ...o, urlHost: o.host === '127.0.0.1' ? 'localhost' : o.host }).catch((e) => {
    console.error(e.code === 'EADDRINUSE' ? `Port ${o.port} is already in use.` : e.message);
    process.exit(1);
  });
  console.log(`Serving ${s.root}\n${s.url}`);
  console.log('Press Ctrl-C to stop.');
  let stopping = false;
  const stop = async () => {
    if (stopping) return;
    stopping = true;
    await s.close();
    process.exit(0);
  };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
