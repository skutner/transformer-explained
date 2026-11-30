import { strict as assert } from 'node:assert';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { startServer } from '../tools/serve.mjs';

// Raw request so the client does not normalise the path.
function get(port, path, method = 'GET') {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, path, method }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks).toString('utf8') }));
    });
    req.on('error', reject);
    req.end();
  });
}

describe('tools/serve.mjs', () => {
  let dir; let srv;
  before(async () => {
    dir = mkdtempSync(join(tmpdir(), 'tx-serve-'));
    mkdirSync(join(dir, 'sub'));
    writeFileSync(join(dir, 'index.html'), '<h1>home</h1>');
    writeFileSync(join(dir, 'sub', 'index.html'), '<h1>sub</h1>');
    writeFileSync(join(dir, 'a.js'), 'export default 1');
    writeFileSync(join(dir, 'a.mjs'), 'export default 2');
    writeFileSync(join(dir, 'm.webmanifest'), '{}');
    writeFileSync(join(dir, 'i.svg'), '<svg xmlns="http://www.w3.org/2000/svg"/>');
    writeFileSync(join(dir, 'd.json'), '{}');
    writeFileSync(join(dir, 't.txt'), 'x');
    writeFileSync(join(dir, 'f.woff2'), 'x');
    srv = await startServer({ root: dir, port: 0 });
  });
  after(async () => { await srv.close(); rmSync(dir, { recursive: true, force: true }); });

  test('port 0 picks a free port and the URL carries the base path', () => {
    assert.ok(srv.port > 0);
    assert.equal(srv.url, `http://127.0.0.1:${srv.port}/transformer-explained/`);
  });

  test('serves files under the base path with the right MIME types', async () => {
    const base = '/transformer-explained/';
    const want = {
      '': 'text/html', 'a.js': 'text/javascript', 'a.mjs': 'text/javascript', 'm.webmanifest': 'application/manifest+json',
      'i.svg': 'image/svg+xml', 'd.json': 'application/json', 't.txt': 'text/plain', 'f.woff2': 'font/woff2',
    };
    for (const [file, type] of Object.entries(want)) {
      const r = await get(srv.port, base + file);
      assert.equal(r.status, 200, file);
      assert.ok(r.headers['content-type'].startsWith(type), `${file}: ${r.headers['content-type']}`);
    }
  });

  test('directories map to index.html, with a redirect for a missing trailing slash', async () => {
    const r = await get(srv.port, '/transformer-explained/sub/');
    assert.equal(r.status, 200);
    assert.equal(r.body, '<h1>sub</h1>');
    const redir = await get(srv.port, '/transformer-explained/sub');
    assert.equal(redir.status, 301);
    assert.equal(redir.headers.location, '/transformer-explained/sub/');
  });

  test('/ and the base path without a slash redirect to the base path', async () => {
    const r = await get(srv.port, '/');
    assert.equal(r.status, 302);
    assert.equal(r.headers.location, '/transformer-explained/');
    const r2 = await get(srv.port, '/transformer-explained');
    assert.equal(r2.status, 301);
    assert.equal(r2.headers.location, '/transformer-explained/');
  });

  test('404 for missing files, for paths outside the base path, and for traversal', async () => {
    assert.equal((await get(srv.port, '/transformer-explained/nope.html')).status, 404);
    assert.equal((await get(srv.port, '/a.js')).status, 404); // root-absolute link must break locally
    assert.equal((await get(srv.port, '/transformer-explained/%2e%2e/%2e%2e/etc/hosts')).status, 404);
    assert.equal((await get(srv.port, '/transformer-explained/..%2fpackage.json')).status, 404);
  });

  test('paths are case-sensitive, like GitHub Pages, even on a case-insensitive file system', async () => {
    const base = '/transformer-explained/';
    assert.equal((await get(srv.port, `${base}a.js`)).status, 200);
    for (const wrong of ['A.js', 'a.JS', 'Sub/', 'SUB/index.html', 'sub/INDEX.html', 'sub/Index.html']) {
      assert.equal((await get(srv.port, base + wrong)).status, 404, wrong);
    }
    assert.equal((await get(srv.port, `${base}sub/`)).status, 200);
    assert.equal((await get(srv.port, `${base}sub/index.html`)).status, 200);
  });

  test('query strings are ignored and HEAD has no body', async () => {
    assert.equal((await get(srv.port, '/transformer-explained/a.js?x=1')).status, 200);
    const h = await get(srv.port, '/transformer-explained/a.js', 'HEAD');
    assert.equal(h.status, 200);
    assert.equal(h.body, '');
  });

  test('POST is refused', async () => {
    assert.equal((await get(srv.port, '/transformer-explained/a.js', 'POST')).status, 405);
  });
});
