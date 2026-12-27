import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import './build.mjs';
const html = await readFile('dist/OrderLens.html');
const server = createServer((req, res) => {
  if (req.url.split('?')[0] !== '/') {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=UTF-8', 'Cache-Control': 'no-store' });
  res.end(html);
});
server.listen(4173, '127.0.0.1', () =>
  console.log('OrderLens is running at http://127.0.0.1:4173'),
);
