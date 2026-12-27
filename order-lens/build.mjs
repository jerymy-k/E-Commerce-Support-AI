import { build } from 'esbuild';
import { readFile, writeFile, mkdir } from 'node:fs/promises';

await mkdir('dist', { recursive: true });
const packed = await build({
  entryPoints: ['src/page.mjs'],
  write: false,
  platform: 'browser',
  bundle: true,
  minify: true,
  target: 'es2022',
  format: 'iife',
  legalComments: 'inline',
});
const read = (file) => readFile(file, 'utf8');
const css = await read('src/styles.css');
const licenses = await Promise.all(
  [
    'node_modules/@tensorpass/aiconnect/NOTICE',
    'node_modules/@tensorpass/aiconnect/LICENSE',
    'node_modules/eventsource-parser/LICENSE',
  ].map(read),
);
const credits = licenses.join('\n').replaceAll('&', '&amp;').replaceAll('<', '&lt;');
const html = (await read('src/page.html'))
  .replace('/* styles */', () => css)
  .replace('/* bundle */', () => packed.outputFiles[0].text.replace(/<\/script/gi, '<\\/script'))
  .replace(
    '</body>',
    () => '<template id="third-party-licenses"><pre>' + credits + '</pre></template>\n</body>',
  );
await writeFile('dist/OrderLens.html', html);
