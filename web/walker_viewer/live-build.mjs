import {build} from 'esbuild';
import {readFile, mkdir, copyFile} from 'node:fs/promises';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const deploy = join(root, '../../src/fastwam/deploy/viewer_static');
const [threeLicense, urdfLicense] = await Promise.all([
  readFile(join(root, 'node_modules/three/LICENSE'), 'utf8'),
  readFile(join(root, 'live-urdf.LICENSE'), 'utf8'),
]);
const banner = `/*!\nThird-party licenses (bundled, unmodified dependencies).\n${threeLicense}\n${urdfLicense}\n*/`;
for (const [entry, directory, html, css] of [
  ['app.js', join(root, 'dist'), 'index.html', 'styles.css'],
  ['live.js', deploy, 'live.html', 'live-styles.css'],
]) {
  await mkdir(directory, {recursive: true});
  await build({
    absWorkingDir: root, entryPoints: [entry], bundle: true, format: 'esm', target: ['es2022'],
    outfile: join(directory, 'app.js'), legalComments: 'inline', banner: {js: banner},
  });
  await copyFile(join(root, html), join(directory, 'index.html'));
  await copyFile(join(root, css), join(directory, 'styles.css'));
}
// Refuse accidental control-network dependencies or CDN additions in the live source.
const liveBundle = await readFile(join(deploy, 'app.js'), 'utf8');
if (/new WebSocket\(/.test(liveBundle)) throw new Error('Live viewer must not connect a WebSocket');
console.log('Built offline dist/ and packaged live viewer_static/ (licenses inline).');
