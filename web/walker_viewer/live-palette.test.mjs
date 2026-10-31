import test from 'node:test';
import assert from 'node:assert/strict';
import {palette, series} from './live-palette.js';

const rgb = hex => hex.match(/[a-f\d]{2}/gi).map(v => parseInt(v, 16) / 255);
const linear = rgb => rgb.map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4);
const luminance = color => linear(rgb(color)).reduce((sum, v, i) => sum + v * [.2126, .7152, .0722][i], 0);
const contrast = (a, b) => (Math.max(luminance(a), luminance(b)) + .05) / (Math.min(luminance(a), luminance(b)) + .05);
// Machado et al., 2009, full severity, applied to linear sRGB.
const cvd = {
  deuteranopia: [[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.01182, .04294, .968881]],
  protanopia: [[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]],
};
function lab(values) {
  const [x, y, z] = [[.4124564, .3575761, .1804375], [.2126729, .7151522, .072175], [.0193339, .119192, .9503041]]
    .map((row, i) => row.reduce((sum, c, j) => sum + c * values[j], 0) / [.95047, 1, 1.08883][i])
    .map(v => v > .008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}
const simulate = (color, matrix) => lab(matrix.map(row => Math.max(0, Math.min(1, row.reduce((s, c, i) => s + c * linear(rgb(color))[i], 0)))));
for (const [theme, colors] of Object.entries(palette)) {
  test(`${theme}: marks reach WCAG 3:1; text reaches 4.5:1`, () => {
    for (const key of [...Object.keys(series), 'warning', 'danger']) {
      for (const bg of ['surface', 'background']) assert.ok(contrast(colors[key], colors[bg]) >= 3, `${key}/${bg}: ${contrast(colors[key], colors[bg])}`);
    }
    for (const key of ['text', 'muted']) assert.ok(contrast(colors[key], colors.surface) >= 4.5, `${key} contrast`);
  });
  for (const [kind, matrix] of Object.entries(cvd)) test(`${theme}: ${kind} pairwise distinction`, () => {
    const keys = Object.keys(series);
    for (let i = 0; i < keys.length; i++) for (let j = i + 1; j < keys.length; j++) {
      const a = simulate(colors[keys[i]], matrix), b = simulate(colors[keys[j]], matrix);
      const delta = Math.hypot(...a.map((v, k) => v - b[k]));
      assert.ok(delta >= 12, `${keys[i]}/${keys[j]} ΔE76=${delta.toFixed(2)} < 12`);
      assert.notDeepEqual(series[keys[i]].dash, series[keys[j]].dash, 'Every series also has a unique line pattern');
    }
  });
}
