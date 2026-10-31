import {palette, series} from './live-palette.js';
import {finite, format, historyValue, HISTORY_SECONDS} from './live-model.js';
const $ = id => document.getElementById(id);
const short = {measured: '实测', model_raw: '模型原始', model_target: '接受目标', published: '已发布', sampled: '采样参考'};
export class JointChart {
  constructor(history, theme) {
    this.history = history; this.theme = theme; this.index = 0; this.active = new Set(['measured', 'model_raw', 'model_target', 'published']);
    this.cursor = null; this.now = 0; this.highlight = null; this.canvas = $('chart'); this.plot = null;
    for (const [key, item] of Object.entries(series)) {
      const label = document.createElement('label'); label.className = 'series-choice';
      const input = document.createElement('input'); input.type = 'checkbox'; input.checked = this.active.has(key); input.setAttribute('aria-label', `显示${item.label}`);
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('aria-hidden', 'true');
      const line = document.createElementNS(svg.namespaceURI, 'line');
      for (const [attr, value] of Object.entries({x1: 1, y1: 6, x2: 27, y2: 6, stroke: `var(--${key.replaceAll('_', '-')})`, 'stroke-width': 2, 'stroke-dasharray': item.dash.join(' ')})) line.setAttribute(attr, value);
      svg.append(line); label.append(input, svg, document.createTextNode(item.label)); $('series-controls').append(label);
      input.addEventListener('change', () => {
        if (input.checked && this.active.size >= 4) { input.checked = false; $('series-note').textContent = '已显示 4 条曲线。请先取消一个来源，再选择采样参考。'; return; }
        input.checked ? this.active.add(key) : this.active.delete(key); $('series-note').textContent = '最多同时显示 4 条曲线；采样参考可替换任一来源。'; this.draw(); this.table();
      });
      const highlight = value => {this.highlight = value; this.draw();};
      label.addEventListener('pointerenter', () => highlight(key)); label.addEventListener('pointerleave', () => highlight(null));
      input.addEventListener('focus', () => highlight(key)); input.addEventListener('blur', () => highlight(null));
    }
    this.canvas.addEventListener('pointermove', event => {
      if (!this.plot) return; const rect = this.canvas.getBoundingClientRect();
      this.selectTime(this.plot.start + Math.max(0, Math.min(1, (event.clientX - rect.left - this.plot.left) / this.plot.width)) * HISTORY_SECONDS);
    });
    this.canvas.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Escape'].includes(event.key)) return;
      event.preventDefault();
      const times = [...new Set(this.history.rows.filter(row => this.active.has(row.stream)).map(row => row.t))].sort((a, b) => a - b);
      if (!times.length) return;
      let value = this.cursor ?? times.at(-1);
      if (event.key === 'ArrowLeft') value = times.findLast(t => t < value - .00001) ?? times[0];
      if (event.key === 'ArrowRight') value = times.find(t => t > value + .00001) ?? times.at(-1);
      if (event.key === 'Home') value = times[0];
      if (event.key === 'End' || event.key === 'Escape') value = null;
      this.selectTime(value);
    });
    $('inspect-time').addEventListener('input', event => this.selectTime(Number(event.target.value)));
    $('history-details').addEventListener('toggle', () => this.table());
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }
  selectTime(value) { this.cursor = value; this.draw(); }
  update(now, theme, index) { this.now = now; this.theme = theme; this.index = index; this.draw(); this.table(); }
  reset() { this.cursor = null; }
  draw() {
    const canvas = this.canvas, rect = canvas.getBoundingClientRect(); if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = rect.width, h = rect.height;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
    const colors = palette[this.theme], pad = {l: 58, r: w < 600 ? 74 : 105, t: 24, b: 35};
    const start = Math.max(0, this.now - HISTORY_SECONDS), end = start + HISTORY_SECONDS;
    const rows = this.history.rows.filter(row => this.active.has(row.stream) && row.t >= start && row.t <= end);
    const values = rows.map(row => historyValue(row, this.index)).filter(finite);
    let min = 0, max = 1;
    if (values.length) { min = Infinity; max = -Infinity; for (const v of values) {min = Math.min(min, v); max = Math.max(max, v);} const spread = Math.max(.01, max - min); min -= spread * .15; max += spread * .15; }
    const x = t => pad.l + (t - start) / HISTORY_SECONDS * (w - pad.l - pad.r), y = v => h - pad.b - (v - min) / (max - min) * (h - pad.t - pad.b);
    this.plot = {start, left: pad.l, width: w - pad.l - pad.r};
    ctx.font = '12px system-ui'; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.fillStyle = colors.muted; ctx.fillText('rad', 8, 14);
    for (let i = 0; i <= 3; i++) {
      const value = min + (max - min) * i / 3, yy = y(value);
      ctx.strokeStyle = colors.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
      ctx.fillStyle = colors.muted; ctx.textAlign = 'right'; ctx.fillText(value.toFixed(3), pad.l - 8, yy + 4);
    }
    ctx.textAlign = 'center'; for (let i = 0; i <= 3; i++) ctx.fillText(`${(start + i * 20).toFixed(1)}`, x(start + i * 20), h - 12);
    ctx.textAlign = 'right'; ctx.fillText('时间 / s', w - 2, h - 12);
    const labels = [];
    for (const key of this.active) {
      const data = rows.filter(row => row.stream === key).sort((a, b) => a.t - b.t);
      ctx.globalAlpha = this.highlight && this.highlight !== key ? .25 : 1;
      ctx.strokeStyle = colors[key]; ctx.lineWidth = 2; ctx.setLineDash(series[key].dash); ctx.beginPath();
      let previous = null, last = null;
      for (const row of data) {
        const value = historyValue(row, this.index);
        if (!finite(value)) {previous = null; continue;}
        if (previous && row.t - previous.t <= 2) ctx.lineTo(x(row.t), y(value)); else ctx.moveTo(x(row.t), y(value));
        previous = row; last = {row, value};
      }
      ctx.stroke(); ctx.setLineDash([]);
      if (last) { ctx.beginPath(); ctx.arc(x(last.row.t), y(last.value), 2, 0, Math.PI * 2); ctx.fillStyle = colors[key]; ctx.fill(); labels.push({key, y: y(last.value)}); }
    }
    ctx.globalAlpha = 1;
    labels.sort((a, b) => a.y - b.y);
    labels.forEach((item, i) => { item.y = Math.max(pad.t + i * 17, Math.min(h - pad.b - (labels.length - 1 - i) * 17, item.y)); if (i) item.y = Math.max(item.y, labels[i - 1].y + 17); ctx.fillStyle = colors[item.key]; ctx.textAlign = 'left'; ctx.fillText(short[item.key], w - pad.r + 8, item.y + 4); });
    if (!values.length) {ctx.fillStyle = colors.muted; ctx.textAlign = 'center'; ctx.fillText('等待有效关节历史', w / 2, h / 2);}
    const cursor = this.cursor === null ? Math.min(this.now, end) : Math.max(start, Math.min(end, this.cursor));
    if (this.cursor !== null) {ctx.strokeStyle = colors.muted; ctx.lineWidth = 1; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(x(cursor), pad.t); ctx.lineTo(x(cursor), h - pad.b); ctx.stroke(); ctx.setLineDash([]);}
    const slider = $('inspect-time'); slider.min = String(start); slider.max = String(end); slider.value = String(cursor); slider.disabled = !rows.length;
    $('inspect-label').textContent = rows.length ? `${cursor.toFixed(3)} s${this.cursor === null ? ' · 跟随最新' : ''}` : '无历史数据';
    $('exact-values').replaceChildren();
    for (const key of this.active) {
      let nearest = null, distance = Infinity;
      for (const row of rows) if (row.stream === key && Math.abs(row.t - cursor) < distance) { nearest = row; distance = Math.abs(row.t - cursor); }
      const value = nearest && distance <= 2 ? historyValue(nearest, this.index) : null;
      const span = document.createElement('span'); span.style.color = colors[key];
      span.textContent = `${series[key].label}：${format(value, 6)}${finite(value) ? ` rad · ${nearest.t.toFixed(3)} s` : '（无有效样本）'}`; $('exact-values').append(span);
    }
  }
  table() {
    if (!$('history-details').open) return;
    const fragment = document.createDocumentFragment();
    for (const row of this.history.rows) {
      if (!this.active.has(row.stream)) continue;
      const tr = document.createElement('tr');
      for (const value of [row.t.toFixed(6), series[row.stream].label, format(historyValue(row, this.index), 6)]) {const td = document.createElement('td'); td.textContent = value; tr.append(td);}
      fragment.append(tr);
    }
    $('history-table').replaceChildren(fragment);
  }
}
