export const HISTORY_SECONDS = 60;
export const MAX_HISTORY_ROWS = 12000;
export const STALE_SECONDS = 2;
export const finite = value => typeof value === 'number' && Number.isFinite(value);
export const format = (value, digits = 4) => finite(value) ? value.toFixed(digits) : '—';
export const present = value => value === null || value === undefined || value === '' ? '—' : String(value);
export const streams = ['measured', 'model_raw', 'model_target', 'published', 'sampled'];
export function checkpointLabel(value) {
  if (typeof value === 'string') return present(value);
  if (!value || typeof value !== 'object' || Array.isArray(value)) return '—';
  const filename = typeof value.filename === 'string' ? present(value.filename) : '—';
  return finite(value.step) ? `${filename} · step ${value.step}` : filename;
}

export function streamAge(stream, elapsed = 0) {
  return finite(stream?.age_s) ? Math.max(0, stream.age_s) + elapsed : Infinity;
}
export function jointValue(stream, index) {
  if (!stream) return null;
  if (Array.isArray(stream.q_valid) ? stream.q_valid[index] !== true : stream.valid !== true) return null;
  return finite(stream.q?.[index]) ? stream.q[index] : null;
}
export function actionValue(stream, index, name = '') {
  if (!stream) return null;
  if (name === 'measured') {
    if (index < 36) return null; // No invented measured base commands.
    const side = index < 42 ? 'left_hand' : 'right_hand', i = (index - 36) % 6;
    if (Array.isArray(stream[`${side}_valid`]) ? stream[`${side}_valid`][i] !== true : stream.valid !== true) return null;
    return finite(stream[side]?.[i]) ? stream[side][i] : null;
  }
  if (stream.valid !== true || (name === 'published' && index >= 36 && stream.hands_published !== true)) return null;
  return finite(stream.action?.[index]) ? stream.action[index] : null;
}
export function completePose(stream) {
  return Array.isArray(stream?.q) && stream.q.length === 30 && stream.q.every((_, i) => jointValue(stream, i) !== null);
}
export function channelAge(stream, index, elapsed = 0) {
  const ages = index < 30 ? stream?.q_age_s : index < 42 ? stream?.left_hand_age_s : stream?.right_hand_age_s;
  const i = index < 30 ? index : (index - 36) % 6;
  return Array.isArray(ages) && finite(ages[i]) ? Math.max(0, ages[i]) + elapsed : streamAge(stream, elapsed);
}
export function historyValue(row, index) {
  if (Array.isArray(row.q_valid) ? row.q_valid[index] !== true : row.valid !== true) return null;
  return finite(row.q?.[index]) ? row.q[index] : null;
}
export class HistoryBuffer {
  constructor() { this.rows = []; this.cursor = 0; this.epoch = null; }
  clear() { this.rows = []; this.cursor = 0; this.epoch = null; }
  ingest(result, now) {
    if (!result || !Array.isArray(result.rows)) throw new Error('历史数据格式错误');
    const changed = result.reset === true || (this.epoch !== null && result.epoch !== this.epoch) || (finite(result.cursor) && result.cursor < this.cursor);
    if (changed) this.clear();
    this.epoch = result.epoch ?? null;
    const incoming = result.rows.filter(row => Number.isSafeInteger(row.seq) && row.seq > this.cursor && finite(row.t) && streams.includes(row.stream) && Array.isArray(row.q));
    incoming.sort((a, b) => a.seq - b.seq);
    for (const row of incoming) {
      if (row.seq <= this.cursor) continue;
      this.rows.push(row); this.cursor = row.seq;
    }
    if (Number.isSafeInteger(result.cursor) && result.cursor >= this.cursor) this.cursor = result.cursor;
    this.prune(now);
    return changed;
  }
  prune(now) {
    this.rows = this.rows.filter(row => row.t >= now - HISTORY_SECONDS && row.t <= now + 1).slice(-MAX_HISTORY_ROWS);
  }
  query() {
    const query = new URLSearchParams({after: String(this.cursor)});
    if (this.epoch !== null) query.set('epoch', String(this.epoch));
    return `/api/history?${query}`;
  }
}
