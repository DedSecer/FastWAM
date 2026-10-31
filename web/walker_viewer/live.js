import {installPalette, series} from './live-palette.js';
import {HistoryBuffer, finite, format, present, checkpointLabel, jointValue, actionValue, streamAge, channelAge, STALE_SECONDS, streams} from './live-model.js';
import {JointChart} from './live-chart.js';
import {PoseViews} from './live-pose.js';

const $ = id => document.getElementById(id);
const history = new HistoryBuffer();
const systemTheme = matchMedia('(prefers-color-scheme: dark)');
let theme = systemTheme.matches ? 'dark' : 'light';
let snapshot = null, receivedAt = 0, paused = false, busy = false, timer = null;
let transportError = '', historyError = '', cameraError = '', lastSuccess = false;
let cameraRevision = null, cameraRequestedRevision = null, cameraBlobURL = null, cameraReceivedAt = 0, cameraSourceAge = null, cameraLoading = false, oldTime = null, oldRevision = null;
const requests = new Set();
installPalette(document.documentElement, theme);
document.documentElement.style.colorScheme = theme;
const chart = new JointChart(history, theme), poses = new PoseViews();
const elapsed = () => snapshot ? Math.max(0, (performance.now() - receivedAt) / 1000) : 0;
const running = () => !paused && !document.hidden;
const fresh = () => running() && lastSuccess && elapsed() <= STALE_SECONDS;
const sourceTime = () => finite(snapshot?.time_s) ? snapshot.time_s + elapsed() : 0;
const text = (id, value) => {$(id).textContent = present(value);};
const bool = value => value === true ? '是' : value === false ? '否' : '—';
const ageText = age => finite(age) ? `${format(age, 1)} s` : '未知';
const duration = value => finite(value) ? `${format(value, 1)} ms` : '—';

function showError(id, value) {$(id).hidden = !value; $(id).textContent = value || '';}
function option(select, value, label) {const node = document.createElement('option'); node.value = value; node.textContent = label; select.append(node);}
for (let i = 0; i < 30; i++) option($('joint'), i, `关节 ${i}`);
for (const side of ['left', 'right']) {for (const [key, item] of Object.entries(series)) option($(`pose-${side}`), key, item.label); $(`pose-${side}`).value = side === 'left' ? 'measured' : 'model_target';}
let jointSignature = '';
function jointNames() {
  const names = snapshot?.metadata?.joint_order;
  if (Array.isArray(names) && names.length === 30) {
    const signature = JSON.stringify(names);
    if (signature !== jointSignature) {jointSignature = signature; [...$('joint').options].forEach((item, i) => {item.textContent = `${i}: ${present(names[i])}`;});}
  }
}

const metricDefinitions = [
  ['generation', '生成耗时', 'inference_ms · 模型生成'],
  ['service', '服务耗时', 'latency_ms · 服务端报告'],
  ['rtt', 'Bridge RTT', 'last_request_ms · 请求往返'],
  ['queue', '剩余队列', 'queue_remaining · 动作数'],
  ['count', '生成次数', 'generation_count · 次'],
  ['step', '当前步骤', 'step · 服务端步骤'],
];
const metricNodes = {};
for (const [key, label, note] of metricDefinitions) {
  const host = document.createElement('div'); host.className = 'metric'; const name = document.createElement('span'); name.textContent = label;
  const value = document.createElement('strong'); value.textContent = '—'; const small = document.createElement('small'); small.textContent = note;
  host.append(name, value, small); $('metrics').append(host); metricNodes[key] = {host, value, small, note};
}
const bridgeFields = [
  ['execute', '真实执行开关'], ['publish_hands', '手部发布开关'], ['mode', '控制模式'],
  ['ready', '就绪门控'], ['reset_required', '需要重新 reset'], ['inflight', '请求在途'],
  ['accepted', '接受计数'], ['rejected', '拒绝计数'], ['published', '成功发布计数'], ['clipped', '裁剪计数'],
  ['age_s', 'Bridge 数据龄'], ['feedback_age_s', '反馈数据龄'], ['target_stale', '目标陈旧'],
  ['imu_rpy', 'IMU RPY / rad'], ['imu_omega', '角速度 / rad·s⁻¹'],
];
const bridgeNodes = {};
for (const [key, label] of bridgeFields) {const host = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = label; dd.textContent = '—'; host.append(dt, dd); $('bridge-values').append(host); bridgeNodes[key] = dd;}

function stateLabel(data) {
  if (!data) return '无数据';
  const age = streamAge(data, elapsed());
  const flags = [];
  if (data.connected === false) flags.push('源断开');
  if (data.valid === false) flags.push(Array.isArray(data.q_valid) && data.q_valid.some(Boolean) ? '部分有效（见掩码）' : '无效');
  if (!fresh() || age > STALE_SECONDS) flags.push('陈旧');
  flags.push(`数据龄 ${ageText(age)}`);
  return flags.join(' · ');
}
function updateSummary() {
  const inf = snapshot?.inference, bridge = snapshot?.bridge;
  text('connection', document.hidden ? '页面隐藏 · 已暂停请求' : paused ? '已暂停刷新 · 非实时' : !lastSuccess ? '遥测断线 · 等待重连' : `遥测已连接 · 接收龄 ${ageText(elapsed())}`);
  $('connection').className = fresh() ? '' : 'warning';
  text('inference-status', `${present(inf?.status)} · ${stateLabel(inf)}`);
  text('checkpoint', checkpointLabel(snapshot?.metadata?.checkpoint));
  text('prompt', inf?.prompt);
  text('observation', `${present(inf?.observation_id)} / ${present(inf?.chunk_observation_id)}`);
  const contract = snapshot?.metadata?.contract;
  text('contract', contract && typeof contract === 'object' ? JSON.stringify(contract) : contract);
  const infAge = streamAge(inf, elapsed()), bridgeAge = streamAge(bridge, elapsed());
  const values = {generation: duration(inf?.inference_ms), service: duration(inf?.latency_ms), rtt: duration(bridge?.last_request_ms), queue: present(inf?.queue_remaining), count: present(inf?.generation_count), step: present(inf?.step)};
  for (const [key, node] of Object.entries(metricNodes)) {
    const stale = !fresh() || (key === 'rtt' ? bridgeAge : infAge) > STALE_SECONDS;
    node.value.textContent = values[key]; node.value.className = stale ? 'stale' : '';
    node.small.textContent = `${node.note}${stale ? ' · 陈旧 / 未知' : ''}`;
  }
  text('bridge-status', `${bridge?.execute === false ? 'dry-run（不发布）' : bridge?.execute === true ? 'execute 已启用' : '执行模式未知'} · ${stateLabel(bridge)}`);
  for (const [key, node] of Object.entries(bridgeNodes)) {
    const value = bridge?.[key];
    if (key === 'age_s') node.textContent = ageText(finite(value) ? value + elapsed() : Infinity);
    else if (key === 'feedback_age_s') node.textContent = value && typeof value === 'object' ? Object.entries(value).map(([source, age]) => `${present(source)}: ${ageText(finite(age) ? age + elapsed() : Infinity)}`).join(' / ') : '—';
    else if (['execute', 'publish_hands', 'ready', 'reset_required', 'inflight', 'target_stale'].includes(key) && (typeof value === 'boolean' || value === null || value === undefined)) node.textContent = bool(value);
    else if (Array.isArray(value)) node.textContent = value.map(v => format(v, 3)).join(' / ');
    else node.textContent = present(value);
    node.className = !fresh() || bridgeAge > STALE_SECONDS ? 'stale' : '';
  }
  text('bridge-reason', `门控原因：${present(bridge?.reason)}。成功发布计数仅表示参考已送往 ROS，不表示机器人执行成功。`);
  showError('inference-error', inf?.error ? `推理错误：${inf.error}` : '');
  showError('bridge-error', bridge?.error ? `Bridge 错误：${bridge.error}` : '');
  const cameraAge = finite(cameraSourceAge) ? cameraSourceAge + Math.max(0, (performance.now() - cameraReceivedAt) / 1000) : Infinity;
  text('camera-age', !cameraBlobURL ? cameraLoading ? '正在读取图像…' : '无图像' : `${cameraLoading ? '更新中 · 旧图 ' : ''}${!fresh() || cameraAge > STALE_SECONDS ? '陈旧 · ' : ''}${ageText(cameraAge)}`);
  $('camera').classList.toggle('stale', !fresh() || cameraAge > STALE_SECONDS);
  showError('network-error', [transportError, historyError, cameraError].filter(Boolean).join('；'));
}

let latestGroup = '', latestRows = [];
const baseLabels = ['x 速度 / m·s⁻¹', 'y 速度 / m·s⁻¹', '高度目标 / m', 'roll 目标 / rad', 'pitch 目标 / rad', 'yaw 角速度 / rad·s⁻¹'];
function latestTable() {
  const group = $('channel-group').value;
  if (group !== latestGroup) {
    latestGroup = group; latestRows = [];
    const fragment = document.createDocumentFragment(), count = group === 'body' ? 30 : group === 'hands' ? 12 : 6;
    for (let i = 0; i < count; i++) {
      const row = document.createElement('tr'), label = document.createElement('th'); label.scope = 'row'; row.append(label);
      const cells = streams.map(() => {const td = document.createElement('td'); row.append(td); return td;});
      fragment.append(row); latestRows.push({label, cells, index: group === 'hands' ? i + 36 : i});
    }
    $('latest-table').replaceChildren(fragment);
    text('latest-caption', group === 'body' ? '身体关节最新值 / rad' : group === 'hands' ? '双手最新通道 / 契约原始单位' : '底座指令 / 契约原始单位（不是世界位移）');
  }
  for (const row of latestRows) {
    const index = row.index;
    row.label.textContent = group === 'body' ? `${index}: ${snapshot?.metadata?.joint_order?.[index] ?? `关节 ${index}`}` : group === 'base' ? `action[${index}] ${baseLabels[index]}` : `action[${index}] ${index < 42 ? '左手' : '右手'} ${((index - 36) % 6) + 1}`;
    streams.forEach((key, i) => {
      const data = snapshot?.streams?.[key], value = group === 'body' ? jointValue(data, index) : actionValue(data, index, key);
      const age = key === 'measured' ? group === 'base' ? Infinity : channelAge(data, index, elapsed()) : streamAge(data, elapsed());
      const stale = !fresh() || age > STALE_SECONDS;
      const notPublished = key === 'published' && group === 'hands' && data?.hands_published !== true;
      row.cells[i].textContent = notPublished ? '未发布' : finite(value) ? `${format(value, 5)}${stale ? '（陈旧）' : ''}` : '—';
      row.cells[i].className = finite(value) && stale ? 'stale' : '';
      row.cells[i].title = finite(value) ? `精确值 ${value}；数据龄 ${ageText(age)}` : notPublished ? '未确认双手成功发布，不展示目标作为已发布手值' : '缺失或此通道无效';
    });
  }
  text('stream-freshness', streams.map(key => `${series[key].label}：${stateLabel(snapshot?.streams?.[key])}`).join('；'));
}
function render() {
  updateSummary(); jointNames(); latestTable(); history.prune(sourceTime()); chart.update(sourceTime(), theme, Number($('joint').value)); poses.update(snapshot, elapsed(), theme, fresh());
}

function clearCamera() {
  $('camera').hidden = true; $('camera').removeAttribute('src'); $('camera-placeholder').hidden = false;
  if (cameraBlobURL) URL.revokeObjectURL(cameraBlobURL);
  cameraBlobURL = null; cameraRevision = null; cameraRequestedRevision = null; cameraSourceAge = null; cameraLoading = false;
}
async function get(url, type = 'json') {
  const controller = new AbortController(); requests.add(controller);
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(url, {method: 'GET', cache: 'no-store', credentials: 'same-origin', redirect: 'error', signal: controller.signal});
    if (!response.ok) throw new Error(`${url.split('?')[0]}: HTTP ${response.status}`);
    if (type === 'blob') {
      if (!/^image\/(png|jpeg|webp)(;|$)/i.test(response.headers.get('content-type') || '')) throw new Error('相机响应不是受支持图像');
      return await response.blob();
    }
    return await response.json();
  } finally {clearTimeout(timeout); requests.delete(controller);}
}
async function updateCamera(data) {
  if (!data || data.url !== '/api/camera/head' || data.revision === null || data.revision === undefined || !finite(data.age_s)) {clearCamera(); cameraError = ''; return;}
  if (data.revision === cameraRequestedRevision) return;
  cameraRequestedRevision = data.revision;
  // Retain the old image and its own age until the replacement has decoded.
  cameraLoading = true; updateSummary();
  let pendingURL = null, decodeTimeout = null;
  try {
    const blob = await get('/api/camera/head', 'blob');
    if (!running()) return;
    pendingURL = URL.createObjectURL(blob);
    const image = new Image(); image.src = pendingURL;
    await Promise.race([image.decode(), new Promise((_, reject) => {decodeTimeout = setTimeout(() => reject(new Error('图像解码超时')), 5000);})]);
    if (!running()) return;
    const previous = cameraBlobURL;
    cameraBlobURL = pendingURL; pendingURL = null; cameraRevision = data.revision;
    cameraReceivedAt = performance.now(); cameraSourceAge = data.age_s + elapsed();
    $('camera').src = cameraBlobURL; $('camera').hidden = false; $('camera-placeholder').hidden = true; cameraError = '';
    if (previous) URL.revokeObjectURL(previous);
  } catch (error) {
    if (running()) cameraError = `输入 RGB 不可用：${error.message}（如有旧图，仍保留并标注其数据龄）`;
  } finally {
    clearTimeout(decodeTimeout);
    if (pendingURL) URL.revokeObjectURL(pendingURL);
    if (!running() && cameraRevision !== data.revision) cameraRequestedRevision = null;
    cameraLoading = false;
  }
}
$('camera').addEventListener('error', () => {clearCamera(); cameraError = '输入 RGB 解码失败'; updateSummary();});
async function poll() {
  if (busy || !running()) return;
  busy = true;
  try {
    const data = await get('/api/snapshot');
    if (!running()) return;
    if (data.version !== 1 || !finite(data.time_s) || !finite(data.revision)) throw new Error('不支持的遥测版本或时钟');
    if ((oldTime !== null && data.time_s < oldTime) || (oldRevision !== null && data.revision < oldRevision)) {history.clear(); chart.reset(); clearCamera();}
    oldTime = data.time_s; oldRevision = data.revision;
    snapshot = data; receivedAt = performance.now(); lastSuccess = true; transportError = '';
    poses.load(data.metadata?.robot_url ?? null); render();
    try {
      const result = await get(history.query());
      if (!running()) return;
      if (history.ingest(result, sourceTime())) chart.reset();
      historyError = '';
    } catch (error) {if (running()) historyError = `历史读取失败：${error.message}`;}
    if (running()) await updateCamera(data.camera);
  } catch (error) {
    if (running()) {lastSuccess = false; transportError = `遥测读取失败：${error.name === 'AbortError' ? '请求超时' : error.message}。保留的数值不是实时数据。`;}
  } finally {
    busy = false; render();
    if (running()) timer = setTimeout(poll, 500);
  }
}
function suspend() {clearTimeout(timer); for (const controller of requests) controller.abort(); render();}
function restart() {clearTimeout(timer); if (running() && !busy) poll(); render();}
$('pause').addEventListener('click', () => {paused = !paused; $('pause').textContent = paused ? '恢复刷新' : '暂停刷新'; $('pause').setAttribute('aria-pressed', String(paused)); paused ? suspend() : restart();});
document.addEventListener('visibilitychange', () => document.hidden ? suspend() : restart());
$('theme').addEventListener('change', () => {theme = $('theme').value === 'system' ? systemTheme.matches ? 'dark' : 'light' : $('theme').value; installPalette(document.documentElement, theme); document.documentElement.style.colorScheme = theme; render();});
systemTheme.addEventListener('change', () => {if ($('theme').value === 'system') $('theme').dispatchEvent(new Event('change'));});
for (const id of ['joint', 'pose-left', 'pose-right', 'channel-group']) $(id).addEventListener('change', render);
window.addEventListener('pagehide', () => {paused = true; suspend(); clearCamera();});
// Age labels advance without inventing new source values; skip work on hidden tabs.
setInterval(() => {if (!document.hidden) render();}, 1000);
render(); poll();
