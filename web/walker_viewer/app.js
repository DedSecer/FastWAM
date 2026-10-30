import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';

const $ = id => document.getElementById(id);
const fmt = value => Number.isFinite(value) ? value.toFixed(5) : '—';
let manifest, sample, step = 0, playing = false, robotReady = false, dimension = 6;
let loadGeneration = 0, lastTick = 0, clock = 0, renderRequested = true, sampleLoading = false;
const views = [];
const actionRows = [];

function fail(error) {
  $('error').hidden = false;
  $('error').textContent = `无法显示数据：${error.message || error}`;
  $('status').textContent = '发生错误';
  playing = false;
  $('play').textContent = '播放';
}
async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}
function cell(row, text, cls) {
  const td = document.createElement('td');
  td.textContent = text;
  if (cls) td.className = cls;
  row.append(td);
  return td;
}
function summaryMetric(label, value) {
  const node = document.createElement('div'); node.className = 'metric';
  const name = document.createElement('span'); name.textContent = label;
  const number = document.createElement('strong'); number.textContent = value;
  node.append(name, number); $('summary').append(node);
}
function referenceFrame(frame) {
  if (!sample) return;
  $('reference-slider').value = frame;
  $('reference-image').src = `/api/samples/${sample.id}/frames/${frame}.png`;
  $('reference-label').textContent = `源帧 ${sample.video_offsets[frame]} · ${(sample.video_offsets[frame] / manifest.fps).toFixed(3)} s`;
}
function updateTransport() {
  ['play','previous','next','reset','timeline'].forEach(id => {$(id).disabled = !robotReady || !sample || sampleLoading;});
}
async function selectSample(id) {
  const generation = ++loadGeneration;
  sampleLoading = true; updateTransport();
  playing = false; $('play').textContent = '播放';
  $('status').textContent = '读取样本…';
  const data = await json(`/api/samples/${id}`);
  if (generation !== loadGeneration) return;
  sample = data; step = 0; clock = 0;
  sampleLoading = false; updateTransport(); $('error').hidden = true;
  $('input-image').src = `/api/samples/${sample.id}/frames/0.png`;
  $('prompt').textContent = sample.prompt;
  $('summary').replaceChildren();
  summaryMetric('结果目录', manifest.run.name);
  summaryMetric('样本 / 输出维度', `${sample.id} / 32 × 48`);
  summaryMetric('动作 MAE（恢复值）', fmt(sample.metrics.mae));
  summaryMetric('动作 RMSE（恢复值）', fmt(sample.metrics.rmse));
  const config = manifest.run.config;
  $('context').textContent = `首帧 ${sample.video_shape[2]} × ${sample.video_shape[3]} · 初始状态 65 维 · T5 ${sample.context.shape.join(' × ')} · mask ${sample.context.mask_true}/${sample.context.mask_shape[0]} · ${config.mixed_precision} / 训练验证设置 ${config.eval_num_inference_steps} 步去噪`;
  $('warnings').textContent = manifest.warnings.join('；');
  $('states-table').replaceChildren();
  manifest.state_labels.forEach((label, i) => {
    const row = document.createElement('tr');
    cell(row, `${i}: ${label}`, 'label'); cell(row, fmt(sample.proprio_normalized[0][i]));
    const potentiallyClipped = sample.state_potentially_clipped[0][i];
    cell(row, `${fmt(sample.proprio[0][i])}${potentiallyClipped ? '（裁剪边界）' : ''}`, potentiallyClipped ? 'warning' : '');
    $('states-table').append(row);
  });
  const padding = sample.action_is_pad.filter(Boolean).length;
  $('padding').textContent = `动作 padding：${padding} / ${sample.prediction.length}；状态为归一化输入的恢复值，不含底座世界位移。`;
  updateStep(0);
  $('status').textContent = '本地数据已就绪 · 无机器人连接';
}
function buildActionTable() {
  manifest.action_labels.forEach((label, i) => {
    const option = document.createElement('option'); option.value = i; option.textContent = `${i}: ${label}`;
    $('action-select').append(option);
    const row = document.createElement('tr');
    cell(row, `${i}: ${label}`, 'label');
    const pred = cell(row, ''), truth = cell(row, ''), diff = cell(row, '');
    row.addEventListener('click', () => { dimension = i; $('action-select').value = i; updateStep(step); });
    $('actions-table').append(row); actionRows.push({row, pred, truth, diff});
  });
  $('action-select').value = dimension;
}
function limitViolations(values) {
  return manifest.joints.filter((joint, i) => (joint.lower !== null && values[i] < joint.lower) || (joint.upper !== null && values[i] > joint.upper));
}
function updateStep(value) {
  if (!sample) return;
  step = Math.max(0, Math.min(sample.prediction.length - 1, Math.round(value)));
  renderRequested = true;
  $('timeline').value = step;
  $('time-label').textContent = `${step} / ${sample.prediction.length - 1} · ${(step / manifest.fps).toFixed(3)} s`;
  const poseIndex = $('follow-state').checked ? step : 0;
  const poses = [sample.proprio[poseIndex].slice(0, 30), sample.ground_truth[step].slice(6, 36), sample.prediction[step].slice(6, 36)];
  if (robotReady) views.forEach((view, i) => manifest.joint_order.forEach((name, j) => view.robot.setJointValue(name, poses[i][j])));
  const badPred = limitViolations(poses[2]), badTruth = limitViolations(poses[1]);
  $('limit-warning').textContent = badPred.length || badTruth.length
    ? `URDF 身体关节限位偏差：预测 ${badPred.length}、真实 ${badTruth.length}。预测越限关节：${badPred.map(j => j.name).join('、') || '无'}。显示原始值，未夹紧。`
    : '当前时刻 30 个身体目标均位于 URDF 关节角限位内；这不代表满足碰撞、速度或力矩约束。';
  $('limit-warning').className = `small ${badPred.length ? 'warning' : 'ok'}`;
  actionRows.forEach(({row, pred, truth, diff}, i) => {
    pred.textContent = fmt(sample.prediction[step][i]); truth.textContent = fmt(sample.ground_truth[step][i]);
    diff.textContent = fmt(Math.abs(sample.prediction[step][i] - sample.ground_truth[step][i]));
    row.classList.toggle('selected', i === dimension);
  });
  const mae = sample.prediction.reduce((sum, v, t) => sum + Math.abs(v[dimension] - sample.ground_truth[t][dimension]), 0) / sample.prediction.length;
  $('action-detail').textContent = `通道 ${dimension} · ${manifest.action_labels[dimension]} · 窗口 MAE ${fmt(mae)}${dimension >= 6 && dimension < 36 ? ' rad' : '（原始指令单位）'}${sample.action_is_pad[step] ? ' · 当前为 padding' : ''}`;
  referenceFrame(Math.min(sample.video_frames - 1, Math.floor(step / 4)));
  drawChart();
}
function drawChart() {
  if (!sample) return;
  const canvas = $('chart'), rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
  const w = rect.width, h = rect.height, pad = {l:60, r:16, t:16, b:28};
  const series = [sample.ground_truth.map(v => v[dimension]), sample.prediction.map(v => v[dimension])];
  let min = Math.min(...series.flat()), max = Math.max(...series.flat());
  const spread = Math.max(max - min, 0.0001); min -= spread * .12; max += spread * .12;
  const x = i => pad.l + i / (sample.prediction.length - 1) * (w - pad.l - pad.r);
  const y = v => h - pad.b - (v - min) / (max - min) * (h - pad.t - pad.b);
  ctx.font = '11px system-ui'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const value = min + (max - min) * i / 4, yy = y(value);
    ctx.strokeStyle = '#28364b'; ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
    ctx.fillStyle = '#9caec5'; ctx.textAlign = 'right'; ctx.fillText(value.toFixed(3), pad.l - 7, yy + 4);
  }
  series.forEach((values, s) => {
    ctx.strokeStyle = s ? '#ffaf6b' : '#5dd4dc'; ctx.lineWidth = 2; ctx.beginPath();
    values.forEach((v, i) => i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))); ctx.stroke();
  });
  ctx.lineWidth = 1; ctx.strokeStyle = '#f0f3fa'; ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(x(step), pad.t); ctx.lineTo(x(step), h-pad.b); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#9caec5'; ctx.textAlign = 'center';
  [0,8,16,24,31].forEach(i => ctx.fillText(`${i}`, x(i), h-7));
}
function createView(id) {
  const host = $(id), scene = new THREE.Scene(); scene.background = new THREE.Color('#09111e');
  const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  host.append(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(36, 1, .01, 100); camera.position.set(2.5,1.3,3.2);
  const controls = new OrbitControls(camera, renderer.domElement); controls.target.set(0,0,0); controls.enableDamping = false; controls.update();
  scene.add(new THREE.HemisphereLight(0xd6ecff,0x4b5362,2.4));
  const light = new THREE.DirectionalLight(0xffffff,3); light.position.set(3,4,5); scene.add(light);
  const grid = new THREE.GridHelper(4,20,0x50647e,0x23344c); grid.position.y=-1; scene.add(grid);
  const axes = new THREE.AxesHelper(.25); scene.add(axes);
  const view = {host, scene, renderer, camera, controls, robot:null};
  controls.addEventListener('change', () => {
    renderRequested = true;
    views.filter(other => other !== view).forEach(other => {other.camera.position.copy(camera.position); other.camera.quaternion.copy(camera.quaternion); other.controls.target.copy(controls.target);});
  });
  const resize = () => { const w=host.clientWidth,h=host.clientHeight; renderer.setSize(w,h,false); camera.aspect=w/h; camera.updateProjectionMatrix(); renderRequested=true; };
  new ResizeObserver(resize).observe(host); resize(); return view;
}
async function loadRobot() {
  views.push(createView('robot-state'),createView('robot-truth'),createView('robot-prediction'));
  const manager = new THREE.LoadingManager();
  let robot;
  await new Promise((resolve,reject) => {
    manager.onProgress = (url,loaded,total) => {$('model-progress').textContent=`模型资源 ${loaded}/${total}`;};
    manager.onError = url => reject(new Error(`模型资源读取失败：${url}`));
    manager.onLoad = () => robot ? resolve() : reject(new Error('URDF 未返回模型'));
    const loader = new URDFLoader(manager); loader.parseCollision=false;
    loader.load('/robot/walker.urdf', result => {robot=result;}, undefined, reject);
  });
  views.forEach((view,i) => {
    view.robot = i === 0 ? robot : robot.clone();
    Object.values(view.robot.joints).forEach(joint => {joint.ignoreLimits=true;});
    view.robot.rotation.x=-Math.PI/2;
    view.scene.add(view.robot);
  });
  robotReady=true; $('model-progress').textContent='30 个身体关节 · 网格已加载';
  updateTransport();
  updateStep(step);
}
function animate(now) {
  requestAnimationFrame(animate);
  const dt=Math.min((now-lastTick)/1000,.1); lastTick=now;
  if (playing && sample && robotReady) {
    clock += dt * manifest.fps * Number($('speed').value);
    if(clock>=1){const advance=Math.floor(clock);clock-=advance;updateStep(step+advance);if(step===sample.prediction.length-1){playing=false;$('play').textContent='播放';}}
  }
  if (renderRequested) {
    views.forEach(view=>view.renderer.render(view.scene,view.camera));
    renderRequested = false;
  }
}
$('play').addEventListener('click',()=>{if(step===sample.prediction.length-1)updateStep(0);playing=!playing;clock=0;$('play').textContent=playing?'暂停':'播放';});
$('previous').addEventListener('click',()=>updateStep(step-1));
$('next').addEventListener('click',()=>updateStep(step+1));
$('reset').addEventListener('click',()=>{playing=false;$('play').textContent='播放';updateStep(0);});
$('timeline').addEventListener('input',e=>updateStep(Number(e.target.value)));
$('follow-state').addEventListener('change',()=>updateStep(step));
$('action-select').addEventListener('change',e=>{dimension=Number(e.target.value);updateStep(step);});
$('reference-slider').addEventListener('input',e=>referenceFrame(Number(e.target.value)));
$('sample-select').addEventListener('change',e=>selectSample(e.target.value).catch(fail));
$('chart').addEventListener('click',e=>{const rect=$('chart').getBoundingClientRect();updateStep((e.clientX-rect.left-60)/(rect.width-76)*(sample.prediction.length-1));});
window.addEventListener('resize',drawChart);
(async()=>{
  manifest=await json('/api/manifest');
  manifest.samples.forEach(item=>{const option=document.createElement('option');option.value=item.id;option.textContent=`样本 ${item.id}`;$('sample-select').append(option);});
  buildActionTable(); $('sample-select').disabled=false;
  requestAnimationFrame(animate);
  await Promise.all([selectSample(manifest.samples[0].id).catch(fail), loadRobot()]);
})().catch(fail);
