import * as THREE from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
import {palette, series} from './live-palette.js';
import {completePose, streamAge, channelAge, STALE_SECONDS, format} from './live-model.js';
const $ = id => document.getElementById(id);

export class PoseViews {
  constructor() { this.views = []; this.url = null; this.robot = null; this.generation = 0; this.state = null; }
  async load(url) {
    if (url === this.url) return;
    this.url = url; const generation = ++this.generation;
    for (const view of this.views) {view.renderer.dispose(); view.controls.dispose(); view.observer.disconnect(); view.host.replaceChildren(); view.host.hidden = true;}
    if (this.robot) this.robot.traverse(obj => {obj.geometry?.dispose(); for (const mat of Array.isArray(obj.material) ? obj.material : [obj.material]) { if (mat) {for (const v of Object.values(mat)) if (v?.isTexture) v.dispose(); mat.dispose();} }});
    this.views = []; this.robot = null;
    if (!url) {$('robot-status').textContent = '未配置 URDF，其他视图仍可使用'; return;}
    if (url !== '/robot/walker.urdf') {$('robot-status').textContent = 'URDF 路径不受支持'; return;}
    $('robot-status').textContent = '正在加载本地 URDF…';
    try {
      const manager = new THREE.LoadingManager();
      // Restrict every mesh/texture to the server's explicitly allowlisted root resources.
      manager.setURLModifier(resource => {
        const resolved = new URL(resource, location.href);
        if (resolved.origin !== location.origin || !resolved.pathname.startsWith('/robot/') || resolved.search || resolved.hash) throw new Error('拒绝非本地机器人资源');
        return resolved.href;
      });
      let robot;
      await new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(new Error('模型加载超时')), 20000);
        const done = callback => value => {clearTimeout(timeout); callback(value);};
        manager.onError = done(resource => reject(new Error(`资源读取失败：${resource}`)));
        manager.onLoad = done(() => robot ? resolve() : reject(new Error('URDF 无模型')));
        const loader = new URDFLoader(manager); loader.parseCollision = false; loader.packages = '/robot'; loader.fetchOptions = {credentials: 'same-origin', redirect: 'error'};
        loader.load(url, result => {robot = result;}, undefined, done(reject));
      });
      if (generation !== this.generation) return;
      this.robot = robot;
      // Finger links remain at their uncalibrated neutral pose; body q only is applied.
      Object.values(robot.joints).forEach(joint => {joint.ignoreLimits = true;});
      for (const side of ['left', 'right']) this.views.push(this.create(side, side === 'left' ? robot : robot.clone()));
      $('robot-status').textContent = '本地 URDF · 骨盆固定 · 非动力学仿真';
      if (this.state) this.update(...this.state);
    } catch (error) { if (generation === this.generation) $('robot-status').textContent = `3D 不可用：${error.message}；数值与曲线仍可使用`; }
  }
  create(side, robot) {
    const host = $(`pose-${side}-view`), renderer = new THREE.WebGLRenderer({antialias: true});
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); host.hidden = false; host.append(renderer.domElement);
    renderer.domElement.tabIndex = 0; renderer.domElement.setAttribute('aria-label', `${side === 'left' ? '左' : '右'}侧固定骨盆姿态，可用方向键旋转，+、- 缩放`);
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(36, 1, .01, 100);
    const reset = () => {camera.position.set(2.5, 1.3, 3.2); camera.lookAt(0, 0, 0);}; reset();
    const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = false;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x647080, 2.4)); const light = new THREE.DirectionalLight(0xffffff, 3); light.position.set(3, 4, 5); scene.add(light);
    robot.rotation.x = -Math.PI / 2; scene.add(robot);
    const render = () => {if (!document.hidden && !host.hidden) renderer.render(scene, camera);};
    controls.addEventListener('change', render);
    renderer.domElement.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', 'Home'].includes(event.key)) return;
      event.preventDefault();
      const offset = camera.position.clone().sub(controls.target), spherical = new THREE.Spherical().setFromVector3(offset);
      if (event.key === 'ArrowLeft') spherical.theta -= .12;
      if (event.key === 'ArrowRight') spherical.theta += .12;
      if (event.key === 'ArrowUp') spherical.phi -= .12;
      if (event.key === 'ArrowDown') spherical.phi += .12;
      if (event.key === '+' || event.key === '=') spherical.radius *= .9;
      if (event.key === '-') spherical.radius *= 1.1;
      spherical.makeSafe(); camera.position.copy(new THREE.Vector3().setFromSpherical(spherical).add(controls.target));
      if (event.key === 'Home') {controls.target.set(0, 0, 0); reset();}
      controls.update(); render();
    });
    const observer = new ResizeObserver(() => {const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); render();}); observer.observe(host);
    return {side, host, renderer, scene, camera, robot, controls, observer, render};
  }
  update(snapshot, elapsed, theme, fresh) {
    this.state = [snapshot, elapsed, theme, fresh];
    for (const side of ['left', 'right']) {
      const key = $(`pose-${side}`).value, data = snapshot?.streams?.[key];
      const age = key === 'measured' && Array.isArray(data?.q_age_s) ? Math.max(...Array.from({length: 30}, (_, i) => channelAge(data, i, elapsed))) : streamAge(data, elapsed);
      const order = snapshot?.metadata?.joint_order;
      const view = this.views.find(v => v.side === side);
      const complete = completePose(data) && Array.isArray(order) && order.length === 30 && (!view || order.every(name => view.robot.joints[name]));
      const available = complete && age <= STALE_SECONDS && fresh;
      $(`pose-${side}-status`).textContent = `${series[key]?.label ?? key} · ${!complete ? '姿态不完整 / 缺失' : !available ? `陈旧 / 断线（${format(age, 1)} s）` : `数据龄 ${format(age, 2)} s`}`;
      if (!view) continue;
      view.robot.visible = available;
      view.scene.background = new THREE.Color(palette[theme].background);
      if (available) order.forEach((name, i) => view.robot.setJointValue(name, data.q[i]));
      view.render();
    }
  }
}
