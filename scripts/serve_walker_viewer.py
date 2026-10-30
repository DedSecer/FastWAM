#!/usr/bin/env python3
"""Read-only, loopback-only viewer for saved Walker offline evaluation bundles."""

import argparse
import io
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path('/data/fastwam-runs/2026-10-28_08-45-25')
DEFAULT_URDF = Path('/home/dedsecer/Repo/WholeBodyControl-PolicyTraining/assets/walker/urdf/walker_tienkung_ei.urdf')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(value, shape, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().float().numpy()
    result = np.asarray(value)
    require(result.shape == shape, f'{name}: expected {shape}, got {result.shape}')
    require(result.dtype.kind in 'biuf' and np.isfinite(result).all(), f'{name}: non-finite or non-numeric values')
    return result


def pad_mask(value, length, name, trim_last=False):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if trim_last and result.shape == (length + 1,):
        result = result[:-1]  # RobotVideoDataset removes the final proprio state.
    result = array(result, (length,), name)
    require(np.isin(result, [0, 1]).all(), f'{name}: expected boolean mask')
    return result.astype(bool)


def reconstruct_state(normalized, mean, std):
    normalized = array(normalized, (32, 65), 'proprio')
    mean = array(mean, (65,), 'state mean')
    std = array(std, (65,), 'state std')
    require((std >= 0).all(), 'state std must be nonnegative')
    restored = normalized * (std + 1e-8) + mean
    require(np.isfinite(restored).all(), 'reconstructed state is non-finite')
    return restored, np.abs(normalized) >= 5.0


def frame_png(video, frame):
    require(video.ndim == 4 and video.shape[:2] == (3, 9), 'video must be [3,9,H,W]')
    require(0 <= frame < 9, 'frame index must be 0..8')
    pixels = np.rint(np.clip((video[:, frame].transpose(1, 2, 0) + 1) * 127.5, 0, 255)).astype(np.uint8)
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format='PNG')
    return output.getvalue()


def labels(conversion, kind, size, joint_order, body_offset):
    require(conversion.get(f'{kind}_dim') == size, f'{kind} dimension mismatch')
    result = [None] * size
    body_name = 'joint_position_cmd' if kind == 'action' else 'joint_position'
    body_seen = False
    for entry in conversion[f'{kind}_layout']:
        name, offset, count = entry['name'], entry['offset'], entry['size']
        require(isinstance(name, str) and isinstance(offset, int) and isinstance(count, int)
                and offset >= 0 and count > 0 and offset + count <= size, f'invalid {kind} layout')
        if name == body_name:
            require(offset == body_offset and count == 30, f'{kind} body joint mapping mismatch')
            body_seen = True
        for index in range(count):
            require(result[offset + index] is None, f'overlapping {kind} layout')
            result[offset + index] = joint_order[index] if name == body_name else f'{name}[{index}]'
    require(body_seen and all(result), f'incomplete {kind} layout')
    return result


def safe_path(path):
    """Reject traversal, URL roots, backslashes, and nested percent encodings."""
    require(not re.search(r'%(?![0-9a-fA-F]{2})', path), 'malformed URL escape')
    decoded = unquote(path, errors='strict')
    require('%' not in decoded and '\\' not in decoded and not any(ord(c) < 32 or ord(c) == 127 for c in decoded), 'unsafe URL')
    require(not decoded.startswith('//') and all(p not in ('.', '..') for p in decoded.split('/')), 'unsafe path')
    return decoded


def robot_resources(urdf, joint_order):
    urdf = Path(urdf).resolve(strict=True)
    content = urdf.read_bytes()
    require(b'<!DOCTYPE' not in content.upper() and b'<!ENTITY' not in content.upper(), 'URDF entities are not supported')
    robot = ET.fromstring(content)
    require(not robot.findall('.//texture'), 'URDF textures are not supported')
    nodes = robot.findall('joint')
    mapping = {node.get('name'): node for node in nodes}
    require(len(mapping) == len(nodes), 'duplicate URDF joint names')
    joints = []
    for name in joint_order:
        require(name in mapping, f'URDF joint missing: {name}')
        joint = mapping[name]
        limit = joint.find('limit')
        require(joint.get('type') == 'revolute' and limit is not None, f'joint needs revolute limits: {name}')
        lower, upper = float(limit.attrib['lower']), float(limit.attrib['upper'])
        require(np.isfinite([lower, upper]).all() and lower <= upper, f'invalid limits: {name}')
        joints.append(dict(name=name, lower=lower, upper=upper))
    resources = {'/robot/walker.urdf': urdf}
    mesh_root = (urdf.parent / 'meshes').resolve()
    for mesh in robot.findall('.//mesh'):
        reference = mesh.attrib['filename']
        require(safe_path(reference) == reference and '?' not in reference and '#' not in reference, 'unsafe mesh URL')
        parts = PurePosixPath(reference).parts
        require(parts and parts[0] == 'meshes' and len(parts) in (2, 3), f'unsupported mesh reference: {reference}')
        require(len(parts) == 2 or parts[1] in ('left', 'right'), f'unsupported mesh subdirectory: {reference}')
        candidate = urdf.parent / reference
        if not candidate.is_file() and len(parts) == 3:
            candidate = mesh_root / parts[-1]  # Verified hand references are flattened on disk.
        candidate = candidate.resolve(strict=True)
        require(candidate.is_file() and candidate.is_relative_to(mesh_root), f'mesh outside asset root: {reference}')
        resources['/robot/' + reference] = candidate
    return resources, joints


class ViewerData:
    def __init__(self, run_dir, urdf, conversion, static_dir=None):
        run_dir = Path(run_dir).resolve(strict=True)
        evaluation = run_dir / 'offline-action-eval'
        conversion = json.loads(Path(conversion).read_text())
        order = conversion['joint_order']
        require(isinstance(order, list) and len(order) == 30 and all(isinstance(n, str) and n for n in order)
                and len(set(order)) == 30, 'expected 30 unique joint names')
        action_labels = labels(conversion, 'action', 48, order, 6)
        state_labels = labels(conversion, 'state', 65, order, 0)
        self.resources, joints = robot_resources(urdf, order)
        config = yaml.safe_load((run_dir / 'config.yaml').read_text())
        require(isinstance(config, dict), 'config must be a mapping')
        train = config.get('data', {}).get('train', {})
        processor = train.get('processor', {})
        require(processor.get('norm_default_mode', 'z-score') == 'z-score'
                and not processor.get('norm_exception_mode') and not processor.get('action_state_transforms'),
                'only untransformed z-score states are supported')
        require(train.get('action_video_freq_ratio', 4) == 4 and train.get('global_sample_stride', 1) == 1,
                'expected video offsets 0,4,...,32 at 30Hz')
        stats = json.loads((run_dir / 'dataset_stats.json').read_text())['state']['default']
        bundle = torch.load(evaluation / 'inputs.pt', map_location='cpu', weights_only=True)
        records, contexts = bundle['samples'], bundle['contexts']
        require(isinstance(records, list) and records and isinstance(contexts, dict), 'invalid input bundle')
        metrics = json.loads((evaluation / 'metrics.json').read_text())
        require(isinstance(metrics, list), 'metrics must be a list')
        metric_map = {}
        for metric in metrics:
            index = metric['index']
            require(type(index) is int and index >= 0 and index not in metric_map, 'invalid or duplicate metrics index')
            json.dumps(metric, allow_nan=False)
            metric_map[index] = metric
        self.samples, self.frames = {}, {}
        for record in records:
            index = record['index']
            require(type(index) is int and index >= 0 and str(index) not in self.samples, 'invalid or duplicate sample index')
            require(index in metric_map, f'missing metrics for {index}')
            sample, sample_id = record['sample'], str(index)
            normalized = array(sample['proprio'], (32, 65), 'proprio')
            array(sample['action'], (32, 48), 'input action')
            restored, clipped = reconstruct_state(normalized, stats['global_mean'], stats['global_std'])
            with np.load(evaluation / f'actions_{index:06d}.npz', allow_pickle=False) as actions:
                prediction = array(actions['prediction'], (32, 48), 'prediction')
                ground_truth = array(actions['ground_truth'], (32, 48), 'ground_truth')
                if 'prediction_normalized' in actions:
                    array(actions['prediction_normalized'], (32, 48), 'prediction_normalized')
                if 'ground_truth_normalized' in actions:
                    saved = array(actions['ground_truth_normalized'], (32, 48), 'ground_truth_normalized')
                    require(np.allclose(saved, array(sample['action'], (32, 48), 'input action')), 'sample/action correspondence mismatch')
            video = sample['video']
            require(hasattr(video, 'shape') and len(video.shape) == 4 and tuple(video.shape[:2]) == (3, 9)
                    and min(video.shape[2:]) > 0, 'video must be [3,9,H,W]')
            video = array(video, tuple(video.shape), 'video')
            prompt = sample['prompt']
            require(isinstance(prompt, str) and prompt in contexts, 'missing prompt context')
            context = contexts[prompt]
            embedding = context['context']
            require(isinstance(embedding, torch.Tensor) and embedding.ndim == 2, 'invalid context embedding')
            require(bool(torch.isfinite(embedding).all()), 'non-finite context embedding')
            context_mask = pad_mask(context['context_mask'], embedding.shape[0], 'context_mask')
            self.frames[sample_id] = [frame_png(video, frame) for frame in range(9)]
            self.samples[sample_id] = dict(
                id=sample_id, index=index, prompt=prompt, prediction=prediction.tolist(), ground_truth=ground_truth.tolist(),
                proprio_normalized=normalized.tolist(), proprio=restored.tolist(), state_potentially_clipped=clipped.tolist(),
                action_is_pad=pad_mask(sample['action_is_pad'], 32, 'action_is_pad').tolist(),
                proprio_is_pad=pad_mask(sample['proprio_is_pad'], 32, 'proprio_is_pad', trim_last=True).tolist(),
                image_is_pad=pad_mask(sample['image_is_pad'], 9, 'image_is_pad').tolist(),
                context=dict(shape=list(embedding.shape), dtype=str(embedding.dtype), mask_shape=list(context_mask.shape),
                             mask_true=int(context_mask.sum()), mask_false=int((~context_mask).sum())),
                video_frames=9, video_offsets=list(range(0, 33, 4)), video_shape=list(video.shape), metrics=metric_map[index])
        require(set(metric_map) == {s['index'] for s in self.samples.values()}, 'metrics/sample index mismatch')
        action_files = {p.name for p in evaluation.glob('actions_*.npz')}
        require(action_files == {f'actions_{s["index"]:06d}.npz' for s in self.samples.values()}, 'action/sample index mismatch')
        summary = {k: v for k, v in config.items() if v is None or isinstance(v, (str, int, float, bool))}
        summary['model'] = {k: config.get('model', {}).get(k) for k in ('model_id', 'proprio_dim', 'action_dit_pretrained_path')}
        summary['data'] = {k: train.get(k) for k in ('dataset_dirs', 'num_frames', 'action_video_freq_ratio', 'is_training_set', 'val_set_proportion')}
        self.manifest = dict(samples=[dict(id=s['id'], index=s['index'], metrics=s['metrics']) for s in self.samples.values()],
                             joint_order=order, joints=joints, action_labels=action_labels, state_labels=state_labels, fps=30,
                             run=dict(name=run_dir.name, config=summary), robot_url='/robot/walker.urdf',
                             warnings=['Offline samples may overlap training episodes; not independent test-set evidence.',
                                       'Kinematic targets only, not execution, dynamics, balance, collision, or task success.',
                                       'Pelvis fixed; base commands are not world trajectories. Hand commands are uncalibrated; fingers remain fixed.',
                                       'Actions are already denormalized; raw joint targets are not clamped to URDF limits.',
                                       'State reconstruction uses normalized * (std + 1e-8) + mean; |normalized| >= 5 may be clipped.',
                                       'Only reference video frame 0 is inference conditioning; subsequent frames include the reference endpoint at offset 32.'])
        self.static_dir = Path(static_dir or ROOT / 'web/walker_viewer/dist').resolve()
        self.json = {'/api/manifest': self.encode(self.manifest)}
        self.json.update({f'/api/samples/{key}': self.encode(value) for key, value in self.samples.items()})

    @staticmethod
    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')

    def resource(self, target):
        require(target.startswith('/') and not target.startswith('//'), 'request must be a local path')
        parsed = urlsplit(target)
        require(not parsed.scheme and not parsed.netloc and not parsed.fragment, 'invalid request URL')
        path = safe_path(parsed.path)
        if path in self.json:
            return 'application/json; charset=utf-8', self.json[path]
        match = re.fullmatch(r'/api/samples/(0|[1-9][0-9]*)/frames/([0-8])\.png', path)
        if match and match[1] in self.frames:
            return 'image/png', self.frames[match[1]][int(match[2])]
        if path in self.resources:
            file = self.resources[path]
            return ('application/xml' if path.endswith('.urdf') else 'application/octet-stream'), file.read_bytes()
        static = {'/': 'index.html', '/index.html': 'index.html', '/app.js': 'app.js', '/styles.css': 'styles.css'}
        if path in static:
            file = (self.static_dir / static[path]).resolve()
            if file.is_relative_to(self.static_dir) and file.is_file():
                return mimetypes.guess_type(file.name)[0] or 'application/octet-stream', file.read_bytes()
        raise FileNotFoundError(path)


def make_handler(data):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            allowed_hosts = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if self.headers.get('Host', '').lower() not in allowed_hosts:
                self.send_error(403, 'Loopback Host required')
                return
            try:
                content_type, body = data.resource(self.path)
            except (ValueError, UnicodeError):
                self.send_error(400, 'Invalid resource path')
                return
            except (FileNotFoundError, OSError):
                self.send_error(404, 'Resource not found')
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN, help='Parent run directory containing offline-action-eval')
    parser.add_argument('--urdf', type=Path, default=DEFAULT_URDF)
    parser.add_argument('--conversion', type=Path, default=ROOT / 'data/walker_teleop_wam/meta/conversion.json')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535')
    try:
        data = ViewerData(args.run_dir, args.urdf, args.conversion)
    except (ValueError, KeyError, TypeError, OSError, ET.ParseError, yaml.YAMLError) as error:
        parser.error(str(error))
    with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(data)) as server:
        print(f'Walker viewer: http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
