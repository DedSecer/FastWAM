"""Synthetic, CPU-only tests for the read-only Walker viewer backend."""

import copy
import http.client
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch
from http.server import ThreadingHTTPServer

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/serve_walker_viewer.py'
SPEC = importlib.util.spec_from_file_location('serve_walker_viewer', SCRIPT)
viewer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(viewer)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / 'run'
        self.evaluation = self.run / 'offline-action-eval'
        self.evaluation.mkdir(parents=True)
        self.static = self.root / 'dist'
        self.static.mkdir()
        for filename in ('index.html', 'app.js', 'styles.css'):
            (self.static / filename).write_text(filename)
        (self.static / 'private.txt').write_text('do not expose')
        self.asset = self.root / 'robot'
        (self.asset / 'meshes').mkdir(parents=True)
        self.urdf = self.asset / 'walker.urdf'
        self.order = [f'joint_{index}' for index in range(30)]
        robot = ET.Element('robot', name='synthetic')
        for name in self.order:
            joint = ET.SubElement(robot, 'joint', name=name, type='revolute')
            ET.SubElement(joint, 'limit', lower='-1.5', upper='2.5')
        for reference in ('meshes/body.STL', 'meshes/left/finger.STL', 'meshes/right/finger_r.STL'):
            ET.SubElement(robot, 'mesh', filename=reference)
            (self.asset / 'meshes' / Path(reference).name).write_bytes(b'solid synthetic mesh')
        ET.ElementTree(robot).write(self.urdf)
        (self.asset / 'meshes/private.STL').write_bytes(b'not referenced')
        self.conversion = dict(
            joint_order=self.order, action_dim=48, state_dim=65,
            action_layout=[dict(name='base', offset=0, size=6), dict(name='joint_position_cmd', offset=6, size=30),
                           dict(name='hands', offset=36, size=12)],
            state_layout=[dict(name='joint_position', offset=0, size=30), dict(name='other', offset=30, size=35)])
        self.conversion_path = self.root / 'conversion.json'
        self.conversion_path.write_text(json.dumps(self.conversion))
        (self.run / 'config.yaml').write_text('seed: 42\ndata:\n  train:\n    is_training_set: true\n')
        self.mean = np.arange(65, dtype=float)
        self.std = np.full(65, 2.0)
        self.std[0] = 0
        (self.run / 'dataset_stats.json').write_text(json.dumps(dict(state=dict(default=dict(
            global_mean=self.mean.tolist(), global_std=self.std.tolist())))))
        proprio = torch.full((32, 65), 0.5)
        proprio[0, :3] = torch.tensor([5.0, -5.0, 4.99])
        self.sample = dict(video=torch.zeros(3, 9, 4, 8), action=torch.zeros(32, 48), proprio=proprio,
                           prompt='Pick up the apple.', image_is_pad=torch.zeros(9, dtype=torch.bool),
                           action_is_pad=torch.zeros(32, dtype=torch.bool),
                           proprio_is_pad=torch.tensor([False] * 30 + [True, False, True]))
        self.bundle = dict(samples=[dict(index=97, sample=self.sample)], contexts={self.sample['prompt']: dict(
            context=torch.zeros(4, 8, dtype=torch.bfloat16), context_mask=torch.tensor([True, True, False, False]))})
        self.save_bundle()
        self.prediction = np.full((32, 48), 3.5, dtype=np.float32)
        self.ground_truth = np.ones((32, 48), dtype=np.float32)
        self.save_actions()
        (self.evaluation / 'metrics.json').write_text(json.dumps([dict(index=97, mae=2.5)]))

    def save_bundle(self):
        torch.save(self.bundle, self.evaluation / 'inputs.pt')

    def save_actions(self, **changes):
        arrays = dict(prediction=self.prediction, ground_truth=self.ground_truth,
                      ground_truth_normalized=self.sample['action'].numpy())
        arrays.update(changes)
        np.savez(self.evaluation / 'actions_000097.npz', **arrays)

    def load(self):
        return viewer.ViewerData(self.run, self.urdf, self.conversion_path, self.static)

    def test_manifest_and_sample_contract(self):
        data = self.load()
        manifest = data.manifest
        self.assertEqual(manifest['samples'], [dict(id='97', index=97, metrics=dict(index=97, mae=2.5))])
        self.assertEqual(manifest['fps'], 30)
        self.assertEqual(manifest['joint_order'], self.order)
        self.assertEqual(manifest['joints'][0], dict(name='joint_0', lower=-1.5, upper=2.5))
        self.assertEqual(len(manifest['action_labels']), 48)
        self.assertEqual(len(manifest['state_labels']), 65)
        self.assertEqual(manifest['action_labels'][6:36], self.order)
        self.assertEqual(manifest['state_labels'][:30], self.order)
        self.assertTrue(manifest['warnings'])
        sample = data.samples['97']
        np.testing.assert_array_equal(sample['prediction'], self.prediction)
        np.testing.assert_array_equal(sample['ground_truth'], self.ground_truth)
        self.assertEqual(sample['video_frames'], 9)
        self.assertEqual(sample['video_offsets'], list(range(0, 33, 4)))
        self.assertEqual(sample['context'], dict(shape=[4, 8], dtype='torch.bfloat16', mask_shape=[4], mask_true=2, mask_false=2))
        self.assertNotIn('embedding', sample)
        self.assertEqual(manifest['run']['config']['seed'], 42)

    def test_safe_load_flags(self):
        with patch.object(viewer.torch, 'load', wraps=torch.load) as load_tensor:
            with patch.object(viewer.np, 'load', wraps=np.load) as load_numpy:
                self.load()
        self.assertTrue(load_tensor.call_args.kwargs['weights_only'])
        self.assertEqual(load_tensor.call_args.kwargs['map_location'], 'cpu')
        self.assertIs(load_numpy.call_args.kwargs['allow_pickle'], False)

    def test_state_reconstruction_zero_std_and_clipping(self):
        sample = self.load().samples['97']
        normalized = self.sample['proprio'].numpy()
        expected = normalized * (self.std + 1e-8) + self.mean
        np.testing.assert_allclose(sample['proprio'], expected, rtol=1e-6, atol=1e-7)
        self.assertAlmostEqual(sample['proprio'][0][0], 5e-8)
        self.assertEqual(sample['state_potentially_clipped'][0][:3], [True, True, False])
        self.assertFalse(sample['state_potentially_clipped'][1][0])

    def test_padding_alignment_removes_final_not_first(self):
        sample = self.load().samples['97']
        self.assertEqual(len(sample['proprio_is_pad']), 32)
        self.assertEqual(sample['proprio_is_pad'][-3:], [False, True, False])
        self.assertEqual(len(sample['action_is_pad']), 32)
        self.sample['proprio_is_pad'] = torch.zeros(32, dtype=torch.bool)
        self.save_bundle()
        self.assertEqual(len(self.load().samples['97']['proprio_is_pad']), 32)
        self.sample['proprio_is_pad'] = torch.zeros(34, dtype=torch.bool)
        self.save_bundle()
        with self.assertRaisesRegex(ValueError, 'proprio_is_pad'):
            self.load()

    def test_png_shape_orientation_and_clipping(self):
        self.sample['video'][0, 0] = -1.1
        self.sample['video'][1, 0] = 0
        self.sample['video'][2, 0] = 1.1
        self.save_bundle()
        data = self.load()
        content_type, payload = data.resource('/api/samples/97/frames/0.png')
        self.assertEqual(content_type, 'image/png')
        with Image.open(io.BytesIO(payload)) as image:
            self.assertEqual(image.size, (8, 4))
            self.assertEqual(image.mode, 'RGB')
            self.assertEqual(image.getpixel((7, 3)), (0, 128, 255))
        for frame in range(9):
            self.assertTrue(data.resource(f'/api/samples/97/frames/{frame}.png')[1].startswith(b'\x89PNG'))

    def test_invalid_shapes_and_nonfinite_values(self):
        original = copy.deepcopy(self.sample)
        cases = [('action', torch.zeros(31, 48)), ('proprio', torch.zeros(32, 64)),
                 ('video', torch.zeros(9, 3, 4, 8)), ('video', torch.full((3, 9, 4, 8), float('nan'))),
                 ('proprio', torch.full((32, 65), float('inf'))), ('action_is_pad', torch.full((32,), 2))]
        for name, value in cases:
            with self.subTest(name=name, shape=value.shape):
                self.bundle['samples'][0]['sample'] = dict(original, **{name: value})
                self.save_bundle()
                with self.assertRaises(ValueError):
                    self.load()
        self.bundle['samples'][0]['sample'] = original
        self.save_bundle()
        for prediction in (np.zeros((31, 48)), np.full((32, 48), np.nan)):
            self.save_actions(prediction=prediction)
            with self.assertRaises(ValueError):
                self.load()

    def test_correspondence_duplicate_ids_and_unsafe_ids(self):
        for index in ('../97', -1, True):
            with self.subTest(index=index):
                self.bundle['samples'][0]['index'] = index
                self.save_bundle()
                with self.assertRaises(ValueError):
                    self.load()
        self.bundle['samples'][0]['index'] = 97
        self.bundle['samples'].append(self.bundle['samples'][0])
        self.save_bundle()
        with self.assertRaisesRegex(ValueError, 'duplicate sample'):
            self.load()
        self.bundle['samples'].pop()
        self.save_bundle()
        self.save_actions(ground_truth_normalized=np.ones((32, 48)))
        with self.assertRaisesRegex(ValueError, 'correspondence'):
            self.load()
        self.save_actions()
        (self.evaluation / 'metrics.json').write_text('[{"index": 98}]')
        with self.assertRaisesRegex(ValueError, 'metrics'):
            self.load()

    def test_object_npz_extra_files_and_nonfinite_metrics_rejected(self):
        self.save_actions(prediction=np.full((32, 48), 'unsafe', dtype=object))
        with self.assertRaises(ValueError):
            self.load()
        self.save_actions()
        extra = self.evaluation / 'actions_000098.npz'
        np.savez(extra, prediction=self.prediction)
        with self.assertRaisesRegex(ValueError, 'action/sample'):
            self.load()
        extra.unlink()
        (self.evaluation / 'metrics.json').write_text('[{"index": 97, "mae": NaN}]')
        with self.assertRaises(ValueError):
            self.load()

    def test_invalid_state_statistics(self):
        for std in ([-1] * 65, [0] * 64, [float('inf')] * 65):
            with self.subTest(std_length=len(std)):
                (self.run / 'dataset_stats.json').write_text(json.dumps(dict(state=dict(default=dict(
                    global_mean=self.mean.tolist(), global_std=std)))))
                with self.assertRaises(ValueError):
                    self.load()

    def test_joint_layout_and_asset_validation(self):
        original = copy.deepcopy(self.conversion)
        changes = [('joint_order', self.order[:-1]), ('joint_order', ['missing'] + self.order[1:]),
                   ('action_layout', [dict(name='joint_position_cmd', offset=5, size=30)])]
        for key, value in changes:
            self.conversion_path.write_text(json.dumps(dict(original, **{key: value})))
            with self.assertRaises(ValueError):
                self.load()
        self.conversion_path.write_text(json.dumps(original))
        (self.asset / 'meshes/body.STL').unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()

    def test_mesh_aliases_and_asset_allowlist(self):
        data = self.load()
        for path in ('body.STL', 'left/finger.STL', 'right/finger_r.STL'):
            self.assertEqual(data.resource('/robot/meshes/' + path)[1], b'solid synthetic mesh')
        self.assertEqual(data.resource('/robot/walker.urdf')[1], self.urdf.read_bytes())
        for path in ('/robot/meshes/private.STL', '/robot/meshes/finger.STL', '/robot/', '/robot/walker.urdf/extra'):
            with self.assertRaises(FileNotFoundError):
                data.resource(path)
        root = ET.parse(self.urdf)
        root.find('.//mesh').set('filename', '../outside.STL')
        root.write(self.urdf)
        with self.assertRaises(ValueError):
            self.load()

    def test_symlink_assets_and_static_escape_are_rejected(self):
        outside = self.root / 'outside.STL'
        outside.write_bytes(b'secret')
        (self.asset / 'meshes/body.STL').unlink()
        (self.asset / 'meshes/body.STL').symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'outside asset root'):
            self.load()
        (self.asset / 'meshes/body.STL').unlink()
        (self.asset / 'meshes/body.STL').write_bytes(b'mesh')
        (self.static / 'app.js').unlink()
        (self.static / 'app.js').symlink_to(outside)
        with self.assertRaises(FileNotFoundError):
            self.load().resource('/app.js')

    def test_route_allowlist_and_decoded_traversal(self):
        data = self.load()
        for route, filename in (('/', 'index.html'), ('/index.html', 'index.html'), ('/app.js', 'app.js'), ('/styles.css', 'styles.css')):
            self.assertEqual(data.resource(route)[1], filename.encode())
        self.assertEqual(json.loads(data.resource('/api/manifest?cache=1')[1])['fps'], 30)
        self.assertEqual(json.loads(data.resource('/api/samples/97')[1])['id'], '97')
        unknown = ['/private.txt', '/inputs.pt', '/config.yaml', '/api/samples/000097', '/api/samples/98',
                   '/api/samples/97/frames/9.png', '/api/samples/97/frames/-1.png', '/api/samples/97/frames/00.png']
        for path in unknown:
            with self.subTest(path=path), self.assertRaises(FileNotFoundError):
                data.resource(path)
        unsafe = ['/../config.yaml', '/robot/meshes/%2e%2e/config.yaml', '/robot/meshes/%252e%252e/config.yaml',
                  '/robot/meshes/%2f..%2fprivate', '/robot\\meshes\\body.STL', '/%00', '/%ff', '/%ZZ',
                  '//evil/robot/walker.urdf', 'https://evil/robot/walker.urdf', '/robot/./walker.urdf']
        for path in unsafe:
            with self.subTest(path=path), self.assertRaises((ValueError, UnicodeError)):
                data.resource(path)

    def test_yaml_safe_load_and_unsupported_normalization(self):
        for config in ('!!python/object/apply:os.system ["false"]',
                       'data:\n  train:\n    processor:\n      norm_default_mode: min/max\n'):
            (self.run / 'config.yaml').write_text(config)
            with self.assertRaises((ValueError, viewer.yaml.YAMLError)):
                self.load()

    def test_http_server_routes_headers_and_methods(self):
        data = self.load()
        handler = viewer.make_handler(data)
        handler.log_message = lambda *args: None
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        self.addCleanup(client.close)
        for path, status in [('/api/manifest', 200), ('/api/samples/97/frames/0.png', 200),
                             ('/robot/meshes/left/finger.STL', 200), ('/unknown', 404), ('/%2e%2e/config.yaml', 400)]:
            client.request('GET', path)
            response = client.getresponse()
            payload = response.read()
            self.assertEqual(response.status, status, path)
            if status == 200:
                self.assertEqual(int(response.getheader('Content-Length')), len(payload))
                self.assertEqual(response.getheader('X-Content-Type-Options'), 'nosniff')
        client.request('GET', '/api/samples/97', headers={'Host': 'untrusted.example'})
        response = client.getresponse()
        response.read()
        self.assertEqual(response.status, 403)
        client.request('POST', '/api/manifest')
        response = client.getresponse()
        response.read()
        self.assertEqual(response.status, 501)


if __name__ == '__main__':
    unittest.main()
