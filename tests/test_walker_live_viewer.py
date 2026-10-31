"""CPU-only store, read-only HTTP, telemetry and control integration tests."""

import base64
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastwam.deploy import protocol
from fastwam.deploy.live_viewer import LiveViewerHTTP, LiveViewerStore, MAX_TELEMETRY_BYTES, robot_resources
from fastwam.deploy.telemetry import TelemetrySender
from test_walker_transport import CONVERSION, HEAD, STATE, MockPolicy, RunningServer, connect, exchange


def sample(seq=1):
    return dict(bridge=dict(execute=False, publish_hands=False, mode="POLICY", ready=False,
                            reason="missing feedback", state_timeout_s=0.5, max_stale_s=1.0,
                            feedback_age_s={"leg": 0.1, "imu": None}, imu_rpy=None, imu_omega=None),
                streams=dict(measured=dict(q=[1.0] * 30, q_valid=[True] * 29 + [False],
                                           q_age_s=[0.1] * 29 + [None], left_hand=None,
                                           right_hand=None, left_hand_valid=[False] * 6,
                                           right_hand_valid=[False] * 6, age_s=0.0, valid=False,
                                           sample_seq=seq),
                             sampled=dict(q=[2.0] * 30, action=[2.0] * 48,
                                          age_s=0.2, valid=True, sample_seq=seq),
                             published=dict(q=None, action=None, age_s=None, valid=False,
                                            hands_published=False, sample_seq=0)))


def fetch(port, path="/api/snapshot", host=None, method="GET", headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request(method, path, headers={"Host": host or f"127.0.0.1:{port}", **(headers or {})})
        response = connection.getresponse()
        return response.status, response.read(), dict(response.getheaders())
    finally:
        connection.close()


def wait_for(predicate, timeout=3):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.store = LiveViewerStore(protocol.make_contract(CONVERSION), history_size=3, clock=lambda: self.now)

    def test_missing_data_ages_masks_and_heartbeat(self):
        initial = self.store.snapshot()
        self.assertIsNone(initial["streams"]["measured"]["q"])
        self.assertIsNone(initial["camera"]["url"])
        self.assertIsNone(initial["inference"]["inference_ms"])
        payload = sample()
        self.store.telemetry(**payload)
        payload["streams"]["measured"]["q"][0] = 900
        self.now += 0.3
        snapshot = self.store.snapshot()
        self.assertEqual(snapshot["streams"]["measured"]["q"][0], 1)
        self.assertAlmostEqual(snapshot["streams"]["sampled"]["age_s"], 0.5)
        self.assertAlmostEqual(snapshot["bridge"]["feedback_age_s"]["leg"], 0.4)
        self.assertEqual(snapshot["streams"]["measured"]["q_valid"], [True] * 29 + [False])
        self.now += 0.3
        self.assertFalse(any(self.store.snapshot()["streams"]["measured"]["q_valid"]))
        self.now += 3
        snapshot = self.store.snapshot()
        self.assertFalse(snapshot["bridge"]["connected"])
        self.assertFalse(snapshot["streams"]["sampled"]["valid"])
        self.assertFalse(any(snapshot["streams"]["measured"]["q_valid"]))

    def test_history_dedup_bounded_cursor_epoch_and_age_pruning(self):
        self.store.telemetry(**sample(1))
        one = self.store.history()
        self.store.telemetry(**sample(1))
        self.assertEqual(self.store.history()["cursor"], one["cursor"])
        self.now += 0.2
        self.store.telemetry(**sample(2))
        history = self.store.history()
        self.assertEqual(len(history["rows"]), 3)
        self.assertTrue(history["reset"])
        self.assertAlmostEqual(history["rows"][-1]["t"], 0.0)
        self.assertEqual(self.store.history(after=history["cursor"])["rows"], [])
        self.store.reset()
        reset = self.store.history(after=history["cursor"], epoch=history["epoch"])
        self.assertTrue(reset["reset"])
        self.assertNotEqual(reset["epoch"], history["epoch"])
        self.store.telemetry(**sample(3))
        self.assertGreater(self.store.history()["cursor"], history["cursor"])
        self.now += 61
        self.assertEqual(self.store.history()["rows"], [])

    def test_camera_reset_and_cached_inference_duration(self):
        self.store.observation(STATE.tolist(), "hello", 7, b"a valid PNG is handled at protocol layer")
        self.store.inference(chunk_observation_id=7)
        self.store.action(list(range(48)), generated=True, inference_ms=31, generation_count=1)
        self.store.action(list(range(48)), generated=False, inference_ms=0)
        snapshot = self.store.snapshot()
        self.assertEqual(snapshot["streams"]["model_raw"]["q"], list(range(6, 36)))
        self.assertEqual(snapshot["inference"]["inference_ms"], 31)
        self.assertEqual(snapshot["inference"]["chunk_observation_id"], 7)
        self.assertIsNotNone(self.store.camera())
        self.store.reset(connected=True)
        with self.assertRaises(FileNotFoundError):
            self.store.camera()
        self.assertIsNone(self.store.snapshot()["streams"]["model_raw"]["action"])

    def test_invalid_samples_are_atomic_and_rejected(self):
        mutations = [lambda p: p["streams"]["measured"].update(q=[0] * 29),
                     lambda p: p["streams"]["measured"].update(q_valid=[1] * 30),
                     lambda p: p["streams"]["measured"].update(q=[float("nan")] * 30),
                     lambda p: p["streams"]["measured"].update(q=None),
                     lambda p: p["streams"]["measured"].update(sample_seq=[]),
                     lambda p: p["streams"]["sampled"].update(action=[0] * 47),
                     lambda p: p["streams"]["sampled"].update(age_s=-1),
                     lambda p: p["bridge"].update(feedback_age_s=[]),
                     lambda p: p["bridge"].update(imu_rpy=[0] * 4),
                     lambda p: p["bridge"].update(feedback_age_s={"imu": "old"}),
                     lambda p: p["streams"].update(model_raw={}),
                     lambda p: p["bridge"].update(huge="x" * MAX_TELEMETRY_BYTES)]
        self.store.telemetry(**sample())
        before = self.store.snapshot()
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                data = sample()
                mutate(data)
                with self.assertRaises(protocol.ProtocolError):
                    self.store.telemetry(**data)
                self.assertEqual(self.store.snapshot(), before)

    def test_disconnect_invalidates_partial_masks(self):
        self.store.telemetry(**sample())
        self.store.bridge_disconnected()
        snapshot = self.store.snapshot()
        self.assertFalse(snapshot["bridge"]["connected"])
        self.assertFalse(any(snapshot["streams"]["measured"]["q_valid"]))
        self.assertFalse(snapshot["streams"]["sampled"]["valid"])


class HTTPTests(unittest.TestCase):
    def test_api_camera_host_readonly_paths_and_lifecycle(self):
        store = LiveViewerStore(protocol.make_contract(CONVERSION))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "index.html").write_text("<html>monitor</html>")
            (root / "secret").write_text("not allowlisted")
            with LiveViewerHTTP(store, port=0, static_dir=root) as viewer:
                port = viewer.port
                status, body, headers = fetch(port)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["version"], 1)
                self.assertEqual(headers["Cache-Control"], "no-store")
                self.assertIn("blob:", headers["Content-Security-Policy"])
                self.assertEqual(fetch(port, "/")[0], 200)
                self.assertEqual(fetch(port, "/api/history?after=0")[0], 200)
                for path in ("/../secret", "/%2e%2e/secret", "/%252e%252e/secret", "/%xx", "/bad%5cpath", "//example.com/api/snapshot", "http://example.com/api/snapshot"):
                    self.assertEqual(fetch(port, path)[0], 400, path)
                for path in ("/secret", "/app.js", "/api/camera/head", "/robot/walker.urdf"):
                    self.assertEqual(fetch(port, path)[0], 404)
                for path in ("/api/history?after=-1", "/api/history?after=1&after=2", "/api/history?other=1"):
                    self.assertEqual(fetch(port, path)[0], 400)
                self.assertEqual(fetch(port, host="evil.example")[0], 403)
                self.assertEqual(fetch(port, headers={"Origin": "https://evil.example"})[0], 403)
                self.assertEqual(fetch(port, headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
                self.assertEqual(fetch(port, headers={"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"})[0], 200)
                self.assertEqual(fetch(port, method="POST")[0], 405)
                png = base64.b64decode(protocol.encode_head_png(HEAD))
                store.observation(STATE.tolist(), "task", 1, png)
                status, body, _ = fetch(port, "/api/camera/head?revision=1")
                self.assertEqual((status, body), (200, png))
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", port))

    def test_urdf_explicit_resources_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "meshes").mkdir()
            (root / "meshes" / "body.stl").write_bytes(b"mesh")
            urdf = root / "robot.urdf"
            urdf.write_text('<robot name="test"><link name="body"><visual><geometry><mesh filename="meshes/body.stl"/></geometry></visual></link><joint name="a" type="revolute"><limit lower="-1" upper="1"/></joint></robot>')
            resources = robot_resources(urdf, ["a"])
            self.assertEqual(set(resources), {"/robot/walker.urdf", "/robot/meshes/body.stl"})
            (root / "secret.stl").write_bytes(b"secret")
            (root / "meshes" / "body.stl").unlink()
            (root / "meshes" / "body.stl").symlink_to(root / "secret.stl")
            with self.assertRaises(ValueError):
                robot_resources(urdf, ["a"])
            urdf.write_text('<!DOCTYPE robot [<!ENTITY bad "x">]><robot/>')
            with self.assertRaises(ValueError):
                robot_resources(urdf, [])

    def test_cpu_imports(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        code = f"import sys;sys.path.insert(0,{source!r});import fastwam.deploy.live_viewer,fastwam.deploy.telemetry;assert 'torch' not in sys.modules;assert 'rclpy' not in sys.modules"
        result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipIf(connect is None, "websockets>=14 required")
class LiveTransportTests(unittest.TestCase):
    def raw_telemetry(self, server, **kwargs):
        import inspect
        options = dict(open_timeout=2, close_timeout=0.2, compression=None, **kwargs)
        if "proxy" in inspect.signature(connect).parameters:
            options["proxy"] = None
        return connect(f"ws://127.0.0.1:{server.server.bound_port}/telemetry", **options)

    def payload(self, cap, **changes):
        return dict(type="telemetry", token=cap["token"], source=cap["source"],
                    contract=protocol.make_contract(CONVERSION), **sample(), **changes)

    def test_enabled_observation_action_camera_and_cached_duration(self):
        policy = MockPolicy()
        policy.contract["checkpoint"] = {"filename": "step_9.pt", "step": 9}
        with RunningServer(policy, viewer=True, viewer_port=0, joint_order=CONVERSION["joint_order"]) as running, running.client(telemetry_source="bridge") as client:
            self.assertEqual(client.ping()["viewer"]["path"], "/telemetry")
            first = client.predict(HEAD, STATE)
            store = running.server.viewer_store
            snapshot = store.snapshot()
            self.assertEqual(snapshot["metadata"]["checkpoint"]["step"], 9)
            self.assertEqual(snapshot["streams"]["observation"]["q"], STATE[:30].tolist())
            self.assertEqual(snapshot["streams"]["model_raw"]["action"], first["action"])
            self.assertEqual(snapshot["inference"]["observation_id"], snapshot["inference"]["chunk_observation_id"])
            generation_ms = snapshot["inference"]["inference_ms"]
            client.predict(HEAD, STATE)
            snapshot = store.snapshot()
            self.assertEqual(snapshot["inference"]["inference_ms"], generation_ms)
            self.assertNotEqual(snapshot["inference"]["observation_id"], snapshot["inference"]["chunk_observation_id"])
            self.assertEqual(len(policy.calls), 1)
            self.assertEqual(fetch(running.server.viewer_http.port, "/api/camera/head")[0], 200)
            client.reset()
            self.assertIsNone(store.snapshot()["streams"]["model_raw"]["action"])
            self.assertEqual(fetch(running.server.viewer_http.port, "/api/camera/head")[0], 404)

    def test_passive_probe_no_ownership_control_priority_and_token_revocation(self):
        with RunningServer(MockPolicy(), viewer=True, viewer_port=0) as running, running.client(telemetry_source="passive") as probe, running.client(telemetry_source="controller") as control:
            old_cap = probe.ping()["viewer"]
            self.assertIsNone(running.server._active)
            with self.raw_telemetry(running) as tele:
                self.assertEqual(exchange(tele, self.payload(old_cap))["type"], "telemetry_ack")
                probe.close()
                self.assertTrue(running.server.viewer_store.snapshot()["bridge"]["connected"])
                control.reset()
                new_cap = control.viewer
                self.assertNotEqual(new_cap["token"], old_cap["token"])
                self.assertEqual(exchange(tele, self.payload(old_cap))["type"], "error")
            with running.client(telemetry_source="passive") as other:
                self.assertIsNone(other.ping()["viewer"]["token"])
            with running.client(telemetry_source="controller") as same:
                self.assertEqual(same.ping()["viewer"]["token"], new_cap["token"])
            self.assertIsNotNone(running.server._active)
            with self.raw_telemetry(running) as tele:
                self.assertEqual(exchange(tele, self.payload(new_cap))["type"], "telemetry_ack")
                control.reset()
                self.assertEqual(exchange(tele, self.payload(new_cap))["type"], "error")
            latest_cap = control.viewer
            control.close()
            wait_for(lambda: running.server._active is None)
            with self.raw_telemetry(running) as tele:
                self.assertEqual(exchange(tele, self.payload(latest_cap))["type"], "error")
            self.assertFalse(running.server.viewer_store.snapshot()["inference"]["connected"])

    def test_disabled_and_browser_origin_rejected(self):
        from websockets.exceptions import ConnectionClosed
        with RunningServer(MockPolicy()) as running, running.client(telemetry_source="probe") as probe:
            self.assertNotIn("viewer", probe.ping())
            self.assertIsNone(running.server.viewer_http)
            with self.raw_telemetry(running) as tele:
                with self.assertRaises(ConnectionClosed):
                    tele.recv(timeout=2)
        with RunningServer(MockPolicy(), viewer=True, viewer_port=0) as running:
            with self.raw_telemetry(running, origin="http://localhost") as tele:
                with self.assertRaises(ConnectionClosed):
                    tele.recv(timeout=2)
            self.assertIsNone(running.server._active)

    def test_validation_contract_dimensions_size_no_control_interference(self):
        mutations = [lambda p: p.update(type="reset"),
                     lambda p: p["contract"].update(layout_hash="0" * 64),
                     lambda p: p["streams"]["measured"].update(q=[0] * 29),
                     lambda p: p["bridge"].update(reason="x" * MAX_TELEMETRY_BYTES)]
        with RunningServer(MockPolicy(), viewer=True, viewer_port=0) as running, running.client(telemetry_source="bridge") as client:
            client.reset()
            cap = client.viewer
            for mutate in mutations:
                payload = self.payload(cap)
                mutate(payload)
                with self.raw_telemetry(running) as tele:
                    self.assertEqual(exchange(tele, payload)["type"], "error")
                self.assertIsNotNone(running.server._active)
                self.assertEqual(client.ping()["type"], "pong")
            self.assertEqual(client.predict(HEAD, STATE)["step"], 1)

    def test_sender_reprobes_after_reset_without_predicting_or_claiming(self):
        with RunningServer(MockPolicy(), viewer=True, viewer_port=0) as running:
            stop = threading.Event()
            sender = TelemetrySender("127.0.0.1", running.server.bound_port, CONVERSION, "bridge", sample, stop)
            thread = threading.Thread(target=sender.run, daemon=True)
            thread.start()
            try:
                wait_for(lambda: running.server.viewer_store.snapshot()["bridge"]["connected"])
                self.assertIsNone(running.server._active)
                self.assertEqual(running.policy.calls, [])
                with running.client(telemetry_source="bridge") as control:
                    control.reset()
                    wait_for(lambda: running.server.viewer_store.snapshot()["bridge"]["connected"])
                    self.assertEqual(running.policy.calls, [])
                    self.assertEqual(control.predict(HEAD, STATE)["step"], 1)
            finally:
                stop.set()
                thread.join(4)
                self.assertFalse(thread.is_alive())

    def test_silent_telemetry_expires_and_same_source_reconnects(self):
        from websockets.exceptions import ConnectionClosed

        with RunningServer(MockPolicy(), viewer=True, viewer_port=0) as running, running.client(telemetry_source="bridge") as control:
            control.predict(HEAD, STATE)
            cap = control.viewer
            owner = running.server._active
            with self.raw_telemetry(running) as silent:
                self.assertEqual(exchange(silent, self.payload(cap))["type"], "telemetry_ack")
                self.assertIsNotNone(running.server._telemetry_socket)
                # Keep TCP open but stop sending samples, like a stalled or
                # half-open sender. No control heartbeat/reset is involved.
                wait_for(lambda: running.server._telemetry_socket is None, timeout=4.5)
                self.assertFalse(running.server.viewer_store.snapshot()["bridge"]["connected"])
                self.assertIs(running.server._active, owner)
                with self.assertRaises(ConnectionClosed):
                    silent.recv(timeout=2)
                with running.client(telemetry_source="bridge") as probe:
                    refreshed = probe.ping()["viewer"]
                with self.raw_telemetry(running) as replacement:
                    self.assertEqual(exchange(replacement, self.payload(refreshed))["type"], "telemetry_ack")
                    self.assertTrue(running.server.viewer_store.snapshot()["bridge"]["connected"])
                    self.assertIs(running.server._active, owner)
                    # Still the original queue: monitor expiry cannot reset it.
                    self.assertEqual(control.predict(HEAD, STATE)["step"], 2)
                    self.assertEqual(len(running.policy.calls), 1)

    def test_camera_png_retention_does_not_block_control_pings(self):
        from unittest.mock import patch
        from fastwam.deploy import server as server_module
        from test_walker_transport import handshake_reset, obs

        started, release = threading.Event(), threading.Event()
        decoder_threads, responses, errors = [], [], []
        original = base64.b64decode

        def slow_retained_png(*args, **kwargs):
            # protocol.decode_head_png validates base64 first; target only the
            # viewer's second decode of the already validated original bytes.
            if not kwargs.get("validate"):
                decoder_threads.append(threading.get_ident())
                started.set()
                if not release.wait(3):
                    raise RuntimeError("test PNG decode release expired")
            return original(*args, **kwargs)

        with RunningServer(MockPolicy(), viewer=True, viewer_port=0) as running, running.raw() as control:
            handshake_reset(control)
            message = obs()

            def request():
                try:
                    responses.append(exchange(control, message))
                except Exception as exc:
                    errors.append(exc)

            with patch.object(server_module.base64, "b64decode", side_effect=slow_retained_png):
                thread = threading.Thread(target=request)
                thread.start()
                try:
                    self.assertTrue(started.wait(2))
                    self.assertNotEqual(decoder_threads[0], running.thread.ident)
                    with running.client(timeout=0.5) as monitor:
                        self.assertEqual(monitor.ping()["type"], "pong")
                    self.assertEqual(fetch(running.server.viewer_http.port)[0], 200)
                finally:
                    release.set()
                    thread.join(3)
            self.assertEqual(errors, [])
            self.assertEqual(responses[0]["type"], "action")
            self.assertEqual(running.server.viewer_store.camera(), original(message["images"]["head_camera"]))

    def test_startup_failure_releases_http_and_executor(self):
        import asyncio
        from unittest.mock import patch
        from fastwam.deploy.server import WalkerPolicyServer

        server = WalkerPolicyServer(MockPolicy(), execution_horizon=2, viewer=True, viewer_port=0)
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            with patch.object(LiveViewerHTTP, "close", autospec=True, side_effect=LiveViewerHTTP.close) as closed:
                with self.assertRaises(OSError):
                    asyncio.run(server.serve(port=occupied.getsockname()[1]))
                self.assertEqual(closed.call_count, 1)
        self.assertIsNone(server.viewer_http)
        self.assertIsNone(server._worker)

    def test_inference_error_persists_after_client_disconnect(self):
        import numpy as np
        policy = MockPolicy()
        policy.bad_chunk = np.full((4, 48), np.nan)
        with RunningServer(policy, viewer=True, viewer_port=0) as running, running.client() as client:
            with self.assertLogs("fastwam.deploy.server", level="ERROR"):
                with self.assertRaises(Exception):
                    client.predict(HEAD, STATE)
            wait_for(lambda: running.server._active is None)
            snapshot = running.server.viewer_store.snapshot()
            self.assertIn("inference failed", snapshot["inference"]["error"])
            self.assertFalse(snapshot["inference"]["connected"])
            self.assertIsNone(snapshot["streams"]["model_raw"]["action"])

    def test_http_responsive_during_inference_and_ports_released(self):
        policy = MockPolicy()
        policy.release.clear()
        with RunningServer(policy, viewer=True, viewer_port=0) as running, running.client() as client:
            http_port = running.server.viewer_http.port
            ws_port = running.server.bound_port
            result = []
            thread = threading.Thread(target=lambda: result.append(client.predict(HEAD, STATE)))
            thread.start()
            self.assertTrue(policy.started.wait(2))
            try:
                status, body, _ = fetch(http_port)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["inference"]["status"], "generating")
                self.assertEqual(fetch(http_port, "/api/history?after=0")[0], 200)
            finally:
                policy.release.set()
                thread.join(3)
            self.assertEqual(len(result), 1)
        for port in (http_port, ws_port):
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()
