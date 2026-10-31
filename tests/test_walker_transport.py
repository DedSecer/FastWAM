"""CPU-only integration tests: ephemeral loopback ports, no real model or ROS."""

import asyncio
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastwam.deploy.client import ServerError, WalkerPolicyClient
from fastwam.deploy import protocol
from fastwam.deploy.server import WalkerPolicyServer, build_argparser, resolve_run_paths

try:
    from websockets.sync.client import connect
except ImportError:
    connect = None

CONVERSION = {"state_dim": 65, "action_dim": 48, "joint_order": ["a", "b"],
              "state_layout": [{"offset": 0, "size": 65}], "action_layout": [{"offset": 0, "size": 48}]}
HEAD = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
STATE = np.arange(65, dtype=np.float32)


class MockPolicy:
    action_horizon = 4

    def __init__(self):
        self.contract = protocol.make_contract(CONVERSION)
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.active = 0
        self.max_active = 0
        self.bad_chunk = None

    def predict_chunk(self, head, state, prompt):
        self.calls.append((head.copy(), state.copy(), prompt))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.started.set()
        try:
            if not self.release.wait(5):
                raise RuntimeError("test worker release deadline expired")
            if self.bad_chunk is not None:
                return self.bad_chunk
            return np.repeat((len(self.calls) * 100 + np.arange(4))[:, None], 48, axis=1).astype(np.float32)
        finally:
            self.active -= 1


class RunningServer:
    def __init__(self, policy, execution_horizon=2, **server_kwargs):
        self.policy = policy
        self.server = WalkerPolicyServer(policy, execution_horizon, **server_kwargs)
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._thread, daemon=True)

    def _thread(self):
        async def run():
            self.loop = asyncio.get_running_loop()
            self.stop = asyncio.Event()
            await self.server.serve(port=0, stop_event=self.stop, ready=lambda _: self.ready.set())
        try:
            asyncio.run(run())
        except BaseException as exc:
            self.error = exc
            self.ready.set()

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(5):
            raise RuntimeError("test server did not start")
        if self.error:
            raise self.error
        return self

    def __exit__(self, *args):
        self.policy.release.set()
        self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(6)
        if self.thread.is_alive():
            raise RuntimeError("test server did not stop")
        if self.error:
            raise self.error

    def client(self, **kwargs):
        kwargs.setdefault("prompt", "Pick the apple.")
        return WalkerPolicyClient(port=self.server.bound_port, conversion_json=CONVERSION, **kwargs)

    def raw(self):
        import inspect
        kwargs = dict(open_timeout=2, close_timeout=1, compression=None)
        if "proxy" in inspect.signature(connect).parameters:
            kwargs["proxy"] = None
        return connect(f"ws://127.0.0.1:{self.server.bound_port}", **kwargs)


def exchange(ws, message):
    ws.send(json.dumps(message))
    return json.loads(ws.recv(timeout=2))


def obs(request_id="obs", **changes):
    return dict(type="obs", request_id=request_id, images={"head_camera": protocol.encode_head_png(HEAD)},
                state=STATE.tolist(), prompt="Pick the apple.", **changes)


def handshake_reset(ws):
    exchange(ws, {"type": "ping", "request_id": "hello"})
    return exchange(ws, {"type": "reset", "request_id": "reset"})


class ProtocolTests(unittest.TestCase):
    def test_layout_hash_is_semantic_and_complete(self):
        reordered = json.loads(json.dumps(CONVERSION, sort_keys=True))
        reordered["state_dim"] = 65.0
        self.assertEqual(protocol.layout_hash(CONVERSION), protocol.layout_hash(reordered))
        reordered["joint_order"].reverse()
        self.assertNotEqual(protocol.layout_hash(CONVERSION), protocol.layout_hash(reordered))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "conversion.json"
            path.write_text(json.dumps(CONVERSION, indent=4))
            self.assertEqual(protocol.layout_hash(path), protocol.layout_hash(CONVERSION))
        with self.assertRaises(protocol.ProtocolError):
            protocol.layout_hash({"bad": float("nan")})

    def test_png_native_resolution_roundtrip(self):
        np.testing.assert_array_equal(protocol.decode_head_png(protocol.encode_head_png(HEAD)), HEAD)
        with self.assertRaises(protocol.ProtocolError):
            protocol.encode_head_png(HEAD.astype(np.float32))

    def test_png_rejects_wrong_format_mode_size_and_pixels(self):
        for mode, fmt in (("RGB", "JPEG"), ("L", "PNG"), ("RGBA", "PNG")):
            with self.subTest(mode=mode, fmt=fmt):
                buffer = io.BytesIO()
                Image.new(mode, (4, 4)).save(buffer, format=fmt)
                with self.assertRaises(protocol.ProtocolError):
                    protocol.decode_head_png(base64.b64encode(buffer.getvalue()).decode())
        encoded = protocol.encode_head_png(HEAD)
        with patch.object(protocol, "MAX_IMAGE_PIXELS", 10):
            with self.assertRaises(protocol.ProtocolError):
                protocol.decode_head_png(encoded)
        with patch.object(protocol, "MAX_PNG_BYTES", 8):
            with self.assertRaises(protocol.ProtocolError):
                protocol.decode_head_png(encoded)
        for value in ("not base64!", base64.b64encode(b"not PNG").decode(), None):
            with self.assertRaises(protocol.ProtocolError):
                protocol.decode_head_png(value)

    def test_strict_json_vectors_and_message_limit(self):
        for raw in ('{"x": NaN}', '{"x":1,"x":2}', '[]', b'{}'):
            with self.assertRaises(protocol.ProtocolError):
                protocol.decode_message(raw)
        for value in ([0] * 64, [[0] * 65], [float("inf")] * 65, [True] * 65, ["0"] * 65):
            with self.assertRaises(protocol.ProtocolError):
                protocol.finite_vector(value, 65, "state")
        with patch.object(protocol, "MAX_MESSAGE_BYTES", 10):
            with self.assertRaises(protocol.ProtocolError):
                protocol.encode_message({"message": "large"})
            with self.assertRaises(protocol.ProtocolError):
                protocol.decode_message('{"message": "large"}')

    def test_execution_horizon_validation(self):
        for horizon in (0, 5, 1.5, True):
            with self.assertRaises(ValueError):
                WalkerPolicyServer(MockPolicy(), execution_horizon=horizon)

    def test_run_directory_selects_numeric_maximum_step(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "checkpoints" / "weights"
            weights.mkdir(parents=True)
            for name in ("config.yaml", "dataset_stats.json", "conversion.json"):
                (root / name).touch()
            for name in ("step_9.pt", "step_100.pt", "step_20.pt", "step_latest.pt"):
                (weights / name).touch()
            args = build_argparser().parse_args(["--run-dir", str(root), "--conversion-json", str(root / "conversion.json")])
            config, checkpoint, stats = resolve_run_paths(args)
            self.assertEqual(checkpoint.name, "step_100.pt")
            self.assertEqual(config, root / "config.yaml")
            self.assertEqual(stats, root / "dataset_stats.json")
            self.assertEqual(args.host, "127.0.0.1")
            self.assertEqual(args.execution_horizon, 32)
            args.checkpoint = weights / "step_9.pt"
            self.assertEqual(resolve_run_paths(args)[1], args.checkpoint)

    def test_imports_and_help_do_not_import_torch(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        code = (f"import sys; sys.path.insert(0, {source!r}); "
                "import fastwam.deploy.protocol, fastwam.deploy.client, fastwam.deploy.server; "
                "assert 'torch' not in sys.modules; "
                "assert 'fastwam.deploy.policy' not in sys.modules")
        result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        script = Path(source).parent / "scripts" / "serve_walker_policy.py"
        result = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--execution-horizon", result.stdout)


@unittest.skipIf(connect is None, "install websockets>=14,<16 for CPU WebSocket integration tests")
class TransportTests(unittest.TestCase):
    def test_action_prefix_reset_task_and_native_inputs(self):
        policy = MockPolicy()
        with RunningServer(policy) as server, server.client(prompt="Pick the apple.") as client:
            first = client.predict(HEAD, STATE)
            second = client.predict(HEAD, STATE)
            third = client.predict(HEAD, STATE)
            self.assertEqual([first["action"][0], second["action"][0], third["action"][0]], [100, 101, 200])
            self.assertEqual([first["step"], second["step"], third["step"]], [1, 2, 3])
            self.assertEqual([first["queue_remaining"], second["queue_remaining"], third["queue_remaining"]], [1, 0, 1])
            self.assertEqual([first["generation_count"], second["generation_count"], third["generation_count"]], [1, 1, 2])
            self.assertGreater(first["inference_ms"], 0)
            self.assertEqual(second["inference_ms"], 0)
            self.assertEqual(len(first["action"]), 48)
            self.assertEqual(len(policy.calls), 2)
            np.testing.assert_array_equal(policy.calls[0][0], HEAD)
            np.testing.assert_array_equal(policy.calls[0][1], STATE)
            self.assertEqual(policy.calls[0][2], "Pick the apple.")
            changed = client.predict(HEAD, STATE, prompt="Put it down.")
            self.assertEqual((changed["step"], changed["action"][0]), (1, 300))
            self.assertEqual(client.reset()["type"], "reset_ack")
            reset = client.predict(HEAD, STATE)
            self.assertEqual((reset["step"], reset["action"][0]), (1, 400))

    def test_single_control_session_ping_is_read_only(self):
        with RunningServer(MockPolicy()) as server, server.client() as one, server.client() as two:
            self.assertEqual(one.ping()["protocol"], protocol.PROTOCOL)
            two.reset()  # first ping did not reserve control
            self.assertEqual(one.ping()["action_dim"], 48)
            with self.assertRaises(ServerError) as error:
                one.reset()
            self.assertEqual(error.exception.code, "session_busy")
            self.assertIsNone(one._ws)
            two.close()
            time.sleep(0.05)
            self.assertEqual(one.predict(HEAD, STATE)["step"], 1)

    def test_disconnect_discards_old_action_queue(self):
        policy = MockPolicy()
        with RunningServer(policy) as server:
            with server.client() as client:
                self.assertEqual(client.predict(HEAD, STATE)["action"][0], 100)
            time.sleep(0.05)
            with server.client() as client:
                reply = client.predict(HEAD, STATE)
                self.assertEqual((reply["action"][0], reply["step"]), (200, 1))

    def test_wire_ids_handshake_errors_and_invalid_cached_obs(self):
        policy = MockPolicy()
        with RunningServer(policy) as server, server.raw() as ws:
            reply = exchange(ws, obs())
            self.assertEqual((reply["type"], reply["request_id"], reply["code"]), ("error", "obs", "handshake_required"))
            pong = exchange(ws, {"type": "ping", "request_id": 123})
            self.assertEqual(pong["request_id"], 123)
            self.assertEqual(exchange(ws, obs())["code"], "reset_required")
            handshake_reset(ws)
            self.assertEqual(exchange(ws, obs())["action"][0], 100)
            bad = obs("invalid")
            bad["state"] = [0] * 64
            reply = exchange(ws, bad)
            self.assertEqual((reply["type"], reply["request_id"]), ("error", "invalid"))
            self.assertEqual(exchange(ws, obs())["code"], "reset_required")
            handshake_reset(ws)
            self.assertEqual(exchange(ws, obs())["action"][0], 200)
            reply = exchange(ws, {"type": "other", "request_id": "unknown"})
            self.assertEqual((reply["request_id"], reply["code"]), ("unknown", "unknown_message_type"))
            ws.send("[]")
            self.assertEqual(json.loads(ws.recv(timeout=2))["type"], "error")

    def test_mismatched_contract_never_acquires_control(self):
        for field, value in (("protocol", "old"), ("state_dim", 64), ("action_dim", 49),
                             ("model_hz", 29), ("layout_hash", "0" * 64)):
            with self.subTest(field=field):
                with RunningServer(MockPolicy()) as server, server.client() as client:
                    server.server.contract[field] = value
                    with self.assertRaises(protocol.ProtocolError):
                        client.predict(HEAD, STATE)
                    self.assertIsNone(client._ws)
                    self.assertIsNone(server.server._active)
                    self.assertEqual(server.policy.calls, [])

    def test_slow_inference_ping_and_disconnect_remain_responsive(self):
        policy = MockPolicy()
        policy.release.clear()
        with RunningServer(policy) as server, server.raw() as first:
            handshake_reset(first)
            first.send(json.dumps(obs()))
            self.assertTrue(policy.started.wait(2))
            with server.client(timeout=0.5) as monitor:
                self.assertEqual(monitor.ping()["type"], "pong")
            first.close()
            time.sleep(0.05)
            with server.raw() as second:
                self.assertEqual(handshake_reset(second)["type"], "reset_ack")
                second.send(json.dumps(obs("new")))
                time.sleep(0.1)
                self.assertEqual(len(policy.calls), 1)
                self.assertEqual(policy.max_active, 1)
                policy.release.set()
                reply = json.loads(second.recv(timeout=2))
                self.assertEqual((reply["request_id"], reply["step"], reply["action"][0]), ("new", 1, 200))
                self.assertEqual(policy.max_active, 1)

    def test_timeout_does_not_resend_and_reconnect_requires_reset(self):
        policy = MockPolicy()
        policy.release.clear()
        with RunningServer(policy) as server, server.client(timeout=0.15) as client:
            with self.assertRaises(TimeoutError):
                client.predict(HEAD, STATE)
            self.assertIsNone(client._ws)
            self.assertEqual(len(policy.calls), 1)
            policy.release.set()
            time.sleep(0.05)
            reply = client.predict(HEAD, STATE)
            self.assertEqual((reply["step"], reply["action"][0]), (1, 200))

    def test_invalid_policy_output_fails_closed(self):
        policy = MockPolicy()
        policy.bad_chunk = np.full((4, 48), np.nan)
        with RunningServer(policy) as server, server.client() as client:
            with self.assertLogs("fastwam.deploy.server", level="ERROR"):
                with self.assertRaises(ServerError) as error:
                    client.predict(HEAD, STATE)
            self.assertEqual(error.exception.code, "internal_error")
            self.assertIsNone(client._ws)

    def test_message_limit_closes_socket(self):
        with RunningServer(MockPolicy()) as server, server.raw() as ws:
            from websockets.exceptions import ConnectionClosed
            ws.send("x" * (protocol.MAX_MESSAGE_BYTES + 1))
            with self.assertRaises(ConnectionClosed):
                ws.recv(timeout=2)

    def test_blank_prompt_cannot_consume_cached_action(self):
        policy = MockPolicy()
        with RunningServer(policy) as server, server.raw() as ws:
            handshake_reset(ws)
            self.assertEqual(exchange(ws, obs())["action"][0], 100)
            invalid = obs("blank")
            invalid["prompt"] = " \t\n"
            reply = exchange(ws, invalid)
            self.assertEqual(reply["type"], "error")
            self.assertEqual(reply["request_id"], "blank")
            self.assertEqual(len(policy.calls), 1)
            self.assertEqual(exchange(ws, obs())["code"], "reset_required")
        with RunningServer(MockPolicy()) as server, server.client(prompt="") as client:
            self.assertEqual(client.ping()["type"], "pong")
            with self.assertRaises(protocol.ProtocolError):
                client.predict(HEAD, STATE)
            self.assertEqual(server.policy.calls, [])

    def test_malformed_action_response_closes_without_retry(self):
        mutations = ({"request_id": "wrong"}, {"action": [0] * 47}, {"step": 9},
                     {"latency_ms": -1}, {"type": "pong"})
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                policy = MockPolicy()
                with RunningServer(policy) as server, server.client() as client:
                    original = server.server._reply

                    async def corrupted(raw, session):
                        response = await original(raw, session)
                        if response["type"] == "action":
                            response.update(mutation)
                        return response

                    server.server._reply = corrupted
                    with self.assertRaises(protocol.ProtocolError):
                        client.predict(HEAD, STATE)
                    self.assertIsNone(client._ws)
                    self.assertEqual(len(policy.calls), 1)

    def test_proxy_discovery_is_disabled(self):
        with RunningServer(MockPolicy()) as server:
            with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1",
                                         "ALL_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
                with server.client() as client:
                    self.assertEqual(client.ping()["type"], "pong")


if __name__ == "__main__":
    unittest.main()
