"""Bounded, CPU-only Walker telemetry and read-only loopback HTTP service."""

from __future__ import annotations

from collections import deque
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path, PurePosixPath
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid
import xml.etree.ElementTree as ET

from .protocol import ProtocolError

MAX_TELEMETRY_BYTES = 64 * 1024
BRIDGE_STREAMS = {"measured", "model_target", "sampled", "published"}


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _age(value):
    if value is not None and (not _number(value) or value < 0):
        raise ProtocolError("age_s must be null or finite and nonnegative")
    return value


def _json_value(value, depth=0):
    if depth > 5:
        raise ProtocolError("telemetry nesting exceeds limit")
    if value is None or type(value) is bool or _number(value):
        return
    if isinstance(value, str) and len(value) <= 16384:
        return
    if isinstance(value, list) and len(value) <= 128:
        for item in value:
            _json_value(item, depth + 1)
        return
    if isinstance(value, dict) and len(value) <= 80 and all(isinstance(k, str) and len(k) <= 128 for k in value):
        for item in value.values():
            _json_value(item, depth + 1)
        return
    raise ProtocolError("telemetry must contain bounded finite JSON values")


def _vector(value, size, name, nullable=False, mask=False):
    if value is None:
        return
    if not isinstance(value, list) or len(value) != size:
        raise ProtocolError(f"{name} must contain {size} values or be null")
    for item in value:
        if mask:
            ok = type(item) is bool
        else:
            ok = _number(item) or (nullable and item is None)
        if not ok:
            raise ProtocolError(f"invalid {name} value")


def validate_telemetry(bridge, streams):
    """Validate and copy a complete low-rate sample; never mutate caller data."""
    if not isinstance(bridge, dict) or not isinstance(streams, dict) or set(streams) - BRIDGE_STREAMS:
        raise ProtocolError("expected bridge and supported streams objects")
    _json_value(bridge)
    _age(bridge.get("age_s", 0))
    feedback_ages = bridge.get("feedback_age_s", {})
    if not isinstance(feedback_ages, dict):
        raise ProtocolError("feedback_age_s must be an object")
    for age in feedback_ages.values():
        _age(age)
    for key in ("state_timeout_s", "max_stale_s"):
        if key in bridge:
            _age(bridge[key])
    for key in ("imu_rpy", "imu_omega"):
        _vector(bridge.get(key), 3, key)
    result = copy.deepcopy(streams)
    for name, stream in result.items():
        if not isinstance(stream, dict):
            raise ProtocolError("stream must be an object")
        _json_value(stream)
        if type(stream.get("valid")) is not bool:
            raise ProtocolError("stream.valid must be boolean")
        _age(stream.get("age_s"))
        if stream["valid"] and stream.get("age_s") is None:
            raise ProtocolError("valid stream requires a known source age")
        if "sample_seq" in stream and type(stream["sample_seq"]) not in (int, str):
            raise ProtocolError("sample_seq must be integer or string")
        if name == "measured":
            _vector(stream.get("action"), 48, "action")
            for key, size in (("q", 30), ("left_hand", 6), ("right_hand", 6)):
                _vector(stream.get(key), size, key, nullable=True)
                mk = {"q": "q_valid", "left_hand": "left_hand_valid", "right_hand": "right_hand_valid"}[key]
                _vector(stream.get(mk), size, mk, mask=True)
                values, mask_values = stream.get(key), stream.get(mk)
                if mask_values is not None and any(flag and (values is None or values[i] is None) for i, flag in enumerate(mask_values)):
                    raise ProtocolError("valid mask requires present finite values")
            if stream["valid"] and (stream.get("q") is None or stream.get("q_valid") is None or not all(stream["q_valid"])):
                raise ProtocolError("valid measured stream requires all body joints")
            for key, size in (("q_age_s", 30), ("left_hand_age_s", 6), ("right_hand_age_s", 6)):
                _vector(stream.get(key), size, key, nullable=True)
                for age in stream.get(key) or []:
                    _age(age)
        else:
            _vector(stream.get("q"), 30, "q")
            _vector(stream.get("action"), 48, "action")
            if stream["valid"] and stream.get("q") is None and stream.get("action") is None:
                raise ProtocolError("valid stream requires data")
            if "hands_published" in stream and type(stream["hands_published"]) is not bool:
                raise ProtocolError("hands_published must be boolean")
    if len(json.dumps(dict(bridge=bridge, streams=result), allow_nan=False).encode("utf-8")) > MAX_TELEMETRY_BYTES:
        raise ProtocolError("telemetry exceeds byte limit")
    return copy.deepcopy(bridge), result


def _empty_stream(name):
    if name == "measured":
        return dict(q=None, q_valid=None, left_hand=None, right_hand=None,
                    left_hand_valid=None, right_hand_valid=None, age_s=None, valid=False)
    if name == "observation":
        return dict(q=None, action=None, age_s=None, valid=False)
    if name == "model_raw":
        return dict(q=None, action=None, age_s=None, valid=False)
    return dict(q=None, action=None, age_s=None, valid=False, **({"hands_published": False} if name == "published" else {}))


class LiveViewerStore:
    """Thread-safe latest samples and bounded history on one monotonic axis."""

    def __init__(self, contract, *, joint_order=None, checkpoint=None, history_size=1800, clock=time.monotonic):
        if type(history_size) is not int or history_size < 1:
            raise ValueError("history_size must be positive")
        self._clock = clock
        self._start = clock()
        self._lock = threading.RLock()
        self._rows = deque(maxlen=history_size)
        self._seq = 0
        self._epoch = uuid.uuid4().hex
        self._revision = 0
        self.metadata = dict(checkpoint=checkpoint if checkpoint is not None else contract.get("checkpoint"),
                             joint_order=list(joint_order or []), contract=dict(contract), robot_url=None)
        self._inference = dict(status="disconnected", connected=False, prompt=None, observation_id=None,
                               chunk_observation_id=None, step=0, generation_count=0, queue_remaining=0,
                               latency_ms=None, inference_ms=None, error=None, age_s=None)
        self._inference_at = None
        self._bridge = dict(connected=False, age_s=None, execute=None, publish_hands=None, mode=None,
                            ready=None, reason=None, accepted=None, rejected=None, published=None,
                            clipped=None, last_request_ms=None)
        self._bridge_at = None
        self._streams = {name: _empty_stream(name) for name in ("observation", "model_raw", "measured", "model_target", "sampled", "published")}
        self._stream_at = {}
        self._sample_keys = {}
        self._camera = None
        self._camera_at = None
        self._camera_revision = 0

    def _changed(self):
        self._revision += 1

    def inference(self, **fields):
        with self._lock:
            self._inference.update(fields)
            self._inference_at = self._clock()
            self._changed()

    def _history_row(self, name, stream, now):
        q = stream.get("q")
        if q is None:
            return
        self._seq += 1
        row = dict(seq=self._seq, t=now - self._start - (stream.get("age_s") or 0), stream=name,
                   q=copy.deepcopy(q), valid=stream["valid"])
        if stream.get("q_valid") is not None:
            row["q_valid"] = list(stream["q_valid"])
        self._rows.append(row)

    def observation(self, state, prompt, observation_id, png):
        with self._lock:
            now = self._clock()
            stream = dict(q=list(state[:30]), action=None, valid=True, age_s=0.0)
            self._streams["observation"] = stream
            self._stream_at["observation"] = now
            self._history_row("observation", stream, now)
            self._camera, self._camera_at = bytes(png), now
            self._camera_revision += 1
            self.inference(status="observed", connected=True, prompt=prompt, observation_id=observation_id, error=None)

    def action(self, action, *, generated=False, **fields):
        with self._lock:
            now = self._clock()
            stream = dict(q=list(action[6:36]), action=list(action), valid=True, age_s=0.0)
            self._streams["model_raw"] = stream
            self._stream_at["model_raw"] = now
            self._history_row("model_raw", stream, now)
            if not generated:
                fields.pop("inference_ms", None)
            self.inference(status="ready", connected=True, error=None, **fields)

    def clear_bridge(self):
        with self._lock:
            self._bridge = dict(connected=False, age_s=None, execute=None, publish_hands=None, mode=None,
                                ready=None, reason=None, accepted=None, rejected=None, published=None,
                                clipped=None, last_request_ms=None)
            self._bridge_at = None
            for name in BRIDGE_STREAMS:
                self._streams[name] = _empty_stream(name)
                self._stream_at.pop(name, None)
            self._sample_keys.clear()
            self._changed()

    def bridge_disconnected(self):
        with self._lock:
            self._bridge["connected"] = False
            for name in BRIDGE_STREAMS:
                self._streams[name]["valid"] = False
            measured = self._streams["measured"]
            for key in ("q_valid", "left_hand_valid", "right_hand_valid"):
                if measured.get(key) is not None:
                    measured[key] = [False] * len(measured[key])
            self._changed()

    def reset(self, connected=False, error=None):
        with self._lock:
            if not connected and error is None:
                error = self._inference.get("error")
            self._inference.update(status="reset" if connected else "disconnected", connected=connected,
                                   prompt=None, observation_id=None, chunk_observation_id=None, step=0,
                                   generation_count=0, queue_remaining=0, latency_ms=None, inference_ms=None, error=error)
            self._inference_at = self._clock()
            for name in ("observation", "model_raw"):
                self._streams[name] = _empty_stream(name)
                self._stream_at.pop(name, None)
            self._camera, self._camera_at = None, None
            self._camera_revision += 1
            self._rows.clear()
            self._epoch = uuid.uuid4().hex
            self.clear_bridge()
            self._changed()

    def telemetry(self, bridge, streams):
        bridge, streams = validate_telemetry(bridge, streams)
        with self._lock:
            now = self._clock()
            self._bridge.update(bridge, connected=True, age_s=bridge.get("age_s", 0.0))
            self._bridge_at = now
            for name, stream in streams.items():
                if name != "measured" and stream.get("q") is None and stream.get("action") is not None:
                    stream["q"] = stream["action"][6:36]
                key = stream.get("sample_seq")
                if key is not None:
                    dedupe = ("seq", key)
                else:
                    dedupe = ("value", json.dumps({k: v for k, v in stream.items() if k not in ("age_s", "q_age_s", "left_hand_age_s", "right_hand_age_s")}, sort_keys=True))
                if self._sample_keys.get(name) != dedupe:
                    self._history_row(name, stream, now)
                    self._sample_keys[name] = dedupe
                self._streams[name] = {**_empty_stream(name), **stream}
                self._stream_at[name] = now
            self._changed()

    def snapshot(self):
        with self._lock:
            now = self._clock()
            inference, bridge, streams = copy.deepcopy((self._inference, self._bridge, self._streams))
            inference["age_s"] = None if self._inference_at is None else now - self._inference_at
            if self._bridge_at is not None and bridge.get("age_s") is not None:
                bridge["age_s"] += now - self._bridge_at
            wait = 0 if self._bridge_at is None else now - self._bridge_at
            bridge["connected"] = bridge["connected"] and self._bridge_at is not None and wait <= 3.0
            for key, age in bridge.get("feedback_age_s", {}).items():
                if age is not None:
                    bridge["feedback_age_s"][key] = age + wait
            for name, stream in streams.items():
                wait = now - self._stream_at.get(name, now)
                if stream.get("age_s") is not None:
                    stream["age_s"] += wait
                for key in ("q_age_s", "left_hand_age_s", "right_hand_age_s"):
                    if stream.get(key) is not None:
                        stream[key] = [None if a is None else a + wait for a in stream[key]]
                if name in BRIDGE_STREAMS and not bridge["connected"]:
                    stream["valid"] = False
                if name == "measured":
                    if not bridge["connected"]:
                        for key in ("q_valid", "left_hand_valid", "right_hand_valid"):
                            if stream.get(key) is not None:
                                stream[key] = [False] * len(stream[key])
                    timeout = bridge.get("state_timeout_s")
                    if _number(timeout) and timeout > 0:
                        for mask_key, age_key in (("q_valid", "q_age_s"), ("left_hand_valid", "left_hand_age_s"), ("right_hand_valid", "right_hand_age_s")):
                            mask, ages = stream.get(mask_key), stream.get(age_key)
                            if mask is not None and ages is not None:
                                stream[mask_key] = [flag and age is not None and age <= timeout for flag, age in zip(mask, ages)]
                        if stream.get("q_valid") is not None:
                            stream["valid"] = stream["valid"] and all(stream["q_valid"])
                elif name in BRIDGE_STREAMS and stream.get("age_s") is not None:
                    timeout = bridge.get("max_stale_s") if name == "model_target" else 0.5
                    if _number(timeout):
                        stream["valid"] = stream["valid"] and stream["age_s"] <= timeout
            return dict(version=1, revision=self._revision, time_s=now - self._start,
                        metadata=copy.deepcopy(self.metadata), inference=inference, bridge=bridge, streams=streams,
                        camera=dict(revision=self._camera_revision, url="/api/camera/head" if self._camera is not None else None,
                                    age_s=None if self._camera_at is None else now - self._camera_at))

    def history(self, after=0, epoch=None):
        if type(after) is not int or after < 0:
            raise ValueError("after must be nonnegative integer")
        with self._lock:
            cutoff = self._clock() - self._start - 60.0
            self._rows = deque((row for row in self._rows if row["t"] >= cutoff), maxlen=self._rows.maxlen)
            oldest = self._rows[0]["seq"] if self._rows else self._seq + 1
            reset = (epoch is not None and epoch != self._epoch) or after > self._seq or after < oldest - 1
            rows = [copy.deepcopy(row) for row in self._rows if reset or row["seq"] > after]
            return dict(rows=rows, cursor=self._seq, epoch=self._epoch, reset=reset)

    def camera(self):
        with self._lock:
            if self._camera is None:
                raise FileNotFoundError("no current input camera")
            return self._camera


def _safe_path(path):
    if re.search(r"%(?![0-9a-fA-F]{2})", path):
        raise ValueError("malformed URL escape")
    decoded = unquote(path, errors="strict")
    if "%" in decoded or "\\" in decoded or any(ord(c) < 32 or ord(c) == 127 for c in decoded):
        raise ValueError("unsafe URL")
    if not decoded.startswith("/") or decoded.startswith("//") or any(p in (".", "..") for p in decoded.split("/")):
        raise ValueError("unsafe path")
    return decoded


def robot_resources(urdf, joint_order):
    """Allow only this URDF and its explicitly referenced, confined meshes."""
    urdf = Path(urdf).resolve(strict=True)
    content = urdf.read_bytes()
    if len(content) > 4 * 1024 * 1024 or b"<!DOCTYPE" in content.upper() or b"<!ENTITY" in content.upper():
        raise ValueError("unsafe URDF")
    robot = ET.fromstring(content)
    if robot.findall(".//texture"):
        raise ValueError("URDF textures are not supported")
    nodes = robot.findall("joint")
    mapping = {n.get("name"): n for n in nodes}
    if len(mapping) != len(nodes):
        raise ValueError("duplicate URDF joints")
    for name in joint_order:
        node = mapping.get(name)
        limit = None if node is None else node.find("limit")
        if node is None or node.get("type") != "revolute" or limit is None:
            raise ValueError(f"missing revolute joint limits: {name}")
        low, high = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("invalid URDF limits")
    resources = {"/robot/walker.urdf": urdf}
    root = (urdf.parent / "meshes").resolve()
    for mesh in robot.findall(".//mesh"):
        ref = mesh.attrib["filename"]
        if _safe_path("/" + ref) != "/" + ref or "?" in ref or "#" in ref:
            raise ValueError("unsafe mesh URL")
        parts = PurePosixPath(ref).parts
        if not parts or parts[0] != "meshes" or len(parts) not in (2, 3) or (len(parts) == 3 and parts[1] not in ("left", "right")):
            raise ValueError("unsupported mesh reference")
        candidate = urdf.parent / ref
        if not candidate.is_file() and len(parts) == 3:
            candidate = root / parts[-1]
        candidate = candidate.resolve(strict=True)
        if not candidate.is_file() or not candidate.is_relative_to(root):
            raise ValueError("mesh outside asset root")
        resources["/robot/" + ref] = candidate
    return resources


class LiveViewerHTTP:
    def __init__(self, store, port=9848, *, urdf=None, static_dir=None):
        self.store = store
        self.port = port
        self.static_dir = Path(static_dir or Path(__file__).parent / "viewer_static").resolve()
        self.resources = robot_resources(urdf, store.metadata["joint_order"]) if urdf else {}
        if self.resources:
            store.metadata["robot_url"] = "/robot/walker.urdf"
        self._server = None
        self._thread = None

    def resource(self, target):
        if not target.startswith("/") or target.startswith("//"):
            raise ValueError("invalid request URL")
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or parsed.fragment:
            raise ValueError("invalid request URL")
        path = _safe_path(parsed.path)
        if path == "/api/snapshot":
            return "application/json; charset=utf-8", self._json(self.store.snapshot())
        if path == "/api/history":
            params = parse_qs(parsed.query, strict_parsing=True, keep_blank_values=True)
            if set(params) - {"after", "epoch"} or any(len(v) != 1 for v in params.values()):
                raise ValueError("invalid history query")
            after = params.get("after", ["0"])[0]
            if not re.fullmatch(r"[0-9]{1,16}", after):
                raise ValueError("invalid cursor")
            return "application/json; charset=utf-8", self._json(self.store.history(int(after), params.get("epoch", [None])[0]))
        if path == "/api/camera/head":
            return "image/png", self.store.camera()
        if path in self.resources:
            file = self.resources[path]
            return ("application/xml" if path.endswith(".urdf") else "application/octet-stream"), file.read_bytes()
        static = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/styles.css": ("styles.css", "text/css; charset=utf-8")}
        if path in static:
            name, content_type = static[path]
            file = (self.static_dir / name).resolve()
            if file.is_relative_to(self.static_dir) and file.is_file():
                return content_type, file.read_bytes()
        raise FileNotFoundError(path)

    @staticmethod
    def _json(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

    def start(self):
        if self._server is not None:
            raise RuntimeError("viewer already running")
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                hosts = self.headers.get_all("Host", [])
                if len(hosts) != 1 or hosts[0].lower() not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                    self.send_error(403, "Loopback Host required")
                    return
                origins = self.headers.get_all("Origin", [])
                allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
                if (len(origins) > 1 or (origins and origins[0] not in allowed_origins)
                        or self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")):
                    self.send_error(403, "Same-origin request required")
                    return
                try:
                    # BaseHTTPRequestHandler normalizes leading // before
                    # do_GET; validate the original target to reject it too.
                    target = self.requestline.split()[1]
                    content_type, body = viewer.resource(target)
                except (ValueError, UnicodeError):
                    self.send_error(400, "Invalid resource path")
                    return
                except (FileNotFoundError, OSError):
                    self.send_error(404, "Resource not found")
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(body)

            def _readonly(self):
                self.send_error(405, "Read-only service")

            do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = do_TRACE = _readonly

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, name="walker-viewer", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._server.server_close()
            self._server = None
            raise
        return self

    def close(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=2)
            self._server = None
            self._thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()
