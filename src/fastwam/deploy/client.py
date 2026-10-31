"""Thin synchronous Walker client; no torch, ROS or model dependencies."""

from __future__ import annotations

import inspect
import math
import re
import threading
import uuid

from .protocol import (
    ACTION_DIM, MAX_MESSAGE_BYTES, ProtocolError, decode_message, encode_head_png,
    encode_message, finite_vector, make_contract, validate_contract, validate_prompt,
)


class ServerError(RuntimeError):
    def __init__(self, body: dict):
        self.code = body.get("code", "server_error")
        self.message = body.get("message", "")
        self.body = body
        super().__init__(f"{self.code}: {self.message}")


class WalkerPolicyClient:
    """One control session over one direct WebSocket connection.

    An uncertain observation is NEVER retransmitted. On any timeout, disconnect,
    server error or malformed reply the socket is closed and the exception is
    propagated. A later explicit call establishes a fresh handshake and reset.
    ``ping`` validates compatibility but doesn't acquire control ownership.
    """

    def __init__(self, host="127.0.0.1", port=8848, timeout=30.0,
                 conversion_json=None, prompt="", telemetry_source=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if conversion_json is None:
            raise ValueError("conversion_json is required for the layout handshake")
        self.contract = make_contract(conversion_json)
        if telemetry_source is not None and (not isinstance(telemetry_source, str) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", telemetry_source)):
            raise ValueError("telemetry_source must be a short source identifier")
        self.telemetry_source = telemetry_source
        self.viewer = None
        self.handshake = None
        # A prompt-free client can probe/reset, but cannot predict until it is
        # given nonempty task text (either here or on an individual call).
        self.prompt = "" if prompt == "" else validate_prompt(prompt)
        self.timeout = float(timeout)
        address = f"[{host}]" if ":" in host and not host.startswith("[") else host
        self.ws_url = f"ws://{address}:{int(port)}"
        self._ws = None
        self._ready = False
        self._last_prompt = None
        self._step = 0
        self._lock = threading.RLock()

    def _exchange(self, message: dict, expected_type: str) -> dict:
        request_id = uuid.uuid4().hex
        try:
            self._ws.send(encode_message({**message, "request_id": request_id}))
            reply = decode_message(self._ws.recv(timeout=self.timeout))
            if reply.get("request_id") != request_id:
                raise ProtocolError("response request_id does not match request")
            if reply.get("type") == "error":
                raise ServerError(reply)
            if reply.get("type") != expected_type:
                raise ProtocolError(f"expected {expected_type!r} response")
            return reply
        except BaseException:
            self.close()
            raise

    def _ping_message(self):
        message = {"type": "ping"}
        if self.telemetry_source is not None:
            message["telemetry_source"] = self.telemetry_source
        return message

    def _remember_handshake(self, reply):
        self.handshake = dict(reply)
        self.viewer = reply.get("viewer") if isinstance(reply.get("viewer"), dict) else None

    def _handshake(self):
        if self._ws is not None:
            return None
        try:
            from websockets.sync.client import connect
        except ImportError as exc:
            raise ImportError("Walker transport requires websockets>=14,<16") from exc
        # Older releases have no proxy discovery; newer ones must explicitly
        # disable it, regardless of HTTP_PROXY / ALL_PROXY in the environment.
        kwargs = dict(open_timeout=min(self.timeout, 10.0), close_timeout=min(self.timeout, 1.0),
                      max_size=MAX_MESSAGE_BYTES, compression=None)
        supported = inspect.signature(connect).parameters
        if "proxy" in supported:
            kwargs["proxy"] = None
        if "ping_interval" in supported:
            kwargs["ping_interval"] = None
        try:
            self._ws = connect(self.ws_url, **kwargs)
            self._ready = False
            reply = self._exchange(self._ping_message(), "pong")
            validate_contract(reply, self.contract)
            self._remember_handshake(reply)
            return reply
        except BaseException:
            self.close()
            raise

    def ping(self) -> dict:
        with self._lock:
            try:
                reply = self._handshake()
                if reply is None:
                    reply = self._exchange(self._ping_message(), "pong")
                validate_contract(reply, self.contract)
                self._remember_handshake(reply)
                return reply
            except BaseException:
                self.close()
                raise

    def _reset(self):
        reply = self._exchange({"type": "reset"}, "reset_ack")
        self.viewer = reply.get("viewer") if isinstance(reply.get("viewer"), dict) else None
        self._ready = True
        self._last_prompt = None
        self._step = 0
        return reply

    def reset(self) -> dict:
        with self._lock:
            self._handshake()
            return self._reset()

    def predict(self, head_rgb, state65, prompt=None) -> dict:
        from .protocol import STATE_DIM

        # Validate locally before acquiring ownership or sending an observation.
        task = validate_prompt(self.prompt if prompt is None else prompt)
        state = finite_vector(state65, STATE_DIM, "state")
        image = encode_head_png(head_rgb)
        with self._lock:
            self._handshake()
            if not self._ready:
                self._reset()
            try:
                reply = self._exchange(dict(type="obs", images={"head_camera": image},
                                            state=state.tolist(), prompt=task), "action")
                finite_vector(reply.get("action"), ACTION_DIM, "action")
                step = reply.get("step")
                expected_step = self._step + 1 if task == self._last_prompt else 1
                if type(step) is not int or step != expected_step:
                    raise ProtocolError(f"action step must be {expected_step}, got {step!r}")
                latency = reply.get("latency_ms")
                if isinstance(latency, bool) or not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
                    raise ProtocolError("latency_ms must be finite and nonnegative")
                self._last_prompt, self._step = task, step
                return reply
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        with self._lock:
            socket, self._ws = self._ws, None
            self.viewer = None
            self.handshake = None
            self._ready = False
            self._last_prompt = None
            self._step = 0
            if socket is not None:
                try:
                    socket.close()
                except Exception:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
