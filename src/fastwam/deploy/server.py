"""Walker JSON WebSocket server with isolated session queues and serial inference."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import time

from .protocol import (
    ACTION_DIM, MAX_MESSAGE_BYTES, ProtocolError, decode_message, decode_observation,
    encode_message, validate_contract, validate_request_id,
)

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _Session:
    actions: deque = field(default_factory=deque)
    step: int = 0
    generation_count: int = 0
    task: str | None = None
    handshaken: bool = False
    ready: bool = False
    closed: bool = False

    def clear(self):
        self.actions.clear()
        self.step = 0
        self.generation_count = 0
        self.task = None


class _RequestError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class WalkerPolicyServer:
    """Serve a policy exposing ``contract``, ``action_horizon``, ``predict_chunk``.

    All GPU inference goes through ONE executor for this server's entire
    lifetime. Cancelling a disconnected connection's coroutine cannot stop its
    running thread; the same one-thread executor still serializes newer work.
    Session queues are owned exclusively by the event loop, never that thread.
    """

    def __init__(self, policy, execution_horizon=32):
        validate_contract(policy.contract)
        self.contract = dict(policy.contract)
        horizon = policy.action_horizon
        if type(horizon) is not int or horizon < 1:
            raise ValueError("policy.action_horizon must be a positive integer")
        if type(execution_horizon) is not int or not 1 <= execution_horizon <= horizon:
            raise ValueError("execution_horizon must be in [1, policy.action_horizon]")
        self.policy = policy
        self.action_horizon = horizon
        self.execution_horizon = execution_horizon
        self._active = None
        self._worker = None
        self.bound_port = None

    def _claim(self, session):
        if self._active is not None and self._active is not session:
            raise _RequestError("session_busy", "another connection owns the control session")
        self._active = session

    def _infer(self, head, state, prompt):
        import numpy as np

        started = time.monotonic()
        chunk = np.asarray(self.policy.predict_chunk(head, state, prompt))
        inference_ms = (time.monotonic() - started) * 1000
        if chunk.ndim != 2 or chunk.shape != (self.action_horizon, ACTION_DIM) or chunk.dtype.kind not in "fiu":
            raise ValueError(f"policy chunk must have shape ({self.action_horizon}, {ACTION_DIM})")
        with np.errstate(over="ignore", invalid="ignore"):
            chunk = chunk.astype(np.float32, copy=True)
        if not np.isfinite(chunk).all():
            raise ValueError("policy returned non-finite physical actions")
        return chunk[:self.execution_horizon].tolist(), inference_ms

    async def _dispatch(self, data, session):
        message_type = data.get("type")
        if message_type == "ping":
            session.handshaken = True
            return {**self.contract, "type": "pong", "action_horizon": self.action_horizon,
                    "execution_horizon": self.execution_horizon}
        if message_type not in ("reset", "obs"):
            raise _RequestError("unknown_message_type", "expected ping, reset or obs")
        if not session.handshaken:
            raise _RequestError("handshake_required", "ping and validate the contract before reset")
        if message_type == "reset":
            self._claim(session)
            session.clear()
            session.ready = True
            return {"type": "reset_ack"}
        if not session.ready:
            raise _RequestError("reset_required", "reset is required before observations")
        self._claim(session)
        started = time.monotonic()
        # PNG decompression is CPU work too; keep ping and disconnect handling
        # responsive while parsing large allowed frames.
        head, state, task = await asyncio.to_thread(decode_observation, data)
        if session.closed:
            raise asyncio.CancelledError
        if session.task != task:
            session.clear()
            session.task = task
        inference_ms = 0.0
        if not session.actions:
            chunk, inference_ms = await asyncio.get_running_loop().run_in_executor(self._worker, self._infer, head, state, task)
            if session.closed:
                raise asyncio.CancelledError
            session.actions.extend(chunk)
            session.generation_count += 1
        action = session.actions.popleft()
        session.step += 1
        return dict(type="action", action=action, step=session.step,
                    latency_ms=(time.monotonic() - started) * 1000,
                    queue_remaining=len(session.actions), inference_ms=inference_ms,
                    generation_count=session.generation_count)

    async def _reply(self, raw, session):
        request_id = None
        try:
            data = decode_message(raw)
            request_id = data.get("request_id")
            validate_request_id(request_id)
            result = await self._dispatch(data, session)
        except (ProtocolError, _RequestError) as exc:
            session.clear()
            session.ready = False
            result = dict(type="error", code=getattr(exc, "code", "validation_error"), message=str(exc))
        except Exception:
            session.clear()
            session.ready = False
            logger.exception("Walker policy request failed")
            result = dict(type="error", code="internal_error", message="policy inference failed; reset required")
        return {**result, "request_id": request_id}

    async def _ws_handler(self, websocket):
        from websockets.exceptions import ConnectionClosed

        session = _Session()
        closed = asyncio.create_task(websocket.wait_closed())
        request = None
        try:
            # No browser-origin clients: this is an unauthenticated trusted-LAN
            # control endpoint, not a browser API.
            headers = getattr(getattr(websocket, "request", None), "headers", None)
            if headers is None:
                headers = getattr(websocket, "request_headers", {})
            if "Origin" in headers:
                await websocket.close(code=1008, reason="browser origins are not permitted")
                return
            async for raw in websocket:
                request = asyncio.create_task(self._reply(raw, session))
                done, _ = await asyncio.wait((request, closed), return_when=asyncio.FIRST_COMPLETED)
                if closed in done:
                    break
                await websocket.send(encode_message(request.result()))
                request = None
        except ConnectionClosed:
            pass
        finally:
            session.closed = True
            session.clear()
            session.ready = False
            if self._active is session:
                self._active = None
            if request is not None:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
            closed.cancel()
            await asyncio.gather(closed, return_exceptions=True)

    async def serve(self, host="127.0.0.1", port=8848, *, stop_event=None, ready=None):
        """Serve until stopped; port=0 and ready(server) support isolated tests."""
        import websockets

        if self._worker is not None:
            raise RuntimeError("server is already running")
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="walker-policy")
        self._worker = worker
        try:
            async with websockets.serve(self._ws_handler, host, port, max_size=MAX_MESSAGE_BYTES,
                                        compression=None, ping_interval=None, close_timeout=1.0, max_queue=2) as listener:
                self.bound_port = listener.sockets[0].getsockname()[1]
                logger.info("Walker server ws://%s:%d (trusted network only)", host, self.bound_port)
                if ready is not None:
                    ready(self)
                if stop_event is None:
                    await asyncio.Future()
                else:
                    await stop_event.wait()
        finally:
            # Do not release/recreate the inference executor until old work has
            # actually finished, even when a request coroutine was cancelled.
            await asyncio.to_thread(worker.shutdown, wait=True, cancel_futures=True)
            self._worker = None
            self._active = None

    def run(self, host="127.0.0.1", port=8848):
        try:
            asyncio.run(self.serve(host, port))
        except KeyboardInterrupt:
            pass


def build_argparser():
    parser = argparse.ArgumentParser(description="Serve the trained FastWAM Walker policy (trusted LAN only).")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        help="Weights file; default: largest numeric step in RUN/checkpoints/weights/step_*.pt")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--conversion-json", type=Path, required=True)
    parser.add_argument("--model-base-path")
    parser.add_argument("--text-cache-dir")
    parser.add_argument("--load-text-encoder", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--compile", action="store_true", dest="compile_action_infer")
    parser.add_argument("--host", default="127.0.0.1", help="Default loopback; explicitly select a trusted LAN interface to expose it")
    parser.add_argument("--port", type=int, default=8848)
    parser.add_argument("--execution-horizon", type=int, default=32)
    parser.add_argument("--seed", type=int)
    return parser


def resolve_run_paths(args):
    run = args.run_dir
    config = args.config or (run / "config.yaml" if run else None)
    stats = args.stats or (run / "dataset_stats.json" if run else None)
    checkpoint = args.checkpoint
    if checkpoint is None and run is not None:
        candidates = []
        for path in (run / "checkpoints" / "weights").glob("step_*.pt"):
            match = re.fullmatch(r"step_(\d+)\.pt", path.name)
            if match and path.is_file():
                candidates.append((int(match.group(1)), path))
        if candidates:
            checkpoint = max(candidates, key=lambda item: (item[0], str(item[1])))[1]
            logger.info("Selected maximum-step checkpoint: %s", checkpoint)
    for label, path in (("config", config), ("stats", stats), ("checkpoint", checkpoint),
                        ("conversion-json", args.conversion_json)):
        if path is None or not path.is_file():
            raise ValueError(f"--{label} must name an existing file (resolved: {path}); provide it explicitly")
    return config, checkpoint, stats


def main(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config, checkpoint, stats = resolve_run_paths(args)
        if args.denoise_steps < 1 or args.execution_horizon < 1:
            raise ValueError("denoise steps and execution horizon must be positive")
        if not 0 <= args.port <= 65535:
            raise ValueError("port must be in [0, 65535]")
    except ValueError as exc:
        parser.error(str(exc))
    # Model imports are deliberately deferred until after --help and argument
    # validation. The transport remains usable in a CPU-only robot environment.
    from .policy import WalkerPolicy

    policy = WalkerPolicy(config_path=config, checkpoint_path=checkpoint, stats_path=stats,
                          conversion_path=args.conversion_json, model_base_path=args.model_base_path,
                          text_cache_dir=args.text_cache_dir, load_text_encoder=args.load_text_encoder,
                          device=args.device, num_inference_steps=args.denoise_steps,
                          compile_action_infer=args.compile_action_infer, seed=args.seed)
    WalkerPolicyServer(policy, execution_horizon=args.execution_horizon).run(args.host, args.port)


if __name__ == "__main__":
    main()
