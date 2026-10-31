"""Best-effort monitor transport, independent of the robot control connection."""

from __future__ import annotations

import inspect

from .client import WalkerPolicyClient
from .live_viewer import MAX_TELEMETRY_BYTES, validate_telemetry
from .protocol import ProtocolError, decode_message, encode_message


class TelemetrySender:
    """Run in a dedicated thread; sample() performs no network operations.

    Probe clients only ping, never reset or predict. Every reconnect probes again
    because control reset/disconnect revokes credentials. A single latest sample
    is encoded per iteration; there is no queue and no retained camera payload.
    All monitor failures are isolated from the control/safety threads.
    """

    def __init__(self, host, port, conversion_json, source, sample, stop_event):
        self.host, self.port = host, port
        self.conversion_json = conversion_json
        self.source = source
        self.sample = sample
        self.stop_event = stop_event

    def _connect(self, url):
        from websockets.sync.client import connect

        kwargs = dict(open_timeout=2.0, close_timeout=0.5, max_size=MAX_TELEMETRY_BYTES,
                      compression=None)
        params = inspect.signature(connect).parameters
        if "proxy" in params:
            kwargs["proxy"] = None
        if "ping_interval" in params:
            kwargs["ping_interval"] = None
        return connect(url, **kwargs)

    def run(self):
        while not self.stop_event.is_set():
            try:
                with WalkerPolicyClient(host=self.host, port=self.port, timeout=2.0,
                                        conversion_json=self.conversion_json,
                                        telemetry_source=self.source) as probe:
                    reply = probe.ping()
                    cap = reply.get("viewer")
                    # Old servers and disallowed passive sources are harmless.
                    if not isinstance(cap, dict) or cap.get("version") != 1 or cap.get("path") != "/telemetry" or not isinstance(cap.get("token"), str):
                        self.stop_event.wait(1.0)
                        continue
                    with self._connect(probe.ws_url + "/telemetry") as socket:
                        while not self.stop_event.is_set():
                            sample = self.sample()
                            if not isinstance(sample, dict):
                                raise ProtocolError("telemetry sample must be an object")
                            bridge, streams = validate_telemetry(sample.get("bridge"), sample.get("streams"))
                            raw = encode_message(dict(type="telemetry", token=cap["token"], source=self.source,
                                                      contract=probe.contract, bridge=bridge, streams=streams))
                            if len(raw.encode("utf-8")) > MAX_TELEMETRY_BYTES:
                                raise ProtocolError("telemetry sample exceeds byte limit")
                            socket.send(raw)
                            ack = decode_message(socket.recv(timeout=2.0))
                            if ack.get("type") != "telemetry_ack":
                                raise ProtocolError("telemetry rejected")
                            self.stop_event.wait(0.2)
            except Exception:
                # Never request control reset, mutate bridge state, or allow a
                # monitoring failure to escape into the independent publisher.
                self.stop_event.wait(0.5)
