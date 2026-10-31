"""Lightweight, versioned Walker wire contract (no model/runtime imports)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
from pathlib import Path

PROTOCOL = "fastwam.walker.v1"
STATE_DIM = 65
ACTION_DIM = 48
MODEL_HZ = 30
MAX_MESSAGE_BYTES = 12 * 1024 * 1024
MAX_PNG_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_IMAGE_SIDE = 8192
MAX_PROMPT_BYTES = 16384
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ProtocolError(ValueError):
    """Malformed data or an incompatible deployment contract."""


def _reject_constant(value):
    raise ProtocolError(f"non-finite JSON number: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(raw):
    try:
        return json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ProtocolError(f"invalid JSON: {exc}") from exc


def _canonical_value(value):
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ProtocolError("conversion keys must be strings")
        return {key: _canonical_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolError("conversion contains non-finite numbers")
        return int(value) if value.is_integer() else value
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise ProtocolError(f"conversion contains non-JSON value: {type(value).__name__}")


def layout_hash(conversion: dict | str | Path) -> str:
    """SHA256 of the complete semantic conversion JSON, not its file bytes.

    Object key order, whitespace and integer-vs-integral-float spelling do not
    matter. Array order and every metadata field do matter. The policy and robot
    bridge must use the same conversion document, not selected layout fields.
    """
    if isinstance(conversion, (str, Path)):
        conversion = strict_json_loads(Path(conversion).read_text(encoding="utf-8"))
    if not isinstance(conversion, dict):
        raise ProtocolError("conversion JSON must be an object")
    canonical = json.dumps(_canonical_value(conversion), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_contract(conversion: dict | str | Path) -> dict:
    return dict(protocol=PROTOCOL, state_dim=STATE_DIM, action_dim=ACTION_DIM,
                model_hz=MODEL_HZ, layout_hash=layout_hash(conversion))


def validate_contract(contract: dict, expected: dict | None = None) -> None:
    if not isinstance(contract, dict):
        raise ProtocolError("policy contract must be an object")
    expected = expected or dict(protocol=PROTOCOL, state_dim=STATE_DIM,
                                action_dim=ACTION_DIM, model_hz=MODEL_HZ)
    for key, value in expected.items():
        actual = contract.get(key)
        if isinstance(actual, bool) or actual != value:
            raise ProtocolError(f"contract mismatch for {key}: expected {value!r}, received {actual!r}")
    digest = contract.get("layout_hash")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ProtocolError("layout_hash must be a lowercase SHA256 hex digest")


def encode_message(data: dict) -> str:
    try:
        raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        size = len(raw.encode("utf-8"))
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ProtocolError(f"message is not valid JSON: {exc}") from exc
    if size > MAX_MESSAGE_BYTES:
        raise ProtocolError("message exceeds byte limit")
    return raw


def decode_message(raw) -> dict:
    if not isinstance(raw, str):
        raise ProtocolError("messages must be JSON text frames")
    if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ProtocolError("message exceeds byte limit")
    data = strict_json_loads(raw)
    if not isinstance(data, dict):
        raise ProtocolError("message must be a JSON object")
    return data


def validate_request_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ProtocolError("request_id must be a string or integer")
    if isinstance(value, str) and (not value or len(value) > 128):
        raise ProtocolError("request_id string length must be 1..128")
    if isinstance(value, int) and not -(2**53) < value < 2**53:
        raise ProtocolError("request_id integer exceeds exact JSON range")
    return value


def validate_prompt(prompt) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ProtocolError("prompt must be nonempty task text")
    if len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise ProtocolError("prompt exceeds byte limit")
    return prompt


def finite_vector(value, dimension: int, name: str):
    import numpy as np

    array = np.asarray(value)
    if array.shape != (dimension,) or array.dtype.kind not in "fiu":
        raise ProtocolError(f"{name} must contain exactly {dimension} real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise ProtocolError(f"{name} must contain finite float32 values")
    return array


def _validate_image_size(width: int, height: int):
    if min(width, height) <= 0 or max(width, height) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
        raise ProtocolError("head_camera exceeds image dimension/pixel limit")


def encode_head_png(head_rgb) -> str:
    """Encode native-resolution RGB. Never resize or compose an L-shape."""
    import numpy as np
    from PIL import Image

    array = np.asarray(head_rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ProtocolError("head_rgb must be HxWx3 uint8 RGB")
    _validate_image_size(array.shape[1], array.shape[0])
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG", compress_level=1)
    payload = buffer.getvalue()
    if len(payload) > MAX_PNG_BYTES:
        raise ProtocolError("head_camera PNG exceeds byte limit")
    return base64.b64encode(payload).decode("ascii")


def decode_head_png(encoded):
    import numpy as np
    from PIL import Image

    if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_PNG_BYTES + 2) // 3):
        raise ProtocolError("head_camera must be size-limited base64 PNG")
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ProtocolError("head_camera is not valid base64") from exc
    if len(payload) > MAX_PNG_BYTES or not payload.startswith(PNG_SIGNATURE):
        raise ProtocolError("head_camera must be size-limited PNG")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            _validate_image_size(*image.size)
            if image.format != "PNG" or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ProtocolError("head_camera must be a single RGB PNG")
            image.verify()
        with Image.open(io.BytesIO(payload)) as image:
            return np.array(image, dtype=np.uint8, copy=True)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ProtocolError(f"invalid head_camera PNG: {exc}") from exc


def decode_observation(data: dict):
    state = finite_vector(data.get("state"), STATE_DIM, "state")
    prompt = validate_prompt(data.get("prompt"))
    images = data.get("images")
    if not isinstance(images, dict) or set(images) != {"head_camera"}:
        raise ProtocolError("images must contain only head_camera")
    return decode_head_png(images["head_camera"]), state, prompt
