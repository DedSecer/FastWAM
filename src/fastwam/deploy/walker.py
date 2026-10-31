"""ROS-free Walker state65 layout, feedback validation and control safety.

No state projection: gravity and both pelvis-relative wrist poses are sent to
FastWAM. Clock arguments are monotonic seconds, never ROS/wall time. These
checks supplement, not replace, the onboard controller and physical E-stop.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .walker_fk import DEFAULT_MODEL, WalkerForwardKinematics

MODEL_HZ = 30.0
PUBLISH_HZ = 100.0
WAM_STATE_DIM, WAM_ACTION_DIM, MIMIC_DIM, NUM_JOINTS, HAND_DIM = 65, 48, 36, 30, 6
CONTROL_MODE_POLICY = 2
WBC_JOINT_ORDER = (
    "hip_roll_l", "hip_pitch_l", "hip_yaw_l", "knee_pitch_l", "ankle_pitch_l", "ankle_roll_l",
    "hip_roll_r", "hip_pitch_r", "hip_yaw_r", "knee_pitch_r", "ankle_pitch_r", "ankle_roll_r",
    "waist_yaw", "head_yaw", "head_pitch", "head_roll",
    "shoulder_pitch_l", "shoulder_roll_l", "shoulder_yaw_l", "elbow_pitch_l", "elbow_yaw_l",
    "wrist_pitch_l", "wrist_roll_l",
    "shoulder_pitch_r", "shoulder_roll_r", "shoulder_yaw_r", "elbow_pitch_r", "elbow_yaw_r",
    "wrist_pitch_r", "wrist_roll_r",
)
CAN_ID_BY_INDEX = (51, 52, 53, 54, 55, 56, 61, 62, 63, 64, 65, 66, 31, 3, 2, 1,
                   11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27)
CAN_ID_BY_NAME = dict(zip(WBC_JOINT_ORDER, CAN_ID_BY_INDEX))
GROUP_IDS = {"leg": set(CAN_ID_BY_INDEX[:12]), "waist": {31}, "head": {1, 2, 3},
             "arm": set(CAN_ID_BY_INDEX[16:])}
MIMIC_FIELDS = (("base_linear_velocity_cmd_xy", 2), ("base_height_cmd", 1),
                ("base_roll_pitch_cmd", 2), ("base_yaw_rate_cmd", 1), ("joint_position_cmd", 30))
ACTION_FIELDS = dict((*MIMIC_FIELDS, ("left_hand_cmd", 6), ("right_hand_cmd", 6)))
STATE_FIELDS = {"joint_position": 30, "left_hand_position": 6, "right_hand_position": 6,
                "base_rpy": 3, "base_angular_velocity": 3, "base_gravity_direction": 3,
                "left_ee_position_quat_xyzw": 7, "right_ee_position_quat_xyzw": 7}


def strip_joint(name):
    return str(name).removesuffix("_joint")


def finite_vector(values, size, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape ({size},) and contain only finite values")
    return array.copy()


def positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _slices(entries, fields, total):
    if not isinstance(entries, list):
        raise ValueError("layout must be a list")
    out, used = {}, np.zeros(total, dtype=bool)
    for entry in entries:
        name, start, size = entry["name"], entry["offset"], entry["size"]
        if type(start) is not int or type(size) is not int or size <= 0:
            raise ValueError("layout offsets/sizes must be positive integer widths")
        if name in out or name not in fields or size != fields[name] or start < 0 or start + size > total:
            raise ValueError(f"invalid layout field {name}")
        if used[start:start + size].any():
            raise ValueError("overlapping layout")
        used[start:start + size] = True
        out[name] = slice(start, start + size)
    if not used.all() or set(out) != set(fields):
        raise ValueError("incomplete layout")
    return out


class WalkerWBCLayout:
    def __init__(self, meta, fk_model=DEFAULT_MODEL):
        if (meta.get("state_dim"), meta.get("action_dim")) != (65, 48):
            raise ValueError("FastWAM Walker requires state65 and action48")
        self.meta = meta
        self.state = _slices(meta.get("state_layout"), STATE_FIELDS, 65)
        self.action = _slices(meta.get("action_layout"), ACTION_FIELDS, 48)
        self.joint_order = list(meta["joint_order"])
        names = [strip_joint(n) for n in self.joint_order]
        if len(names) != 30 or set(names) != set(WBC_JOINT_ORDER):
            raise ValueError("joint_order must contain exactly the Walker 30 joints")
        if meta.get("joints_without_feedback"):
            raise ValueError("full state65 requires feedback for every joint")
        if not str(meta.get("ee_pose_frame", "")).startswith("pelvis-relative"):
            raise ValueError("FK frame must be pelvis-relative")
        if set(meta.get("ee_frames", {})) != {"left", "right"}:
            raise ValueError("both wrist FK frames must be specified")
        self.joint_permutation = np.array([names.index(n) for n in WBC_JOINT_ORDER])
        self.index_by_can = {CAN_ID_BY_NAME[n]: i for i, n in enumerate(names)}
        self.fk = WalkerForwardKinematics(self.joint_order, meta["ee_frames"], fk_model)

    @classmethod
    def from_json(cls, path, **kwargs):
        return cls(json.loads(Path(path).read_text()), **kwargs)

    def to_mimic(self, action):
        a = finite_vector(action, 48, "action")
        parts = [a[self.action[n]] for n, _ in MIMIC_FIELDS]
        parts[-1] = parts[-1][self.joint_permutation]
        return np.concatenate(parts)

    def hands(self, action):
        a = finite_vector(action, 48, "action")
        return a[self.action["left_hand_cmd"]], a[self.action["right_hand_cmd"]]

    def zero_velocity(self, action):
        a = finite_vector(action, 48, "hold")
        a[self.action["base_linear_velocity_cmd_xy"]] = 0
        a[self.action["base_yaw_rate_cmd"]] = 0
        return a

    def measured_hold(self, state, base_height=1.0):
        s = finite_vector(state, 65, "state65")
        a = np.zeros(48)
        for dest, source in (("joint_position_cmd", "joint_position"),
                             ("left_hand_cmd", "left_hand_position"),
                             ("right_hand_cmd", "right_hand_position")):
            a[self.action[dest]] = s[self.state[source]]
        a[self.action["base_height_cmd"]] = positive(base_height, "base_height")
        a[self.action["base_roll_pitch_cmd"]] = s[self.state["base_rpy"]][:2]
        return a


def gravity_direction(base_rpy):
    """R.T @ [0,0,-1], R = Rz(yaw) Ry(pitch) Rx(roll).

    Original walker_teleop_to_lerobot.gravity_direction uses Rotation(quat).inv()
    on world-down. This is its NumPy Euler equivalent for the hardware IMU's RPY.
    """
    roll, pitch, _ = finite_vector(base_rpy, 3, "RPY")
    return np.array([np.sin(pitch), -np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch)])


def assemble_state(layout, *, joint_position, left_hand, right_hand, base_rpy, base_angular_velocity):
    fields = {"joint_position": joint_position, "left_hand_position": left_hand,
              "right_hand_position": right_hand, "base_rpy": base_rpy,
              "base_angular_velocity": base_angular_velocity,
              "base_gravity_direction": gravity_direction(base_rpy)}
    for side, (xyz, quat) in layout.fk.ee_poses(joint_position).items():
        fields[f"{side}_ee_position_quat_xyzw"] = np.r_[xyz, quat]
    out = np.empty(65)
    for name, value in fields.items():
        out[layout.state[name]] = finite_vector(value, STATE_FIELDS[name], name)
    return finite_vector(out, 65, "state65")


class WalkerRobotConfig:
    """Reads the actual runner YAML; never substitute dataset statistics."""
    def __init__(self, doc):
        if not isinstance(doc, dict) or doc.get("robot") != "walker":
            raise ValueError("robot-config must describe walker")
        self.joint_order = doc["joint_order_policy"]
        if [strip_joint(n) for n in self.joint_order] != list(WBC_JOINT_ORDER):
            raise ValueError("robot-config joint_order_policy does not match hardware publish order")
        if doc["observation"]["n_mimic_obs"] != 36:
            raise ValueError("robot-config observation.n_mimic_obs must be 36")
        self.default_dof_pos = finite_vector(doc["default_dof_pos"], 30, "default_dof_pos")
        # observation_builder.cpp's default_mimic_observation uses z=1.0.
        self.base_height = positive(doc.get("default_base_height", 1.0), "default_base_height")

    @classmethod
    def from_yaml(cls, path):
        import yaml
        return cls(yaml.safe_load(Path(path).read_text()))


class ActionBounds:
    """Physical joint limits from a local URDF; conservative base/hand envelope.

    URDF safety_controller limits further narrow hard limits. Continuous,
    missing, duplicate or unbounded joints are rejected. No training min/max.
    """
    def __init__(self, layout, urdf_path, *, max_vxy=0.3, max_yaw_rate=0.3,
                 min_height=0.6, max_height=1.1, max_tilt=0.3):
        self.layout = layout
        lo, hi = np.zeros(48), np.zeros(48)
        for field, low, high in (
            ("base_linear_velocity_cmd_xy", -positive(max_vxy, "max_vxy"), max_vxy),
            ("base_yaw_rate_cmd", -positive(max_yaw_rate, "max_yaw_rate"), max_yaw_rate),
            ("base_height_cmd", positive(min_height, "min_height"), positive(max_height, "max_height")),
            ("base_roll_pitch_cmd", -positive(max_tilt, "max_tilt"), max_tilt),
            ("left_hand_cmd", 0., 1.), ("right_hand_cmd", 0., 1.),
        ):
            lo[layout.action[field]], hi[layout.action[field]] = low, high
        root = ET.parse(urdf_path).getroot()
        if root.tag != "robot":
            raise ValueError("--urdf must be a local expanded URDF, not MJCF or xacro")
        limits = {}
        for joint in root.findall("joint"):
            name = strip_joint(joint.get("name", ""))
            if name not in WBC_JOINT_ORDER:
                continue
            limit = joint.find("limit")
            if name in limits or joint.get("type") != "revolute" or limit is None:
                raise ValueError(f"invalid/bounded revolute URDF joint required: {name}")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not np.isfinite([lower, upper]).all():
                raise ValueError(f"nonfinite URDF limits: {name}")
            safety = joint.find("safety_controller")
            if safety is not None:
                soft = [float(safety.get("soft_lower_limit", lower)),
                        float(safety.get("soft_upper_limit", upper))]
                if not np.isfinite(soft).all():
                    raise ValueError(f"nonfinite URDF safety limits: {name}")
                lower, upper = max(lower, soft[0]), min(upper, soft[1])
            limits[name] = (lower, upper)
        if set(limits) != set(WBC_JOINT_ORDER):
            raise ValueError(f"URDF missing joint limits: {sorted(set(WBC_JOINT_ORDER) - set(limits))}")
        pairs = np.array([limits[strip_joint(n)] for n in layout.joint_order])
        lo[layout.action["joint_position_cmd"]], hi[layout.action["joint_position_cmd"]] = pairs.T
        if not np.isfinite([lo, hi]).all() or np.any(lo > hi):
            raise ValueError("invalid physical bounds")
        self.lower, self.upper = lo, hi

    def clip(self, action):
        # Infinities must never be made finite by clipping.
        return np.clip(finite_vector(action, 48, "policy action"), self.lower, self.upper)

    def validate_hold(self, action):
        action = finite_vector(action, 48, "measured hold")
        if np.any(action < self.lower) or np.any(action > self.upper):
            raise ValueError("measured startup hold lies outside physical bounds; refusing to actuate")
        return action


class FeedbackStore:
    """Caller serializes updates/readout. Every joint and group has its own age."""
    def __init__(self, layout):
        self.layout = layout
        self.joints = np.zeros(30)
        self.joint_stamps = np.full(30, -np.inf)
        self.group_stamps = {name: -np.inf for name in GROUP_IDS}
        self.hands = {side: np.zeros(6) for side in ("left", "right")}
        self.hand_stamps = {side: np.full(6, -np.inf) for side in self.hands}
        self.rpy, self.omega = np.zeros(3), np.zeros(3)
        self.imu_stamp = self.image_stamp = -np.inf
        self.image = None

    def ingest_joints(self, group, samples, now):
        if group not in GROUP_IDS:
            raise ValueError("unknown feedback group")
        samples = list(samples)
        ids = [int(can_id) for can_id, _ in samples]
        if not samples or len(ids) != len(set(ids)) or not set(ids) <= GROUP_IDS[group]:
            raise ValueError("invalid, duplicate or wrong-group CAN id")
        values = finite_vector([v for _, v in samples], len(samples), "joint feedback")
        for can_id, value in zip(ids, values):
            index = self.layout.index_by_can[can_id]
            self.joints[index], self.joint_stamps[index] = value, now
        self.group_stamps[group] = now

    def ingest_hand(self, side, names, positions, now):
        names = list(names)
        if not names:
            # Legacy Inspire JointState omits names: exactly six positions use
            # the same fixed 1..6 order as LocoManip-WAM. Never infer partial order.
            finite_vector(positions, 6, "unnamed hand feedback")
            names = list("123456")
        if side not in self.hands or len(names) != len(set(names)) or not set(names) <= set("123456"):
            raise ValueError("hand feedback requires unique joint names 1..6")
        values = finite_vector(positions, len(names), "hand feedback")
        for name, value in zip(names, values):
            index = int(name) - 1
            self.hands[side][index], self.hand_stamps[side][index] = value, now

    def ingest_imu(self, rpy, omega, now):
        rpy, omega = finite_vector(rpy, 3, "IMU RPY"), finite_vector(omega, 3, "IMU omega")
        self.rpy, self.omega, self.imu_stamp = rpy, omega, now

    def ingest_image(self, image, now):
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
            raise ValueError("head RGB must be a nonempty uint8 HWC image")
        self.image, self.image_stamp = image.copy(), now

    def freshness_reason(self, now, timeout):
        checks = [("joint feedback", self.joint_stamps), ("IMU", [self.imu_stamp]),
                  ("head RGB", [self.image_stamp])]
        checks += [(f"{g} status", [t]) for g, t in self.group_stamps.items()]
        checks += [(f"{s} hand", t) for s, t in self.hand_stamps.items()]
        for name, stamps in checks:
            ages = now - np.asarray(stamps)
            if np.any(~np.isfinite(ages)) or np.any(ages < 0) or np.any(ages > timeout):
                return f"missing/stale {name}"
        return ""

    def state(self):
        return assemble_state(self.layout, joint_position=self.joints, left_hand=self.hands["left"],
                              right_hand=self.hands["right"], base_rpy=self.rpy,
                              base_angular_velocity=self.omega)


@dataclass(frozen=True)
class RequestToken:
    generation: int
    serial: int
    started: float


class SafetyController:
    """Pure control state machine; all methods require the caller's short mutex.

    Sensor/mode/transport faults invalidate the generation, clear interpolation,
    and require a successful server reset before another request. Slow inference
    within request_timeout is not a fault: it may finish while hold continues.
    Only the matching in-flight token may install an action.
    """
    def __init__(self, layout, bounds=None, *, state_timeout=0.2, request_timeout=30.,
                 max_stale=0.5, ramp_s=3., base_height=1.0):
        self.layout, self.bounds = layout, bounds
        self.state_timeout = positive(state_timeout, "state_timeout")
        self.request_timeout = positive(request_timeout, "request_timeout")
        self.max_stale = positive(max_stale, "max_stale")
        self.ramp_s = positive(ramp_s, "ramp_s")
        self.base_height = positive(base_height, "base_height")
        self.mode = None
        self.generation = self.serial = 0
        self.reset_required = True
        self.clipped_actions = 0
        self.clipped_dimension_counts = np.zeros(48, dtype=np.int64)
        self.last_clipped_dims = []
        self.inflight = None
        self.hold = self.target = self.previous = None
        self.accepted_at = -np.inf
        self.ready = False
        self.reason = "waiting for measured state"
        self._unhealthy = True
        self._ramp_from = None
        self._ramp_left = self.ramp_s
        self._ramp_elapsed = 0.
        self._last_tick = None
        self._stalled = False
        self._recapture_hold = True

    def fault(self, reason):
        self.generation += 1
        self.reset_required = True
        self.inflight = None
        self.target = self.previous = None
        self._ramp_from = None
        self._ramp_left, self._ramp_elapsed = self.ramp_s, 0.
        self.reason = str(reason)
        if self.hold is not None:
            self.hold = self.layout.zero_velocity(self.hold)

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self.fault(f"control mode changed to {mode}")
            self._recapture_hold = True
            self.ready = False
            self._unhealthy = True

    def update_health(self, feedback, now):
        reason = feedback.freshness_reason(now, self.state_timeout)
        if not reason and (self.hold is None or self._recapture_hold):
            hold = self.layout.measured_hold(feedback.state(), self.base_height)
            if self.bounds is not None:
                hold = self.bounds.validate_hold(hold)
            self.hold = hold
            self._recapture_hold = False
        reason = reason or ("runner is not in POLICY" if self.mode != CONTROL_MODE_POLICY else "")
        if reason:
            if not self._unhealthy:
                self.fault(reason)
            self.reason = reason
            self._unhealthy = True
            self.ready = False
        else:
            self.ready, self._unhealthy = True, False
        if self.inflight is not None and now - self.inflight.started > self.request_timeout:
            self.fault("network request deadline exceeded")
        return self.ready

    def reset_token(self):
        return self.generation if self.ready and self.reset_required else None

    def finish_reset(self, generation):
        if generation == self.generation and self.ready:
            self.reset_required = False
            return True
        return False

    def begin_request(self, now):
        if not self.ready or self.reset_required or self.inflight is not None or self.hold is None:
            return None
        self.serial += 1
        self.inflight = RequestToken(self.generation, self.serial, now)
        return self.inflight

    def accept(self, token, action, now):
        if token != self.inflight or token.generation != self.generation or not self.ready or self.reset_required:
            return False
        if now - token.started > self.request_timeout:
            self.fault("late network result")
            return False
        try:
            action = finite_vector(action, 48, "policy action")
            self.last_clipped_dims = []
            if self.bounds is not None:
                raw_action = action
                action = self.bounds.clip(action)
                self.last_clipped_dims = np.flatnonzero(action != raw_action).tolist()
                if self.last_clipped_dims:
                    self.clipped_actions += 1
                    self.clipped_dimension_counts[self.last_clipped_dims] += 1
        except ValueError:
            self.fault("invalid policy action")
            raise
        self.inflight = None
        self.previous, self.target = self.hold.copy(), action.copy()
        self.accepted_at = now
        self.reason = "active"
        return True

    def sample(self, now):
        if self.hold is None:
            return None  # No invented startup pose is ever published.
        dt = 0. if self._last_tick is None else max(0., min(now - self._last_tick, 1 / PUBLISH_HZ * 2))
        self._last_tick = now
        active = self.ready and not self.reset_required and self.target is not None and now - self.accepted_at <= self.max_stale
        if not active:
            self.hold = self.layout.zero_velocity(self.hold)
            if not self._stalled:
                self._ramp_left = max(0., self._ramp_left - self._ramp_elapsed)
                self._ramp_elapsed, self._ramp_from = 0., None
            self._stalled = True
            # Hold is intentionally independent of the network request. A healthy
            # long inference may still complete; sensor/mode faults cannot.
            return self.hold.copy()
        self._stalled = False
        alpha = np.clip((now - self.accepted_at) * MODEL_HZ, 0., 1.)
        interpolated = self.previous * (1 - alpha) + self.target * alpha
        if self._ramp_left > 0:
            if self._ramp_from is None:
                self._ramp_from = self.hold.copy()
                dt = 0.
            self._ramp_elapsed += dt
            ramp = min(1., self._ramp_elapsed / self._ramp_left)
            interpolated = (1 - ramp) * self._ramp_from + ramp * interpolated
            if ramp == 1:
                self._ramp_left, self._ramp_elapsed = 0., 0.
        self.hold = finite_vector(interpolated, 48, "publish target")
        return self.hold.copy()
