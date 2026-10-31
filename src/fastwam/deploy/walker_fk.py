"""NumPy pelvis-relative FK, ported from LocoManip-WAM's Walker bridge.

The bundled MJCF retains the converter model's kinematic tree, without meshes,
actuators or dynamics. Quaternion multiplication preserves the converter's wxyz
sign convention; outputs are xyz and quaternion xyzw, not world-frame poses.
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

DEFAULT_MODEL = Path(__file__).parent / "assets" / "walker_tienkung_ei_nofinger.xml"


def _vec(element, key, default):
    value = np.asarray([float(x) for x in element.get(key, default).split()])
    if not np.isfinite(value).all():
        raise ValueError(f"nonfinite FK attribute {key}")
    return value


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def _rotate(q, v):
    return v + 2 * np.cross(q[1:], np.cross(q[1:], v) + q[0] * v)


def _unit(value):
    norm = np.linalg.norm(value)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid FK axis or quaternion")
    return value / norm


class WalkerForwardKinematics:
    def __init__(self, joint_order, ee_frames, model_path=DEFAULT_MODEL):
        root = ET.parse(model_path).getroot()
        compiler = root.find("compiler")
        if compiler is not None and compiler.get("angle", "degree") != "radian":
            raise ValueError("FK model must use radians")
        world = root.find("worldbody")
        bases = [] if world is None else [b for b in world.findall("body") if b.find("freejoint") is not None]
        if len(bases) != 1:
            raise ValueError("FK needs exactly one floating pelvis")
        index = {name: i for i, name in enumerate(joint_order)}
        if len(index) != len(joint_order):
            raise ValueError("duplicate FK joint names")
        self.num_joints = len(index)
        parents = {}

        def walk(body):
            for child in body.findall("body"):
                name = child.get("name")
                if name in parents:
                    raise ValueError("duplicate FK body name")
                parents[name] = (child, body.get("name"))
                walk(child)

        walk(bases[0])
        self._chains = {}
        for side, name in ee_frames.items():
            chain = []
            while name != bases[0].get("name"):
                body, parent = parents[name]
                if any(body.get(k) is not None for k in ("euler", "axisangle", "xyaxes", "zaxis", "childclass")) or body.find("frame") is not None:
                    raise ValueError("unsupported FK body transform")
                position = _vec(body, "pos", "0 0 0")
                quat = _unit(_vec(body, "quat", "1 0 0 0"))
                if position.shape != (3,) or quat.shape != (4,):
                    raise ValueError("invalid FK body transform shape")
                joints = []
                for joint in body.findall("joint"):
                    if joint.get("type", "hinge") != "hinge" or any(joint.get(k) is not None for k in ("class", "ref")):
                        raise ValueError("only unreferenced hinge FK joints are supported")
                    axis = _unit(_vec(joint, "axis", "0 0 1"))
                    anchor = _vec(joint, "pos", "0 0 0")
                    if axis.shape != (3,) or anchor.shape != (3,):
                        raise ValueError("invalid FK joint shape")
                    joints.append((axis, anchor, index[joint.get("name")]))
                chain.append((position, quat, joints))
                name = parent
            self._chains[side] = chain[::-1]

    def ee_poses(self, q):
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (self.num_joints,) or not np.isfinite(q).all():
            raise ValueError("FK requires finite joint angles in dataset order")
        out = {}
        for side, chain in self._chains.items():
            pos, quat = np.zeros(3), np.array([1., 0., 0., 0.])
            for body_pos, body_quat, joints in chain:
                pos += _rotate(quat, body_pos)
                quat = _quat_mul(quat, body_quat)
                for axis, anchor, qi in joints:
                    world_anchor = pos + _rotate(quat, anchor)
                    half = q[qi] / 2
                    quat = _unit(_quat_mul(quat, np.r_[np.cos(half), np.sin(half) * axis]))
                    pos = world_anchor - _rotate(quat, anchor)
            out[side] = (pos, quat[[1, 2, 3, 0]])
        return out
