"""RGB-only ROS 2 Walker bridge; network and publication never share a thread.

Default is dry-run: subscriptions and policy requests, but NO control publisher
is constructed. --execute requires the runner YAML and a local expanded URDF.
--publish-hands is an independent opt-in; MotionReference hand/neck arrays stay
empty. Optional telemetry runs independently of control. No OpenWAM, depth,
cv_bridge, torch or MuJoCo dependency.
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import threading
import time
import uuid

import numpy as np
from PIL import Image as PILImage

from .walker import (
    ActionBounds, FeedbackStore, GROUP_IDS, MODEL_HZ, PUBLISH_HZ, SafetyController,
    WalkerRobotConfig, WalkerWBCLayout, finite_vector, positive,
)

TOPIC_MOTION_REFERENCE = "/tienkung/motion_reference"
TOPIC_CONTROL_MODE = "/tienkung/control_mode"
TOPIC_HAND_CTRL = {s: f"/inspire_hand/ctrl/{s}_hand" for s in ("left", "right")}
TOPIC_HAND_STATE = {s: f"/inspire_hand/state/{s}_hand" for s in ("left", "right")}
TOPIC_STATUS = {s: f"/{s}/status" for s in ("leg", "arm", "waist", "head")}
TOPIC_IMU_STATUS = "/imu/status"
TOPIC_HEAD_COLOR = "/ob_camera_head/color/image_raw"
DEFAULT_CONVERSION = Path(__file__).resolve().parents[3] / "data/walker_teleop_wam/meta/conversion.json"


def decode_compressed_rgb(message):
    """Pillow's RGB output; not BGR and not compressedDepth."""
    with PILImage.open(BytesIO(bytes(message.data))) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def decode_raw_rgb(message):
    encoding = str(message.encoding).lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported raw RGB encoding {message.encoding!r}")
    h, w, stride = int(message.height), int(message.width), int(message.step)
    if h <= 0 or w <= 0 or stride < w * channels:
        raise ValueError("invalid raw RGB dimensions/stride")
    raw = bytes(message.data)
    if len(raw) != h * stride:
        raise ValueError("raw RGB buffer length must equal height * step")
    frame = np.ndarray((h, w, channels), np.uint8, buffer=raw, strides=(stride, channels, 1))
    if channels == 1:
        return np.repeat(frame, 3, axis=2)
    frame = frame[:, :, :3]
    return frame[:, :, ::-1].copy() if encoding.startswith("bgr") else frame.copy()


def positive_seconds(value):
    try:
        return positive(value, "seconds")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion-json", default=str(DEFAULT_CONVERSION))
    parser.add_argument("--robot-config", help="local tienkung runner walker_config.yaml (required for execution)")
    parser.add_argument("--urdf", help="local expanded URDF with physical limits for all 30 joints")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8848)
    parser.add_argument("--prompt", required=True, help="exact task instruction used for the deployed checkpoint")
    parser.add_argument("--execute", action="store_true", help="explicitly allow robot control publishers")
    parser.add_argument("--publish-hands", action="store_true", help="also create hand publishers (requires --execute)")
    parser.add_argument("--head-topic", default=TOPIC_HEAD_COLOR + "/compressed")
    parser.add_argument("--motion-reference-topic", default=TOPIC_MOTION_REFERENCE)
    parser.add_argument("--control-mode-topic", default=TOPIC_CONTROL_MODE)
    parser.add_argument("--state-timeout-s", type=positive_seconds, default=0.2)
    parser.add_argument("--request-timeout-s", type=positive_seconds, default=30.)
    parser.add_argument("--max-stale-s", type=positive_seconds, default=0.5,
                        help="pause targets and zero velocity during slow inference; request timeout is separate")
    parser.add_argument("--ramp-s", type=positive_seconds, default=3.)
    parser.add_argument("--max-vxy", type=positive_seconds, default=0.3)
    parser.add_argument("--max-yaw-rate", type=positive_seconds, default=0.3)
    parser.add_argument("--min-height", type=positive_seconds, default=0.6)
    parser.add_argument("--max-height", type=positive_seconds, default=1.1)
    parser.add_argument("--max-tilt", type=positive_seconds, default=0.3)
    return parser


def validate_args(args):
    if not args.prompt.strip():
        raise ValueError("--prompt must be a nonempty checkpoint task instruction")
    if args.execute and (not args.robot_config or not args.urdf):
        raise ValueError("--execute requires both --robot-config and --urdf")
    if args.publish_hands and not args.execute:
        raise ValueError("--publish-hands requires --execute; dry-run creates no control publishers")
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be in 1..65535")
    for name in ("state_timeout_s", "request_timeout_s", "max_stale_s", "ramp_s",
                 "max_vxy", "max_yaw_rate", "min_height", "max_height", "max_tilt"):
        positive(getattr(args, name), name)
    if args.min_height > args.max_height:
        raise ValueError("--min-height exceeds --max-height")


class WalkerMimicBridge:
    def __init__(self, args, *, client_factory=None, clock=time.monotonic):
        validate_args(args)
        self.args, self.clock = args, clock
        self.layout = WalkerWBCLayout.from_json(args.conversion_json)
        config = WalkerRobotConfig.from_yaml(args.robot_config) if args.robot_config else None
        bounds = ActionBounds(self.layout, args.urdf, max_vxy=args.max_vxy, max_yaw_rate=args.max_yaw_rate,
                              min_height=args.min_height, max_height=args.max_height,
                              max_tilt=args.max_tilt) if args.urdf else None
        self.feedback = FeedbackStore(self.layout)
        self.control = SafetyController(self.layout, bounds, state_timeout=args.state_timeout_s,
                                        request_timeout=args.request_timeout_s, max_stale=args.max_stale_s,
                                        ramp_s=args.ramp_s, base_height=config.base_height if config else 1.)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.client_factory = client_factory
        self.published = self.accepted = self.rejected = 0
        self.last_error = ""
        self.last_request_ms = self.queue_remaining = self.inference_ms = None
        self._last_status_log = -np.inf
        self.telemetry_source = uuid.uuid4().hex
        self._sampled_action = self._published_action = None
        self._sampled_at = self._published_at = None
        self._sampled_seq = self._published_seq = 0
        self._hands_published = False
        self._feedback_seq = 0
        # Delay every ROS import until after argument/layout/physical-limit checks.
        import rclpy
        from bodyctrl_msgs.msg import Imu, MotorStatusMsg
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Image, JointState
        from tienkung_interfaces.msg import ControlMode, MotionReference

        self._rclpy, self._MotionReference, self._JointState = rclpy, MotionReference, JointState
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node("fastwam_walker_mimic_bridge")
        self.motion_pub = None
        self.hand_pub = {}
        if args.execute:
            self.motion_pub = self.node.create_publisher(MotionReference, args.motion_reference_topic, 10)
            if args.publish_hands:
                self.hand_pub = {s: self.node.create_publisher(JointState, topic, 10)
                                 for s, topic in TOPIC_HAND_CTRL.items()}
        for group, topic in TOPIC_STATUS.items():
            self.node.create_subscription(MotorStatusMsg, topic,
                                          lambda msg, g=group: self._on_status(msg, g), 10)
        self.node.create_subscription(Imu, TOPIC_IMU_STATUS, self._on_imu, qos_profile_sensor_data)
        for side, topic in TOPIC_HAND_STATE.items():
            self.node.create_subscription(JointState, topic, lambda msg, s=side: self._on_hand(msg, s), 10)
        self.node.create_subscription(ControlMode, args.control_mode_topic, self._on_mode, 10)
        compressed = args.head_topic.endswith("/compressed")
        self.node.create_subscription(CompressedImage if compressed else Image, args.head_topic,
                                      self._on_compressed if compressed else self._on_raw, qos_profile_sensor_data)

    def _check_source_stamp(self, message, receipt_now):
        # Map acquisition age to the monotonic clock so queued samples retain
        # their existing age after receipt, rather than receiving a new timeout.
        # Headerless/zero-stamped legacy feedback uses monotonic receipt time.
        stamp = getattr(getattr(message, "header", None), "stamp", None)
        if stamp is None:
            return receipt_now
        source = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        if source == 0:
            return receipt_now
        ros_now = self.node.get_clock().now().nanoseconds * 1e-9
        if not np.isfinite(source) or ros_now - source > self.args.state_timeout_s or source - ros_now > 0.05:
            raise ValueError("stale/future sensor source timestamp")
        return receipt_now - max(0., ros_now - source)

    def _invalidate(self, kind):
        if kind in self.feedback.group_stamps:
            self.feedback.group_stamps[kind] = -np.inf
        elif kind in self.feedback.hands:
            self.feedback.hand_stamps[kind][:] = -np.inf
        elif kind == "imu":
            self.feedback.imu_stamp = -np.inf
        elif kind == "image":
            self.feedback.image_stamp = -np.inf

    def _receive(self, message, kind, update):
        now = self.clock()
        with self.lock:
            try:
                # Detect gaps BEFORE a returning sensor overwrites its old age.
                # Even a fault that recovers during one prediction invalidates it.
                self.control.update_health(self.feedback, now)
                acquisition = self._check_source_stamp(message, now)
                update(acquisition)
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:
                self._invalidate(kind)
                self.control.fault(f"invalid {kind}: {exc}")
                self.last_error = str(exc)
            finally:
                if kind in self.feedback.group_stamps or kind in self.feedback.hands:
                    self._feedback_seq += 1

    def _on_status(self, msg, group):
        self._receive(msg, group, lambda now: self.feedback.ingest_joints(
            group, [(int(item.name), float(item.pos)) for item in msg.status], now))

    def _on_hand(self, msg, side):
        self._receive(msg, side, lambda now: self.feedback.ingest_hand(side, msg.name, msg.position, now))

    def _on_imu(self, msg):
        self._receive(msg, "imu", lambda now: self.feedback.ingest_imu(
            [msg.euler.roll, msg.euler.pitch, msg.euler.yaw],
            [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], now))

    def _on_mode(self, msg):
        with self.lock:
            self.control.set_mode(int(msg.mode))

    def _image(self, msg, decoder):
        try:
            frame = decoder(msg)  # Decode outside control lock.
        except Exception as exc:
            with self.lock:
                self._invalidate("image")
                self.control.fault(f"invalid RGB: {exc}")
            return
        self._receive(msg, "image", lambda now: self.feedback.ingest_image(frame, now))

    def _on_compressed(self, msg):
        self._image(msg, decode_compressed_rgb)

    def _on_raw(self, msg):
        self._image(msg, decode_raw_rgb)

    def publish_action(self, action):
        """Caller holds the short lock through send, excluding mode transitions."""
        action = finite_vector(action, 48, "publication")
        if not self.args.execute:
            return
        msg = self._MotionReference()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.body_mimic = self.layout.to_mimic(action).tolist()
        msg.left_hand, msg.right_hand, msg.neck = [], [], []
        self.motion_pub.publish(msg)
        # Record only a successful ROS send, never the model response or dry-run.
        self._published_action = action
        self._published_at = self.clock()
        self._published_seq += 1
        self._hands_published = False
        if self.args.publish_hands:
            for side, hand in zip(("left", "right"), self.layout.hands(action)):
                hand_msg = self._JointState()
                hand_msg.header.stamp = msg.header.stamp
                hand_msg.name = [str(i) for i in range(1, 7)]
                hand_msg.position = hand.tolist()
                self.hand_pub[side].publish(hand_msg)
            self._hands_published = True
        self.published += 1

    def publish_tick(self):
        with self.lock:
            now = self.clock()
            try:
                self.control.update_health(self.feedback, now)
            except Exception as exc:
                self.control.fault(f"state/hold validation: {exc}")
                self.control.ready = False
                self.last_error = str(exc)
            action = self.control.sample(now)
            if action is not None:
                self._sampled_action = action
                self._sampled_at = now
                self._sampled_seq += 1
                self.publish_action(action)
            return action

    def publish_loop(self):
        deadline = self.clock()
        while not self.stop.is_set():
            try:
                self.publish_tick()
            except Exception as exc:
                # A failed ROS send must not permanently kill the publishing thread.
                with self.lock:
                    self.control.fault(f"publication failed: {exc}")
                    self.last_error = str(exc)
                self.node.get_logger().error(self.last_error)
            deadline = max(deadline + 1 / PUBLISH_HZ, self.clock())
            self.stop.wait(max(0., deadline - self.clock()))

    def _make_client(self):
        if self.client_factory is None:
            from .client import WalkerPolicyClient
            factory = WalkerPolicyClient
        else:
            factory = self.client_factory
        return factory(host=self.args.host, port=self.args.port, timeout=self.args.request_timeout_s,
                       conversion_json=self.args.conversion_json, prompt=self.args.prompt,
                       telemetry_source=self.telemetry_source)

    def telemetry_snapshot(self):
        """Copy bounded state under the lock; format only in the monitor thread.

        This is observational: never call update_health/sample/FK here. Missing
        feedback remains masked, including before POLICY or the first request.
        """
        now = self.clock()
        with self.lock:
            feedback, control = self.feedback, self.control
            joints, joint_stamps = feedback.joints.copy(), feedback.joint_stamps.copy()
            hands = {side: value.copy() for side, value in feedback.hands.items()}
            hand_stamps = {side: value.copy() for side, value in feedback.hand_stamps.items()}
            stamps = {**feedback.group_stamps, "imu": feedback.imu_stamp, "image": feedback.image_stamp}
            imu_rpy, imu_omega = feedback.rpy.copy(), feedback.omega.copy()
            measured_seq = self._feedback_seq
            target = None if control.target is None else control.target.copy()
            target_at, target_seq = control.accepted_at, self.accepted
            sampled = None if self._sampled_action is None else self._sampled_action.copy()
            published = None if self._published_action is None else self._published_action.copy()
            sampled_at, published_at = self._sampled_at, self._published_at
            sampled_seq, published_seq = self._sampled_seq, self._published_seq
            hands_published = self._hands_published
            reason = control.reason
            if control.ready:
                if control.reset_required:
                    reason = "waiting for server reset"
                elif control.target is not None and now - control.accepted_at > control.max_stale:
                    reason = "holding: model target stale"
                elif control.inflight is not None:
                    reason = "waiting for inference (publisher independent)"
                elif control.target is None:
                    reason = "waiting for first target"
            bridge = dict(execute=self.args.execute, publish_hands=self.args.publish_hands,
                          mode=control.mode, ready=control.ready, reason=reason, error=self.last_error,
                          accepted=self.accepted, rejected=self.rejected, published=self._published_seq,
                          clipped=control.clipped_actions, last_request_ms=self.last_request_ms,
                          queue_remaining=self.queue_remaining, inference_ms=self.inference_ms,
                          reset_required=control.reset_required, inflight=control.inflight is not None,
                          state_timeout_s=self.args.state_timeout_s, max_stale_s=control.max_stale)
        def age(stamp):
            return float(max(0., now - stamp)) if stamp is not None and np.isfinite(stamp) else None

        joint_ages = [age(stamp) for stamp in joint_stamps]
        # Invalid group messages revoke the whole group's feedback even if an
        # individual joint's last good value has not reached its age timeout.
        for group, ids in GROUP_IDS.items():
            group_age = age(stamps[group])
            if group_age is None or group_age > self.args.state_timeout_s:
                for can_id in ids:
                    joint_ages[self.layout.index_by_can[can_id]] = None
        q_valid = [value is not None and value <= self.args.state_timeout_s for value in joint_ages]
        measured = dict(q=joints.tolist(), q_valid=q_valid, q_age_s=joint_ages,
                        age_s=0., valid=all(q_valid), sample_seq=measured_seq)
        ages = {name: age(stamp) for name, stamp in stamps.items()}
        for side in ("left", "right"):
            values = [age(stamp) for stamp in hand_stamps[side]]
            measured[f"{side}_hand"] = hands[side].tolist()
            measured[f"{side}_hand_age_s"] = values
            measured[f"{side}_hand_valid"] = [value is not None and value <= self.args.state_timeout_s
                                                for value in values]
            ages[f"{side}_hand"] = max(values) if all(value is not None for value in values) else None
        bridge["feedback_age_s"] = ages
        imu_valid = ages["imu"] is not None and ages["imu"] <= self.args.state_timeout_s
        bridge["imu_rpy"] = imu_rpy.tolist() if imu_valid else None
        bridge["imu_omega"] = imu_omega.tolist() if imu_valid else None
        target_age = age(target_at)
        bridge["target_stale"] = target_age is None or target_age > bridge["max_stale_s"]
        streams = {"measured": measured}
        for name, action, stamp, seq in (("model_target", target, target_at, target_seq),
                                          ("sampled", sampled, sampled_at, sampled_seq),
                                          ("published", published, published_at, published_seq)):
            action_age = age(stamp)
            valid = action is not None and action_age is not None
            if name == "model_target":
                valid = valid and bridge["ready"] and not bridge["reset_required"] and not bridge["target_stale"]
            else:
                valid = valid and action_age <= 0.5
            streams[name] = dict(q=None if action is None else action[self.layout.action["joint_position_cmd"]].tolist(),
                                 action=None if action is None else action.tolist(),
                                 age_s=action_age, valid=bool(valid), sample_seq=seq)
        streams["published"]["hands_published"] = hands_published
        return dict(bridge=bridge, streams=streams)

    def telemetry_loop(self):
        # No control requests or reset: diagnostics also work before POLICY.
        from .telemetry import TelemetrySender

        TelemetrySender(host=self.args.host, port=self.args.port,
                        conversion_json=self.args.conversion_json, source=self.telemetry_source,
                        sample=self.telemetry_snapshot, stop_event=self.stop).run()

    def log_status(self):
        """Throttled network-thread diagnostics; never log under the control lock."""
        now = self.clock()
        if now - self._last_status_log < 2.:
            return
        self._last_status_log = now
        with self.lock:
            control = self.control
            reason = control.reason
            if control.ready:
                if control.reset_required:
                    reason = "waiting for server reset"
                elif control.inflight is not None:
                    reason = "waiting for inference (publisher independent)"
                elif control.target is None:
                    reason = "waiting for first target"
                elif now - control.accepted_at > control.max_stale:
                    reason = "holding: model target stale"
            status = (f"{'EXECUTE' if self.args.execute else 'DRY RUN'} mode={control.mode} "
                      f"reason={reason}; accepted={self.accepted} rejected={self.rejected} "
                      f"published={self.published} clipped={control.clipped_actions} "
                      f"request_ms={self.last_request_ms} queue_remaining={self.queue_remaining} "
                      f"inference_ms={self.inference_ms}")
        self.node.get_logger().info(status)

    def network_loop(self):
        client = None
        try:
            while not self.stop.is_set():
                start = self.clock()
                try:
                    with self.lock:
                        ready = self.control.update_health(self.feedback, start)
                    if not ready:
                        self.log_status()
                        self.stop.wait(1 / MODEL_HZ)
                        continue
                    if client is None:
                        client = self._make_client()
                        client.ping()  # Client strictly validates v1/layout hash/dimensions/rate.
                        with self.lock:
                            self.control.reset_required = True
                    with self.lock:
                        self.control.update_health(self.feedback, self.clock())
                        generation = self.control.reset_token()
                    if generation is not None:
                        client.reset()
                        with self.lock:
                            self.control.update_health(self.feedback, self.clock())
                            self.control.finish_reset(generation)
                    with self.lock:
                        now = self.clock()
                        self.control.update_health(self.feedback, now)
                        token = self.control.begin_request(now)
                        if token is not None:
                            image = self.feedback.image  # Immutable once stored; callbacks replace it.
                            # FK stays out of the publisher path except initial measured hold.
                            state = self.feedback.state()
                    if token is not None:
                        self.log_status()
                        request_started = self.clock()
                        try:
                            response = client.predict(image, state)
                        finally:
                            self.last_request_ms = round((self.clock() - request_started) * 1000., 1)
                        with self.lock:
                            self.queue_remaining = response.get("queue_remaining")
                            self.inference_ms = response.get("inference_ms")
                            now = self.clock()
                            self.control.update_health(self.feedback, now)
                            accepted = self.control.accept(token, response["action"], now)
                            self.accepted += int(accepted)
                            self.rejected += int(not accepted)
                            clipped = self.control.last_clipped_dims if accepted else []
                            clipping_count = self.control.clipped_actions
                        if clipped and (clipping_count == 1 or clipping_count % 30 == 0):
                            self.node.get_logger().warning(
                                f"physical limits clipped {clipping_count} actions; latest dimensions={clipped}")
                except Exception as exc:
                    with self.lock:
                        self.control.fault(f"policy connection/result: {exc}")
                        self.last_error = str(exc)
                    self.node.get_logger().error(self.last_error)
                    if client is not None:
                        try:
                            client.close()
                        except Exception:
                            pass
                        client = None
                    self.stop.wait(0.5)
                self.log_status()
                self.stop.wait(max(0., 1 / MODEL_HZ - (self.clock() - start)))
        finally:
            if client is not None:
                client.close()

    def run(self):
        publisher = threading.Thread(target=self.publish_loop, name="walker-publish-100hz", daemon=True)
        network = threading.Thread(target=self.network_loop, name="walker-policy-30hz", daemon=True)
        monitor = threading.Thread(target=self.telemetry_loop, name="walker-telemetry", daemon=True)
        self.node.get_logger().info(
            f"{'EXECUTE' if self.args.execute else 'DRY RUN (no control publishers)'}: "
            "waiting for complete measured state; POLICY-gated 3s default ramp. "
            "Keep the physical E-stop ready. Exit only after a safe controller handover.")
        publisher.start()
        network.start()
        monitor.start()
        try:
            while not self.stop.is_set() and self._rclpy.ok():
                self._rclpy.spin_once(self.node, timeout_sec=0.02)
        except KeyboardInterrupt:
            self.node.get_logger().warning("Bridge exiting: reference publication will stop; ensure safe handover.")
        finally:
            self.stop.set()
            publisher.join(timeout=2.)
            network.join(timeout=1.)
            monitor.join(timeout=0.1)
            self.node.destroy_node()


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    WalkerMimicBridge(args).run()


if __name__ == "__main__":
    main()
