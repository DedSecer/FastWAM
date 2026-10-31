"""CPU-only control tests. Never connect to ROS or publish real commands."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from fastwam.deploy.walker import (
    ACTION_FIELDS, STATE_FIELDS, ActionBounds, CAN_ID_BY_NAME, FeedbackStore, GROUP_IDS, SafetyController,
    WalkerRobotConfig, WalkerWBCLayout, WBC_JOINT_ORDER, assemble_state, gravity_direction,
)
from fastwam.deploy.ros_bridge import (
    WalkerMimicBridge, argument_parser, decode_compressed_rgb, decode_raw_rgb, validate_args,
)

ROOT = Path(__file__).resolve().parents[1]


def synthetic_metadata():
    def entries(fields):
        offset, out = 0, []
        for name, size in fields.items():
            out.append(dict(name=name, offset=offset, size=size))
            offset += size
        return out
    return dict(state_dim=65, action_dim=48,
                state_layout=entries(STATE_FIELDS), action_layout=entries(ACTION_FIELDS),
                joint_order=[name + "_joint" for name in WBC_JOINT_ORDER],
                joints_without_feedback=[],
                ee_frames={"left": "wrist_roll_l_link", "right": "wrist_roll_r_link"},
                ee_pose_frame="pelvis-relative, position + quaternion xyzw")


@pytest.fixture(autouse=True)
def synthetic_conversion(tmp_path, monkeypatch):
    # A clean clone has no training dataset. CLI mocks use explicit temporary
    # metadata via the parser default rather than ignored data/ files.
    from fastwam.deploy import ros_bridge
    path = tmp_path / "conversion.json"
    path.write_text(json.dumps(synthetic_metadata()))
    monkeypatch.setattr(ros_bridge, "DEFAULT_CONVERSION", path)
    return path


@pytest.fixture
def layout(synthetic_conversion):
    return WalkerWBCLayout.from_json(synthetic_conversion)


def fill(store, now, *, omit=None):
    for group, ids in GROUP_IDS.items():
        pairs = [(i, 0.) for i in reversed(sorted(ids)) if i != omit]
        if pairs:
            store.ingest_joints(group, pairs, now)
    for side in ("left", "right"):
        store.ingest_hand(side, list("654321"), [0.6, 0.5, 0.4, 0.3, 0.2, 0.1], now)
    store.ingest_imu([0., 0., 0.], [0.1, 0.2, 0.3], now)
    store.ingest_image(np.zeros((4, 5, 3), np.uint8), now)


def armed(layout, **kwargs):
    feedback = FeedbackStore(layout)
    fill(feedback, 1.)
    control = SafetyController(layout, **kwargs)
    control.set_mode(2)
    assert control.update_health(feedback, 1.)
    assert control.finish_reset(control.reset_token())
    return control, feedback


def test_complete_state65_gravity_and_fk(layout):
    rpy = np.array([0.25, -0.5, 0.8])
    state = assemble_state(layout, joint_position=np.zeros(30), left_hand=np.ones(6),
                           right_hand=np.zeros(6), base_rpy=rpy, base_angular_velocity=[1, 2, 3])
    assert state.shape == (65,)
    np.testing.assert_allclose(state[48:51], gravity_direction(rpy))
    roll, pitch, yaw = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    np.testing.assert_allclose(state[48:51], (rz @ ry @ rx).T @ [0., 0., -1.])
    for start in (51, 58):
        assert np.linalg.norm(state[start:start + 3]) > 0.1
        assert np.linalg.norm(state[start + 3:start + 7]) == pytest.approx(1.)
    # Base rotation must not rotate pelvis-relative wrist poses.
    other = assemble_state(layout, joint_position=np.zeros(30), left_hand=np.ones(6),
                           right_hand=np.zeros(6), base_rpy=[0, 0, 0], base_angular_velocity=[0, 0, 0])
    np.testing.assert_array_equal(other[51:], state[51:])
    assert not hasattr(layout, "project_state")


def test_can_mapping_and_dataset_permutation(layout):
    meta = deepcopy(layout.meta)
    meta["joint_order"] = list(reversed(meta["joint_order"]))
    permuted = WalkerWBCLayout(meta)
    store = FeedbackStore(permuted)
    for group, ids in GROUP_IDS.items():
        store.ingest_joints(group, [(i, i / 100.) for i in sorted(ids, reverse=True)], 1.)
    for index, name in enumerate(meta["joint_order"]):
        assert store.joints[index] == CAN_ID_BY_NAME[name.removesuffix("_joint")] / 100.
    action = np.zeros(48)
    action[6:36] = store.joints
    mimic = permuted.to_mimic(action)
    np.testing.assert_allclose(mimic[6:], [CAN_ID_BY_NAME[n] / 100. for n in WBC_JOINT_ORDER])
    for side, value in layout.fk.ee_poses(mimic[6:]).items():
        pose = permuted.fk.ee_poses(store.joints)[side]
        np.testing.assert_allclose(pose[0], value[0])
        np.testing.assert_allclose(pose[1], value[1])


@pytest.mark.parametrize("mutation", [
    lambda m: m.update(state_dim=48),
    lambda m: m["joint_order"].__setitem__(1, m["joint_order"][0]),
    lambda m: m["state_layout"][1].update(offset=0),
    lambda m: m["action_layout"][0].update(size=1),
    lambda m: m.update(joints_without_feedback=["waist_yaw_joint"]),
])
def test_invalid_layout_rejected(layout, mutation):
    meta = deepcopy(layout.meta)
    mutation(meta)
    with pytest.raises(ValueError):
        WalkerWBCLayout(meta)


def test_per_joint_and_group_freshness(layout):
    store = FeedbackStore(layout)
    fill(store, 1.)
    assert store.freshness_reason(1.1, 0.5) == ""
    fill(store, 1.7, omit=51)
    assert "joint feedback" in store.freshness_reason(1.7, 0.5)
    store.ingest_joints("leg", [(51, 0.)], 1.7)
    assert store.freshness_reason(1.7, 0.5) == ""
    store.group_stamps["head"] = 0.
    assert "head status" in store.freshness_reason(1.7, 0.5)
    with pytest.raises(ValueError):
        store.ingest_joints("arm", [(51, 0.)], 2.)
    with pytest.raises(ValueError):
        store.ingest_joints("arm", [(11, np.inf)], 2.)
    with pytest.raises(ValueError):
        store.ingest_joints("arm", [(11, 0.), (11, 1.)], 2.)


def test_hand_names_and_individual_ages(layout):
    store = FeedbackStore(layout)
    fill(store, 1.)
    np.testing.assert_allclose(store.hands["left"], np.arange(1, 7) / 10.)
    fill(store, 2.)
    store.hand_stamps["left"][0] = 1.
    store.ingest_hand("left", ["2"], [0.8], 2.)
    assert "left hand" in store.freshness_reason(2., 0.5)
    store.ingest_hand("left", [], [0.3] * 6, 2.)
    np.testing.assert_allclose(store.hands["left"], 0.3)
    with pytest.raises(ValueError):
        store.ingest_hand("left", [], [0.] * 5, 2.)


def test_initial_measured_hold_and_policy_gate(layout):
    store, control = FeedbackStore(layout), SafetyController(layout)
    assert control.sample(0.) is None
    assert not control.update_health(store, 0.)
    fill(store, 1.)
    store.joints[:] = np.arange(30) / 100.
    assert not control.update_health(store, 1.)
    hold = control.sample(1.)
    np.testing.assert_array_equal(hold[6:36], store.joints)
    np.testing.assert_array_equal(hold[[0, 1, 5]], 0.)
    assert control.begin_request(1.) is None
    control.set_mode(2)
    control.update_health(store, 1.)
    assert control.begin_request(1.) is None  # reset mandatory
    control.finish_reset(control.reset_token())
    assert control.begin_request(1.) is not None


def test_ramp_interpolation_and_sensor_fault(layout):
    control, store = armed(layout, state_timeout=10., max_stale=10.)
    token = control.begin_request(1.)
    action = control.hold.copy()
    action[0], action[6], action[36] = 0.2, 1., 1.
    assert control.accept(token, action, 1.)
    start = control.sample(1.)
    assert start[6] == 0.
    for now in np.arange(1.01, 2.51, 0.01):
        mid = control.sample(float(now))
    assert 0.45 < mid[6] < 0.55
    for now in np.arange(2.51, 4.02, 0.01):
        end = control.sample(float(now))
    assert end[6] == pytest.approx(1.)
    for group in store.group_stamps:
        store.group_stamps[group] = -np.inf
    control.update_health(store, 4.1)
    held = control.sample(4.1)
    assert held[6] == end[6]
    np.testing.assert_array_equal(held[[0, 1, 5]], 0.)
    assert control.target is None and control.reset_required


@pytest.mark.parametrize("fault", ["sensor", "mode", "network"])
def test_fault_generation_rejects_results_after_recovery(layout, fault):
    control, store = armed(layout, request_timeout=0.4)
    token = control.begin_request(1.)
    generation = control.generation
    if fault == "sensor":
        control.update_health(store, 1.6)
    elif fault == "mode":
        control.set_mode(0)
        control.set_mode(2)
    else:
        fill(store, 1.5)
        control.update_health(store, 1.5)
    fill(store, 1.7)
    control.update_health(store, 1.7)
    assert control.generation > generation
    assert not control.accept(token, np.zeros(48), 1.7)
    assert not control.finish_reset(generation)
    assert control.reset_required
    assert control.finish_reset(control.reset_token())
    assert control.begin_request(1.7) is not None


def test_slow_inference_is_not_sensor_fault(layout):
    control, store = armed(layout, max_stale=0.1, request_timeout=5.)
    token = control.begin_request(1.)
    for now in np.arange(1., 3., 0.05):
        fill(store, now)
        assert control.update_health(store, now)
        np.testing.assert_array_equal(control.sample(now)[[0, 1, 5]], 0.)
    assert control.accept(token, control.hold, 3.)
    assert not control.reset_required


def test_nan_action_faults_before_clipping(layout, tmp_path):
    bounds = make_bounds(layout, tmp_path)
    for bad in (np.nan, np.inf, -np.inf):
        action = np.zeros(48)
        action[0] = bad
        with pytest.raises(ValueError):
            bounds.clip(action)
        control, _ = armed(layout)
        token = control.begin_request(1.)
        with pytest.raises(ValueError):
            control.accept(token, action, 1.)
        assert control.reset_required and control.target is None


def make_bounds(layout, tmp_path):
    path = tmp_path / "robot.urdf"
    joints = "".join(f'<joint name="{n}_joint" type="revolute"><limit lower="-1" upper="1"/></joint>'
                     for n in WBC_JOINT_ORDER)
    path.write_text(f'<robot name="walker">{joints}</robot>')
    return ActionBounds(layout, path)


def test_physical_bounds_and_robot_config(layout, tmp_path):
    bounds = make_bounds(layout, tmp_path)
    action = np.full(48, 100.)
    clipped = bounds.clip(action)
    assert np.max(clipped[6:36]) == 1.
    assert clipped[0] == 0.3 and clipped[2] == 1.1
    with pytest.raises(ValueError):
        bounds.validate_hold(action)
    control, _ = armed(layout, bounds=bounds)
    token = control.begin_request(1.)
    assert control.accept(token, action, 1.)
    assert control.clipped_actions == 1
    assert control.last_clipped_dims == list(range(48))
    np.testing.assert_array_equal(control.clipped_dimension_counts, np.ones(48))
    path = tmp_path / "missing.urdf"
    path.write_text('<robot name="missing"/>')
    with pytest.raises(ValueError):
        ActionBounds(layout, path)
    config = dict(robot="walker", joint_order_policy=list(WBC_JOINT_ORDER),
                  default_dof_pos=[0.] * 30, observation={"n_mimic_obs": 36})
    assert WalkerRobotConfig(config).base_height == 1.
    config["joint_order_policy"] = list(reversed(WBC_JOINT_ORDER))
    with pytest.raises(ValueError):
        WalkerRobotConfig(config)


def test_raw_rgb_stride_and_compressed_color():
    raw = bytes([255, 0, 0, 0, 255, 0, 99, 99, 0, 0, 255, 1, 2, 3, 99, 99])
    msg = NS(height=2, width=2, step=8, encoding="rgb8", data=raw)
    decoded = decode_raw_rgb(msg)
    np.testing.assert_array_equal(decoded, [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [1, 2, 3]]])
    msg.encoding = "bgr8"
    np.testing.assert_array_equal(decode_raw_rgb(msg), decoded[:, :, ::-1])
    msg.step = 5
    with pytest.raises(ValueError):
        decode_raw_rgb(msg)
    buffer = BytesIO()
    Image.fromarray(decoded).save(buffer, format="PNG")
    np.testing.assert_array_equal(decode_compressed_rgb(NS(data=buffer.getvalue())), decoded)


def test_dry_run_default_and_execution_checks():
    parser = argument_parser()
    args = parser.parse_args(["--prompt", "test task"])
    validate_args(args)
    assert not args.execute and not args.publish_hands
    with pytest.raises(ValueError):
        validate_args(parser.parse_args(["--execute", "--prompt", "test task"]))
    with pytest.raises(ValueError):
        validate_args(parser.parse_args(["--publish-hands", "--prompt", "test task"]))
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_walker_bridge.py"), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--execute" in result.stdout


def mock_ros(monkeypatch):
    class Message:
        def __init__(self):
            self.header = NS(stamp=NS(sec=0, nanosec=0))
    publishers = []
    logger = NS(info=lambda *a: None, error=lambda *a: None, warning=lambda *a: None)
    def create_publisher(kind, topic, qos):
        pub = NS(topic=topic, messages=[], publish=lambda msg: pub.messages.append(msg))
        publishers.append(pub)
        return pub
    node = NS(create_publisher=create_publisher, create_subscription=lambda *a: None,
              get_logger=lambda: logger,
              get_clock=lambda: NS(now=lambda: NS(nanoseconds=0, to_msg=lambda: NS(sec=0, nanosec=0))))
    monkeypatch.setitem(sys.modules, "rclpy", NS(ok=lambda: True, create_node=lambda _: node))
    monkeypatch.setitem(sys.modules, "rclpy.qos", NS(qos_profile_sensor_data=object()))
    monkeypatch.setitem(sys.modules, "bodyctrl_msgs.msg", NS(Imu=Message, MotorStatusMsg=Message))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", NS(Image=Message, CompressedImage=Message, JointState=Message))
    monkeypatch.setitem(sys.modules, "tienkung_interfaces.msg", NS(ControlMode=Message, MotionReference=Message))
    return publishers


def test_telemetry_before_policy_masks_missing_feedback(monkeypatch):
    mock_ros(monkeypatch)
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: 1.)
    before = (bridge.control.generation, bridge.control.reset_required, bridge.control.hold)
    snapshot = bridge.telemetry_snapshot()
    measured = snapshot["streams"]["measured"]
    assert measured["q_valid"] == [False] * 30
    assert measured["q_age_s"] == [None] * 30
    assert measured["left_hand_valid"] == [False] * 6
    assert snapshot["bridge"]["imu_rpy"] is None
    assert snapshot["bridge"]["published"] == 0
    assert not snapshot["streams"]["published"]["valid"]
    assert snapshot["streams"]["published"]["action"] is None
    assert before == (bridge.control.generation, bridge.control.reset_required, bridge.control.hold)
    # Monitor may be called before control health has ever been evaluated.
    fill(bridge.feedback, 1.)
    snapshot = bridge.telemetry_snapshot()
    assert all(snapshot["streams"]["measured"]["q_valid"])
    assert snapshot["bridge"]["mode"] is None
    assert bridge.control.hold is None


def test_telemetry_is_detached_and_ages_feedback(monkeypatch):
    mock_ros(monkeypatch)
    now = [1.]
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: now[0])
    fill(bridge.feedback, 1.)
    snapshot = bridge.telemetry_snapshot()
    snapshot["streams"]["measured"]["q"][0] = 99.
    assert bridge.feedback.joints[0] == 0.
    now[0] = 1.3
    snapshot = bridge.telemetry_snapshot()
    assert not any(snapshot["streams"]["measured"]["q_valid"])
    assert not any(snapshot["streams"]["measured"]["right_hand_valid"])
    assert snapshot["bridge"]["imu_rpy"] is None
    assert snapshot["bridge"]["feedback_age_s"]["image"] == pytest.approx(0.3)
    # Snapshot must be strict JSON, with no inf stamps from missing streams.
    json.dumps(snapshot, allow_nan=False)
    from fastwam.deploy.live_viewer import validate_telemetry
    validate_telemetry(snapshot["bridge"], snapshot["streams"])


def test_telemetry_invalid_group_revokes_last_good_joints(monkeypatch):
    mock_ros(monkeypatch)
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: 1.)
    fill(bridge.feedback, 1.)
    assert bridge.telemetry_snapshot()["streams"]["measured"]["valid"]
    # A malformed leg message invalidates the group, not its old numeric slots.
    bridge._on_status(NS(status=[NS(name="999", pos=0.)]), "leg")
    snapshot = bridge.telemetry_snapshot()
    measured = snapshot["streams"]["measured"]
    assert not measured["valid"]
    assert snapshot["bridge"]["feedback_age_s"]["leg"] is None
    leg_indices = [bridge.layout.index_by_can[can_id] for can_id in GROUP_IDS["leg"]]
    assert all(not measured["q_valid"][index] and measured["q_age_s"][index] is None for index in leg_indices)
    assert all(measured["q_valid"][index] for index in range(30) if index not in leg_indices)
    assert bridge.control.reset_required


def test_telemetry_distinguishes_dry_run_reference_and_target(monkeypatch):
    mock_ros(monkeypatch)
    now = [1.]
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: now[0])
    fill(bridge.feedback, 1.)
    bridge.control.set_mode(2)
    bridge.control.update_health(bridge.feedback, 1.)
    bridge.control.finish_reset(bridge.control.reset_token())
    token = bridge.control.begin_request(1.)
    action = np.ones(48)
    assert bridge.control.accept(token, action, 1.)
    bridge.accepted += 1
    sampled = bridge.publish_tick()
    snapshot = bridge.telemetry_snapshot()
    assert snapshot["streams"]["model_target"]["action"] == action.tolist()
    assert snapshot["streams"]["sampled"]["action"] == sampled.tolist()
    assert snapshot["streams"]["sampled"]["valid"]
    assert snapshot["streams"]["sampled"]["action"] != action.tolist()  # Ramp remains unchanged.
    assert snapshot["streams"]["published"]["action"] is None
    assert snapshot["bridge"]["published"] == 0
    now[0] = 2.
    snapshot = bridge.telemetry_snapshot()
    assert not snapshot["streams"]["model_target"]["valid"]
    assert not snapshot["streams"]["sampled"]["valid"]


def test_monitor_failure_never_faults_control(monkeypatch):
    from fastwam.deploy import telemetry
    mock_ros(monkeypatch)
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: 1.)
    fill(bridge.feedback, 1.)
    bridge.control.set_mode(2)
    bridge.control.update_health(bridge.feedback, 1.)
    before = (bridge.control.generation, bridge.control.reason, bridge.control.ready)
    class FailingSender:
        def __init__(self, **kwargs):
            assert kwargs["source"] == bridge.telemetry_source
            assert kwargs["sample"]()["bridge"]["mode"] == 2
        def run(self):
            raise OSError("monitor unavailable")
    monkeypatch.setattr(telemetry, "TelemetrySender", FailingSender)
    with pytest.raises(OSError):
        bridge.telemetry_loop()
    assert before == (bridge.control.generation, bridge.control.reason, bridge.control.ready)
    assert bridge.publish_tick() is not None


def test_dry_run_constructs_no_control_publishers(monkeypatch):
    publishers = mock_ros(monkeypatch)
    args = argument_parser().parse_args(["--prompt", "test task"])
    bridge = WalkerMimicBridge(args)
    assert publishers == []
    bridge.publish_action(np.zeros(48))
    assert publishers == []


@pytest.mark.parametrize("hands_enabled", [False, True])
def test_execute_publisher_topics_and_payload(monkeypatch, layout, tmp_path, hands_enabled):
    import yaml
    publishers = mock_ros(monkeypatch)
    make_bounds(layout, tmp_path)
    config = tmp_path / "runner.yaml"
    config.write_text(yaml.safe_dump(dict(robot="walker", joint_order_policy=list(WBC_JOINT_ORDER),
                                         default_dof_pos=[0.] * 30, observation={"n_mimic_obs": 36})))
    argv = ["--execute", "--prompt", "test task", "--robot-config", str(config), "--urdf", str(tmp_path / "robot.urdf")]
    if hands_enabled:
        argv.append("--publish-hands")
    bridge = WalkerMimicBridge(argument_parser().parse_args(argv))
    assert [p.topic for p in publishers] == ["/tienkung/motion_reference"] + (
        ["/inspire_hand/ctrl/left_hand", "/inspire_hand/ctrl/right_hand"] if hands_enabled else [])
    action = np.arange(48) / 100.
    bridge.publish_action(action)
    msg = publishers[0].messages[0]
    np.testing.assert_allclose(msg.body_mimic, action[:36])
    assert msg.neck == msg.left_hand == msg.right_hand == []
    if hands_enabled:
        assert publishers[1].messages[0].name == list("123456")
        np.testing.assert_allclose(publishers[1].messages[0].position, action[36:42])
        np.testing.assert_allclose(publishers[2].messages[0].position, action[42:48])
    published = bridge.telemetry_snapshot()["streams"]["published"]
    np.testing.assert_allclose(published["action"], action)
    assert published["valid"] and published["hands_published"] == hands_enabled
    # A failed next motion send must not be recorded as submitted.
    def fail_send(msg):
        raise RuntimeError("ROS publisher failed")
    publishers[0].publish = fail_send
    with pytest.raises(RuntimeError):
        bridge.publish_action(action + 1.)
    published = bridge.telemetry_snapshot()["streams"]["published"]
    np.testing.assert_allclose(published["action"], action)
    assert published["sample_seq"] == 1
    if hands_enabled:
        # Body submission still happened even if a subsequent hand send fails.
        publishers[0].publish = lambda msg: publishers[0].messages.append(msg)
        publishers[2].publish = fail_send
        with pytest.raises(RuntimeError):
            bridge.publish_action(action + 0.1)
        snapshot = bridge.telemetry_snapshot()
        published = snapshot["streams"]["published"]
        np.testing.assert_allclose(published["action"], action + 0.1)
        assert published["sample_seq"] == 2
        assert not published["hands_published"]
        assert snapshot["bridge"]["published"] == 2


def test_returning_callback_detects_gap_before_refresh(monkeypatch):
    mock_ros(monkeypatch)
    now = [1.]
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: now[0])
    fill(bridge.feedback, now[0])
    bridge.control.set_mode(2)
    bridge.control.update_health(bridge.feedback, now[0])
    bridge.control.finish_reset(bridge.control.reset_token())
    token = bridge.control.begin_request(now[0])
    now[0] = 2.
    # All channels return between publisher ticks; first callback must latch the gap.
    msg = NS(status=[NS(name=str(i), pos=0.) for i in GROUP_IDS["leg"]])
    bridge._on_status(msg, "leg")
    fill(bridge.feedback, now[0])
    bridge.control.update_health(bridge.feedback, now[0])
    assert not bridge.control.accept(token, np.zeros(48), now[0])
    assert bridge.control.reset_required


def test_queued_sensor_retains_acquisition_age(monkeypatch):
    mock_ros(monkeypatch)
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: 50.)
    bridge.node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=10_000_000_000))
    fill(bridge.feedback, 50.)
    bridge.control.set_mode(2)
    stamp = NS(sec=9, nanosec=810_000_000)
    message = NS(header=NS(stamp=stamp), name=list("123456"), position=[0.] * 6)
    bridge._on_hand(message, "left")
    np.testing.assert_allclose(bridge.feedback.hand_stamps["left"], 49.81)
    assert bridge.feedback.freshness_reason(50.005, 0.2) == ""
    assert "left hand" in bridge.feedback.freshness_reason(50.02, 0.2)
    assert bridge._check_source_stamp(NS(), 50.) == 50.
    assert bridge._check_source_stamp(NS(header=NS(stamp=NS(sec=0, nanosec=0))), 50.) == 50.


def test_policy_mode_change_recaptures_measured_hold(layout):
    control, feedback = armed(layout)
    old_hold = control.hold.copy()
    control.set_mode(0)
    assert not control.update_health(feedback, 1.)
    # External control moves the robot after the initial non-POLICY hold.
    fill(feedback, 1.1)
    feedback.joints[:] = 0.4
    feedback.rpy[:] = [0.1, 0.2, 0.3]
    control.set_mode(2)
    assert control.update_health(feedback, 1.1)
    held = control.sample(1.1)
    assert not np.array_equal(held, old_hold)
    np.testing.assert_allclose(held[6:36], 0.4)
    np.testing.assert_allclose(held[3:5], [0.1, 0.2])
    np.testing.assert_array_equal(held[[0, 1, 5]], 0.)
    assert control.reset_required and control._ramp_left == 3.
    # Mode change with stale feedback must keep the existing finite hold until
    # fresh measurements become available; it must not drop publication.
    control.set_mode(0)
    assert not control.update_health(feedback, 2.)
    np.testing.assert_array_equal(control.sample(2.), held)
    control.set_mode(2)
    assert not control.update_health(feedback, 2.)
    np.testing.assert_array_equal(control.sample(2.), held)
    fill(feedback, 2.01)
    feedback.joints[:] = 0.6
    assert control.update_health(feedback, 2.01)
    np.testing.assert_allclose(control.sample(2.01)[6:36], 0.6)
    assert control.reset_required


def test_status_logging_is_throttled_and_outside_control_lock(monkeypatch):
    mock_ros(monkeypatch)
    now = [1.]
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), clock=lambda: now[0])
    logs = []
    def info(message):
        assert not bridge.lock._is_owned()
        logs.append(message)
    bridge.node.get_logger().info = info
    bridge.log_status()
    assert "DRY RUN" in logs[0] and "waiting for measured state" in logs[0]
    now[0] = 2.
    bridge.log_status()
    assert len(logs) == 1
    bridge.accepted, bridge.rejected, bridge.published = 12, 2, 0
    bridge.last_request_ms, bridge.queue_remaining, bridge.inference_ms = 21.5, 7, 0.
    now[0] = 3.
    bridge.log_status()
    assert len(logs) == 2
    for field in ("accepted=12", "rejected=2", "published=0", "clipped=0",
                  "request_ms=21.5", "queue_remaining=7", "inference_ms=0.0"):
        assert field in logs[-1]


def test_blocked_network_does_not_block_publisher_and_recovery_reset(monkeypatch):
    mock_ros(monkeypatch)
    started, release = threading.Event(), threading.Event()
    calls = []
    class FakeClient:
        def __init__(self, **kwargs):
            pass
        def ping(self):
            calls.append("ping")
        def reset(self):
            calls.append("reset")
        def predict(self, image, state):
            calls.append("predict")
            assert state.shape == (65,)
            started.set()
            release.wait(2.)
            return {"action": np.zeros(48)}
        def close(self):
            calls.append("close")
    now = [1.]
    bridge = WalkerMimicBridge(argument_parser().parse_args(["--prompt", "test task"]), client_factory=FakeClient, clock=lambda: now[0])
    fill(bridge.feedback, 1.)
    bridge.control.set_mode(2)
    worker = threading.Thread(target=bridge.network_loop)
    worker.start()
    assert started.wait(1.)
    try:
        for t in np.arange(1., 1.41, 0.01):
            now[0] = float(t)
            fill(bridge.feedback, now[0])
            assert bridge.publish_tick() is not None
        now[0] = 1.7
        held = bridge.publish_tick()  # stale during in-flight inference
        np.testing.assert_array_equal(held[[0, 1, 5]], 0.)
        fill(bridge.feedback, 1.7)
        bridge.control.update_health(bridge.feedback, 1.7)
        bridge.stop.set()
        release.set()
        worker.join(2.)
        assert not worker.is_alive()
        assert bridge.accepted == 0 and bridge.rejected == 1
        assert bridge.control.reset_required
        assert calls[:3] == ["ping", "reset", "predict"]
    finally:
        bridge.stop.set()
        release.set()
        worker.join(2.)
