"""CPU tests with the real training processor and a tiny stand-in FastWAM."""

import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torchvision.transforms import Resize

from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
from fastwam.datasets.lerobot.transforms.image import ToTensor
from fastwam.deploy import policy as policy_module
from fastwam.deploy.policy import DEFAULT_PROMPT, WalkerPolicy
from fastwam.deploy.protocol import layout_hash

ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    def __init__(self):
        self.mot = torch.nn.Linear(2, 2)
        self.proprio_encoder = torch.nn.Linear(65, 2)
        self.result = torch.linspace(-2, 2, 32 * 48).reshape(32, 48)
        self.calls = []
        self.eval = Mock(return_value=self)
        self.load_checkpoint = Mock(side_effect=AssertionError("Permissive loader must never be used"))
        context = torch.ones(1, 128, 4096)
        mask = torch.arange(128).unsqueeze(0) < 11
        self.encode_prompt = Mock(return_value=(context, mask))

    def infer_action(self, **kwargs):
        assert not torch.is_grad_enabled()
        self.calls.append(kwargs)
        return {"action": self.result}


@pytest.fixture
def setup_policy(tmp_path, monkeypatch):
    # Use the checked-in model/data configuration, resolved as in saved config.yaml.
    cfg = OmegaConf.create({
        "model": OmegaConf.load(ROOT / "configs/model/fastwam_walker.yaml"),
        "data": OmegaConf.load(ROOT / "configs/data/walker_lerobot_v30.yaml"),
        "mixed_precision": "no",
    })
    cfg = OmegaConf.to_container(cfg, resolve=True)
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create(cfg), config_path)
    conversion = {"robot": "walker", "state_dim": 65, "action_dim": 48,
                  "joint_order": [f"joint_{i}" for i in range(30)],
                  "ee_pose_frame": "pelvis-relative, position + quaternion xyzw",
                  "cameras": {"observation.images.head": "head RGB"}}
    fields = {
        "state_layout": [("joint_position", 30), ("left_hand_position", 6),
                         ("right_hand_position", 6), ("base_rpy", 3), ("base_angular_velocity", 3),
                         ("base_gravity_direction", 3), ("left_ee_position_quat_xyzw", 7),
                         ("right_ee_position_quat_xyzw", 7)],
        "action_layout": [("base_linear_velocity_cmd_xy", 2), ("base_height_cmd", 1),
                          ("base_roll_pitch_cmd", 2), ("base_yaw_rate_cmd", 1),
                          ("joint_position_cmd", 30), ("left_hand_cmd", 6), ("right_hand_cmd", 6)],
    }
    for key, values in fields.items():
        offset = 0
        conversion[key] = []
        for name, size in values:
            conversion[key].append(dict(name=name, offset=offset, size=size))
            offset += size
    conversion_path = tmp_path / "conversion.json"
    conversion_path.write_text(json.dumps(conversion))
    stats = {}
    for key, dim in (("state", 65), ("action", 48)):
        stats[key] = {"default": {
            "global_mean": np.linspace(-1, 1, dim).tolist(),
            "global_std": np.linspace(0.1, 2, dim).tolist(),
        }}
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps(stats))
    model = FakeModel()
    checkpoint = {"mot": copy.deepcopy(model.mot.state_dict()),
                  "proprio_encoder": copy.deepcopy(model.proprio_encoder.state_dict()), "step": 10240}
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    model_base = tmp_path / "models"
    converted = model_base / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    converted.mkdir(parents=True)
    (converted / "Wan2.2_VAE.safetensors").touch()
    (converted / "models_t5_umt5-xxl-enc-bf16.safetensors").touch()
    tokenizer = model_base / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    tokenizer.mkdir(parents=True)
    (tokenizer / "tokenizer.json").touch()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    task = "pick up the apple"
    full_prompt = DEFAULT_PROMPT.format(task=task)
    cache_path = cache_dir / (hashlib.sha256(full_prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt")
    context = torch.arange(128, dtype=torch.float32)[:, None].expand(-1, 4096).clone()
    mask = torch.arange(128) < 17
    torch.save({"context": context, "mask": mask}, cache_path)
    create = Mock(return_value=model)
    monkeypatch.setattr(policy_module, "_create_model", create)
    kwargs = dict(config_path=config_path, checkpoint_path=checkpoint_path,
                  stats_path=stats_path, conversion_path=conversion_path,
                  model_base_path=model_base, text_cache_dir=cache_dir, device="cpu", seed=12)
    return dict(kwargs=kwargs, cfg=cfg, conversion=conversion, stats=stats, model=model,
                checkpoint=checkpoint, create=create, task=task, cache_path=cache_path,
                context=context, mask=mask)


def test_training_preprocessing_and_physical_chunk(setup_policy):
    s = setup_policy
    policy = WalkerPolicy(**s["kwargs"], compile_action_infer=True)
    rgb = np.random.default_rng(13).integers(0, 256, (180, 320, 3), dtype=np.uint8)
    state = np.linspace(-30, 30, 65, dtype=np.float32)
    output = policy.predict_chunk(rgb, state, s["task"])
    call = s["model"].calls[-1]
    expected = ToTensor()(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0))
    expected = Resize([224, 224])(expected)
    expected = ResizeSmallestSideAspectPreserving({"img_h": 224, "img_w": 448})(expected)
    expected = CenterCrop({"img_h": 224, "img_w": 448})(expected)
    expected = Normalize({"mean": 0.5, "std": 0.5})(expected)
    torch.testing.assert_close(call["input_image"], expected, rtol=0, atol=0)
    direct = Normalize({"mean": 0.5, "std": 0.5})(Resize([224, 448])(ToTensor()(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0))))
    assert not torch.allclose(call["input_image"], direct)
    norm = policy.processor.normalizer.normalizers["state"]["default"]
    torch.testing.assert_close(call["proprio"], norm.forward(torch.from_numpy(state).unsqueeze(0)))
    assert call["proprio"].abs().max() == 5
    expected_action = policy.processor.normalizer.normalizers["action"]["default"].backward(s["model"].result)
    np.testing.assert_array_equal(output, expected_action.numpy())
    assert output.shape == (32, 48) and output.dtype == np.float32
    assert call["action_horizon"] == 32 and call["num_inference_steps"] == 10
    assert call["compile_action_infer"] is True and call["seed"] == 12
    assert call["prompt"] is None and "num_video_frames" not in call
    assert call["context_mask"].all()
    torch.testing.assert_close(call["context"][0, :17], s["context"][:17])
    assert not call["context"][0, 17:].any()
    expected_contract = dict(protocol="fastwam.walker.v1", state_dim=65, action_dim=48,
                             model_hz=30, action_horizon=32, image_size=[224, 448],
                             layout_hash=layout_hash(s["conversion"]))
    assert all(policy.contract[key] == value for key, value in expected_contract.items())
    assert policy.contract["checkpoint"] == {"filename": "checkpoint.pt", "step": 10240}
    assert policy.contract["config_sha256"] == hashlib.sha256(s["kwargs"]["config_path"].read_bytes()).hexdigest()
    assert policy.contract["stats_sha256"] == hashlib.sha256(s["kwargs"]["stats_path"].read_bytes()).hexdigest()
    assert policy.contract["action_units"]["joint_position_cmd"] == "rad"
    assert "224x224" in policy.contract["image_semantics"]["preprocessing"]
    s["model"].load_checkpoint.assert_not_called()


def test_skip_pretrained_and_local_environment(setup_policy, monkeypatch):
    s = setup_policy
    monkeypatch.setenv("DIFFSYNTH_SKIP_DOWNLOAD", "false")
    monkeypatch.setenv("DIFFSYNTH_MODEL_BASE_PATH", "/previous")
    def create(config, **kwargs):
        assert config == s["cfg"]["model"]
        assert kwargs["skip_dit_load_from_pretrain"] is True
        assert kwargs["action_dit_pretrained_path"] is None
        assert kwargs["load_text_encoder"] is False
        assert kwargs["compile_training_denoise"] is False
        assert os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] == "true"
        assert os.environ["DIFFSYNTH_MODEL_BASE_PATH"] == str(s["kwargs"]["model_base_path"])
        return s["model"]
    s["create"].side_effect = create
    WalkerPolicy(**s["kwargs"])
    assert os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] == "false"
    assert os.environ["DIFFSYNTH_MODEL_BASE_PATH"] == "/previous"


@pytest.mark.parametrize("field,change", [
    ("model.proprio_dim", 64), ("model._target_", "fastwam.runtime.create_fastwam_joint"),
    ("model.action_dit_config.action_dim", 14), ("data.train.num_frames", 17),
    ("data.train.video_size", [224, 224]), ("data.train.concat_multi_camera", "robotwin"),
    ("data.train.processor.norm_default_mode", "min/max"),
    ("data.train.processor.action_state_transforms", []),
    ("data.train.processor.train_transforms.1.size", [224, 448]),
    ("data.train.global_sample_stride", 2), ("data.train.context_len", 512),
])
def test_incompatible_configs_fail_before_model(setup_policy, field, change):
    s = setup_policy
    cfg = OmegaConf.create(s["cfg"])
    OmegaConf.update(cfg, field, change)
    OmegaConf.save(cfg, s["kwargs"]["config_path"])
    with pytest.raises(ValueError, match="Unsupported Walker"):
        WalkerPolicy(**s["kwargs"])
    s["create"].assert_not_called()


@pytest.mark.parametrize("section,defect", [
    ("mot", "missing_section"), ("proprio_encoder", "missing_section"),
    ("mot", "missing_weight"), ("proprio_encoder", "missing_weight"),
    ("mot", "wrong_shape"), ("mot", "unexpected_weight"),
])
def test_strict_checkpoint_weights(setup_policy, section, defect):
    s = setup_policy
    payload = s["checkpoint"]
    if defect == "missing_section":
        del payload[section]
    elif defect == "missing_weight":
        del payload[section]["bias"]
    elif defect == "wrong_shape":
        payload[section]["weight"] = torch.zeros(1, 1)
    else:
        payload[section]["unexpected"] = torch.zeros(1)
    torch.save(payload, s["kwargs"]["checkpoint_path"])
    with pytest.raises(ValueError, match="checkpoint"):
        WalkerPolicy(**s["kwargs"])


def test_prompt_wrapped_once_and_bound_cache_only(setup_policy):
    s = setup_policy
    policy = WalkerPolicy(**s["kwargs"])
    full = DEFAULT_PROMPT.format(task=s["task"])
    assert policy._full_prompt(full) == policy._full_prompt(s["task"]) == full
    with pytest.raises(ValueError, match="multiply wrapped"):
        policy._full_prompt(DEFAULT_PROMPT.format(task=full))
    with pytest.raises(FileNotFoundError, match="requested prompt"):
        policy._text_context(DEFAULT_PROMPT.format(task="a different task"))
    s["model"].encode_prompt.assert_not_called()
    for task in ("", "   ", None, 3, DEFAULT_PROMPT.format(task="")):
        with pytest.raises(ValueError):
            policy._full_prompt(task)


def test_online_text_matches_training_mask_handling(setup_policy):
    s = setup_policy
    policy = WalkerPolicy(**s["kwargs"], load_text_encoder=True)
    full = policy._full_prompt("a new online task")
    context, mask = policy._text_context(full)
    s["model"].encode_prompt.assert_called_once_with(full)
    assert mask.all() and context[:, :11].all() and not context[:, 11:].any()
    again, _ = policy._text_context(full)
    assert again is context
    assert s["model"].encode_prompt.call_count == 1
    policy._text_context(policy._full_prompt("another new task"))
    policy._text_context(full)
    assert s["model"].encode_prompt.call_count == 3  # only the most recent entry survives


def test_prompt_template_matches_training_source_without_importing_dataset():
    import ast

    source = ROOT / "src/fastwam/datasets/lerobot/robot_video_dataset.py"
    tree = ast.parse(source.read_text())
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "DEFAULT_PROMPT" for target in node.targets))
    assert DEFAULT_PROMPT == ast.literal_eval(assignment.value)


@pytest.mark.parametrize("defect", ["context_shape", "mask_shape", "mask_value", "nan", "wrong_prompt"])
def test_invalid_prompt_cache_rejected(setup_policy, defect):
    s = setup_policy
    payload = dict(context=s["context"], mask=s["mask"])
    if defect == "context_shape":
        payload["context"] = torch.ones(127, 4096)
    elif defect == "mask_shape":
        payload["mask"] = torch.ones(127)
    elif defect == "mask_value":
        payload["mask"] = torch.full((128,), 2)
    elif defect == "nan":
        payload["context"][0, 0] = float("nan")
    else:
        payload["prompt"] = "wrong binding"
    torch.save(payload, s["cache_path"])
    policy = WalkerPolicy(**s["kwargs"])
    with pytest.raises(ValueError):
        policy._text_context(policy._full_prompt(s["task"]))


def test_missing_local_vae_fails_before_model(setup_policy):
    s = setup_policy
    (s["kwargs"]["model_base_path"] / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="downloads are disabled"):
        WalkerPolicy(**s["kwargs"])
    s["create"].assert_not_called()


def test_no_cache_directory_requires_explicit_online_encoding(setup_policy):
    s = setup_policy
    s["kwargs"]["text_cache_dir"] = s["kwargs"]["text_cache_dir"] / "missing"
    with pytest.raises(FileNotFoundError, match="text_cache_dir"):
        WalkerPolicy(**s["kwargs"])
    s["create"].assert_not_called()


@pytest.mark.parametrize("bad_state", [np.zeros(64), np.zeros((1, 65)), [float("nan")] * 65, [float("inf")] * 65])
def test_invalid_state_rejected(setup_policy, bad_state):
    s = setup_policy
    policy = WalkerPolicy(**s["kwargs"])
    with pytest.raises(ValueError):
        policy.predict_chunk(np.zeros((40, 60, 3), np.uint8), bad_state, s["task"])
    assert not s["model"].calls


@pytest.mark.parametrize("result", [torch.zeros(0, 48), torch.zeros(32, 47), torch.full((32, 48), float("nan"))])
def test_invalid_model_output_rejected(setup_policy, result):
    s = setup_policy
    policy = WalkerPolicy(**s["kwargs"])
    s["model"].result = result
    with pytest.raises(ValueError):
        policy.predict_chunk(np.zeros((40, 60, 3), np.uint8), np.zeros(65), s["task"])


def test_bad_statistics_fail_before_model(setup_policy):
    s = setup_policy
    s["stats"]["action"]["default"]["global_std"][0] = -1
    s["kwargs"]["stats_path"].write_text(json.dumps(s["stats"]))
    with pytest.raises(ValueError, match="standard deviation"):
        WalkerPolicy(**s["kwargs"])
    s["create"].assert_not_called()


def test_conversion_layout_mismatch_rejected(setup_policy):
    s = setup_policy
    s["conversion"]["action_layout"][0]["offset"] = 2
    s["kwargs"]["conversion_path"].write_text(json.dumps(s["conversion"]))
    with pytest.raises(ValueError, match="conversion.action_layout"):
        WalkerPolicy(**s["kwargs"])
    s["create"].assert_not_called()
