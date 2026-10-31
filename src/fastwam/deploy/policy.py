"""Action-only deployment for the trained single-head-camera Walker FastWAM."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

from .protocol import finite_vector, make_contract, strict_json_loads

# Identical to lerobot.robot_video_dataset.DEFAULT_PROMPT. Importing that module
# would unnecessarily require the entire LeRobot/video dataset stack on a server.
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _require(value, expected, name):
    if value != expected:
        raise ValueError(f"Unsupported Walker config {name}: expected {expected!r}, got {value!r}")


def _validate_config(cfg):
    """Fail closed rather than silently applying Walker transforms to another model."""
    try:
        model, data = cfg["model"], cfg["data"]["train"]
        processor = data["processor"]
        expected_model = {
            "_target_": "fastwam.runtime.create_fastwam",
            "model_id": "Wan-AI/Wan2.2-TI2V-5B",
            "tokenizer_model_id": "Wan-AI/Wan2.1-T2V-1.3B",
            "tokenizer_max_len": 128,
            "proprio_dim": 65,
        }
        for key, value in expected_model.items():
            _require(model.get(key), value, f"model.{key}")
        for key, value in {
            "num_frames": 33, "global_sample_stride": 1, "action_video_freq_ratio": 4,
            "video_size": [224, 448], "concat_multi_camera": None, "camera_key": None,
            "context_len": 128,
        }.items():
            _require(data.get(key), value, f"data.train.{key}")
        if data.get("override_instruction") is not None:
            raise ValueError("Unsupported Walker config: override_instruction must be absent")
        if data.get("_target_") not in {
            "fastwam.datasets.lerobot.robot_video_dataset.RobotVideoDataset",
            "fastwam.datasets.lerobot3.robot_video_dataset.RobotVideoDataset",
        }:
            raise ValueError("Unsupported Walker config: expected RobotVideoDataset training metadata")
        for key, value in {
            "_target_": "fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor",
            "num_obs_steps": 33, "num_output_cameras": 1, "action_output_dim": 48,
            "proprio_output_dim": 65, "norm_default_mode": "z-score",
            "use_stepwise_action_norm": False, "norm_exception_mode": None,
            "action_state_transforms": None, "delta_action_dim_mask": None,
            "tokenizer": None,
            "action_state_merger": {
                "_target_": "fastwam.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign"
            },
        }.items():
            _require(processor.get(key), value, f"processor.{key}")
        shape_meta = processor["shape_meta"]
        _require(data["shape_meta"], shape_meta, "data.train.shape_meta")
        _require(shape_meta["action"], [{"key": "default", "raw_shape": 48, "shape": 48}], "action metadata")
        _require(shape_meta["state"], [{"key": "default", "raw_shape": 65, "shape": 65}], "state metadata")
        images = shape_meta["images"]
        if len(images) != 1 or images[0].get("key") != "head" or images[0].get("shape") != [3, 224, 224]:
            raise ValueError("Unsupported Walker config: expected one head RGB camera with processor size 224x224")
        raw_shape = images[0].get("raw_shape", [])
        if len(raw_shape) != 3 or raw_shape[0] != 3:
            raise ValueError("Unsupported Walker config: head camera must be RGB")
        expected_transforms = [
            {"_target_": "fastwam.datasets.lerobot.transforms.image.ToTensor"},
            {"_target_": "torchvision.transforms.Resize", "size": [224, 224]},
        ]
        for key in ("train_transforms", "val_transforms"):
            _require(processor.get(key), expected_transforms, f"processor.{key}")
        for key, value in {
            "action_dim": 48, "text_dim": 4096, "hidden_dim": 1024,
            "ffn_dim": 4096, "num_heads": 24, "attn_head_dim": 128, "num_layers": 30,
        }.items():
            _require(model["action_dit_config"].get(key), value, f"action_dit_config.{key}")
        for key, value in {
            "action_dim": 48, "text_dim": 4096, "hidden_dim": 3072,
            "ffn_dim": 14336, "num_heads": 24, "attn_head_dim": 128, "num_layers": 30,
            "in_dim": 48, "out_dim": 48, "patch_size": [1, 2, 2],
            "video_attention_mask_mode": "first_frame_causal",
            "has_image_input": False, "require_clip_embedding": False,
            "require_vae_embedding": False, "fuse_vae_embedding_in_latents": True,
            "action_conditioned": True, "action_group_causal_mask_mode": "group_diagonal",
        }.items():
            _require(model["video_dit_config"].get(key), value, f"video_dit_config.{key}")
        if cfg.get("mixed_precision") not in {"no", "fp16", "bf16"}:
            raise ValueError("Unsupported mixed_precision; expected no, fp16 or bf16")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid Walker saved training config: {exc}") from exc


def _validate_conversion(conversion):
    if not isinstance(conversion, dict):
        raise ValueError("Walker conversion metadata must be a JSON object")
    for key, value in {"robot": "walker", "state_dim": 65, "action_dim": 48}.items():
        _require(conversion.get(key), value, f"conversion.{key}")
    layouts = {
        "state_layout": [
            ("joint_position", 30), ("left_hand_position", 6), ("right_hand_position", 6),
            ("base_rpy", 3), ("base_angular_velocity", 3), ("base_gravity_direction", 3),
            ("left_ee_position_quat_xyzw", 7), ("right_ee_position_quat_xyzw", 7),
        ],
        "action_layout": [
            ("base_linear_velocity_cmd_xy", 2), ("base_height_cmd", 1),
            ("base_roll_pitch_cmd", 2), ("base_yaw_rate_cmd", 1),
            ("joint_position_cmd", 30), ("left_hand_cmd", 6), ("right_hand_cmd", 6),
        ],
    }
    for key, fields in layouts.items():
        expected, offset = [], 0
        for name, size in fields:
            expected.append({"name": name, "offset": offset, "size": size})
            offset += size
        _require(conversion.get(key), expected, f"conversion.{key}")
    joints = conversion.get("joint_order")
    if not isinstance(joints, list) or len(joints) != 30 or not all(isinstance(x, str) for x in joints) or len(set(joints)) != 30:
        raise ValueError("Walker conversion requires 30 unique joint_order names")
    _require(conversion.get("ee_pose_frame"), "pelvis-relative, position + quaternion xyzw", "conversion.ee_pose_frame")
    _require(conversion.get("cameras"), {"observation.images.head": "head RGB"}, "conversion.cameras")
    for key in ("fps", "model_hz"):
        if key in conversion:
            _require(conversion[key], 30, f"conversion.{key}")


@contextmanager
def _local_model_environment(model_base_path):
    """The existing loader consults these variables only during construction."""
    overrides = {"DIFFSYNTH_SKIP_DOWNLOAD": "true"}
    if model_base_path is not None:
        overrides["DIFFSYNTH_MODEL_BASE_PATH"] = str(Path(model_base_path).expanduser().resolve())
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _check_local_components(model_cfg, load_text_encoder):
    base = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "./checkpoints")).expanduser()
    if model_cfg.get("redirect_common_files", True):
        root = base / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
        required = [root / "Wan2.2_VAE.safetensors"]
        if load_text_encoder:
            required.append(root / "models_t5_umt5-xxl-enc-bf16.safetensors")
    else:
        root = base / model_cfg["model_id"]
        required = [root / "Wan2.2_VAE.pth"]
        if load_text_encoder:
            required.append(root / "models_t5_umt5-xxl-enc-bf16.pth")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required local model component not found: {path}; downloads are disabled")
    if load_text_encoder:
        tokenizer = base / model_cfg["tokenizer_model_id"] / "google/umt5-xxl"
        if not tokenizer.is_dir() or not any(tokenizer.iterdir()):
            raise FileNotFoundError(f"Required local tokenizer not found: {tokenizer}; downloads are disabled")


def _create_model(model_cfg, **overrides):
    # Lazy import avoids runtime/trainer dependencies in CPU preprocessing tests.
    from fastwam.runtime import create_fastwam

    kwargs = {key: value for key, value in model_cfg.items() if not key.startswith("_")}
    kwargs.update(overrides)
    return create_fastwam(**kwargs)


def _load_checkpoint_strict(model, payload):
    # Do not use FastWAM.load_checkpoint: it tolerates missing MoT/proprio weights.
    for name in ("mot", "proprio_encoder"):
        module = getattr(model, name, None)
        if module is None or not isinstance(payload.get(name), Mapping) or not payload[name]:
            raise ValueError(f"Walker checkpoint requires complete {name} weights")
        try:
            module.load_state_dict(payload[name], strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Walker checkpoint has incompatible/incomplete {name} weights: {exc}") from exc


class WalkerPolicy:
    """RGB + complete raw state65 to a physical 32x48 action chunk at 30 Hz.

    Paths in a saved config retain their normal working-directory-relative
    interpretation; pass text_cache_dir/model_base_path when moving a run.
    This class does not construct a dataset or decode/generate video.
    """

    def __init__(
        self, config_path, checkpoint_path, stats_path, conversion_path,
        model_base_path=None, text_cache_dir=None, load_text_encoder=False,
        device="cuda", num_inference_steps=10, compile_action_infer=False, seed=None,
    ):
        self.config = OmegaConf.to_container(OmegaConf.load(Path(config_path).expanduser()), resolve=True)
        _validate_config(self.config)
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int) or num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be a positive integer")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63):
            raise ValueError("seed must be None or an integer in [0, 2**63)")
        if not isinstance(load_text_encoder, bool) or not isinstance(compile_action_infer, bool):
            raise ValueError("load_text_encoder and compile_action_infer must be booleans")
        conversion = strict_json_loads(Path(conversion_path).expanduser().read_text(encoding="utf-8"))
        _validate_conversion(conversion)
        self.action_horizon = 32
        self.contract = make_contract(conversion)
        self.contract.update(
            action_horizon=self.action_horizon, image_size=[224, 448],
            config_sha256=hashlib.sha256(Path(config_path).expanduser().read_bytes()).hexdigest(),
            stats_sha256=hashlib.sha256(Path(stats_path).expanduser().read_bytes()).hexdigest(),
            image_semantics={
                "input": "head RGB uint8 HWC, native camera resolution",
                "preprocessing": "ToTensor; bilinear resize 224x224; bicubic aspect-preserving resize; center crop 224x448; normalize mean=std=0.5",
            },
            action_units={
                "base_linear_velocity_cmd_xy": "m/s", "base_height_cmd": "m",
                "base_roll_pitch_cmd": "rad", "base_yaw_rate_cmd": "rad/s",
                "joint_position_cmd": "rad", "left_hand_cmd": "dataset-native command units",
                "right_hand_cmd": "dataset-native command units",
            },
        )
        self.num_inference_steps = num_inference_steps
        self.compile_action_infer = compile_action_infer
        self.seed = seed
        self.load_text_encoder = load_text_encoder
        self.device = torch.device(device)
        self.model_dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[self.config["mixed_precision"]]
        train_cfg = self.config["data"]["train"]
        cache_dir = text_cache_dir if text_cache_dir is not None else train_cfg.get("text_embedding_cache_dir")
        self.text_cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self._last_text_prompt = None
        self._last_text_context = None
        if not load_text_encoder and (self.text_cache_dir is None or not self.text_cache_dir.is_dir()):
            raise FileNotFoundError("A local text_cache_dir is required when load_text_encoder=False; no empty-task fallback is allowed")
        self.processor = instantiate(OmegaConf.create(train_cfg["processor"])).eval()
        stats = load_dataset_stats_from_json(str(Path(stats_path).expanduser()))
        for field, dim in (("state", 65), ("action", 48)):
            for stat in ("global_mean", "global_std"):
                try:
                    value = stats[field]["default"][stat]
                except (KeyError, TypeError) as exc:
                    raise ValueError(f"Missing normalization statistics: {field}.default.{stat}") from exc
                if not isinstance(value, torch.Tensor) or value.shape != (dim,) or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid {field}.default.{stat}: expected {dim} finite values")
                if stat == "global_std" and (value < 0).any():
                    raise ValueError(f"Invalid negative standard deviation for {field}")
        self.processor.set_normalizer_from_stats(stats)
        self._resize = ResizeSmallestSideAspectPreserving({"img_w": 448, "img_h": 224})
        self._crop = CenterCrop({"img_w": 448, "img_h": 224})
        self._normalize_image = Normalize({"mean": 0.5, "std": 0.5})
        # mmap avoids an additional eager CPU copy of the multi-GB checkpoint.
        payload = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(payload, Mapping) or any(not isinstance(payload.get(key), Mapping) or not payload[key] for key in ("mot", "proprio_encoder")):
            raise ValueError("Walker checkpoint requires complete mot and proprio_encoder weights; legacy dit-only checkpoints are unsupported")
        with _local_model_environment(model_base_path):
            _check_local_components(self.config["model"], load_text_encoder)
            self.model = _create_model(
                self.config["model"], skip_dit_load_from_pretrain=True,
                action_dit_pretrained_path=None, load_text_encoder=load_text_encoder,
                compile_training_denoise=False, model_dtype=self.model_dtype, device=str(self.device),
            )
        _load_checkpoint_strict(self.model, payload)
        step = payload.get("step")
        if step is not None and (isinstance(step, bool) or not isinstance(step, int)):
            raise ValueError("Checkpoint step metadata must be an integer or None")
        self.contract["checkpoint"] = {"filename": Path(checkpoint_path).name, "step": step}
        self.model.eval()

    @staticmethod
    def _full_prompt(prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty task instruction")
        prefix = DEFAULT_PROMPT.partition("{task}")[0]
        # Accept either task text or an already wrapped training prompt, once only.
        task = prompt[len(prefix):] if prompt.startswith(prefix) else prompt
        if not task.strip() or task.startswith(prefix):
            raise ValueError("prompt must contain one task, not an empty or multiply wrapped instruction")
        return DEFAULT_PROMPT.format(task=task)

    def _prepare_image(self, head_rgb):
        image = np.asarray(head_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0 or image.dtype != np.uint8:
            raise ValueError("head_rgb must be a non-empty HxWx3 uint8 RGB image")
        image = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0)
        # Training first squashes to 224-square; its second resize/crop must NOT
        # be replaced by a direct resize from the camera frame to 224x448.
        for transform in self.processor.train_transforms:
            image = transform(image)
        return self._normalize_image(self._crop(self._resize(image)))

    def _normalize_state(self, state65):
        state = torch.from_numpy(finite_vector(state65, 65, "state65").copy()).unsqueeze(0)
        return self.processor.normalizer.normalizers["state"]["default"].forward(state)

    @staticmethod
    def _training_context(context, mask):
        if not isinstance(context, torch.Tensor) or context.shape != (128, 4096) or not context.is_floating_point():
            raise ValueError("Text context must be a floating tensor [128,4096]")
        if not isinstance(mask, torch.Tensor) or mask.shape != (128,):
            raise ValueError("Text context mask must be a tensor [128]")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Text context mask must contain only boolean/0/1 values")
        context = context.detach().clone()
        mask = mask.to(device=context.device, dtype=torch.bool)
        context[~mask] = 0.0
        if not torch.isfinite(context).all():
            raise ValueError("Text context contains non-finite unmasked values")
        return context.unsqueeze(0), torch.ones_like(mask).unsqueeze(0)

    def _text_context(self, full_prompt):
        # Keep one prompt only: online T5 encoding and cache disk I/O should not
        # recur for every chunk, nor accumulate memory for arbitrary task text.
        if full_prompt == self._last_text_prompt:
            return self._last_text_context
        context, mask = self._load_text_context(full_prompt)
        self._last_text_context = (
            context.to(device=self.device, dtype=self.model_dtype),
            mask.to(device=self.device, dtype=torch.bool),
        )
        self._last_text_prompt = full_prompt
        return self._last_text_context

    def _load_text_context(self, full_prompt):
        digest = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
        cache_path = self.text_cache_dir / f"{digest}.t5_len128.wan22ti2v5b.pt" if self.text_cache_dir is not None else None
        if cache_path is not None and cache_path.is_file():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            if not isinstance(payload, Mapping) or "context" not in payload or "mask" not in payload:
                raise ValueError(f"Invalid prompt-bound text cache: {cache_path}")
            if "prompt" in payload and payload["prompt"] != full_prompt:
                raise ValueError(f"Prompt binding mismatch in text cache: {cache_path}")
            return self._training_context(payload["context"], payload["mask"])
        if not self.load_text_encoder:
            raise FileNotFoundError(f"Missing text embedding cache for the requested prompt: {cache_path}; precompute this exact full prompt or enable load_text_encoder")
        # FastWAM.encode_prompt already zeroes padding and makes the mask all
        # true. Apply the same validation/handling for online and cached input.
        context, mask = self.model.encode_prompt(full_prompt)
        if context.ndim != 3 or context.shape[0] != 1 or mask.ndim != 2 or mask.shape[0] != 1:
            raise ValueError("Online text encoder must return one [1,128,4096] context and [1,128] mask")
        return self._training_context(context[0], mask[0])

    @torch.inference_mode()
    def predict_chunk(self, head_rgb, state65, prompt) -> np.ndarray:
        full_prompt = self._full_prompt(prompt)
        image = self._prepare_image(head_rgb)
        proprio = self._normalize_state(state65)
        context, context_mask = self._text_context(full_prompt)
        prediction = self.model.infer_action(
            prompt=None, input_image=image.to(device=self.device, dtype=self.model_dtype),
            proprio=proprio.to(device=self.device, dtype=self.model_dtype),
            context=context.to(device=self.device, dtype=self.model_dtype),
            context_mask=context_mask.to(device=self.device), action_horizon=self.action_horizon,
            num_inference_steps=self.num_inference_steps, compile_action_infer=self.compile_action_infer,
            seed=self.seed, rand_device="cpu", tiled=False, text_cfg_scale=1.0,
        )
        action = prediction.get("action") if isinstance(prediction, Mapping) else None
        if not isinstance(action, torch.Tensor) or action.shape != (self.action_horizon, 48):
            raise ValueError("Model must return an action tensor with shape [32,48]")
        # processor.postprocess slices off num_obs_steps-1 (32) here, yielding
        # an empty chunk. Only invert the action field's training normalizer.
        action = self.processor.normalizer.normalizers["action"]["default"].backward(
            action.detach().to(device="cpu", dtype=torch.float32)
        )
        if not torch.isfinite(action).all():
            raise ValueError("Model returned a non-finite physical action chunk")
        return action.numpy().astype(np.float32, copy=True)
