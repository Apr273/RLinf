# Copyright 2026 The RLinf Authors.
# Local project extension for BEHAVIOR-1K R1Pro DreamZero SFT.

from __future__ import annotations

from typing import Any

import numpy as np
from groot.vla.data.dataset.lerobot import ModalityConfig
from groot.vla.data.transform.base import ComposedModalityTransform
from groot.vla.data.transform.concat import ConcatTransform
from groot.vla.data.transform.state_action import StateActionToTensor, StateActionTransform
from groot.vla.data.transform.video import VideoColorJitter, VideoCrop, VideoResize, VideoToNumpy, VideoToTensor

from rlinf.data.datasets.dreamzero.data_transforms.base import RolloutObsLayout
from rlinf.data.datasets.dreamzero.data_transforms.dream_transform import DreamTransform

_VIDEO_KEYS = [
    "video.left_wrist",
    "video.head",
    "video.right_wrist",
]
_STATE_KEYS = ["state.proprio"]
_ACTION_KEYS = [
    "action.base",
    "action.trunk",
    "action.left_arm",
    "action.left_gripper",
    "action.right_arm",
    "action.right_gripper",
]

_VIDEO_BACKEND = "torchvision"

_TRAINING_PROMPT_PREFIX = "A multi-view video shows that a BEHAVIOR-1K R1Pro robot "
_MULTIVIEW_LAYOUT = (
    " The video is split into three horizontal views: the left view shows the "
    "left wrist camera, the middle view shows the head camera, and the right "
    "view shows the right wrist camera. The robot "
)


class BehaviorR1ProDataTransform:
    """DreamZero data transform for BEHAVIOR-1K R1Pro LeRobot datasets."""

    TAG = "behavior_r1pro"
    DEFAULT_TAG_MAPPING = {"behavior_r1pro": 31}
    DEFAULT_ACTION_HORIZON = 16
    ROLLOUT_OBS_LAYOUT = RolloutObsLayout(
        video_fields=(
            ("left_wrist_images", "video.left_wrist"),
            ("main_images", "video.head"),
            ("right_wrist_images", "video.right_wrist"),
        ),
        state_fields=(("states", "state.proprio"),),
        binarize_gripper=False,
        fill_missing_video_keys=False,
    )

    @staticmethod
    def format_training_prompt(instruction: str) -> str:
        return _TRAINING_PROMPT_PREFIX + instruction + _MULTIVIEW_LAYOUT + instruction

    @staticmethod
    def concat_multiview_video(images: np.ndarray) -> np.ndarray:
        """Horizontal concat: left wrist | head | right wrist."""
        v, t, c, h, w = images.shape
        if v < 3:
            raise ValueError(
                f"behavior_r1pro expects 3 video views, got v={v} with shape {images.shape}"
            )
        concat_images = np.zeros((1, t, c, h, 3 * w), dtype=images.dtype)
        concat_images[0, :, :, :, :w] = images[0]
        concat_images[0, :, :, :, w : 2 * w] = images[1]
        concat_images[0, :, :, :, 2 * w :] = images[2]
        return concat_images

    @staticmethod
    def get_modality_config() -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=list(range(25)),
                eval_delta_indices=[0],
                modality_keys=list(_VIDEO_KEYS),
            ),
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=list(_STATE_KEYS),
            ),
            "action": ModalityConfig(
                delta_indices=list(range(16)),
                modality_keys=list(_ACTION_KEYS),
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.task"],
            ),
            "lapa_action": ModalityConfig(
                delta_indices=[0],
                modality_keys=["lapa_action"],
            ),
        }

    @staticmethod
    def get_transform(
        *,
        tokenizer_path: str,
        cfg: Any,
        embodiment_tag_mapping: dict[str, int],
    ) -> ComposedModalityTransform:
        target_height = int(cfg.get("target_video_height", 160))
        target_width = int(cfg.get("target_video_width", 480))
        return BehaviorR1ProDataTransform._build_composed_transform(
            tokenizer_path=tokenizer_path,
            state_horizon=int(cfg.get("state_horizon", 1)),
            action_horizon=int(cfg.get("action_horizon", BehaviorR1ProDataTransform.DEFAULT_ACTION_HORIZON)),
            max_state_dim=int(cfg.get("max_state_dim", 256)),
            max_action_dim=int(cfg.get("max_action_dim", 32)),
            max_length=int(cfg.get("max_seq_len", 512)),
            target_video_height=target_height,
            target_video_width=target_width,
            default_instruction=str(cfg.get("default_instruction", "Perform the BEHAVIOR household task.")),
            language_dropout_prob=float(cfg.get("language_dropout_prob", 0.0)),
            always_use_default_instruction=bool(cfg.get("always_use_default_instruction", False)),
            embodiment_tag_mapping=dict(embodiment_tag_mapping),
        )

    @staticmethod
    def _build_composed_transform(
        tokenizer_path: str,
        state_horizon: int,
        action_horizon: int,
        max_state_dim: int,
        max_action_dim: int,
        max_length: int,
        target_video_height: int,
        target_video_width: int,
        default_instruction: str,
        language_dropout_prob: float,
        always_use_default_instruction: bool,
        embodiment_tag_mapping: dict[str, int],
    ) -> ComposedModalityTransform:
        vk = list(_VIDEO_KEYS)
        state_k = list(_STATE_KEYS)
        action_k = list(_ACTION_KEYS)
        per_view_width = max(1, int(target_video_width) // 3)

        transforms: list[Any] = [
            VideoToTensor(apply_to=vk, backend=_VIDEO_BACKEND),
            VideoCrop(apply_to=vk, backend=_VIDEO_BACKEND, scale=0.95),
            VideoResize(apply_to=vk, backend=_VIDEO_BACKEND, height=int(target_video_height), width=per_view_width, interpolation="linear"),
            VideoColorJitter(apply_to=vk, backend=_VIDEO_BACKEND, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=vk, backend=_VIDEO_BACKEND),
            StateActionToTensor(apply_to=state_k),
            StateActionTransform(apply_to=state_k, normalization_modes={"state.proprio": "q99"}),
            StateActionToTensor(apply_to=action_k),
            StateActionTransform(
                apply_to=action_k,
                normalization_modes={
                    "action.base": "q99",
                    "action.trunk": "q99",
                    "action.left_arm": "q99",
                    "action.left_gripper": "q99",
                    "action.right_arm": "q99",
                    "action.right_gripper": "q99",
                },
            ),
            ConcatTransform(
                apply_to=[],
                video_concat_order=vk,
                state_concat_order=state_k,
                action_concat_order=action_k,
            ),
            DreamTransform(
                default_instruction=default_instruction,
                language_dropout_prob=language_dropout_prob,
                always_use_default_instruction=always_use_default_instruction,
                max_state_dim=max_state_dim,
                max_action_dim=max_action_dim,
                max_length=max_length,
                state_horizon=state_horizon,
                action_horizon=action_horizon,
                tokenizer_path=tokenizer_path,
                embodiment_tag_mapping=embodiment_tag_mapping,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)
