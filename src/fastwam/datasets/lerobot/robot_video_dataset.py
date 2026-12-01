import hashlib
import os
from typing import Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from ..latent_cache import LatentCacheReader
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _describe_transforms(transforms) -> list:
    """Stable text form of the per-camera image transforms (for the latent-cache fingerprint)."""
    if isinstance(transforms, dict):
        return [[str(k), _describe_transforms(v)] for k, v in transforms.items()]
    out = []
    for t in transforms or []:
        text = repr(t)
        if " at 0x" in text:  # default object repr: use the class name and its public attributes instead
            attrs = {k: v for k, v in vars(t).items() if not k.startswith("_")} if hasattr(t, "__dict__") else {}
            text = f"{type(t).__name__}({attrs})"
        out.append(text)
    return out

class RobotVideoDataset(torch.utils.data.Dataset):
    base_dataset_cls = BaseLerobotDataset

    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        use_text_embed_cache=True,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        tolerance_s: Optional[float] = None,
        video_backend: Optional[str] = None, # e.g. "pyav_sparse:1" (see lerobot/datasets/video_utils.py); None = library default
        presample_images: Optional[bool] = None, # True: decode/transform only the video frames the model uses; None = reader default
        # VAE-latent cache (scripts/precompute_video_latents.py, fastwam/datasets/latent_cache.py): every sample
        # encoded once, alone, by the frozen VAE. When set, samples carry `video_latents` instead of `video` and
        # the video decode is skipped entirely. None = original pipeline (decode + batched VAE in the step).
        latent_cache_dir: Optional[str] = None,
        latent_cache_audit: bool = False,              # also decode `video` so the model re-encodes per sample and asserts bit-identity
        latent_cache_env_check: str = "error",         # error | warn | off: torch / CUDA / cuDNN / GPU model must match the cache
    ):
        self.lerobot_dataset = self.base_dataset_cls(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            image_subsample_stride=action_video_freq_ratio,
            tolerance_s=tolerance_s,
            video_backend=video_backend,
            presample_images=presample_images,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.use_text_embed_cache = bool(use_text_embed_cache)
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if self.lerobot_dataset.presample_images:
                processor.num_image_steps = len(self.video_sample_indices)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

        self.latent_cache = None
        self.latent_cache_audit = bool(latent_cache_audit)
        self._force_video = False
        if latent_cache_dir is not None:
            self.latent_cache = LatentCacheReader(
                latent_cache_dir,
                fingerprint=self.latent_cache_fingerprint(),
                num_samples=len(self),
                env_check=latent_cache_env_check,
            )
            for problem in self.latent_cache.env_problems:
                logger.warning("Latent cache environment mismatch (continuing, latent_cache_env_check=warn): %s", problem)
            if not self.latent_cache_audit:
                # LeRobot skips the video decode; actions, states, pad flags and the task string are unchanged.
                self.lerobot_dataset._set_return_images(False)
            logger.info(
                "Using VAE latent cache %s: %d samples, latent shape %s %s, per-sample encode%s",
                latent_cache_dir, self.latent_cache.num_samples,
                list(self.latent_cache.shape), self.latent_cache.meta["dtype"],
                " [AUDIT: video is decoded too]" if self.latent_cache_audit else "",
            )

    def __len__(self):
        return len(self.lerobot_dataset)

    def latent_cache_fingerprint(self) -> dict:
        """Settings that determine the pixels the VAE sees for a given dataset index (stored in the cache meta)."""
        base = self.lerobot_dataset
        proc = base.processor
        transforms = None
        if proc is not None:
            active = proc.train_transforms if getattr(proc, "is_train", True) else proc.val_transforms
            transforms = _describe_transforms(active)
        return {
            "dataset_dirs": [str(d) for d in base.dataset_dirs],
            "num_samples": len(self),
            "val_set_proportion": float(base.val_set_proportion),
            "is_training_set": bool(base.is_training_set),
            "global_sample_stride": int(base.global_sample_stride),
            "num_frames": int(self.num_frames),
            "action_video_freq_ratio": int(self.action_video_freq_ratio),
            "num_video_frames": len(self.video_sample_indices),
            "video_size": [int(v) for v in self.video_size],
            "concat_multi_camera": self.concat_multi_camera,
            "camera_key": self.camera_key,
            "image_keys": [m["key"] for m in base.image_meta],
            "image_shapes": [list(m["shape"]) for m in base.image_meta],
            "image_transforms": transforms,
        }

    def get_sample_with_video(self, idx):
        """Sample with the decoded `video` and WITHOUT cached latents (trainer evaluation: batch 1, VAE path as before)."""
        if self.latent_cache is None:
            return self[idx]
        self._force_video = True
        self.lerobot_dataset._set_return_images(True)
        try:
            return self[idx]
        finally:
            self._force_video = False
            if not self.latent_cache_audit:
                self.lerobot_dataset._set_return_images(False)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))

        image_is_pad = sample["image_is_pad"]
        use_cache = self.latent_cache is not None and not self._force_video

        video = None
        if "pixel_values" in sample:
            video = self._process_video(sample["pixel_values"])  # [C, T_video, H, W], range [-1, 1]
        elif not use_cache:
            raise KeyError("sample has no `pixel_values` (video decode disabled) and no latent cache is configured")
        if not self.lerobot_dataset.presample_images:
            image_is_pad = image_is_pad[self.video_sample_indices]
        video_latents = None
        if use_cache:
            video_latents = self.latent_cache.read(int(sample["idx"]))  # [C_latent, T_latent, h, w]
        num_video_frames = int(video.shape[1]) if video is not None else len(self.video_sample_indices)

        # Proxy (from lerobot):
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if num_video_frames <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got {num_video_frames}")
        if action.shape[0] % (num_video_frames - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {num_video_frames - 1}"
            )

        task = sample["instruction"]

        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        data = {
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
            "sample_idx": int(sample["idx"]),
        }
        if video is not None:
            data["video"] = video
        if video_latents is not None:
            data["video_latents"] = video_latents
            if self.latent_cache_audit:
                data["latent_cache_audit"] = True
        if self.use_text_embed_cache:
            context, context_mask = self._get_cached_text_context(instruction)
            # NOTE: to keep consistent with wan2.2's behavior
            context[~context_mask] = 0.0
            data["context"] = context
            data["context_mask"] = torch.ones_like(context_mask)
        return data

    def _process_video(self, video):
        """pixel_values [T, C, H, W] or [num_cameras, T, C, H, W] (uint8 frames, already Resized per camera)
        -> concatenated, resized, center-cropped, normalized video [C, T_video, H, W] in [-1, 1]."""
        num_cameras = 1
        if video.ndim == 5:
            if not self.lerobot_dataset.presample_images:
                video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            if not self.lerobot_dataset.presample_images:
                video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]
        return video

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            # trace back
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data
