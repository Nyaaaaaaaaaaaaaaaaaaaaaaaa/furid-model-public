from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def gpu_train_preprocess(images: torch.Tensor, image_size: int) -> torch.Tensor:
    images = _to_bchw_float(images)
    images = F.interpolate(images, size=(image_size, image_size), mode="bilinear", align_corners=False)
    images = _add_random_noise(images, min_std=0.01, max_std=0.04)
    images = images.clamp(0.0, 1.0)
    return _normalize(images)


def gpu_eval_preprocess(images: torch.Tensor, image_size: int) -> torch.Tensor:
    images = _to_bchw_float(images)
    images = F.interpolate(images, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return _normalize(images)


def _to_bchw_float(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4:
        raise ValueError(f"expected image batch with 4 dims, got shape={tuple(images.shape)}")
    if images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2)
    elif images.shape[1] != 3:
        raise ValueError(f"expected NHWC or NCHW RGB batch, got shape={tuple(images.shape)}")
    return images.float().div(255.0)


def _add_random_noise(images: torch.Tensor, min_std: float, max_std: float) -> torch.Tensor:
    batch = images.shape[0]
    std = torch.empty((batch, 1, 1, 1), device=images.device, dtype=images.dtype).uniform_(min_std, max_std)
    return images + torch.randn_like(images) * std


def _normalize(images: torch.Tensor) -> torch.Tensor:
    return images.sub(0.5).div(0.5)


class EvalTransform:
    def __init__(self, image_size: int) -> None:
        if image_size <= 0:
            raise ValueError(f"image_size must be > 0, got {image_size}")
        self.image_size = int(image_size)

    def __call__(self, *, image: np.ndarray) -> dict[str, torch.Tensor]:
        image = self._resize_longest(image)
        image = self._pad_to_square(image)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div(255.0)
        return {"image": _normalize(tensor)}

    def _resize_longest(self, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected RGB image with shape [H,W,3], got {image.shape}")
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest == 0:
            raise ValueError(f"expected non-empty image, got {image.shape}")
        if longest == self.image_size:
            return image

        scale = self.image_size / float(longest)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    def _pad_to_square(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        crop_top = max(0, (height - self.image_size) // 2)
        crop_left = max(0, (width - self.image_size) // 2)
        image = image[crop_top : crop_top + self.image_size, crop_left : crop_left + self.image_size]

        height, width = image.shape[:2]
        pad_height = self.image_size - height
        pad_width = self.image_size - width
        if pad_height <= 0 and pad_width <= 0:
            return image

        top = max(0, pad_height // 2)
        bottom = max(0, pad_height - top)
        left = max(0, pad_width // 2)
        right = max(0, pad_width - left)
        return np.pad(image, ((top, bottom), (left, right), (0, 0)), mode="constant", constant_values=0)


def build_eval_transform(image_size: int) -> EvalTransform:
    return EvalTransform(image_size)
