from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Sample:
    stack_path: Path
    view_index: int
    label: int
    identity: str
    loss_weight: float
    source: str


class FurIdentityDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Sample],
        transform: Any | None = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform
        self._stack_cache: dict[Path, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _read_rgb(self, sample: Sample) -> np.ndarray:
        return read_sample_rgb(sample, self._stack_cache)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = self._read_rgb(sample)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image, sample.label, np.float32(sample.loss_weight)


def discover_samples(
    root: Path,
    plus_weight: float = 0.9,
    include_base: bool = True,
    include_plus: bool = True,
) -> tuple[list[Sample], dict[str, int]]:
    if not root.exists():
        raise FileNotFoundError(f"data root not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"data root must be a directory: {root}")
    if plus_weight <= 0:
        raise ValueError(f"plus_weight must be > 0, got {plus_weight}")
    if not include_base and not include_plus:
        raise ValueError("at least one of include_base/include_plus must be true")

    sample_dirs = [
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith("sample_") and _render_result_ok(path)
    ]
    sample_dirs.sort(key=lambda path: path.name)
    if not sample_dirs:
        raise RuntimeError(f"no completed sample_* render directories found under {root}")

    id_to_label = {path.name: idx for idx, path in enumerate(sample_dirs)}
    samples: list[Sample] = []
    for sample_dir in sample_dirs:
        identity = sample_dir.name
        label = id_to_label[identity]
        if include_base:
            samples.extend(_stack_samples(sample_dir / "views.npy", label, identity, 1.0, "base"))
        if include_plus:
            samples.extend(_stack_samples(sample_dir / "plus" / "views.npy", label, identity, plus_weight, "plus"))

    if not samples:
        raise RuntimeError(f"no NPY view stacks found under completed samples in {root}")
    return samples, id_to_label


def split_train_val(samples: Sequence[Sample], val_ratio: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    rng = random.Random(seed)
    by_id: dict[str, list[Sample]] = {}
    for sample in samples:
        by_id.setdefault(sample.identity, []).append(sample)

    train: list[Sample] = []
    val: list[Sample] = []
    for _, group in by_id.items():
        group = list(group)
        rng.shuffle(group)
        if len(group) <= 1:
            train.extend(group)
            continue

        val_count = max(1, int(round(len(group) * val_ratio)))
        val_count = min(val_count, len(group) - 1)
        val.extend(group[:val_count])
        train.extend(group[val_count:])

    if not val:
        raise RuntimeError("validation split is empty; reduce val_ratio or add more rendered views")

    return train, val


def _render_result_ok(sample_dir: Path) -> bool:
    result_path = sample_dir / "render_result.json"
    if not result_path.is_file():
        return False
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return payload.get("status") == "ok"


def _stack_samples(
    stack_path: Path,
    label: int,
    identity: str,
    loss_weight: float,
    source: str,
) -> list[Sample]:
    if not stack_path.is_file():
        return []
    stack = np.load(stack_path, mmap_mode="r")
    if stack.ndim != 4 or stack.shape[-1] not in (3, 4):
        raise ValueError(f"expected NPY stack shape [N,H,W,3|4], got {stack.shape}: {stack_path}")
    return [
        Sample(
            stack_path=stack_path,
            view_index=view_index,
            label=label,
            identity=identity,
            loss_weight=float(loss_weight),
            source=source,
        )
        for view_index in range(int(stack.shape[0]))
    ]


def read_sample_rgb(sample: Sample, stack_cache: dict[Path, np.ndarray] | None = None) -> np.ndarray:
    stack = None if stack_cache is None else stack_cache.get(sample.stack_path)
    if stack is None:
        stack = np.load(sample.stack_path, mmap_mode="r")
        if stack.ndim != 4 or stack.shape[-1] not in (3, 4):
            raise ValueError(f"expected NPY stack shape [N,H,W,3|4], got {stack.shape}: {sample.stack_path}")
        if stack_cache is not None:
            stack_cache[sample.stack_path] = stack

    frame = np.asarray(stack[sample.view_index])
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255 if frame.max(initial=0) > 1.0 else 1.0)
        frame = (frame * 255.0).astype(np.uint8) if frame.max(initial=0) <= 1 else frame.astype(np.uint8)

    if frame.shape[-1] == 4:
        alpha = frame[:, :, 3:4].astype(np.float32) / 255.0
        rgb = frame[:, :, :3].astype(np.float32) * alpha
        frame = rgb.astype(np.uint8)

    return np.ascontiguousarray(frame[:, :, :3])
