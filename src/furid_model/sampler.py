from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterator

from torch.utils.data import Sampler

from furid_model.dataset import Sample


class PKBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        samples: list[Sample],
        p: int,
        k: int,
        seed: int = 42,
        drop_last: bool = True,
    ) -> None:
        if p <= 0 or k <= 0:
            raise ValueError(f"p and k must be > 0, got p={p}, k={k}")
        self.p = int(p)
        self.k = int(k)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.batch_size = self.p * self.k

        by_label: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(samples):
            by_label[s.label].append(i)
        self.by_label = dict(by_label)
        self.labels = sorted(self.by_label.keys())
        if len(self.labels) < self.p:
            raise RuntimeError(
                f"PK sampler requires at least p={self.p} classes in train split, got {len(self.labels)}"
            )
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        n = sum(len(v) for v in self.by_label.values())
        if self.drop_last:
            return max(1, n // self.batch_size)
        return max(1, (n + self.batch_size - 1) // self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        num_batches = len(self)
        for _ in range(num_batches):
            labels = rng.sample(self.labels, self.p)
            batch: list[int] = []
            for y in labels:
                idxs = self.by_label[y]
                if len(idxs) >= self.k:
                    batch.extend(rng.sample(idxs, self.k))
                else:
                    batch.extend(rng.choices(idxs, k=self.k))
            rng.shuffle(batch)
            yield batch
