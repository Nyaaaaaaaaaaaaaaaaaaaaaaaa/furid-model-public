from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin: float = 0.2) -> None:
        super().__init__()
        self.margin = float(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Keep metric computation in float32 to avoid AMP half overflow in masked_fill sentinels.
        embeddings = F.normalize(embeddings.float(), dim=1)
        sim = embeddings @ embeddings.t()
        dist = 1.0 - sim  # cosine distance

        labels = labels.view(-1)
        same = labels[:, None].eq(labels[None, :])
        diff = ~same
        eye = torch.eye(same.size(0), dtype=torch.bool, device=same.device)
        pos_mask = same & ~eye
        neg_mask = diff

        has_pos = pos_mask.any(dim=1)
        has_neg = neg_mask.any(dim=1)
        valid = has_pos & has_neg
        if not valid.any():
            return embeddings.new_zeros(())

        hardest_pos = dist.masked_fill(~pos_mask, -1e4).max(dim=1).values
        hardest_neg = dist.masked_fill(~neg_mask, 1e4).min(dim=1).values

        loss = F.relu(hardest_pos - hardest_neg + self.margin)
        loss = loss[valid]
        if loss.numel() == 0:
            return embeddings.new_zeros(())
        return loss.mean()
