from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaFaceHead(nn.Module):
    """AdaFace-style adaptive margin head for identity classification."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 64.0,
        margin: float = 0.4,
        h: float = 0.333,
        t_alpha: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.h = h
        self.t_alpha = t_alpha
        self.eps = eps

        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.register_buffer("batch_mean", torch.tensor(20.0))
        self.register_buffer("batch_std", torch.tensor(100.0))

    def forward(self, embeddings: torch.Tensor, norms: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # cosine in [-1, 1]
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        cosine = cosine.clamp(-1.0 + self.eps, 1.0 - self.eps)

        safe_norm = norms.detach().clamp(min=0.001, max=100.0)
        with torch.no_grad():
            mean = safe_norm.mean()
            std = safe_norm.std(unbiased=False).clamp(min=self.eps)
            self.batch_mean = self.t_alpha * mean + (1.0 - self.t_alpha) * self.batch_mean
            self.batch_std = self.t_alpha * std + (1.0 - self.t_alpha) * self.batch_std

        margin_scaler = (safe_norm - self.batch_mean) / (self.batch_std + self.eps)
        margin_scaler = margin_scaler.clamp(-1.0, 1.0)

        adaptive_margin = self.margin * (1.0 + self.h * margin_scaler)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        theta = torch.acos(cosine)
        target_cos = torch.cos(theta + adaptive_margin.view(-1, 1))

        logits = cosine * (1.0 - one_hot) + target_cos * one_hot
        logits = logits * self.scale
        return logits
