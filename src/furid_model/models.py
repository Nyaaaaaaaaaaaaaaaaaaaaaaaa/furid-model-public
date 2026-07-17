from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class EmbeddingNet(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        embedding_dim: int = 512,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name in {"efficientnet_b0", "efficientnet_b1", "efficientnet_b2"}:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool="avg",
            )
            in_features = self.backbone.num_features
        elif backbone_name.startswith("edgeface_"):
            self.backbone = torch.hub.load(
                "otroshi/edgeface",
                backbone_name,
                pretrained=pretrained,
                trust_repo=True,
            )
            in_features = 512
        else:
            raise ValueError(f"unsupported backbone: {backbone_name}")

        self.proj = nn.Identity() if in_features == embedding_dim else nn.Linear(in_features, embedding_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.backbone(x)
        x = self.proj(x)
        norms = torch.norm(x, p=2, dim=1, keepdim=True)
        embeddings = F.normalize(x, p=2, dim=1)
        return embeddings, norms
