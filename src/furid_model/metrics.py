from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F


def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, ks: tuple[int, ...] = (1, 5)) -> dict[int, float]:
    with torch.no_grad():
        max_k = min(max(ks), logits.shape[1])
        pred = logits.topk(max_k, dim=1).indices
        correct = pred.eq(labels.unsqueeze(1))
        out = {}
        for k in ks:
            kk = min(k, max_k)
            out[k] = correct[:, :kk].any(dim=1).float().mean().item()
        return out


def retrieval_metrics(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    topk: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    embeddings = F.normalize(embeddings, dim=1)
    labels = labels.view(-1)

    idx_by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels.tolist()):
        idx_by_class.setdefault(y, []).append(i)

    query_idx: list[int] = []
    gallery_idx: list[int] = []
    for _, idxs in idx_by_class.items():
        if len(idxs) < 2:
            continue
        half = max(1, len(idxs) // 2)
        query_idx.extend(idxs[:half])
        gallery_idx.extend(idxs[half:])

    if not query_idx or not gallery_idx:
        return {"recall@1": 0.0, "recall@5": 0.0, "map": 0.0}

    q_emb = embeddings[query_idx]
    q_lbl = labels[query_idx]
    g_emb = embeddings[gallery_idx]
    g_lbl = labels[gallery_idx]

    sim = q_emb @ g_emb.t()
    sorted_idx = torch.argsort(sim, dim=1, descending=True)

    result: dict[str, float] = {}
    for k in topk:
        kk = min(k, g_emb.shape[0])
        top = sorted_idx[:, :kk]
        hit = (g_lbl[top] == q_lbl.unsqueeze(1)).any(dim=1).float().mean().item()
        result[f"recall@{k}"] = hit

    ap_scores: list[float] = []
    for i in range(sorted_idx.shape[0]):
        order = sorted_idx[i]
        relevant = (g_lbl[order] == q_lbl[i]).float()
        num_pos = int(relevant.sum().item())
        if num_pos == 0:
            continue
        cumsum = torch.cumsum(relevant, dim=0)
        rank = torch.arange(1, relevant.numel() + 1, device=relevant.device, dtype=torch.float32)
        precision = cumsum / rank
        ap = (precision * relevant).sum() / num_pos
        ap_scores.append(float(ap.item()))

    result["map"] = sum(ap_scores) / max(1, len(ap_scores))
    return result


def pair_separation_metrics(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    num_pos_pairs: int = 3000,
    num_neg_pairs: int = 3000,
    seed: int = 42,
) -> dict[str, float]:
    embeddings = F.normalize(embeddings, dim=1)
    labels = labels.view(-1)
    rng = random.Random(seed)

    idx_by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels.tolist()):
        idx_by_class.setdefault(y, []).append(i)

    valid_classes = [c for c, idxs in idx_by_class.items() if len(idxs) >= 2]
    if len(valid_classes) < 2:
        return {
            "pos_p10": 0.0,
            "pos_median": 0.0,
            "neg_p90": 0.0,
            "neg_median": 0.0,
            "val_margin": 0.0,
        }

    pos_scores: list[float] = []
    for _ in range(max(1, num_pos_pairs)):
        c = rng.choice(valid_classes)
        a, b = rng.sample(idx_by_class[c], 2)
        s = float(torch.dot(embeddings[a], embeddings[b]).item())
        pos_scores.append(s)

    neg_scores: list[float] = []
    for _ in range(max(1, num_neg_pairs)):
        c1, c2 = rng.sample(valid_classes, 2)
        a = rng.choice(idx_by_class[c1])
        b = rng.choice(idx_by_class[c2])
        s = float(torch.dot(embeddings[a], embeddings[b]).item())
        neg_scores.append(s)

    pos_arr = np.asarray(pos_scores, dtype=np.float32)
    neg_arr = np.asarray(neg_scores, dtype=np.float32)

    pos_p10 = float(np.quantile(pos_arr, 0.10))
    pos_median = float(np.quantile(pos_arr, 0.50))
    neg_p90 = float(np.quantile(neg_arr, 0.90))
    neg_median = float(np.quantile(neg_arr, 0.50))
    margin = pos_p10 - neg_p90

    return {
        "pos_p10": pos_p10,
        "pos_median": pos_median,
        "neg_p90": neg_p90,
        "neg_median": neg_median,
        "val_margin": float(margin),
    }
