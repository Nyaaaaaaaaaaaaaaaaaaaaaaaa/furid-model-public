from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from furid_model.compare import load_model, pick_device
from furid_model.dataset import Sample, discover_samples, read_sample_rgb
from furid_model.augment import build_eval_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pair verification metrics from a trained checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.ckpt or last.ckpt")
    parser.add_argument("--data-root", type=str, required=True, help="Root folder of chunked render samples")
    parser.add_argument("--plus-weight", type=float, default=0.9)
    parser.add_argument("--max-positive-pairs", type=int, default=5000)
    parser.add_argument("--max-negative-pairs", type=int, default=5000)
    parser.add_argument("--image-size", type=int, default=None, help="Override image size from checkpoint config")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def collect_by_identity(root: Path, plus_weight: float) -> dict[str, list[Sample]]:
    samples, _ = discover_samples(root, plus_weight=plus_weight)
    by_id: dict[str, list[Sample]] = {}
    for sample in samples:
        by_id.setdefault(sample.identity, []).append(sample)
    by_id = {k: v for k, v in by_id.items() if len(v) >= 2}
    if not by_id:
        raise RuntimeError("no valid identities found for pair evaluation")
    return by_id


def sample_positive_pairs(by_id: dict[str, list[Sample]], max_pairs: int, rng: random.Random) -> list[tuple[Sample, Sample, int]]:
    pairs: list[tuple[Sample, Sample, int]] = []
    ids = list(by_id.keys())
    while len(pairs) < max_pairs:
        identity = rng.choice(ids)
        imgs = by_id[identity]
        if len(imgs) < 2:
            continue
        a, b = rng.sample(imgs, 2)
        pairs.append((a, b, 1))
    return pairs


def sample_negative_pairs(by_id: dict[str, list[Sample]], max_pairs: int, rng: random.Random) -> list[tuple[Sample, Sample, int]]:
    pairs: list[tuple[Sample, Sample, int]] = []
    ids = list(by_id.keys())
    while len(pairs) < max_pairs:
        id1, id2 = rng.sample(ids, 2)
        a = rng.choice(by_id[id1])
        b = rng.choice(by_id[id2])
        pairs.append((a, b, 0))
    return pairs


def compute_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    auc = float(roc_auc_score(labels, scores))

    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx_eer = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx_eer] + fnr[idx_eer]) / 2.0)
    eer_threshold = float(thresholds[idx_eer])

    best_acc = -1.0
    best_thr = 0.0
    for thr in thresholds:
        pred = (scores >= thr).astype(np.int32)
        acc = float((pred == labels).mean())
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)

    return {
        "roc_auc": auc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "best_acc": best_acc,
        "best_acc_threshold": best_thr,
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()

    device = pick_device(args.device)
    model, ckpt_image_size = load_model(checkpoint_path, device)
    image_size = int(args.image_size) if args.image_size else ckpt_image_size

    by_id = collect_by_identity(data_root, float(args.plus_weight))
    pos_pairs = sample_positive_pairs(by_id, args.max_positive_pairs, rng)
    neg_pairs = sample_negative_pairs(by_id, args.max_negative_pairs, rng)
    pairs = pos_pairs + neg_pairs
    rng.shuffle(pairs)

    transform = build_eval_transform(image_size)
    stack_cache: dict[Path, np.ndarray] = {}
    emb_cache: dict[tuple[str, int], torch.Tensor] = {}

    def get_emb(sample: Sample) -> torch.Tensor:
        key = (str(sample.stack_path), sample.view_index)
        if key not in emb_cache:
            image_np = read_sample_rgb(sample, stack_cache)
            x = transform(image=image_np)["image"].unsqueeze(0).to(device)
            with torch.no_grad():
                emb, _ = model(x)
            emb_cache[key] = emb[0].detach()
        return emb_cache[key]

    scores = np.zeros(len(pairs), dtype=np.float32)
    labels = np.zeros(len(pairs), dtype=np.int32)
    for i, (p1, p2, label) in enumerate(pairs):
        e1 = get_emb(p1)
        e2 = get_emb(p2)
        score = float(torch.sum(e1 * e2).item())
        scores[i] = max(-1.0, min(1.0, score))
        labels[i] = label

    m = compute_metrics(scores, labels)

    print(f"device={device}")
    print(f"checkpoint={checkpoint_path}")
    print(f"data_root={data_root}")
    print(f"plus_weight={args.plus_weight}")
    print(f"num_identities={len(by_id)}")
    print(f"num_pairs={len(pairs)}")
    print(f"num_positive={len(pos_pairs)}")
    print(f"num_negative={len(neg_pairs)}")
    print(f"roc_auc={m['roc_auc']:.6f}")
    print(f"eer={m['eer']:.6f}")
    print(f"eer_threshold={m['eer_threshold']:.6f}")
    print(f"best_acc={m['best_acc']:.6f}")
    print(f"best_acc_threshold={m['best_acc_threshold']:.6f}")


if __name__ == "__main__":
    main()
