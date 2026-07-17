from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from furid_model.adaface import AdaFaceHead
from furid_model.augment import gpu_eval_preprocess, gpu_train_preprocess
from furid_model.dataset import FurIdentityDataset, discover_samples, split_train_val
from furid_model.losses import BatchHardTripletLoss
from furid_model.metrics import pair_separation_metrics, retrieval_metrics, topk_accuracy
from furid_model.models import EmbeddingNet
from furid_model.sampler import PKBatchSampler


DEFAULT_CONFIG = {
    "seed": 42,
    "data": {
        "root": "",
        "val_ratio": 0.2,
        "image_size": 224,
        "include_base": True,
        "include_plus": True,
        "plus_weight": 0.9,
    },
    "model": {
        "backbone": "efficientnet_b0",
        "embedding_dim": 512,
        "pretrained": True,
    },
    "adaface": {
        "scale": 64.0,
        "margin": 0.4,
        "h": 0.333,
        "t_alpha": 1.0,
    },
    "train": {
        "epochs": 20,
        "batch_size": 512,
        "num_workers": 16,
        "prefetch_factor": 6,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "amp": True,
        "log_interval": 50,
        "save_every_epoch": True,
    },
    "retrieval": {
        "use_pk_sampler": True,
        "p": 32,
        "k": 4,
        "triplet_weight": 0.3,
        "triplet_margin": 0.2,
    },
    "selection": {
        "metric": "val_margin",
        "mode": "max",
        "min_delta": 1e-4,
        "early_stop_patience": 3,
        "margin_num_pos_pairs": 3000,
        "margin_num_neg_pairs": 3000,
    },
    "output_dir": "runs/default",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fur head retrieval training")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--plus-weight", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        merge_dict(cfg, user_cfg)
    return cfg


def merge_dict(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            merge_dict(dst[k], v)
        else:
            dst[k] = v


def make_loaders(cfg: dict) -> tuple[DataLoader, DataLoader, int]:
    root = Path(cfg["data"]["root"]).expanduser().resolve()

    all_samples, id_to_label = discover_samples(
        root,
        plus_weight=float(cfg["data"].get("plus_weight", 0.9)),
        include_base=bool(cfg["data"].get("include_base", True)),
        include_plus=bool(cfg["data"].get("include_plus", True)),
    )
    train_samples, val_samples = split_train_val(
        all_samples,
        val_ratio=float(cfg["data"]["val_ratio"]),
        seed=int(cfg["seed"]),
    )

    train_ds = FurIdentityDataset(train_samples)
    val_ds = FurIdentityDataset(val_samples)

    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"]["num_workers"])
    prefetch_factor = int(cfg["train"].get("prefetch_factor", 4))
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    use_pk_sampler = bool(cfg.get("retrieval", {}).get("use_pk_sampler", False))
    if use_pk_sampler:
        p = int(cfg["retrieval"]["p"])
        k = int(cfg["retrieval"]["k"])
        train_sampler = PKBatchSampler(train_samples, p=p, k=k, seed=int(cfg["seed"]), drop_last=True)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            **loader_kwargs,
        )
        effective_bs = p * k
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            **loader_kwargs,
        )
        effective_bs = batch_size
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=num_workers > 0,
        **loader_kwargs,
    )

    print(
        f"dataset: classes={len(id_to_label)} train_views={len(train_ds)} "
        f"val_views={len(val_ds)} "
        f"train_batch_size={effective_bs} pk_sampler={use_pk_sampler}"
    )
    return train_loader, val_loader, len(id_to_label)


def train_one_epoch(
    model: EmbeddingNet,
    head: AdaFaceHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    triplet_criterion: nn.Module,
    triplet_weight: float,
    device: torch.device,
    amp: bool,
    log_interval: int,
    image_size: int,
) -> dict[str, float]:
    model.train()
    head.train()

    loss_sum = 0.0
    ce_sum = 0.0
    tri_sum = 0.0
    n = 0
    pbar = tqdm(loader, desc="train", leave=False)
    for step, (images, labels, weights) in enumerate(pbar, 1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True).float()
        images = gpu_train_preprocess(images, image_size)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=amp):
            embeddings, norms = model(images)
            logits = head(embeddings, norms, labels)
            ce_per_sample = criterion(logits, labels)
            ce_loss = (ce_per_sample * weights).mean()
            tri_loss = triplet_criterion(embeddings, labels)
            loss = ce_loss + triplet_weight * tri_loss * weights.mean()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        loss_sum += float(loss.item()) * bs
        ce_sum += float(ce_loss.item()) * bs
        tri_sum += float(tri_loss.item()) * bs
        n += bs

        if step % log_interval == 0:
            pbar.set_postfix(
                loss=f"{loss_sum / max(1, n):.4f}",
                ce=f"{ce_sum / max(1, n):.4f}",
                tri=f"{tri_sum / max(1, n):.4f}",
            )

    return {
        "loss": loss_sum / max(1, n),
        "ce_loss": ce_sum / max(1, n),
        "triplet_loss": tri_sum / max(1, n),
    }


@torch.no_grad()
def evaluate(
    model: EmbeddingNet,
    head: AdaFaceHead,
    loader: DataLoader,
    criterion: nn.Module,
    triplet_criterion: nn.Module,
    triplet_weight: float,
    margin_num_pos_pairs: int,
    margin_num_neg_pairs: int,
    margin_seed: int,
    device: torch.device,
    amp: bool,
    image_size: int,
) -> dict[str, float]:
    model.eval()
    head.eval()

    loss_sum = 0.0
    ce_sum = 0.0
    tri_sum = 0.0
    n = 0

    all_embeddings = []
    all_labels = []
    acc1_accum = 0.0
    acc5_accum = 0.0

    for images, labels, weights in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True).float()
        images = gpu_eval_preprocess(images, image_size)

        with torch.autocast(device_type=device.type, enabled=amp):
            embeddings, norms = model(images)
            logits = head(embeddings, norms, labels)
            ce_per_sample = criterion(logits, labels)
            ce_loss = (ce_per_sample * weights).mean()
            tri_loss = triplet_criterion(embeddings, labels)
            loss = ce_loss + triplet_weight * tri_loss * weights.mean()

        bs = images.size(0)
        loss_sum += float(loss.item()) * bs
        ce_sum += float(ce_loss.item()) * bs
        tri_sum += float(tri_loss.item()) * bs
        n += bs

        acc = topk_accuracy(logits, labels, ks=(1, 5))
        acc1_accum += acc[1] * bs
        acc5_accum += acc[5] * bs

        all_embeddings.append(embeddings.detach().cpu())
        all_labels.append(labels.detach().cpu())

    embeddings = torch.cat(all_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)
    retrieval = retrieval_metrics(embeddings, labels, topk=(1, 5))
    separation = pair_separation_metrics(
        embeddings,
        labels,
        num_pos_pairs=margin_num_pos_pairs,
        num_neg_pairs=margin_num_neg_pairs,
        seed=margin_seed,
    )

    return {
        "loss": loss_sum / max(1, n),
        "ce_loss": ce_sum / max(1, n),
        "triplet_loss": tri_sum / max(1, n),
        "acc1": acc1_accum / max(1, n),
        "acc5": acc5_accum / max(1, n),
        "recall@1": retrieval["recall@1"],
        "recall@5": retrieval["recall@5"],
        "map": retrieval["map"],
        "pos_p10": separation["pos_p10"],
        "pos_median": separation["pos_median"],
        "neg_p90": separation["neg_p90"],
        "neg_median": separation["neg_median"],
        "val_margin": separation["val_margin"],
    }


def save_ckpt(
    path: Path,
    model: EmbeddingNet,
    head: AdaFaceHead,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metric: float,
    cfg: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "config": cfg,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))

    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root
    if args.plus_weight is not None:
        cfg["data"]["plus_weight"] = args.plus_weight
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    if not cfg["data"]["root"]:
        raise ValueError("data.root must be set")

    set_seed(int(cfg["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"] and device.type == "cuda")
    print(f"device={device} amp={amp}")

    train_loader, val_loader, num_classes = make_loaders(cfg)

    model = EmbeddingNet(
        backbone_name=cfg["model"]["backbone"],
        embedding_dim=int(cfg["model"]["embedding_dim"]),
        pretrained=bool(cfg["model"]["pretrained"]),
    ).to(device)

    head = AdaFaceHead(
        embedding_dim=int(cfg["model"]["embedding_dim"]),
        num_classes=num_classes,
        scale=float(cfg["adaface"]["scale"]),
        margin=float(cfg["adaface"]["margin"]),
        h=float(cfg["adaface"]["h"]),
        t_alpha=float(cfg["adaface"]["t_alpha"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss(reduction="none")
    triplet_criterion = BatchHardTripletLoss(margin=float(cfg["retrieval"]["triplet_margin"]))
    triplet_weight = float(cfg["retrieval"]["triplet_weight"])
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(cfg["train"]["epochs"]),
    )
    scaler = torch.amp.GradScaler(enabled=amp)

    output_dir = Path(cfg["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    image_size = int(cfg["data"]["image_size"])
    selection_cfg = cfg.get("selection", {})
    selection_metric = str(selection_cfg.get("metric", "val_margin"))
    selection_mode = str(selection_cfg.get("mode", "max")).lower()
    min_delta = float(selection_cfg.get("min_delta", 1e-4))
    patience = int(selection_cfg.get("early_stop_patience", 3))
    margin_num_pos_pairs = int(selection_cfg.get("margin_num_pos_pairs", 3000))
    margin_num_neg_pairs = int(selection_cfg.get("margin_num_neg_pairs", 3000))
    if selection_mode not in {"max", "min"}:
        raise ValueError(f"selection.mode must be 'max' or 'min', got {selection_mode}")

    best_metric = -float("inf") if selection_mode == "max" else float("inf")
    no_improve_epochs = 0
    total_epochs = int(cfg["train"]["epochs"])
    start = time.time()

    for epoch in range(1, total_epochs + 1):
        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        print(f"\nEpoch {epoch}/{total_epochs}")
        train_stat = train_one_epoch(
            model,
            head,
            train_loader,
            optimizer,
            scaler,
            criterion,
            triplet_criterion,
            triplet_weight,
            device,
            amp,
            int(cfg["train"]["log_interval"]),
            image_size,
        )
        val_stat = evaluate(
            model,
            head,
            val_loader,
            criterion,
            triplet_criterion,
            triplet_weight,
            margin_num_pos_pairs,
            margin_num_neg_pairs,
            int(cfg["seed"]) + epoch,
            device,
            amp,
            image_size,
        )
        scheduler.step()

        print(
            "train_loss={train_loss:.4f} train_ce={train_ce:.4f} train_tri={train_tri:.4f} "
            "val_loss={val_loss:.4f} val_ce={val_ce:.4f} val_tri={val_tri:.4f} "
            "acc1={acc1:.4f} acc5={acc5:.4f} recall@1={r1:.4f} recall@5={r5:.4f} map={mapv:.4f} "
            "pos_p10={pp10:.4f} neg_p90={np90:.4f} margin={margin:.4f}".format(
                train_loss=train_stat["loss"],
                train_ce=train_stat["ce_loss"],
                train_tri=train_stat["triplet_loss"],
                val_loss=val_stat["loss"],
                val_ce=val_stat["ce_loss"],
                val_tri=val_stat["triplet_loss"],
                acc1=val_stat["acc1"],
                acc5=val_stat["acc5"],
                r1=val_stat["recall@1"],
                r5=val_stat["recall@5"],
                mapv=val_stat["map"],
                pp10=val_stat["pos_p10"],
                np90=val_stat["neg_p90"],
                margin=val_stat["val_margin"],
            )
        )

        save_ckpt(output_dir / "last.ckpt", model, head, optimizer, scaler, epoch, best_metric, cfg)
        if bool(cfg["train"].get("save_every_epoch", False)):
            save_ckpt(
                output_dir / f"epoch_{epoch:03d}.ckpt",
                model,
                head,
                optimizer,
                scaler,
                epoch,
                best_metric,
                cfg,
            )

        current_metric = float(val_stat[selection_metric])
        improved = (
            current_metric > (best_metric + min_delta)
            if selection_mode == "max"
            else current_metric < (best_metric - min_delta)
        )

        if improved:
            best_metric = current_metric
            no_improve_epochs = 0
            save_ckpt(output_dir / "best.ckpt", model, head, optimizer, scaler, epoch, best_metric, cfg)
            print(f"new best {selection_metric}={best_metric:.6f}")
        else:
            no_improve_epochs += 1
            print(f"no improvement in {selection_metric} for {no_improve_epochs} epoch(s)")
            if patience > 0 and no_improve_epochs >= patience:
                print(f"early stop at epoch {epoch} due to {selection_metric} plateau")
                break

    elapsed = (time.time() - start) / 60.0
    print(f"done in {elapsed:.2f} min, best_{selection_metric}={best_metric:.6f}")


if __name__ == "__main__":
    main()
