from __future__ import annotations

import argparse
import heapq
import time
from pathlib import Path

import numpy as np
import torch

from furid_model.augment import build_eval_transform
from furid_model.compare import embed_path, load_model, pick_device
from furid_model.dataset import Sample, discover_samples, read_sample_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find nearest training images for one or more query images")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.ckpt or last.ckpt")
    parser.add_argument("--data-root", type=str, required=True, help="Chunked render training data root")
    parser.add_argument("--queries", type=str, nargs="+", required=True, help="Query image paths")
    parser.add_argument("--plus-weight", type=float, default=0.9)
    parser.add_argument("--topk", type=int, default=10, help="Top K neighbors per query")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for gallery embedding")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size from checkpoint")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def sample_name(sample: Sample) -> str:
    return f"{sample.identity}\t{sample.source}\tview={sample.view_index}\t{sample.stack_path}"


def main() -> None:
    args = parse_args()

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    query_paths = [Path(p).expanduser().resolve() for p in args.queries]

    device = pick_device(args.device)
    model, ckpt_image_size = load_model(checkpoint, device)
    image_size = int(args.image_size) if args.image_size else ckpt_image_size
    transform = build_eval_transform(image_size)

    query_embeddings = [embed_path(model, qp, image_size, device).detach() for qp in query_paths]
    gallery_samples, _ = discover_samples(data_root, plus_weight=float(args.plus_weight))
    if not gallery_samples:
        raise RuntimeError(f"no gallery images found under {data_root}")

    heaps: list[list[tuple[float, str]]] = [[] for _ in query_embeddings]
    topk = int(args.topk)
    batch_size = int(args.batch_size)
    start = time.time()
    processed = 0

    batch_tensors: list[torch.Tensor] = []
    batch_samples: list[Sample] = []
    stack_cache: dict[Path, np.ndarray] = {}

    def flush_batch() -> None:
        nonlocal processed
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
        with torch.no_grad():
            emb, _ = model(x)
            sims = torch.stack([(emb @ q) for q in query_embeddings], dim=1).cpu().numpy()
        for bi, sample in enumerate(batch_samples):
            for qi in range(len(query_embeddings)):
                score = float(sims[bi, qi])
                h = heaps[qi]
                if len(h) < topk:
                    heapq.heappush(h, (score, sample_name(sample)))
                elif score > h[0][0]:
                    heapq.heapreplace(h, (score, sample_name(sample)))
        processed += len(batch_samples)
        batch_tensors.clear()
        batch_samples.clear()
        if processed % 4096 == 0:
            speed = processed / max(1e-6, time.time() - start)
            print(f"processed={processed}/{len(gallery_samples)} speed={speed:.1f} view/s")

    for sample in gallery_samples:
        rgb = read_sample_rgb(sample, stack_cache)
        x = transform(image=rgb)["image"]
        batch_tensors.append(x)
        batch_samples.append(sample)
        if len(batch_tensors) >= batch_size:
            flush_batch()
    flush_batch()

    print(f"device={device}")
    print(f"checkpoint={checkpoint}")
    print(f"data_root={data_root}")
    print(f"gallery_size={len(gallery_samples)}")
    print(f"processed={processed}")
    print(f"elapsed_sec={time.time() - start:.2f}")

    for qi, qp in enumerate(query_paths):
        best = sorted(heaps[qi], key=lambda t: t[0], reverse=True)
        print(f"\\nQUERY {qi + 1}: {qp}")
        for rank, (score, path) in enumerate(best, 1):
            print(f"{rank}\\t{score:.6f}\\t{path}")


if __name__ == "__main__":
    main()
