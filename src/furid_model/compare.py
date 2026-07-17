from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from furid_model.augment import build_eval_transform
from furid_model.models import EmbeddingNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two images with a trained checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.ckpt or last.ckpt")
    parser.add_argument("--image1", type=str, required=True)
    parser.add_argument("--image2", type=str, required=True)
    parser.add_argument("--bg1", type=str, default=None, help="Optional background for image1 if RGBA")
    parser.add_argument("--bg2", type=str, default=None, help="Optional background for image2 if RGBA")
    parser.add_argument("--image-size", type=int, default=None, help="Override eval image size")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def pick_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cuda requested but not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[EmbeddingNet, int]:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt.get("config", {})

    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    backbone = model_cfg.get("backbone", "efficientnet_b1")
    embedding_dim = int(model_cfg.get("embedding_dim", 512))
    image_size = int(data_cfg.get("image_size", 224))

    model = EmbeddingNet(
        backbone_name=backbone,
        embedding_dim=embedding_dim,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()
    return model, image_size


def _fit_background(bg: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    tw, th = target_size
    bw, bh = bg.size
    if bw < tw or bh < th:
        scale = max(tw / bw, th / bh)
        bg = bg.resize((int(bw * scale) + 1, int(bh * scale) + 1), Image.Resampling.BICUBIC)
        bw, bh = bg.size

    if bw == tw and bh == th:
        return bg

    x = max(0, (bw - tw) // 2)
    y = max(0, (bh - th) // 2)
    return bg.crop((x, y, x + tw, y + th))


def read_rgb(path: Path, bg_path: Path | None) -> np.ndarray:
    img = Image.open(path)
    if img.mode == "RGBA":
        if bg_path is not None:
            bg = Image.open(bg_path).convert("RGB")
            bg = _fit_background(bg, img.size)
            img = Image.alpha_composite(bg.convert("RGBA"), img).convert("RGB")
        else:
            black = Image.new("RGBA", img.size, (0, 0, 0, 255))
            img = Image.alpha_composite(black, img).convert("RGB")
    else:
        img = img.convert("RGB")
    return np.asarray(img)


@torch.no_grad()
def embed(model: EmbeddingNet, image_np: np.ndarray, image_size: int, device: torch.device) -> torch.Tensor:
    transform = build_eval_transform(image_size)
    x = transform(image=image_np)["image"].unsqueeze(0).to(device)
    emb, _ = model(x)
    return emb[0]


@torch.no_grad()
def embed_path(
    model: EmbeddingNet,
    image_path: Path,
    image_size: int,
    device: torch.device,
    bg_path: Path | None = None,
) -> torch.Tensor:
    image_np = read_rgb(image_path, bg_path)
    return embed(model, image_np, image_size, device)


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    image1_path = Path(args.image1).expanduser().resolve()
    image2_path = Path(args.image2).expanduser().resolve()
    bg1_path = Path(args.bg1).expanduser().resolve() if args.bg1 else None
    bg2_path = Path(args.bg2).expanduser().resolve() if args.bg2 else None

    device = pick_device(args.device)
    model, ckpt_image_size = load_model(checkpoint_path, device)
    image_size = int(args.image_size) if args.image_size else ckpt_image_size

    img1 = read_rgb(image1_path, bg1_path)
    img2 = read_rgb(image2_path, bg2_path)

    e1 = embed(model, img1, image_size, device)
    e2 = embed(model, img2, image_size, device)

    cosine = float(torch.sum(e1 * e2).item())
    cosine = max(min(cosine, 1.0), -1.0)
    l2 = float(torch.norm(e1 - e2, p=2).item())
    angle = float(math.degrees(math.acos(cosine)))

    print(f"device={device}")
    print(f"checkpoint={checkpoint_path}")
    print(f"image1={image1_path}")
    print(f"image2={image2_path}")
    print(f"embedding_dim={e1.numel()}")
    print(f"cosine_similarity={cosine:.6f}")
    print(f"l2_distance={l2:.6f}")
    print(f"angle_distance_deg={angle:.3f}")


if __name__ == "__main__":
    main()
