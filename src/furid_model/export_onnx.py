from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

from furid_model.compare import load_model, pick_device


class EmbeddingExportWrapper(nn.Module):
    def __init__(self, model: nn.Module, output_mode: str) -> None:
        super().__init__()
        self.model = model
        self.output_mode = output_mode

    def forward(self, x: torch.Tensor):
        embedding, norm = self.model(x)
        if self.output_mode == "embedding":
            return embedding
        if self.output_mode == "both":
            return embedding, norm
        raise ValueError(f"unsupported output_mode: {self.output_mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained embedding model to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.ckpt)")
    parser.add_argument("--output", type=str, required=True, help="Path to output ONNX file")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--image-size", type=int, default=None, help="Override image size from checkpoint")
    parser.add_argument("--output-mode", type=str, default="embedding", choices=["embedding", "both"])
    parser.add_argument("--dynamic-batch", action="store_true", help="Enable dynamic batch axis in ONNX")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--slim", action="store_true", help="Run onnxslim after export")
    parser.add_argument("--slim-output", type=str, default=None, help="Slimmed ONNX output path")
    parser.add_argument("--skip-onnx-check", action="store_true", help="Skip ONNX checker after export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    model, ckpt_image_size = load_model(ckpt_path, device)
    image_size = int(args.image_size) if args.image_size else ckpt_image_size
    model.eval()

    wrapper = EmbeddingExportWrapper(model, args.output_mode).to(device).eval()

    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    input_names = ["input"]
    if args.output_mode == "embedding":
        output_names = ["embedding"]
    else:
        output_names = ["embedding", "norm"]

    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            export_params=True,
            do_constant_folding=True,
            opset_version=int(args.opset),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    if not args.skip_onnx_check:
        import onnx
        onnx.checker.check_model(str(out_path))

    slimmed_path: Path | None = None
    if args.slim:
        onnxslim_bin = shutil.which("onnxslim")
        if onnxslim_bin is None:
            raise RuntimeError(
                "onnxslim executable not found. Run `uv sync` first, "
                "or install with `uv add onnxslim`."
            )
        slimmed_path = (
            Path(args.slim_output).expanduser().resolve()
            if args.slim_output
            else out_path.with_name(f"{out_path.stem}.slim{out_path.suffix}")
        )
        slimmed_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [onnxslim_bin, str(out_path), str(slimmed_path)],
            check=True,
        )

    print(f"exported_onnx={out_path}")
    if slimmed_path is not None:
        print(f"slimmed_onnx={slimmed_path}")
    print(f"checkpoint={ckpt_path}")
    print(f"device={device}")
    print(f"image_size={image_size}")
    print(f"output_mode={args.output_mode}")
    print(f"dynamic_batch={args.dynamic_batch}")
    print(f"slim={args.slim}")


if __name__ == "__main__":
    main()
