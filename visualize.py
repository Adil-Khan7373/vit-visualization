#!/usr/bin/env python3
"""CLI for visualizing Vision Transformer (ViT) predictions from scratch in PyTorch.

Examples:
    # Default Grad-Attention Rollout summary on the sample Samoyed image
    python visualize.py images/samoyed.jpg

    # Compare all three methods side-by-side with raw 14x14 patch maps
    python visualize.py images/samoyed.jpg --method all --show-raw-patches \\
        --output outputs/samoyed_summary.png

    # Save a borderless standalone overlay (no matplotlib annotations)
    python visualize.py images/samoyed.jpg --method grad_rollout --standalone-overlay \\
        --output outputs/samoyed_overlay.png

    # Compare two target classes on a multi-object image
    python visualize.py images/elephant_zebra.jpg --preprocess resize --method all \\
        --compare-classes zebra "African elephant" \\
        --output outputs/elephant_zebra_class_comparison.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.preprocessing import (
    SUPPORTED_MODELS,
    load_vit_model,
    preprocess_image,
    resolve_target_class,
)
from src.rendering import (
    make_crop_overlay,
    make_full_frame_overlay,
    save_class_comparison_figure,
    save_full_frame_figure,
    save_standalone_overlay,
    save_summary_figure,
)
from src.vit_explainer import AttentionRollout, GradAttentionRollout, ViTGradCAM

METHOD_ORDER = ("grad_rollout", "gradcam", "rollout")


def build_explainer(model, method: str, args: argparse.Namespace):
    if method == "grad_rollout":
        return GradAttentionRollout(model, start_layer=args.start_layer)
    if method == "gradcam":
        return ViTGradCAM(model, layer_index=args.layer)
    if method == "rollout":
        return AttentionRollout(
            model,
            head_fusion=args.head_fusion,
            discard_ratio=args.discard_ratio,
            start_layer=args.start_layer,
        )
    raise ValueError(f"Unknown method: {method!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize image regions driving a pretrained PyTorch ViT prediction."
    )
    parser.add_argument("image", type=Path, help="Path to an input image (JPEG/PNG/etc.).")
    parser.add_argument(
        "--model",
        default="vit_b_16",
        choices=list(SUPPORTED_MODELS.keys()),
        help="Pretrained torchvision ViT architecture (default: vit_b_16).",
    )
    parser.add_argument(
        "--method",
        default="grad_rollout",
        choices=[*METHOD_ORDER, "all"],
        help="Attribution method to compute (default: grad_rollout).",
    )
    parser.add_argument(
        "--preprocess",
        default="crop",
        choices=["crop", "resize"],
        help=(
            "'crop' matches official ImageNet Resize(256)+CenterCrop(224); "
            "'resize' directly resizes the full frame to 224x224 (default: crop)."
        ),
    )
    parser.add_argument("--class-id", type=int, default=None, help="Target ImageNet class index.")
    parser.add_argument(
        "--class-name", type=str, default=None, help="Target ImageNet class name (substring ok)."
    )
    parser.add_argument(
        "--compare-classes",
        nargs="+",
        default=None,
        help="Two or more class names or integer IDs to compare side-by-side in a grid.",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Encoder block index whose ln_1 is hooked for ViT Grad-CAM (default: -1).",
    )
    parser.add_argument(
        "--start-layer",
        type=int,
        default=0,
        help="First encoder block included in attention rollout methods (default: 0).",
    )
    parser.add_argument(
        "--head-fusion",
        default="mean",
        choices=["mean", "min", "max"],
        help="Head aggregation strategy for vanilla Attention Rollout (default: mean).",
    )
    parser.add_argument(
        "--discard-ratio",
        type=float,
        default=0.0,
        help="Fraction of lowest attention weights dropped in vanilla rollout (default: 0.0).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.52,
        help="Heatmap overlay opacity in [0, 1] (default: 0.52).",
    )
    parser.add_argument(
        "--cmap",
        default="inferno",
        help="Matplotlib colormap name (default: inferno).",
    )
    parser.add_argument(
        "--upsample",
        default="bilinear",
        choices=["bilinear", "bicubic", "nearest"],
        help="Interpolation mode for upsampling patch maps (default: bilinear).",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Map the heatmap strictly back onto the full original rectangular image.",
    )
    parser.add_argument(
        "--standalone-overlay",
        action="store_true",
        help="Save only the raw blended overlay PNG (requires a single --method).",
    )
    parser.add_argument(
        "--show-raw-patches",
        action="store_true",
        help="Include a second row showing uninterpolated patch-grid saliency maps.",
    )
    parser.add_argument(
        "--show-grid",
        action="store_true",
        help="Draw faint ViT patch boundaries on the overlay.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predicted ImageNet classes to print (default: 5).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (e.g. 'cpu', 'cuda'). Defaults to CUDA if available, else CPU.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to outputs/<stem>_<method>.png.",
    )
    return parser.parse_args()


def _parse_class_token(token: str, categories: list[str]) -> int:
    if token.isdigit():
        cls_id = resolve_target_class(categories, class_id=int(token))
    else:
        cls_id = resolve_target_class(categories, class_name=token)
    assert cls_id is not None
    return cls_id


def _print_top_k(logits: np.ndarray, categories: list[str], top_k: int) -> None:
    shifted = logits - logits.max()
    probs = np.exp(shifted) / np.exp(shifted).sum()
    indices = np.argsort(-probs)[:top_k]
    print(f"Top-{len(indices)} predictions:")
    for rank, idx in enumerate(indices, start=1):
        print(f"  {rank}. [{idx:3d}] {categories[idx]:28s}  p = {probs[idx]:.4f}  logit = {logits[idx]:.2f}")


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if args.standalone_overlay and args.method == "all":
        raise ValueError("--standalone-overlay requires a single --method (not 'all').")
    if args.compare_classes is not None and (
        args.class_id is not None or args.class_name is not None
    ):
        raise ValueError("Do not combine --compare-classes with --class-id or --class-name.")
    if args.compare_classes is not None and len(args.compare_classes) < 2:
        raise ValueError("--compare-classes requires at least two class IDs or names.")

    model, categories, spec = load_vit_model(args.model, device=args.device)
    prep = preprocess_image(args.image, spec, mode=args.preprocess)
    methods = list(METHOD_ORDER) if args.method == "all" else [args.method]
    explainers = [(m, build_explainer(model, m, args)) for m in methods]

    if args.output is None:
        suffix = "class_comparison" if args.compare_classes else args.method
        if args.full_frame:
            suffix += "_full_frame"
        elif args.standalone_overlay:
            suffix += "_overlay"
        out_path = Path("outputs") / f"{args.image.stem}_{suffix}.png"
    else:
        out_path = args.output

    orig_h, orig_w = prep.original_rgb.shape[:2]
    print(f"Model: {args.model} ({spec.weights_name})")
    print(f"Image: {args.image} ({orig_w}x{orig_h}) | preprocess={args.preprocess} | crop_box={prep.crop_box}")

    if args.compare_classes is not None:
        class_ids = [_parse_class_token(tok, categories) for tok in args.compare_classes]
        rows = []
        for cls_id in class_ids:
            row_res = [(m, exp.explain(prep.tensor, target_class=cls_id)) for m, exp in explainers]
            rows.append((cls_id, row_res))
        _print_top_k(rows[0][1][0][1].logits, categories, args.top_k)
        saved = save_class_comparison_figure(
            prep=prep,
            class_rows=rows,
            categories=categories,
            model_name=args.model,
            output_path=out_path,
            alpha=args.alpha,
            cmap_name=args.cmap,
            upsample_mode=args.upsample,
        )
        print(f"Saved class comparison figure to: {saved}")
        return

    target_class = resolve_target_class(categories, class_id=args.class_id, class_name=args.class_name)
    results = [(m, exp.explain(prep.tensor, target_class=target_class)) for m, exp in explainers]
    ref = results[0][1]
    _print_top_k(ref.logits, categories, args.top_k)
    print(
        f"Visualized target: [{ref.target_class}] {categories[ref.target_class]} "
        f"(p = {ref.target_prob:.4f}, grid = {ref.grid_size[0]}x{ref.grid_size[1]})"
    )
    for m, res in results:
        if res.is_degenerate:
            print(f"  Warning: {m} produced a constant/zero map for this target class.")

    if args.standalone_overlay:
        _, res = results[0]
        if args.full_frame:
            overlay = make_full_frame_overlay(
                prep, res.patch_map, alpha=args.alpha, cmap_name=args.cmap, upsample_mode=args.upsample
            )
        else:
            overlay, _ = make_crop_overlay(
                prep, res.patch_map, alpha=args.alpha, cmap_name=args.cmap, upsample_mode=args.upsample
            )
        saved = save_standalone_overlay(overlay, out_path)
    elif args.full_frame:
        m, res = results[0]
        if len(results) > 1:
            print(f"Note: --full-frame renders the first method ({m}); use --method to select another.")
        saved = save_full_frame_figure(
            prep=prep,
            method_key=m,
            result=res,
            categories=categories,
            model_name=args.model,
            output_path=out_path,
            alpha=args.alpha,
            cmap_name=args.cmap,
            upsample_mode=args.upsample,
        )
    else:
        saved = save_summary_figure(
            prep=prep,
            results=results,
            categories=categories,
            model_name=args.model,
            output_path=out_path,
            alpha=args.alpha,
            cmap_name=args.cmap,
            upsample_mode=args.upsample,
            show_grid=args.show_grid,
            show_raw_heatmap=args.show_raw_patches,
        )

    print(f"Saved visualization to: {saved}")


if __name__ == "__main__":
    main()
