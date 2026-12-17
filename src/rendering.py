"""Visualization and publication-style figure rendering for ViT saliency maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image

from .preprocessing import PreprocessedImage
from .vit_explainer import ExplanationResult, UpsampleMode, upsample_map

METHOD_DISPLAY_NAMES = {
    "gradcam": "ViT Grad-CAM",
    "grad_rollout": "Grad-Attention Rollout",
    "rollout": "Attention Rollout",
}


def colorize_heatmap(heatmap: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    """Map a ``(H, W)`` float array in ``[0, 1]`` to an ``(H, W, 3)`` uint8 RGB image."""
    cmap = matplotlib.colormaps[cmap_name]
    clipped = np.clip(heatmap, 0.0, 1.0)
    rgb = cmap(clipped)[..., :3]
    return np.round(rgb * 255.0).astype(np.uint8)


def blend_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.52,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """Alpha-blend a normalized ``(H, W)`` heatmap onto an ``(H, W, 3)`` uint8 image."""
    if image_rgb.shape[:2] != heatmap.shape[:2]:
        raise ValueError(
            f"Image shape {image_rgb.shape[:2]} does not match heatmap shape {heatmap.shape[:2]}."
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    colored = colorize_heatmap(heatmap, cmap_name=cmap_name).astype(np.float32)
    base = image_rgb.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def make_crop_overlay(
    prep: PreprocessedImage,
    patch_map: np.ndarray,
    alpha: float = 0.52,
    cmap_name: str = "inferno",
    upsample_mode: UpsampleMode = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(overlay_rgb, upsampled_heatmap)`` on the exact original-res model crop."""
    h, w = prep.crop_rgb.shape[:2]
    heatmap = upsample_map(patch_map, (h, w), mode=upsample_mode)
    overlay = blend_overlay(prep.crop_rgb, heatmap, alpha=alpha, cmap_name=cmap_name)
    return overlay, heatmap


def make_full_frame_overlay(
    prep: PreprocessedImage,
    patch_map: np.ndarray,
    alpha: float = 0.52,
    cmap_name: str = "inferno",
    upsample_mode: UpsampleMode = "bilinear",
    dim_outside: float = 0.50,
) -> np.ndarray:
    """Map the saliency overlay strictly onto ``prep.crop_box`` inside the full image.

    Pixels outside the center crop were never passed to the Vision Transformer, so
    they are gently dimmed rather than assigned interpolated saliency values.
    """
    canvas = np.clip(
        np.round(prep.original_rgb.astype(np.float32) * dim_outside), 0, 255
    ).astype(np.uint8)
    left, top, right, bottom = prep.crop_box
    crop_h, crop_w = bottom - top, right - left
    heatmap = upsample_map(patch_map, (crop_h, crop_w), mode=upsample_mode)
    crop_slice = prep.original_rgb[top:bottom, left:right]
    canvas[top:bottom, left:right] = blend_overlay(
        crop_slice, heatmap, alpha=alpha, cmap_name=cmap_name
    )
    return canvas


def _draw_patch_grid(ax: plt.Axes, height: int, width: int, grid_size: tuple[int, int]) -> None:
    h_p, w_p = grid_size
    for r in range(1, h_p):
        ax.axhline(r * height / h_p, color="white", linewidth=0.35, alpha=0.30)
    for c in range(1, w_p):
        ax.axvline(c * width / w_p, color="white", linewidth=0.35, alpha=0.30)


def save_standalone_overlay(overlay_rgb: np.ndarray, output_path: str | Path) -> Path:
    """Save a raw RGB overlay image without matplotlib borders."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay_rgb).save(path)
    return path


def save_summary_figure(
    prep: PreprocessedImage,
    results: list[tuple[str, ExplanationResult]],
    categories: list[str],
    model_name: str,
    output_path: str | Path,
    alpha: float = 0.52,
    cmap_name: str = "inferno",
    upsample_mode: UpsampleMode = "bilinear",
    show_grid: bool = False,
    show_raw_heatmap: bool = False,
) -> Path:
    """Save a crisp multi-panel figure comparing the input image and saliency overlays."""
    n_methods = len(results)
    n_cols = 1 + n_methods
    n_rows = 2 if show_raw_heatmap else 1

    fig_w = 3.55 * n_cols + 0.55
    fig_h = 3.95 * n_rows + 0.65
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(fig_w, fig_h), dpi=180, squeeze=False, facecolor="white"
    )

    h, w = prep.crop_rgb.shape[:2]
    ax0 = axes[0, 0]
    ax0.imshow(prep.crop_rgb)
    view_note = "center crop" if prep.is_cropped else "full frame"
    ax0.set_title(f"Input ({view_note})", fontsize=11, fontweight="bold", pad=8, color="#1a1a1a")
    ax0.axis("off")

    if show_raw_heatmap:
        ax_b0 = axes[1, 0]
        ax_b0.imshow(prep.model_input_rgb)
        ax_b0.set_title(
            f"ViT Input ({prep.model_input_rgb.shape[1]}x{prep.model_input_rgb.shape[0]})",
            fontsize=10.5,
            pad=7,
            color="#333333",
        )
        _draw_patch_grid(ax_b0, prep.model_input_rgb.shape[0], prep.model_input_rgb.shape[1], results[0][1].grid_size)
        ax_b0.axis("off")

    ref_res = results[0][1]
    for col, (key, res) in enumerate(results, start=1):
        overlay, heatmap = make_crop_overlay(
            prep, res.patch_map, alpha=alpha, cmap_name=cmap_name, upsample_mode=upsample_mode
        )
        ax = axes[0, col]
        ax.imshow(overlay)
        if show_grid:
            _draw_patch_grid(ax, h, w, res.grid_size)
        label = METHOD_DISPLAY_NAMES.get(key, res.method)
        sub = " (class-agnostic)" if key == "rollout" else ""
        if res.is_degenerate:
            sub += " [flat]"
        ax.set_title(f"{label}{sub}", fontsize=11, fontweight="bold", pad=8, color="#1a1a1a")
        ax.axis("off")

        if show_raw_heatmap:
            ax_b = axes[1, col]
            ax_b.imshow(res.patch_map, cmap=cmap_name, vmin=0.0, vmax=1.0, interpolation="nearest")
            ax_b.set_title(
                f"Patch Map ({res.grid_size[0]}x{res.grid_size[1]})",
                fontsize=10.0,
                pad=7,
                color="#333333",
            )
            ax_b.axis("off")

    target_name = categories[ref_res.target_class]
    pred_name = categories[ref_res.predicted_class]
    if ref_res.target_class == ref_res.predicted_class:
        header = (
            f"{model_name}  |  Predicted: {pred_name} "
            f"(class {ref_res.predicted_class}, p = {ref_res.target_prob:.1%}, "
            f"logit = {ref_res.target_logit:.2f})"
        )
    else:
        pred_prob = float(
            np.exp(ref_res.logits[ref_res.predicted_class] - ref_res.logits.max())
            / np.exp(ref_res.logits - ref_res.logits.max()).sum()
        )
        header = (
            f"{model_name}  |  Target: {target_name} (p = {ref_res.target_prob:.1%})  "
            f"|  Top-1: {pred_name} (p = {pred_prob:.1%})"
        )
    fig.suptitle(header, fontsize=12.5, fontweight="bold", y=0.972, color="#111111")
    top_margin = 0.89 if show_raw_heatmap else 0.85
    fig.subplots_adjust(left=0.02, right=0.915, top=top_margin, bottom=0.03, wspace=0.05, hspace=0.14)

    cbar_ax = fig.add_axes([0.93, 0.14, 0.016, 0.66])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap_name)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Relative importance (normalized)", fontsize=9.5, color="#222222", labelpad=8)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=8.5)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def save_full_frame_figure(
    prep: PreprocessedImage,
    method_key: str,
    result: ExplanationResult,
    categories: list[str],
    model_name: str,
    output_path: str | Path,
    alpha: float = 0.52,
    cmap_name: str = "inferno",
    upsample_mode: UpsampleMode = "bilinear",
) -> Path:
    """Save a side-by-side full-frame figure highlighting exact CenterCrop alignment."""
    full_overlay = make_full_frame_overlay(
        prep, result.patch_map, alpha=alpha, cmap_name=cmap_name, upsample_mode=upsample_mode
    )
    h, w = prep.original_rgb.shape[:2]
    aspect = w / h
    fig, axes = plt.subplots(
        1, 2, figsize=(4.6 * aspect * 2 + 0.7, 5.2), dpi=180, facecolor="white"
    )
    left, top, right, bottom = prep.crop_box

    axes[0].imshow(prep.original_rgb)
    axes[0].set_title(f"Original Image ({w}x{h})", fontsize=11.5, fontweight="bold", pad=8)
    axes[0].axis("off")

    axes[1].imshow(full_overlay)
    label = METHOD_DISPLAY_NAMES.get(method_key, result.method)
    axes[1].set_title(f"{label} (mapped to model crop)", fontsize=11.5, fontweight="bold", pad=8)
    axes[1].axis("off")

    if prep.is_cropped:
        for ax in axes:
            rect = mpatches.Rectangle(
                (left, top),
                right - left,
                bottom - top,
                linewidth=1.6,
                edgecolor="#ffffff",
                linestyle="--",
                facecolor="none",
                alpha=0.9,
            )
            ax.add_patch(rect)

    target_name = categories[result.target_class]
    fig.suptitle(
        f"{model_name}  |  {target_name} (p = {result.target_prob:.1%})  —  "
        "Dashed box marks evaluated CenterCrop region",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.02, right=0.91, top=0.87, bottom=0.03, wspace=0.05)

    cbar_ax = fig.add_axes([0.925, 0.14, 0.016, 0.66])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap_name)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Relative importance", fontsize=9.5, labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def save_class_comparison_figure(
    prep: PreprocessedImage,
    class_rows: list[tuple[int, list[tuple[str, ExplanationResult]]]],
    categories: list[str],
    model_name: str,
    output_path: str | Path,
    alpha: float = 0.54,
    cmap_name: str = "inferno",
    upsample_mode: UpsampleMode = "bilinear",
) -> Path:
    """Save a grid comparing multiple target classes across explanation methods."""
    n_rows = len(class_rows)
    method_keys = [k for k, _ in class_rows[0][1]]
    n_cols = 1 + len(method_keys)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.4 * n_cols + 0.6, 3.45 * n_rows + 0.8),
        dpi=180,
        squeeze=False,
        facecolor="white",
    )

    for r_idx, (cls_id, results) in enumerate(class_rows):
        ref = results[0][1]
        cls_name = categories[cls_id]
        ax_orig = axes[r_idx, 0]
        ax_orig.imshow(prep.crop_rgb)
        if r_idx == 0:
            ax_orig.set_title("Input Image", fontsize=11, fontweight="bold", pad=8)
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])
        for spine in ax_orig.spines.values():
            spine.set_visible(False)
        ax_orig.set_ylabel(
            f"Target: {cls_name}\n(p = {ref.target_prob:.1%}, logit = {ref.target_logit:.2f})",
            fontsize=10,
            fontweight="bold",
            color="#111111",
            labelpad=10,
        )

        for c_idx, (key, res) in enumerate(results, start=1):
            overlay, _ = make_crop_overlay(
                prep, res.patch_map, alpha=alpha, cmap_name=cmap_name, upsample_mode=upsample_mode
            )
            ax = axes[r_idx, c_idx]
            ax.imshow(overlay)
            if r_idx == 0:
                title = METHOD_DISPLAY_NAMES.get(key, res.method)
                if key == "rollout":
                    title += "\n(class-agnostic)"
                else:
                    title += "\n(class-discriminative)"
                ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            ax.axis("off")

    fig.suptitle(
        f"Class-Discrimination Test ({model_name}, preprocess={prep.preprocess_mode})",
        fontsize=12.5,
        fontweight="bold",
        y=0.972,
        color="#111111",
    )
    fig.subplots_adjust(left=0.075, right=0.915, top=0.865, bottom=0.03, wspace=0.05, hspace=0.08)

    cbar_ax = fig.add_axes([0.93, 0.14, 0.016, 0.66])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap_name)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Relative importance", fontsize=9.5, labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def save_validation_figure(
    row_specs: list[tuple[str, dict[str, dict]]],
    model_name: str,
    output_path: str | Path,
) -> Path:
    """Save Deletion and Insertion faithfulness curves for one or more test cases.

    Args:
        row_specs: List of ``(target_label, curves_by_method)`` entries (one row each).
    """
    styles = {
        "grad_rollout": ("Grad-Attention Rollout", "#1c7ed6", "-", 2.3),
        "gradcam": ("ViT Grad-CAM", "#d9480f", "-", 2.2),
        "rollout": ("Attention Rollout", "#2b8a3e", "-", 2.0),
        "center": ("Center Gaussian baseline", "#868e96", "--", 1.5),
        "random": ("Random baseline (3 seeds)", "#6c757d", ":", 1.7),
    }

    n_rows = len(row_specs)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(12.4, 4.1 * n_rows + 0.7), dpi=180, squeeze=False, facecolor="white"
    )

    for r_idx, (target_label, curves_by_method) in enumerate(row_specs):
        ax_del, ax_ins = axes[r_idx, 0], axes[r_idx, 1]
        for key, data in curves_by_method.items():
            name, color, ls, lw = styles.get(key, (key, "#333333", "-", 1.8))
            frac = np.asarray(data["fractions"]) * 100.0
            ax_del.plot(
                frac,
                data["deletion_probs"],
                label=f"{name} (AUC = {data['deletion_auc']:.3f})",
                color=color,
                linestyle=ls,
                linewidth=lw,
            )
            ax_ins.plot(
                frac,
                data["insertion_probs"],
                label=f"{name} (AUC = {data['insertion_auc']:.3f})",
                color=color,
                linestyle=ls,
                linewidth=lw,
            )

        for ax, title, xlabel, loc in (
            (ax_del, f"{target_label} — Deletion (lower AUC is better)", "Most-salient patches blurred (%)", "upper right"),
            (ax_ins, f"{target_label} — Insertion (higher AUC is better)", "Most-salient patches revealed (%)", "lower right"),
        ):
            ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#111111")
            ax.set_xlabel(xlabel, fontsize=9.8)
            ax.set_ylabel(f"P({target_label})", fontsize=9.8)
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(
                loc=loc, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6"
            )

    fig.suptitle(
        f"Deletion & Insertion Faithfulness Curves ({model_name}, Gaussian blur baseline)",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
        color="#111111",
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.90, bottom=0.075, wspace=0.22, hspace=0.36)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def save_occlusion_figure(
    row_specs: list[tuple[str, PreprocessedImage, np.ndarray, float, dict[str, np.ndarray], dict[str, dict[str, float]]]],
    model_name: str,
    output_path: str | Path,
    cmap_name: str = "inferno",
) -> Path:
    """Save 7x7 blur-occlusion sensitivity maps alongside the three attribution methods."""
    n_rows = len(row_specs)
    fig, axes = plt.subplots(
        n_rows, 4, figsize=(13.6, 3.65 * n_rows + 0.85), dpi=180, squeeze=False, facecolor="white"
    )

    for r_idx, (label, prep, occ_norm, max_drop, method_maps, corrs) in enumerate(row_specs):
        ax_occ = axes[r_idx, 0]
        occ_ov, _ = make_crop_overlay(prep, occ_norm, alpha=0.56, cmap_name=cmap_name)
        ax_occ.imshow(occ_ov)
        ax_occ.set_title(
            f"Occlusion ({occ_norm.shape[0]}x{occ_norm.shape[1]})\nmax logit drop = +{max_drop:.2f}",
            fontsize=9.6,
            fontweight="bold",
            pad=7,
        )
        ax_occ.set_xticks([])
        ax_occ.set_yticks([])
        for spine in ax_occ.spines.values():
            spine.set_visible(False)
        ax_occ.set_ylabel(label, fontsize=10.5, fontweight="bold", labelpad=10)

        for col, key in enumerate(("grad_rollout", "gradcam", "rollout"), start=1):
            ax = axes[r_idx, col]
            ov, _ = make_crop_overlay(prep, method_maps[key], alpha=0.56, cmap_name=cmap_name)
            ax.imshow(ov)
            c = corrs[key]
            ax.set_title(
                f"{METHOD_DISPLAY_NAMES[key]}\nr = {c['pearson']:+.2f},  ρ = {c['spearman']:+.2f}",
                fontsize=10.2,
                fontweight="bold",
                pad=7,
            )
            ax.axis("off")

    fig.suptitle(
        f"7x7 Blur Occlusion Sensitivity vs. Attribution Maps ({model_name})  —  r: Pearson, ρ: Spearman",
        fontsize=12.0,
        fontweight="bold",
        y=0.972,
        color="#111111",
    )
    fig.subplots_adjust(left=0.055, right=0.92, top=0.875, bottom=0.03, wspace=0.10, hspace=0.22)

    cbar_ax = fig.add_axes([0.935, 0.14, 0.015, 0.66])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap_name)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Relative importance", fontsize=9.5, labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path
