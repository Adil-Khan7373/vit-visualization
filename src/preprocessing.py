"""Model loading and coordinate-aligned image preprocessing for torchvision ViTs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from torchvision.models import (
    ViT_B_16_Weights,
    ViT_B_32_Weights,
    ViT_L_16_Weights,
    ViT_L_32_Weights,
    vit_b_16,
    vit_b_32,
    vit_l_16,
    vit_l_32,
)
from torchvision.transforms import InterpolationMode

PreprocessMode = Literal["crop", "resize"]

SUPPORTED_MODELS = {
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_V1),
    "vit_b_32": (vit_b_32, ViT_B_32_Weights.IMAGENET1K_V1),
    "vit_l_16": (vit_l_16, ViT_L_16_Weights.IMAGENET1K_V1),
    "vit_l_32": (vit_l_32, ViT_L_32_Weights.IMAGENET1K_V1),
}


@dataclass(frozen=True)
class TransformSpec:
    """Preprocessing parameters read directly from the pretrained weight preset."""

    model_name: str
    weights_name: str
    resize_size: int
    crop_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: InterpolationMode


@dataclass
class PreprocessedImage:
    """Model input tensor paired with coordinate-aligned RGB arrays for overlay."""

    tensor: torch.Tensor  # (1, 3, crop_size, crop_size) normalized float32
    original_rgb: np.ndarray  # (H_orig, W_orig, 3) uint8
    crop_rgb: np.ndarray  # (H_crop, W_crop, 3) uint8 exact original-res region seen by model
    model_input_rgb: np.ndarray  # (crop_size, crop_size, 3) uint8 unnormalized input to ViT
    crop_box: tuple[int, int, int, int]  # (left, top, right, bottom) in original_rgb coords
    preprocess_mode: PreprocessMode

    @property
    def is_cropped(self) -> bool:
        h, w = self.original_rgb.shape[:2]
        return self.crop_box != (0, 0, w, h)


def get_transform_spec(model_name: str = "vit_b_16") -> TransformSpec:
    """Return the exact ``TransformSpec`` associated with a supported ViT model."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model {model_name!r}. Choose from: {', '.join(SUPPORTED_MODELS)}."
        )
    _, weights = SUPPORTED_MODELS[model_name]
    preset = weights.transforms()
    resize_size = int(preset.resize_size[0])
    crop_size = int(preset.crop_size[0])
    return TransformSpec(
        model_name=model_name,
        weights_name=str(weights),
        resize_size=resize_size,
        crop_size=crop_size,
        mean=(float(preset.mean[0]), float(preset.mean[1]), float(preset.mean[2])),
        std=(float(preset.std[0]), float(preset.std[1]), float(preset.std[2])),
        interpolation=preset.interpolation,
    )


def load_vit_model(
    model_name: str = "vit_b_16", device: torch.device | str | None = None
) -> tuple[nn.Module, list[str], TransformSpec]:
    """Load a pretrained torchvision ViT classifier in ``eval()`` mode."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model {model_name!r}. Choose from: {', '.join(SUPPORTED_MODELS)}."
        )
    builder, weights = SUPPORTED_MODELS[model_name]
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = builder(weights=weights).to(target_device).eval()
    categories = list(weights.meta["categories"])
    spec = get_transform_spec(model_name)
    return model, categories, spec


def _compute_original_crop_box(
    orig_w: int, orig_h: int, resized_w: int, resized_h: int, crop_size: int
) -> tuple[int, int, int, int]:
    """Map torchvision's ``CenterCrop(crop_size)`` box back to original image pixels."""
    # Matches torchvision.transforms.functional.center_crop integer rounding.
    crop_left_r = int(round((resized_w - crop_size) / 2.0))
    crop_top_r = int(round((resized_h - crop_size) / 2.0))
    left = max(0, int(round(crop_left_r * orig_w / resized_w)))
    top = max(0, int(round(crop_top_r * orig_h / resized_h)))
    right = min(orig_w, int(round((crop_left_r + crop_size) * orig_w / resized_w)))
    bottom = min(orig_h, int(round((crop_top_r + crop_size) * orig_h / resized_h)))
    return left, top, right, bottom


def preprocess_image(
    image: Image.Image | str | Path,
    spec: TransformSpec,
    mode: PreprocessMode = "crop",
) -> PreprocessedImage:
    """Preprocess an image and record exact geometry for spatially aligned overlays.

    Args:
        image: File path or ``PIL.Image``. EXIF orientation tags are applied
            automatically before RGB conversion.
        spec: Weight-matched ``TransformSpec``.
        mode:
            - ``"crop"`` (default): Official ImageNet evaluation transform
              (resize shorter side to ``resize_size``, then ``CenterCrop(crop_size)``).
            - ``"resize"``: Direct resize to ``(crop_size, crop_size)`` with no
              cropping (useful for pre-framed square scenes or subjects near edges).
    """
    if mode not in ("crop", "resize"):
        raise ValueError(f"mode must be 'crop' or 'resize', got {mode!r}.")

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            pil_img = ImageOps.exif_transpose(opened).convert("RGB")
    else:
        pil_img = ImageOps.exif_transpose(image).convert("RGB")

    orig_w, orig_h = pil_img.size
    original_rgb = np.asarray(pil_img, dtype=np.uint8)

    if mode == "crop":
        resized = TF.resize(pil_img, spec.resize_size, interpolation=spec.interpolation)
        resized_w, resized_h = resized.size
        model_pil = TF.center_crop(resized, [spec.crop_size, spec.crop_size])
        crop_box = _compute_original_crop_box(
            orig_w, orig_h, resized_w, resized_h, spec.crop_size
        )
        crop_rgb = np.asarray(pil_img.crop(crop_box), dtype=np.uint8)
    else:
        model_pil = TF.resize(
            pil_img, [spec.crop_size, spec.crop_size], interpolation=spec.interpolation
        )
        crop_box = (0, 0, orig_w, orig_h)
        crop_rgb = original_rgb.copy()

    model_input_rgb = np.asarray(model_pil, dtype=np.uint8)
    tensor = TF.normalize(
        TF.to_tensor(model_pil), mean=list(spec.mean), std=list(spec.std)
    ).unsqueeze(0)

    return PreprocessedImage(
        tensor=tensor,
        original_rgb=original_rgb,
        crop_rgb=crop_rgb,
        model_input_rgb=model_input_rgb,
        crop_box=crop_box,
        preprocess_mode=mode,
    )


def resolve_target_class(
    categories: list[str],
    class_id: int | None = None,
    class_name: str | None = None,
) -> int | None:
    """Resolve optional ``class_id`` or ``class_name`` to an ImageNet class index."""
    if class_id is not None and class_name is not None:
        raise ValueError("Specify at most one of --class-id or --class-name.")
    if class_id is not None:
        if not (0 <= class_id < len(categories)):
            raise ValueError(f"class_id={class_id} must be in [0, {len(categories) - 1}].")
        return int(class_id)
    if class_name is not None:
        needle = class_name.strip().lower()
        exact = [i for i, c in enumerate(categories) if c.lower() == needle]
        if len(exact) == 1:
            return exact[0]
        partial = [i for i, c in enumerate(categories) if needle in c.lower()]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            preview = ", ".join(f"[{i}] {categories[i]}" for i in partial[:8])
            raise ValueError(
                f"Ambiguous class name {class_name!r}. Matches: {preview}. "
                "Pass an exact name or --class-id."
            )
        raise ValueError(f"No ImageNet class matched {class_name!r}.")
    return None
