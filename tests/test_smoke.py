import numpy as np
import torch
from PIL import Image
from torchvision.models.vision_transformer import VisionTransformer

from src.preprocessing import get_transform_spec, preprocess_image
from src.rendering import make_crop_overlay
from src.vit_explainer import AttentionRollout, GradAttentionRollout


def make_test_model():
    torch.manual_seed(7)
    return VisionTransformer(image_size=224, patch_size=16, num_layers=2, num_heads=4, hidden_dim=64, mlp_dim=128, num_classes=10).eval()


def test_preprocessing_attention_rollout_and_overlay():
    model = make_test_model()
    image = Image.new("RGB", (320, 240), color=(120, 90, 60))
    prepared = preprocess_image(image, get_transform_spec("vit_b_16"))
    assert tuple(prepared.tensor.shape) == (1, 3, 224, 224)
    result = AttentionRollout(model).explain(prepared.tensor)
    assert result.grid_size == (14, 14)
    assert result.patch_map.shape == (14, 14)
    assert np.isfinite(result.patch_map).all()
    assert 0.0 <= float(result.patch_map.min()) <= float(result.patch_map.max()) <= 1.0
    overlay, _ = make_crop_overlay(prepared, result.patch_map)
    assert overlay.shape[:2] == prepared.crop_rgb.shape[:2]
    assert overlay.shape[2] == 3
    assert overlay.dtype == np.uint8


def test_gradient_attention_rollout_executes_and_returns_valid_result():
    model = make_test_model()
    result = GradAttentionRollout(model).explain(torch.randn(1, 3, 224, 224))
    assert result.grid_size == (14, 14)
    assert result.patch_map.shape == (14, 14)
    assert result.logits.shape == (10,)
    assert np.isfinite(result.logits).all() and np.isfinite(result.patch_map).all()
    assert 0 <= result.predicted_class < 10 and 0 <= result.target_class < 10
    assert 0.0 <= result.target_prob <= 1.0
    assert 0.0 <= float(result.patch_map.min()) <= float(result.patch_map.max()) <= 1.0
