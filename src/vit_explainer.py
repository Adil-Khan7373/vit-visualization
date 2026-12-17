"""From-scratch PyTorch interpretability methods for Vision Transformers (ViT).

Implements three visualization methods without external interpretability libraries:
1. ``ViTGradCAM``: Grad-CAM (Selvaraju et al., 2017) adapted to ViT patch tokens,
   hooking ``ln_1`` before the final self-attention layer where patch tokens still
   carry non-zero gradients with respect to the ``[CLS]`` classification logit.
2. ``GradAttentionRollout``: Gradient-weighted attention rollout
   (Chefer et al., ICCV 2021), combining per-head attention maps with their
   positive gradients across encoder layers via residual accumulation.
3. ``AttentionRollout``: Class-agnostic attention rollout
   (Abnar & Zuidema, ACL 2020), propagating fused attention matrices through
   residual skip connections from input patches to the ``[CLS]`` token.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HeadFusion = Literal["mean", "min", "max"]
UpsampleMode = Literal["bilinear", "bicubic", "nearest"]


@dataclass
class ExplanationResult:
    """Container returned by every ViT explainer."""

    method: str
    patch_map: np.ndarray  # (H_p, W_p) float32 in [0, 1]
    raw_patch_map: np.ndarray  # (H_p, W_p) float32 before min-max normalization
    target_class: int
    predicted_class: int
    target_logit: float
    target_prob: float
    logits: np.ndarray  # (num_classes,) float32
    grid_size: tuple[int, int]  # (H_p, W_p)
    is_degenerate: bool


def normalize_map(arr: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, bool]:
    """Min-max normalize a 2D array to ``[0, 1]``.

    Returns ``(zeros, True)`` if the input is constant within ``eps``.
    """
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Saliency map contains NaN or Inf values.")
    vmin = float(arr_f32.min())
    vmax = float(arr_f32.max())
    span = vmax - vmin
    if span < eps:
        return np.zeros_like(arr_f32, dtype=np.float32), True
    return (arr_f32 - vmin) / span, False


def upsample_map(
    patch_map: np.ndarray,
    size: tuple[int, int],
    mode: UpsampleMode = "bilinear",
) -> np.ndarray:
    """Upsample a ``(H_p, W_p)`` saliency map to ``size = (height, width)``.

    Output is clamped to ``[0, 1]`` (preventing slight bicubic ringing) and
    returned as ``float32``.
    """
    if patch_map.ndim != 2:
        raise ValueError(f"Expected 2D patch_map, got shape {patch_map.shape}.")
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Target size must be positive, got {size}.")

    tensor = torch.from_numpy(np.asarray(patch_map, dtype=np.float32))[None, None]
    align_corners = False if mode in ("bilinear", "bicubic") else None
    resized = F.interpolate(
        tensor, size=(height, width), mode=mode, align_corners=align_corners
    )
    return resized[0, 0].clamp(0.0, 1.0).numpy()


def _get_vit_blocks_and_patch_size(model: nn.Module) -> tuple[Sequence[nn.Module], int]:
    """Extract encoder blocks and patch size from a torchvision-style ViT."""
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    patch_size = getattr(model, "patch_size", None)
    if layers is None or len(layers) == 0 or patch_size is None:
        raise TypeError(
            "Expected a torchvision VisionTransformer with 'encoder.layers' and 'patch_size'."
        )
    for idx, block in enumerate(layers):
        if not (hasattr(block, "ln_1") and hasattr(block, "self_attention")):
            raise TypeError(
                f"Encoder block {idx} is missing expected 'ln_1' or 'self_attention' modules."
            )
    return layers, int(patch_size)


def _resolve_grid_size(
    num_patch_tokens: int, input_hw: tuple[int, int], patch_size: int
) -> tuple[int, int]:
    """Compute and verify the 2D patch grid dimensions ``(H_p, W_p)``."""
    h_in, w_in = input_hw
    if h_in % patch_size != 0 or w_in % patch_size != 0:
        raise ValueError(
            f"Input spatial dimensions {(h_in, w_in)} are not divisible by patch_size={patch_size}."
        )
    h_p, w_p = h_in // patch_size, w_in // patch_size
    if h_p * w_p != num_patch_tokens:
        raise ValueError(
            f"Expected {h_p * w_p} patch tokens for input {(h_in, w_in)} and "
            f"patch_size={patch_size}, but found {num_patch_tokens}. "
            "Models with extra special/register tokens are not supported."
        )
    return h_p, w_p


def _prepare_single_input(
    input_tensor: torch.Tensor, device: torch.device, requires_grad: bool
) -> torch.Tensor:
    """Validate and normalize a single-image input tensor to shape ``(1, C, H, W)``."""
    if input_tensor.ndim == 3:
        x = input_tensor.unsqueeze(0)
    elif input_tensor.ndim == 4:
        if input_tensor.shape[0] != 1:
            raise ValueError(
                f"Explainers operate on one image at a time; got batch size {input_tensor.shape[0]}."
            )
        x = input_tensor
    else:
        raise ValueError(
            f"Expected input tensor of shape (C, H, W) or (1, C, H, W), got {tuple(input_tensor.shape)}."
        )
    return x.detach().to(device=device, dtype=torch.float32).requires_grad_(requires_grad)


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _select_target(logits: torch.Tensor, target_class: int | None) -> tuple[int, int]:
    """Return ``(predicted_class, target_class)`` and validate index range."""
    num_classes = logits.shape[-1]
    predicted = int(logits[0].argmax().item())
    target = predicted if target_class is None else int(target_class)
    if not (0 <= target < num_classes):
        raise ValueError(
            f"target_class={target} is out of range for {num_classes} output classes."
        )
    return predicted, target


def _explicit_self_attention(
    mha: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    need_weights: bool = False,
    average_attn_weights: bool = True,
    on_attn_weights: Callable[[torch.Tensor], None] | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run exact scaled dot-product self-attention while keeping ``attn`` on-graph.

    In PyTorch's ``nn.MultiheadAttention``, ``F.multi_head_attention_forward``
    passes the 3D ``attn_output_weights`` into ``bmm(..., v)`` *before* reshaping
    it with ``.view(B, H, N, N)`` for the return tuple. Registering a backward hook
    on the returned tensor therefore misses the autograd path and yields no
    gradient. Computing the standard ``softmax(QK^T / sqrt(d_h)) V`` directly with
    the module's own projection weights exposes the exact post-softmax tensor that
    feeds ``matmul(attn, v)`` so ``torch.autograd.grad`` differentiates cleanly
    through every head and layer.
    """
    unsupported_flags = {
        "key_padding_mask": kwargs.get("key_padding_mask") is not None,
        "attn_mask": kwargs.get("attn_mask") is not None,
        "is_causal": bool(kwargs.get("is_causal", False)),
        "bias_k/bias_v": mha.bias_k is not None or mha.bias_v is not None,
        "add_zero_attn": bool(mha.add_zero_attn),
    }
    active = [name for name, flag in unsupported_flags.items() if flag]
    if active:
        raise NotImplementedError(
            f"Explicit self-attention capture does not support: {', '.join(active)}."
        )
    if not (query.data_ptr() == key.data_ptr() == value.data_ptr()):
        raise NotImplementedError("Explicit attention capture only supports self-attention.")

    x = query if mha.batch_first else query.transpose(0, 1)
    bsz, seq_len, embed_dim = x.shape
    num_heads = mha.num_heads
    head_dim = embed_dim // num_heads

    if mha._qkv_same_embed_dim:
        qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        bias_q = bias_k = bias_v = None
        if mha.in_proj_bias is not None:
            bias_q, bias_k, bias_v = mha.in_proj_bias.chunk(3, dim=0)
        q = F.linear(x, mha.q_proj_weight, bias_q)
        k = F.linear(x, mha.k_proj_weight, bias_k)
        v = F.linear(x, mha.v_proj_weight, bias_v)

    q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)  # (B, H, N, d_h)
    k = k.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    v = v.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    attn = F.softmax(scores, dim=-1)  # (B, H, N, N)
    if on_attn_weights is not None:
        on_attn_weights(attn)

    attn_dropped = F.dropout(attn, p=mha.dropout, training=mha.training)
    out = torch.matmul(attn_dropped, v)  # (B, H, N, d_h)
    out = out.transpose(1, 2).contiguous().view(bsz, seq_len, embed_dim)
    out = mha.out_proj(out)

    if not mha.batch_first:
        out = out.transpose(0, 1)

    if need_weights:
        returned_attn = attn.mean(dim=1) if average_attn_weights else attn
        return out, returned_attn
    return out, None


class _CaptureSelfAttention:
    """Context manager that captures per-layer ``(B, H, N, N)`` attention tensors.

    Restores every ``MultiheadAttention`` instance's ``__dict__`` cleanly on exit
    even if an exception occurs during the forward pass.
    """

    def __init__(
        self, blocks: Sequence[nn.Module], start_layer: int = 0, keep_graph: bool = True
    ) -> None:
        self.blocks = blocks
        self.start_layer = start_layer
        self.keep_graph = keep_graph
        self.attentions: list[torch.Tensor] = []
        self._saved: list[tuple[nn.Module, bool, object]] = []

    def __enter__(self) -> "_CaptureSelfAttention":
        self.attentions = []
        self._saved = []
        try:
            for idx in range(self.start_layer, len(self.blocks)):
                mha = self.blocks[idx].self_attention
                if not isinstance(mha, nn.MultiheadAttention):
                    raise TypeError(
                        f"Expected nn.MultiheadAttention in block {idx}, got {type(mha).__name__}."
                    )
                had_override = "forward" in mha.__dict__
                prev = mha.__dict__.get("forward")
                self._saved.append((mha, had_override, prev))

                def _make_wrapper(module: nn.MultiheadAttention):
                    def _wrapped(query, key, value, **kwargs):
                        return _explicit_self_attention(
                            module,
                            query,
                            key,
                            value,
                            on_attn_weights=lambda a: self.attentions.append(
                                a if self.keep_graph else a.detach()
                            ),
                            **kwargs,
                        )

                    return _wrapped

                mha.forward = _make_wrapper(mha)
        except Exception:
            self._restore()
            raise
        return self

    def _restore(self) -> None:
        for mha, had_override, prev in reversed(self._saved):
            if had_override:
                mha.__dict__["forward"] = prev
            elif "forward" in mha.__dict__:
                del mha.__dict__["forward"]
        self._saved.clear()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._restore()


class _PreserveEvalMode:
    """Temporarily sets a model to ``eval()`` and restores its prior mode on exit."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._was_training = False

    def __enter__(self) -> None:
        self._was_training = self.model.training
        if self._was_training:
            self.model.eval()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._was_training:
            self.model.train(True)


class ViTGradCAM:
    """Grad-CAM adapted to a Vision Transformer image classifier.

    Hooks ``encoder.layers[layer_index].ln_1`` (LayerNorm immediately *before*
    the block's multi-head self-attention). In the final block (``layer_index=-1``),
    hooking ``ln_2`` or the block output yields identically zero patch gradients
    because the classification head reads only the ``[CLS]`` token and all layers
    after the last self-attention act strictly token-wise.

    Patch activations ``A`` and gradients ``G`` are extracted by discarding token 0
    (``[CLS]``), computing channel weights via global average pooling across patch
    positions, taking the weighted sum across channels, applying ReLU, and
    reshaping the ``H_p * W_p`` sequence back into a 2D spatial grid.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_index: int = -1,
        use_relu: bool = True,
        use_softmax: bool = False,
    ) -> None:
        blocks, patch_size = _get_vit_blocks_and_patch_size(model)
        num_layers = len(blocks)
        resolved = layer_index if layer_index >= 0 else num_layers + layer_index
        if not (0 <= resolved < num_layers):
            raise ValueError(
                f"layer_index={layer_index} is out of range for {num_layers} encoder layers."
            )
        self.model = model
        self.layer_index = resolved
        self.patch_size = patch_size
        self.target_module = blocks[resolved].ln_1
        self.use_relu = use_relu
        self.use_softmax = use_softmax

    def explain(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> ExplanationResult:
        """Compute the ViT Grad-CAM saliency map for a single input image."""
        device = _model_device(self.model)
        x = _prepare_single_input(input_tensor, device=device, requires_grad=True)
        captured: dict[str, torch.Tensor] = {}

        def _forward_hook(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"Expected Tensor from target layer, got {type(output).__name__}.")
            captured["activations"] = output

        with _PreserveEvalMode(self.model), torch.enable_grad():
            handle = self.target_module.register_forward_hook(_forward_hook)
            try:
                logits = self.model(x)
            finally:
                handle.remove()

            if "activations" not in captured:
                raise RuntimeError("Forward hook did not capture target layer activations.")

            predicted, target = _select_target(logits, target_class)
            probs = F.softmax(logits.detach(), dim=-1)
            score = F.softmax(logits, dim=-1)[0, target] if self.use_softmax else logits[0, target]

            acts = captured["activations"]  # (1, 1 + N_p, D)
            # Using autograd.grad avoids allocating .grad buffers on model parameters
            # and still works when all model weights are frozen.
            grads = torch.autograd.grad(score, acts, retain_graph=False)[0]

        acts_patch = acts.detach()[0, 1:, :]  # (N_p, D)
        grads_patch = grads.detach()[0, 1:, :]  # (N_p, D)
        h_p, w_p = _resolve_grid_size(acts_patch.shape[0], (x.shape[2], x.shape[3]), self.patch_size)

        channel_weights = grads_patch.mean(dim=0)  # (D,)
        cam = torch.matmul(acts_patch, channel_weights)  # (N_p,)
        if self.use_relu:
            cam = F.relu(cam)

        raw_map = cam.view(h_p, w_p).cpu().numpy().astype(np.float32)
        norm_map, is_degenerate = normalize_map(raw_map)

        return ExplanationResult(
            method=f"gradcam (layer {self.layer_index} ln_1)",
            patch_map=norm_map,
            raw_patch_map=raw_map,
            target_class=target,
            predicted_class=predicted,
            target_logit=float(logits[0, target].detach().cpu().item()),
            target_prob=float(probs[0, target].cpu().item()),
            logits=logits[0].detach().cpu().numpy().astype(np.float32),
            grid_size=(h_p, w_p),
            is_degenerate=is_degenerate,
        )


class GradAttentionRollout:
    """Gradient-weighted attention rollout (Chefer et al., ICCV 2021).

    For each encoder layer ``l`` from ``start_layer`` to ``L - 1``:
        ``A_bar^(l) = mean_h( ReLU( d(y^c)/d(A_h^(l)) * A_h^(l) ) )``
        ``R <- R + A_bar^(l) @ R``
    initialized with ``R = I_N``. The first row excluding ``[CLS]``, ``R[0, 1:]``,
    measures each input patch's accumulated positive contribution to the target
    class through all attention heads and residual skip connections.
    """

    def __init__(
        self,
        model: nn.Module,
        start_layer: int = 0,
        use_softmax: bool = False,
    ) -> None:
        blocks, patch_size = _get_vit_blocks_and_patch_size(model)
        num_layers = len(blocks)
        resolved = start_layer if start_layer >= 0 else num_layers + start_layer
        if not (0 <= resolved < num_layers):
            raise ValueError(
                f"start_layer={start_layer} is out of range for {num_layers} encoder layers."
            )
        self.model = model
        self.blocks = blocks
        self.start_layer = resolved
        self.patch_size = patch_size
        self.use_softmax = use_softmax

    def explain(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> ExplanationResult:
        """Compute the gradient-weighted attention rollout map for one image."""
        device = _model_device(self.model)
        x = _prepare_single_input(input_tensor, device=device, requires_grad=True)

        with _PreserveEvalMode(self.model), torch.enable_grad():
            with _CaptureSelfAttention(
                self.blocks, start_layer=self.start_layer, keep_graph=True
            ) as cap:
                logits = self.model(x)
                attn_tensors = cap.attentions

            expected = len(self.blocks) - self.start_layer
            if len(attn_tensors) != expected:
                raise RuntimeError(
                    f"Expected {expected} attention tensors, captured {len(attn_tensors)}."
                )

            predicted, target = _select_target(logits, target_class)
            probs = F.softmax(logits.detach(), dim=-1)
            score = F.softmax(logits, dim=-1)[0, target] if self.use_softmax else logits[0, target]

            attn_grads = torch.autograd.grad(score, attn_tensors, retain_graph=False)

        num_tokens = attn_tensors[0].shape[-1]
        h_p, w_p = _resolve_grid_size(num_tokens - 1, (x.shape[2], x.shape[3]), self.patch_size)

        rollout = torch.eye(num_tokens, device=device, dtype=torch.float32)
        for attn, grad in zip(attn_tensors, attn_grads):
            # Clamp negative contributions before averaging across heads (Chefer et al., Eq. 6).
            weighted = (grad[0].detach() * attn[0].detach()).clamp(min=0.0).mean(dim=0)
            rollout = rollout + torch.matmul(weighted, rollout)

        cls_to_patches = rollout[0, 1:]
        raw_map = cls_to_patches.view(h_p, w_p).cpu().numpy().astype(np.float32)
        norm_map, is_degenerate = normalize_map(raw_map)

        return ExplanationResult(
            method="grad_rollout",
            patch_map=norm_map,
            raw_patch_map=raw_map,
            target_class=target,
            predicted_class=predicted,
            target_logit=float(logits[0, target].detach().cpu().item()),
            target_prob=float(probs[0, target].cpu().item()),
            logits=logits[0].detach().cpu().numpy().astype(np.float32),
            grid_size=(h_p, w_p),
            is_degenerate=is_degenerate,
        )


class AttentionRollout:
    """Class-agnostic Attention Rollout (Abnar & Zuidema, ACL 2020).

    Fuses attention heads at each layer, optionally discards the lowest-weight
    entries (excluding ``[CLS]`` positions), blends in the identity matrix to
    model residual skip connections, row-normalizes, and multiplies sequentially.
    Because it uses only forward-pass attention weights, the resulting saliency
    map is identical regardless of ``target_class``.
    """

    def __init__(
        self,
        model: nn.Module,
        head_fusion: HeadFusion = "mean",
        discard_ratio: float = 0.0,
        start_layer: int = 0,
        residual_weight: float = 0.5,
    ) -> None:
        if head_fusion not in ("mean", "min", "max"):
            raise ValueError(f"head_fusion must be 'mean', 'min', or 'max', got {head_fusion!r}.")
        if not (0.0 <= discard_ratio < 1.0):
            raise ValueError(f"discard_ratio must be in [0, 1), got {discard_ratio}.")
        if not (0.0 <= residual_weight <= 1.0):
            raise ValueError(f"residual_weight must be in [0, 1], got {residual_weight}.")

        blocks, patch_size = _get_vit_blocks_and_patch_size(model)
        num_layers = len(blocks)
        resolved = start_layer if start_layer >= 0 else num_layers + start_layer
        if not (0 <= resolved < num_layers):
            raise ValueError(
                f"start_layer={start_layer} is out of range for {num_layers} encoder layers."
            )
        self.model = model
        self.blocks = blocks
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        self.start_layer = resolved
        self.residual_weight = residual_weight
        self.patch_size = patch_size

    def _fuse_heads(self, attn: torch.Tensor) -> torch.Tensor:
        if self.head_fusion == "mean":
            return attn.mean(dim=0)
        if self.head_fusion == "max":
            return attn.max(dim=0).values
        return attn.min(dim=0).values

    def explain(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> ExplanationResult:
        """Compute the class-agnostic attention rollout map for one image."""
        device = _model_device(self.model)
        x = _prepare_single_input(input_tensor, device=device, requires_grad=False)

        with _PreserveEvalMode(self.model), torch.no_grad():
            with _CaptureSelfAttention(
                self.blocks, start_layer=self.start_layer, keep_graph=False
            ) as cap:
                logits = self.model(x)
                attn_tensors = cap.attentions

            predicted, target = _select_target(logits, target_class)
            probs = F.softmax(logits, dim=-1)

            num_tokens = attn_tensors[0].shape[-1]
            h_p, w_p = _resolve_grid_size(num_tokens - 1, (x.shape[2], x.shape[3]), self.patch_size)
            eye = torch.eye(num_tokens, device=device, dtype=torch.float32)
            rollout = eye.clone()

            for attn in attn_tensors:
                fused = self._fuse_heads(attn[0].float()).clone()  # (N, N)
                if self.discard_ratio > 0.0:
                    flat = fused.view(-1)
                    num_drop = int(flat.numel() * self.discard_ratio)
                    if num_drop > 0:
                        lowest_idx = flat.argsort()[:num_drop]
                        lowest_idx = lowest_idx[lowest_idx != 0]
                        flat[lowest_idx] = 0.0

                augmented = self.residual_weight * eye + (1.0 - self.residual_weight) * fused
                augmented = augmented / augmented.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                rollout = torch.matmul(augmented, rollout)

        cls_to_patches = rollout[0, 1:]
        raw_map = cls_to_patches.view(h_p, w_p).cpu().numpy().astype(np.float32)
        norm_map, is_degenerate = normalize_map(raw_map)

        return ExplanationResult(
            method="rollout",
            patch_map=norm_map,
            raw_patch_map=raw_map,
            target_class=target,
            predicted_class=predicted,
            target_logit=float(logits[0, target].cpu().item()),
            target_prob=float(probs[0, target].cpu().item()),
            logits=logits[0].cpu().numpy().astype(np.float32),
            grid_size=(h_p, w_p),
            is_degenerate=is_degenerate,
        )
