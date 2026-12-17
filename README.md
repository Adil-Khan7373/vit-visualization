# ViT Image Visualization

A PyTorch implementation that visualizes image regions relevant to a pretrained Vision Transformer (ViT) image-classification prediction.

## What it does

- Loads a pretrained `torchvision` ViT-B/16 ImageNet classifier.
- Computes **gradient-weighted attention rollout** for the predicted class.
- Converts the `[CLS]` token's patch relevance into a 14 × 14 heatmap.
- Resizes the heatmap and blends it with the image seen by the model.
- Saves a PNG overlay and prints the top-5 ImageNet predictions.

Attention capture and rollout are implemented directly in PyTorch. No Grad-CAM or model-interpretability library is used.

## Project files

```text
vit-visualization-simple/
├── images/samoyed.jpg
├── outputs/samoyed_overlay.png
├── src/ (preprocessing, rendering, and ViT explanation code)
├── tests/test_smoke.py
├── validate.py
├── visualize.py
├── requirements.txt
└── README.md
```

## Run the visualization

Python 3.10–3.13 is recommended. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the included image:

```bash
python visualize.py images/samoyed.jpg --method grad_rollout --standalone-overlay --output outputs/samoyed_overlay.png
```

Use another image by replacing `images/samoyed.jpg` with its path. The first run downloads official pretrained ViT-B/16 ImageNet weights through `torchvision`; internet access is required unless the weights are already cached. CUDA is used automatically when available, otherwise CPU is used.

## Method

For each transformer encoder layer, the implementation captures the multi-head self-attention matrix `A` while keeping it connected to PyTorch autograd. It differentiates the selected class logit `yᶜ` with respect to each attention matrix, then fuses positive gradient-weighted attention across heads:

`Ā(l) = mean_heads(ReLU((∂yᶜ / ∂A(l)) ⊙ A(l)))`

Layer contributions are accumulated with residual connections:

`R ← R + Ā(l) @ R`, initialized with the identity matrix.

The first row of the final matrix, excluding `[CLS]`, gives patch relevance. The scores are reshaped to the patch grid, normalized, upsampled, and blended with the model input image.

## Implementation decisions and assumptions

- **Model:** pretrained `torchvision` ViT-B/16 with ImageNet-1K weights.
- **Target:** top predicted class by default; `--class-id` and `--class-name` can select another class.
- **Preprocessing:** official ImageNet resize and center-crop transform associated with the selected weights.
- **Patch map:** a 224 × 224 ViT-B/16 input produces a 14 × 14 patch map. Upsampling improves display size; it does not add model evidence.
- **Supported architecture:** `torchvision`-style ViT with encoder blocks using `nn.MultiheadAttention` and one `[CLS]` token.
- **Interpretation:** attribution is not a segmentation mask and does not prove causal importance.

## Validation and test results

The automated suite was run in the build environment: **2 tests passed**. Detailed offline smoke-test measurements are stored in `outputs/validation_metrics.json`.

Run automated tests:

```bash
python -m pytest -q
```

Run the offline validation and save a JSON report:

```bash
python validate.py
```
## Validation

**What was checked (random-weight ViT, offline):** preprocessing, attention capture,
patch-grid shape (14×14), finite and normalized maps, and overlay generation.
`pytest` passes (2 tests); metrics are in `outputs/validation_metrics.json`.

**What this does not show:** random weights say nothing about semantic localization,
and grad-rollout gave a degenerate (all-zero) map on the random model, so the
gradient path is only checked for running without errors.

**Pretrained result:** `outputs/samoyed_overlay.png` was generated with the
pretrained torchvision ViT-B/16 via `visualize.py`. The overlay is a qualitative
check, not a localization score (no ground-truth regions are available).

The smoke validation uses a small randomly initialized ViT so it can run without downloading ImageNet weights. It checks preprocessing, attention capture, patch-map dimensions, finite values, normalization, and overlay creation. It writes `outputs/validation_metrics.json` and `outputs/smoke_test_overlay.png`.

**Validation limitation:** random weights test the implementation path, not ImageNet accuracy or semantic localization. A meaningful class-specific result must be generated with the pretrained weights using the main command. The supplied `outputs/samoyed_overlay.png` is retained as the project sample; regenerate it when pretrained weights are available.

No accuracy or localization score is claimed because the assignment provides no ground-truth region annotations.
