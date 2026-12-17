# ViT Image Visualization

A PyTorch implementation that visualizes image regions relevant to a pretrained Vision Transformer (ViT) image-classification prediction.

## What it does

- Loads a pretrained `torchvision` ViT-B/16 ImageNet classifier.
- Implements three visualization methods: gradient-weighted attention rollout, ViT Grad-CAM, and class-agnostic attention rollout.
- Converts patch relevance into a 14 × 14 heatmaps for a 224 × 224 input.
- Overlays the heatmaps on the input image and prints the top-5 ImageNet predictions.

Attention capture, gradient weighting, rollout, and Grad-CAM are implemented directly in PyTorch. No external Grad-CAM or model-interpretability library is used.

## Project files

```text
vit-visualization-simple/
├── images/samoyed.jpg
├── outputs/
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

Run the included image with gradient-weighted attention rollout:

```bash
python visualize.py images/samoyed.jpg --method grad_rollout --standalone-overlay --output outputs/samoyed_overlay.png
```

To compare all three methods:

```bash
python visualize.py images/samoyed.jpg --method all --show-raw-patches --output outputs/pretrained_method_comparison.png
```

Use another image by replacing `images/samoyed.jpg` with its path. The first run downloads official pretrained ViT-B/16 ImageNet weights through `torchvision`; internet access is required unless the weights are already cached. CUDA is used automatically when available, otherwise CPU is used.

## Method

### Gradient-weighted attention rollout

For each transformer encoder layer, the implementation captures the multi-head self-attention matrix `A` while keeping it connected to PyTorch autograd. It differentiates the selected class logit `yᶜ` with respect to each attention matrix, then fuses positive gradient-weighted attention across heads:

`Ā(l) = mean_heads(ReLU((∂yᶜ / ∂A(l)) ⊙ A(l)))`

Layer contributions are accumulated with residual connections:

`R ← R + Ā(l) @ R`

The first row of the final matrix, excluding the `[CLS]` token, gives patch relevance. The scores are reshaped to the patch grid, normalized, upsampled, and blended with the model input image.

### Other methods

- **ViT Grad-CAM:** uses gradients and activations from the ViT representation to produce a class-specific localization map.
- **Attention Rollout:** combines attention across layers with residual connections without using class gradients; it is class-agnostic.

## Implementation decisions and assumptions

- **Model:** pretrained `torchvision` ViT-B/16 with ImageNet-1K weights.
- **Target:** top predicted class by default; `--class-id` and `--class-name` can select another class.
- **Preprocessing:** official ImageNet resize and center-crop transform associated with the selected weights.
- **Patch map:** a 224 × 224 ViT-B/16 input produces a 14 × 14 patch map. Upsampling improves display size; it does not add model evidence.
- **Supported architecture:** `torchvision`-style ViT with encoder blocks using `nn.MultiheadAttention` and one `[CLS]` token.
- **Interpretation:** attribution maps are visual explanations, not segmentation masks, and do not prove causal importance.

## Validation and results

### Pretrained inference — Samoyed image

The included `images/samoyed.jpg` image was evaluated using the pretrained `vit_b_16` model with `ViT_B_16_Weights.IMAGENET1K_V1`.

| Result | Value |
|---|---:|
| Top-1 prediction | Samoyed (class 258) |
| Top-1 probability | 0.8205 (82.05%) |
| Second prediction | Pomeranian (2.54%) |
| Input dimensions | 900 × 706 |
| Center-crop dimensions | 618 × 618 |
| ViT input / patch grid | 224 × 224 / 14 × 14 |

All three visualization methods ran successfully on this pretrained input. In the generated comparison, gradient-weighted attention rollout showed a strong response around the dog's face, ViT Grad-CAM produced more scattered high-activation regions, and class-agnostic attention rollout showed broader attention over the subject. These are qualitative observations from one example, not quantitative localization measurements.

Generate the comparison with:

```bash
python visualize.py images/samoyed.jpg --method all --show-raw-patches --output outputs/pretrained_method_comparison.png
```

### Automated offline checks

The automated smoke-test suite previously completed with **2 tests passed**. The offline validation uses a small randomly initialized ViT so it can run without downloading ImageNet weights. It checks preprocessing, attention capture, patch-map dimensions, finite and normalized maps, and overlay generation.

Run the tests and offline validation:

```bash
python -m pytest -q
python validate.py
```

The offline random-weight checks validate implementation mechanics only; they do not demonstrate ImageNet classification or semantic localization. In particular, gradient-weighted rollout can be degenerate on a randomly initialized model. The pretrained Samoyed run above is the semantic inference check.

No accuracy benchmark or localization score is claimed. The assignment input has no ground-truth region annotations, so the heatmaps are assessed qualitatively.
