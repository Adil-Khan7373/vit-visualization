"""Offline smoke validation using a randomly initialized torchvision ViT."""
import json, time
from pathlib import Path
import numpy as np
import torch
from torchvision.models.vision_transformer import VisionTransformer
from src.preprocessing import get_transform_spec, preprocess_image
from src.rendering import make_crop_overlay, save_standalone_overlay
from src.vit_explainer import AttentionRollout, GradAttentionRollout

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
OUT.mkdir(exist_ok=True)

def stats(result):
    a=result.patch_map
    return {"shape":list(a.shape),"finite":bool(np.isfinite(a).all()),"min":float(a.min()),"max":float(a.max()),"std":float(a.std()),"is_degenerate":bool(result.is_degenerate)}

def main():
    torch.manual_seed(7)
    model=VisionTransformer(image_size=224,patch_size=16,num_layers=2,num_heads=4,hidden_dim=64,mlp_dim=128,num_classes=10).eval()
    image=ROOT/"images"/"samoyed.jpg"
    prep=preprocess_image(image,get_transform_spec("vit_b_16"))
    t=time.perf_counter(); plain=AttentionRollout(model).explain(prep.tensor); plain_time=time.perf_counter()-t
    t=time.perf_counter(); grad=GradAttentionRollout(model).explain(prep.tensor); grad_time=time.perf_counter()-t
    overlay,_=make_crop_overlay(prep,plain.patch_map)
    overlay_path=save_standalone_overlay(overlay,OUT/"smoke_test_overlay.png")
    report={"validation_type":"offline smoke test with randomly initialized model","classification_accuracy":None,"localization_accuracy":None,"input_image":str(image.relative_to(ROOT)),"input_tensor_shape":list(prep.tensor.shape),"patch_grid":list(plain.grid_size),"attention_rollout":{**stats(plain),"runtime_seconds":round(plain_time,4)},"gradient_weighted_attention_rollout":{**stats(grad),"runtime_seconds":round(grad_time,4),"predicted_class_index":int(grad.predicted_class),"target_class_index":int(grad.target_class),"target_probability":float(grad.target_prob)},"overlay":{"path":str(overlay_path.relative_to(ROOT)),"shape":list(overlay.shape),"dtype":str(overlay.dtype),"file_size_bytes":overlay_path.stat().st_size},"notes":["Random weights validate code execution only, not ImageNet prediction quality or localization.","A degenerate gradient map can occur with random weights.","Run visualize.py after pretrained ImageNet weights are available for the assignment result."]}
    path=OUT/"validation_metrics.json"; path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2)); print("\nSaved report:",path)

if __name__=="__main__": main()
