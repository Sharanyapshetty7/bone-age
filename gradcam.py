"""Grad-CAM on the last ResNet block: which regions pushed the age estimate up."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from preprocessing import SIZE, preprocess


def gradcam(model, img, sex: str):
    """Returns (overlay image, age in normalised units) for the un-augmented view."""
    b = model.backbone
    with torch.no_grad():  # no gradients needed up to the last feature map
        x = b.maxpool(b.relu(b.bn1(b.conv1(preprocess(img)))))
        feats = b.layer4(b.layer3(b.layer2(b.layer1(x))))
    feats.requires_grad_(True)
    s = torch.tensor([[float(sex == "Male")]])
    out = model.head(torch.cat([feats.mean((2, 3)), model.sex(s)], 1)).sum()
    grad, = torch.autograd.grad(out, feats)  # backprop through the small head only
    cam = F.relu((grad.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = cam / cam.max().clamp(min=1e-8)
    cam = F.interpolate(cam, (SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    return overlay(img, cam.detach().numpy()), out.item()


def overlay(img, cam):
    base = ImageOps.contain(img, (SIZE, SIZE))  # same scaling as the model input
    left, top = round((SIZE - base.width) * 0.5), round((SIZE - base.height) * 0.5)
    heat = cam[top:top + base.height, left:left + base.width]  # drop the black padding
    color = np.stack([np.ones_like(heat), heat, np.zeros_like(heat)], -1) * 255
    alpha = 0.55 * heat[..., None]
    rgb = np.asarray(base.convert("RGB"), dtype=np.float32)
    return Image.fromarray((rgb * (1 - alpha) + color * alpha).astype(np.uint8))
