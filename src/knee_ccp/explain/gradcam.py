"""Grad-CAM (Selvaraju et al., 2017) for the CNNs. A heat map shows where the gradient signal concentrates;
it does not prove clinical reasoning (stated in the report and the demo)."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from knee_ccp.neural.cnn import XrayDataset


class GradCAM:
    def __init__(self, model: torch.nn.Module):
        self.model = model.eval()
        self.acts = self.grads = None
        layer = model.gradcam_layer()
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, img_uint8: np.ndarray, target: int | None = None, device="cpu"):
        x, _ = XrayDataset(img_uint8[None], None, False, {}, self.model.channels_in)[0]
        x = x.unsqueeze(0).to(device).requires_grad_(True)
        self.model.to(device).zero_grad()
        logits = self.model(x)
        if self.model.head_type == "coral":  # explain the expected grade for ordinal heads
            from knee_ccp.neural.torch_utils import coral_to_proba
            proba = coral_to_proba(logits)
            score = (proba * torch.arange(proba.shape[1], device=proba.device)).sum()
        else:
            proba = torch.softmax(logits, 1)
            target = int(proba.argmax()) if target is None else target
            score = logits[0, target]
        score.backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, img_uint8.shape[::-1])
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, proba.detach().cpu().numpy()[0]


def overlay(img_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.repeat(img_uint8[:, :, None], 3, axis=2)
    return (alpha * heat + (1 - alpha) * base).astype(np.uint8)
