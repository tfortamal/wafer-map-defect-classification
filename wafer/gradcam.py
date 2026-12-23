"""Grad-CAM: which cells of the wafer map pushed the CNN towards its answer.

Used as a sanity check: for a Scratch the heat should sit on the scratch,
for an Edge-Ring on the edge. If it sat on empty wafer area, the model would
be using an artefact rather than the defect.
"""
import torch
import torch.nn.functional as F

from wafer.cnn import DEVICE, to_tensor


def gradcam(model, wafer_map, class_index):
    model.eval()
    x = to_tensor(wafer_map[None]).to(DEVICE)
    feats = model.features(x)
    feats.retain_grad()
    logits = model.head(feats)
    model.zero_grad()
    logits[0, class_index].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)        # importance of each channel
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))   # weighted sum of channels
    cam = F.interpolate(cam, size=wafer_map.shape, mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu()
    return (cam / cam.max()).numpy() if cam.max() > 0 else cam.numpy()
