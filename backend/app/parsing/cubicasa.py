"""CubiCasa5K model loading, inference, and polygon extraction.

Preprocessing follows samples.ipynb exactly:
  - image normalized to [-1, 1] via: pixel / 255 * 2 - 1  (from svg_loader.py line 98)
  - 4-rotation averaging with RotateNTurns
  - split_prediction already applies softmax to room/icon channels
"""
from __future__ import annotations

import sys
import os

# CubiCasa5k is a submodule, not installed as a package.
_CUBICASA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "third_party", "cubicasa5k"
)
if _CUBICASA_PATH not in sys.path:
    sys.path.insert(0, _CUBICASA_PATH)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from floortrans.models import get_model
from floortrans.post_prosessing import split_prediction, get_polygons  # misspelling intentional
from floortrans.loaders.augmentations import RotateNTurns

ROOM_CLASSES: list[str] = [
    "Background", "Outdoor", "Wall", "Kitchen", "Living Room",
    "Bed Room", "Bath", "Entry", "Railing", "Storage", "Garage", "Undefined",
]
ICON_CLASSES: list[str] = [
    "No Icon", "Window", "Door", "Closet", "Electrical Appliance",
    "Toilet", "Sink", "Sauna Bench", "Fire Place", "Bathtub", "Chimney",
]
N_CLASSES = 44
SPLIT = [21, 12, 11]

_rot = RotateNTurns()


def load_model(weights_path: str, device: str = "cpu") -> torch.nn.Module:
    # get_model calls init_weights() which loads a relative path inside cubicasa5k.
    # We must cd there so the relative path resolves, then cd back.
    import os
    cwd = os.getcwd()
    try:
        os.chdir(_CUBICASA_PATH)
        model = get_model("hg_furukawa_original", 51)
    finally:
        os.chdir(cwd)

    # CRITICAL: must match samples.ipynb exactly
    model.conv4_ = torch.nn.Conv2d(256, N_CLASSES, bias=True, kernel_size=1)
    model.upsample = torch.nn.ConvTranspose2d(
        N_CLASSES, N_CLASSES, kernel_size=4, stride=4
    )
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval().to(device)
    return model


def _preprocess(image: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
    """Convert HxWx3 uint8 RGB array to a (1,3,H,W) tensor in [-1,1]."""
    # Ensure RGB
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[2] == 4:
        image = image[:, :, :3]

    h, w = image.shape[:2]
    # Normalization from svg_loader.py line 98: fplan = 2 * (fplan / 255.0) - 1
    tensor = torch.from_numpy(image).float() / 255.0 * 2.0 - 1.0  # (H,W,3) in [-1,1]
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    return tensor, (h, w)


def infer(
    model: torch.nn.Module,
    image: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference with 4-rotation averaging.

    Returns:
        heatmaps : (21, H, W)  — junction heatmaps (raw, NOT softmaxed)
        rooms_seg: (12, H, W)  — per-class softmax probabilities
        icons_seg: (11, H, W)  — per-class softmax probabilities
    """
    img_tensor, img_size = _preprocess(image)
    img_tensor = img_tensor.to(device)

    height, width = img_size
    rotations = [(0, 0), (1, -1), (2, 2), (-1, 1)]
    prediction = torch.zeros([len(rotations), N_CLASSES, height, width])

    with torch.no_grad():
        for i, (forward, back) in enumerate(rotations):
            rot_image = _rot(img_tensor, "tensor", forward)
            pred = model(rot_image)
            pred = _rot(pred, "tensor", back)
            pred = _rot(pred, "points", back)
            pred = F.interpolate(pred, size=(height, width), mode="bilinear", align_corners=True)
            prediction[i] = pred[0]

    prediction = torch.mean(prediction, dim=0, keepdim=True)  # (1, 44, H, W)
    heatmaps, rooms_seg, icons_seg = split_prediction(prediction, img_size, SPLIT)
    # split_prediction already applies softmax to rooms_seg and icons_seg
    return heatmaps, rooms_seg, icons_seg


def extract_polygons(
    heatmaps: np.ndarray,
    rooms_seg: np.ndarray,
    icons_seg: np.ndarray,
) -> tuple[np.ndarray, list[dict], list, list[dict]]:
    """Delegate to CubiCasa post-processor.

    Returns:
        polygons     : (N, 4, 2) numpy array — walls + icons + openings concatenated
        types        : list[dict] — matching type dicts with 'type', 'class', optional 'prob'
        room_polygons: list of Shapely Polygon objects
        room_types   : list[dict] — {'type': 'room', 'class': int}
    """
    return get_polygons(
        (heatmaps, rooms_seg, icons_seg),
        threshold=0.2,
        all_opening_types=[1, 2],
    )
