"""Imaging inference: read an X-ray, preprocess it EXACTLY as in training, run DenseNet121, and compute Grad-CAM.

Training-time preprocessing this file reproduces (rsna-prep / rsna-training notebooks):
    DICOM pixel_array (uint8, MONOCHROME2) -> cv2.resize to 256x256 with INTER_AREA -> /255 -> copy to 3 channels
    -> ImageNet mean/std normalisation. No augmentation at inference.
Anything the model never saw in training (16-bit DICOMs, inverted MONOCHROME1, PNG/JPG photos of films,
non-square images) is still processed, but returned with a warning so the app can show it.

torch is imported here only, so the policy, rules, RAG and verifier code (and their tests) run without it.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
CLASS_NAMES = ("Normal", "No Lung Opacity / Not Normal", "Lung Opacity")


# --------------------------------------------------------------------------------------------------------------
# Reading files
# --------------------------------------------------------------------------------------------------------------
def is_dicom(data: bytes, filename: str = "") -> bool:
    return filename.lower().endswith(".dcm") or data[128:132] == b"DICM"


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (arr * 255).round().astype(np.uint8)


def read_xray(data: bytes, filename: str = "") -> tuple[np.ndarray, dict]:
    """Return (grayscale uint8 image, info). info has 'view' ('AP', 'PA' or None), 'format' and 'warnings'."""
    warnings: list[str] = []
    if is_dicom(data, filename):
        import pydicom
        ds = pydicom.dcmread(io.BytesIO(data))
        arr = ds.pixel_array
        if arr.ndim != 2:
            raise ValueError("expected a single-frame grayscale DICOM")
        if arr.dtype != np.uint8:
            try:
                from pydicom.pixels import apply_voi_lut
                arr = apply_voi_lut(arr, ds)
            except Exception:
                pass
            arr = _to_uint8(arr)
            warnings.append("The DICOM was not 8-bit like the training data, so it was rescaled; results are less reliable.")
        if str(ds.get("PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
            arr = 255 - arr                                   # MONOCHROME1 stores bright as low numbers: flip it
            warnings.append("MONOCHROME1 image was inverted to match the training data.")
        view = str(ds.get("ViewPosition", "")).strip().upper() or None
        info = {"format": "dicom", "view": view if view in ("AP", "PA") else None}
    else:
        buf = np.frombuffer(data, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError("could not read the file as DICOM, PNG or JPEG")
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY if arr.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        if arr.dtype != np.uint8:
            arr = _to_uint8(arr)
        warnings.append("PNG/JPEG files carry no view information and may be processed differently from the "
                        "original DICOM; results are less reliable than for a DICOM.")
        info = {"format": "image", "view": None}

    h, w = arr.shape
    if min(h, w) < 128:
        raise ValueError(f"image is too small ({w}x{h}); expected a full chest X-ray")
    if max(h, w) / min(h, w) > 1.15:
        warnings.append("The image is not square; training images were square, so it was stretched to 256x256.")
    info["warnings"] = warnings
    info["original_size"] = [int(w), int(h)]
    return np.ascontiguousarray(arr), info


def preprocess(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (the 256x256 uint8 image, normalised float32 array of shape (1, 3, 256, 256))."""
    small = cv2.resize(img_u8, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = np.repeat((small.astype(np.float32) / 255.0)[None], 3, axis=0)
    x = (x - MEAN) / STD
    return small, x[None].astype(np.float32)


def overlay_png(img256: np.ndarray, cam: np.ndarray, alpha: float = 0.35) -> bytes:
    """Blend a 0-1 heatmap over the X-ray and return PNG bytes."""
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(img256, cv2.COLOR_GRAY2BGR)
    ok, png = cv2.imencode(".png", cv2.addWeighted(heat, alpha, base, 1 - alpha, 0))
    if not ok:
        raise RuntimeError("could not encode the heatmap")
    return png.tobytes()


# --------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------
def make_densenet(n: int = 3, dropout: float = 0.2):
    """Identical architecture to the training notebook (weights=None: the trained weights are loaded afterwards)."""
    import torch.nn as nn
    import torchvision
    m = torchvision.models.densenet121(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier.in_features, n))
    return m


def forward_with_cam(model, x, cls: int = 2):
    """Softmax probabilities and Grad-CAM for class `cls` (2 = Lung Opacity), as audited in notebook 04."""
    import torch
    import torch.nn.functional as F
    feats = model.features(x)                                 # (B, 1024, 8, 8)
    act = F.relu(feats)                                       # DenseNet's own ReLU before pooling
    logits = model.classifier(F.adaptive_avg_pool2d(act, 1).flatten(1))
    grads, = torch.autograd.grad(logits[:, cls].sum(), act)
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return logits.detach().float().softmax(1), cam.detach()


class ImagingModel:
    """Load the trained DenseNet121 once; call analyse() per upload."""

    def __init__(self, weights_path: str | Path | None = None, device: str | None = None, model=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            path = Path(weights_path or "models/densenet121_plain.pt")
            if not path.exists():
                raise FileNotFoundError(f"model weights not found at {path}. Download densenet121_plain.pt from your "
                                        "Kaggle training notebook output and put it in models/")
            model = make_densenet()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()

    def analyse(self, data: bytes, filename: str = "") -> dict:
        import torch
        img, info = read_xray(data, filename)
        small, x = preprocess(img)
        probs, cam = forward_with_cam(self.model, torch.from_numpy(x).to(self.device))
        from src.imaging.assessment import assess_quality      # heuristic quality screen, used by the agent
        return {"p_raw": [float(p) for p in probs[0].cpu().numpy()], "image_256": small,
                "cam": cam[0].cpu().numpy(), "quality": assess_quality(img), **info}
