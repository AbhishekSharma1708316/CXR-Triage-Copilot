"""Imaging inference tests. They use a randomly initialised DenseNet121, so no trained weights are needed."""
import io
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pydicom = pytest.importorskip("pydicom")

from src.clinical.rules import Intake                                         # noqa: E402
from src.copilot.pipeline import Copilot, resolve_view                        # noqa: E402
from src.imaging.model import (ImagingModel, forward_with_cam, make_densenet,  # noqa: E402
                               overlay_png, preprocess, read_xray)


def make_dicom(arr: np.ndarray, view="AP", photometric="MONOCHROME2") -> bytes:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("x.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    bits = 8 if arr.dtype == np.uint8 else 16
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits, bits - 1, 0
    ds.ViewPosition = view
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


@pytest.fixture(scope="module")
def xray():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (512, 512), dtype=np.uint8)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return ImagingModel(model=make_densenet(), device="cpu")


def test_preprocess_matches_training(xray):
    small, x = preprocess(xray)
    assert small.shape == (256, 256) and x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    expected = cv2.resize(xray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    assert np.allclose(x[0, 0] * 0.229 + 0.485, expected, atol=1e-5)         # undo ImageNet normalisation, channel 0
    assert np.allclose(x[0, 0] * 0.229 + 0.485, x[0, 2] * 0.225 + 0.406, atol=1e-5)   # all channels are the same image


def test_dicom_view_and_pixels(xray):
    img, info = read_xray(make_dicom(xray, view="PA"), "a.dcm")
    assert info["format"] == "dicom" and info["view"] == "PA" and np.array_equal(img, xray) and not info["warnings"]


def test_monochrome1_is_inverted(xray):
    img, info = read_xray(make_dicom(xray, photometric="MONOCHROME1"), "a.dcm")
    assert np.array_equal(img, 255 - xray) and any("inverted" in w for w in info["warnings"])


def test_16bit_dicom_is_rescaled_with_warning(xray):
    img, info = read_xray(make_dicom(xray.astype(np.uint16) * 16), "a.dcm")
    assert img.dtype == np.uint8 and any("8-bit" in w for w in info["warnings"])


def test_unknown_dicom_view_is_none(xray):
    _, info = read_xray(make_dicom(xray, view="LL"), "a.dcm")
    assert info["view"] is None


def test_png_has_no_view_and_warns(xray):
    ok, png = cv2.imencode(".png", xray)
    img, info = read_xray(png.tobytes(), "a.png")
    assert info["view"] is None and np.array_equal(img, xray) and info["warnings"]


def test_garbage_and_tiny_images_rejected():
    with pytest.raises(ValueError):
        read_xray(b"not an image at all", "a.png")
    ok, png = cv2.imencode(".png", np.zeros((64, 64), np.uint8))
    with pytest.raises(ValueError):
        read_xray(png.tobytes(), "a.png")


def test_forward_with_cam_shapes(model, xray):
    _, x = preprocess(xray)
    probs, cam = forward_with_cam(model.model, torch.from_numpy(x))
    assert probs.shape == (1, 3) and abs(float(probs.sum()) - 1) < 1e-5
    assert cam.shape == (1, 256, 256) and float(cam.min()) >= 0 and float(cam.max()) <= 1 + 1e-6


def test_analyse_and_overlay(model, xray):
    r = model.analyse(make_dicom(xray), "a.dcm")
    assert len(r["p_raw"]) == 3 and r["view"] == "AP"
    png = overlay_png(r["image_256"], r["cam"])
    assert cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).shape == (256, 256, 3)


def test_missing_weights_message():
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        ImagingModel("does/not/exist.pt")


@pytest.mark.parametrize("header,user,expected", [("AP", None, "AP"), (None, "pa", "PA"), ("AP", "AP", "AP"),
                                                  ("AP", "PA", None), (None, None, None), (None, "LAT", None)])
def test_resolve_view(header, user, expected):
    assert resolve_view(header, user)[0] == expected


class StubImaging:
    """Fixed probabilities, so the pipeline's heatmap rule can be tested deterministically."""
    def __init__(self, p):
        self.p = p

    def analyse(self, data, filename=""):
        return {"p_raw": list(self.p), "image_256": np.zeros((256, 256), np.uint8), "cam": np.ones((256, 256), np.float32),
                "view": "AP", "format": "dicom", "warnings": []}


def test_heatmap_only_when_imaging_urgent():
    intake = Intake(age=40)
    urgent = Copilot(imaging_model=StubImaging((0.02, 0.08, 0.90))).run_image(b"", "a.dcm", intake)
    normal = Copilot(imaging_model=StubImaging((0.97, 0.02, 0.01))).run_image(b"", "a.dcm", intake)
    assert urgent["heatmap_png_base64"] and normal["heatmap_png_base64"] is None


def test_view_conflict_uses_strictest_thresholds():
    r = Copilot(imaging_model=StubImaging((0.5, 0.3, 0.2))).run_image(b"", "a.dcm", Intake(age=40), view="PA")
    assert r["case"]["imaging"]["view"] is None and any("disagrees" in w for w in r["warnings"])


def test_end_to_end_with_real_network(model, xray):
    r = Copilot(imaging_model=model).run_image(make_dicom(xray), "a.dcm", Intake(age=70, spo2=88))
    assert r["final"]["label"] == "Urgent" and r["explanation_source"] == "template"


# ----------------------------------------------------------------------------------------------------------------------
# The trained checkpoint (only if models/densenet121_plain.pt is present) feeding the agent
# ----------------------------------------------------------------------------------------------------------------------
WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "densenet121_plain.pt"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="trained weights not present")
def test_trained_checkpoint_feeds_the_agent():
    from src.agent.scenarios import load_scenario
    from src.copilot.pipeline import Copilot
    from src.imaging.model import ImagingModel
    cp = Copilot(imaging_model=ImagingModel(WEIGHTS, device="cpu"))            # checkpoint still loads (strict)
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(120, 55, (512, 512)), 0, 255).astype(np.uint8)    # synthetic image, NOT an X-ray
    ok, png = cv2.imencode(".png", img)
    imaging = cp.analyse_image_for_agent(png.tobytes(), "synthetic.png", view="PA")
    assert imaging["source"] == "model" and len(imaging["p_raw"]) == 3 and abs(sum(imaging["p_raw"]) - 1) < 1e-4
    case = load_scenario("S1_normal")
    case.p_raw = None                                                          # no synthetic output: the model's is used
    out = cp.run_agent(case, imaging=imaging)
    assert out["simulation"]["imaging_source"] == "model"
    assert out["simulation"]["final_agent_state"]["imaging"]["p_raw"] == [round(p, 4) for p in imaging["p_raw"]]
    assert out["simulation"]["final_state"]["status"] == "CLOSED"
