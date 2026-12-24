import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checks import BadImage, load_xray
from gradcam import gradcam
from model import BoneAgeNet
from preprocessing import preprocess

rng = np.random.default_rng(0)


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


GOOD = png(rng.integers(0, 180, (600, 400)))


@pytest.mark.parametrize("data", [
    b"not an image", GOOD[:500], b"0" * (11 * 1024 * 1024),
    png(rng.integers(0, 255, (300, 300, 3))), png(np.zeros((300, 300))),
    png(rng.integers(0, 180, (50, 50))), png(np.where(rng.random((300, 300)) < .1, 0, 255)),
])
def test_bad_uploads_rejected(data):
    with pytest.raises(BadImage):
        load_xray(data)


def test_gradcam_matches_model_output():
    torch.manual_seed(0)
    model, img = BoneAgeNet().eval(), load_xray(GOOD)
    heat, out = gradcam(model, img, "Male")
    with torch.no_grad():
        expected = model(preprocess(img), torch.tensor([[1.0]])).item()
    assert out == pytest.approx(expected, abs=1e-5)
    assert heat.size == (341, 512)
