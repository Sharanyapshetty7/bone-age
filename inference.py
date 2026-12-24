"""Weight download, model loading and prediction. No UI code here."""
import hashlib
import os
from pathlib import Path

import torch

from model import BoneAgeNet
from preprocessing import preprocess, tta_views

WEIGHTS_URL = ("https://github.com/Sharanyapshetty7/bone-age/releases/download/"
               "v1.0.0/stage2_512.pt")
WEIGHTS_SHA256 = "e8f35e2975b9c6a2d9adf220b044ed466390d0e280ec0aa33673fe162c212720"
WEIGHTS_PATH = Path(os.getenv("WEIGHTS_PATH", "weights/stage2_512.pt"))
AGE_MEAN, AGE_STD = 127.32226407613005, 41.17428364568501


def fetch_weights(path: Path = WEIGHTS_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # never leave a half-written .pt behind
        torch.hub.download_url_to_file(WEIGHTS_URL, str(part), progress=False)
        part.replace(path)
    with path.open("rb") as f:  # hash in chunks, not one 96 MB read
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"Checksum mismatch for {path}. Delete it and retry.")
    return path


def load_model() -> BoneAgeNet:
    path = fetch_weights()
    with torch.device("meta"):  # build the layers without allocating throwaway weights
        model = BoneAgeNet()
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, assign=True)  # use the loaded tensors directly
    return model.eval()


@torch.inference_mode()
def predict(model, img, sex: str, tta: bool = True) -> float:
    """Bone age in months. Views run one at a time to keep memory low."""
    if sex not in ("Female", "Male"):
        raise ValueError("sex must be 'Female' or 'Male'")
    x = preprocess(img)
    s = torch.tensor([[float(sex == "Male")]])
    views = tta_views(x) if tta else [x]
    z = torch.cat([model(v, s) for v in views]).mean().item()
    return z * AGE_STD + AGE_MEAN
