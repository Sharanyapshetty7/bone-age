# Bone Age Estimation from Hand X-rays

Estimates a child's skeletal age from a left-hand X-ray and sex, using ResNet-50 in PyTorch.

**[Try the live app](https://bone-age-yxbgwcckchqh5aarezkajw.streamlit.app/)** (if it is asleep, wake it and wait)

> **Research demo only. Not clinically validated. Not for diagnosis.**

<img src="docs/desktop.png" width="600" alt="Sample result with Grad-CAM heatmap">

*Sample result: recorded age 16 y, estimate 16 y 6 m (error +5.8 months).*

<img src="docs/mobile.jpg" width="600" alt="Mobile view">

*Mobile view of a deliberate failure case: recorded age 24 months, estimate 6 months.*

## Features
- Result in years and months, with a Grad-CAM heatmap
- One-click sample X-rays
- Upload checks (format, size, colour or blank images)
- Uploads are processed in memory and not saved by the app
- Model weights stored as a GitHub Release asset and checksum-verified

## Results (held-out test set, n = 1,262)

| Metric | Value |
|---|---|
| Baseline MAE (always predict the mean age) | 33.6 months |
| **Test MAE** | **6.33 months** |
| **Test MAE with test-time augmentation (TTA)** | **6.21 months** |
| Predictions within 12 months of the true age | 88% |
| MAE, girls / boys (TTA) | 6.46 / 5.99 months |

Error by true bone-age bracket (TTA):

| Bracket (months) | n | MAE (months) |
|---|---|---|
| 0-36 | 38 | 8.34 |
| 36-72 | 123 | 6.32 |
| 72-108 | 259 | 7.17 |
| 108-144 | 362 | 6.98 |
| 144-180 | 412 | 4.85 |
| 180-240 | 68 | 5.28 |

## Data
- RSNA Pediatric Bone Age dataset (Kaggle: `kmader/rsna-bone-age`), 12,611 labelled radiographs with bone age in months and sex.
- Random 80/10/10 train/validation/test split (10,088 / 1,261 / 1,262), stratified by sex and 2-year age bin. Seed 42.

## Method
- **Preprocessing:** pad to square, resize, grayscale replicated to 3 channels, ImageNet normalisation.
- **Augmentation (train only):** random affine (±10° rotation, 5% shift, 0.9-1.1 scale) and brightness/contrast jitter.
- **Model:** ImageNet-pretrained ResNet-50 backbone; the child's sex is embedded (Linear 1→32) and concatenated with the 2048-d image features, followed by an MLP head (256 units, dropout 0.3) that outputs age.
- **Target and loss:** age standardised with training-set mean/std; L1 loss (directly optimises MAE).
- **Training:** AdamW, one-cycle LR schedule, mixed precision. Stage 1 at 256px (12 epochs, lr 3e-4), then fine-tune at 512px (8 epochs, lr 1e-4). Best checkpoint by validation MAE.
- **Inference:** TTA averaging 6 views (original, horizontal flip, ±5° rotation, ±10px shift).

Validation MAE was 6.86 months at 256px and 6.44 months at 512px.

## Engineering
| Check | Result |
|---|---|
| App vs notebook predictions, 12 test images | largest difference 0.32 months |
| Median time per image, TTA / no TTA (one CPU core, development machine) | 2.25 s / 0.4 s |

## Limitations
- One dataset, no external validation. Not tested on Indian or other hospital populations.
- Error is highest for ages 0-3 years (8.34 months, only 38 test images), then 6-12 years (about 7 months).
- A single prediction can be far off.
- Upload checks cannot tell a hand X-ray from other greyscale images.
- Grad-CAM shows only regions that raised the estimate and can highlight background.

## Run locally (Python 3.13)
```bash
git clone https://github.com/Sharanyapshetty7/bone-age
cd bone-age
pip install -r requirements-dev.txt
python -m pytest -q tests/test_app.py tests/test_ui.py
python -m streamlit run streamlit_app.py
```
The weights download automatically on the first prediction.

## Files
- `streamlit_app.py`: user interface
- `model.py`, `preprocessing.py`, `inference.py`: network, image pipeline, prediction
- `checks.py`, `gradcam.py`: upload checks and heatmap
- `tests/`: unit, UI and notebook-parity tests
- `bone_age_notebook.ipynb`: training and evaluation

## Data attribution
RSNA Pediatric Bone Age Challenge. See [samples/ATTRIBUTION.md](samples/ATTRIBUTION.md) for the download link and citation.
