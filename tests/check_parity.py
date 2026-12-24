"""Compare app predictions with the Kaggle reference. Usage: python tests/check_parity.py DIR"""
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import load_model, predict

ref = Path(sys.argv[1])
model, worst = load_model(), 0.0
print("id      true  kaggle     app   diff  (no TTA)  kaggle     app   diff  (TTA)")
for r in csv.DictReader(open(ref / "predictions.csv")):
    path = next(ref.rglob(f"{r['id']}.png"))
    img, sex = Image.open(path), "Male" if r["male"] == "1" else "Female"
    line = f"{r['id']:<6} {r['boneage']:>5}"
    for key, tta in (("pred", False), ("pred_tta", True)):
        p = predict(model, img, sex, tta)
        worst = max(worst, abs(p - float(r[key])))
        line += f" {float(r[key]):7.2f} {p:7.2f} {p - float(r[key]):+6.2f}         "
    print(line)
print(f"Largest difference: {worst:.3f} months (limit 0.5)")
sys.exit(worst > 0.5)
