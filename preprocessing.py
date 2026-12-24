"""Image to tensor, exactly as in the notebook's validation and test path."""
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

SIZE = 512
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def preprocess(img: Image.Image):
    img = ImageOps.pad(img.convert("L"), (SIZE, SIZE), color=0)
    x = TF.to_tensor(img).repeat(3, 1, 1)
    return TF.normalize(x, MEAN, STD).unsqueeze(0)


def tta_views(x):
    """The same six views the notebook averaged."""
    return [x, x.flip(3), TF.rotate(x, 5), TF.rotate(x, -5),
            TF.affine(x, 0, [10, 0], 1.0, 0), TF.affine(x, 0, [-10, 0], 1.0, 0)]
