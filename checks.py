"""Reject bad uploads before they reach the model. These are simple rules, not an X-ray detector."""
import io

import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
MIN_SIDE = 128


class BadImage(ValueError):
    pass


def load_xray(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise BadImage("File is larger than 10 MB.")
    try:
        img = Image.open(io.BytesIO(data), formats=["PNG", "JPEG"])  # checks content, not the name
        if img.width * img.height > MAX_PIXELS:  # from the header, before decoding
            raise BadImage("Image has more than 25 megapixels.")
        img.load()
    except BadImage:
        raise
    except Exception:
        raise BadImage("This is not a readable PNG or JPEG image.")
    if min(img.size) < MIN_SIDE:
        raise BadImage("Image is too small (minimum 128 pixels per side).")
    if img.mode.startswith(("I", "F")):
        raise BadImage("16-bit images are not supported. Export as 8-bit PNG or JPEG.")
    img = ImageOps.exif_transpose(img)  # phone photos may be stored rotated
    rgb = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.int16)
    if (rgb.max(2) - rgb.min(2)).mean() > 12:
        raise BadImage("This looks like a colour photo, not an X-ray.")
    gray = rgb.mean(2)
    if gray.std() < 12:
        raise BadImage("Image is almost blank.")
    if (gray > 235).mean() > 0.5:
        raise BadImage("Image is mostly white, like a document or screenshot.")
    return img.convert("L")
