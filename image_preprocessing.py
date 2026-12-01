"""
image_preprocessing.py
-----------------------
Prepares a single word-crop image (already segmented from a full
prescription image by your existing segmentation step) for the CRNN.

Steps: grayscale -> resize to a fixed height, keeping aspect ratio ->
pad/crop to a fixed width -> normalize to [0, 1] -> convert to a tensor.
"""

import numpy as np
from PIL import Image
import torch

IMG_HEIGHT = 32
IMG_WIDTH = 128


def preprocess_image(image_path: str) -> torch.Tensor:
    """Returns a tensor of shape (1, IMG_HEIGHT, IMG_WIDTH) - one grayscale channel."""
    img = Image.open(image_path).convert("L")  # grayscale

    # Resize height to IMG_HEIGHT, keep aspect ratio for width.
    w, h = img.size
    new_w = max(1, int(w * (IMG_HEIGHT / h)))
    img = img.resize((new_w, IMG_HEIGHT))

    # Pad (or, if unusually wide, squash) to a fixed width so every image
    # in a batch is the same shape.
    canvas = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), color=255)  # white background
    if new_w <= IMG_WIDTH:
        canvas.paste(img, (0, 0))
    else:
        canvas = img.resize((IMG_WIDTH, IMG_HEIGHT))

    array = np.array(canvas, dtype=np.float32) / 255.0  # normalize to [0, 1]
    tensor = torch.from_numpy(array).unsqueeze(0)  # (1, H, W)
    return tensor
