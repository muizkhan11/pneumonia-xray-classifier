"""Load PneumoniaMNIST and answer simple questions about it."""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPLITS = ("train", "val", "test")
CLASS_NAMES = ("normal", "pneumonia")  # label 0, label 1


def load_split(split):
    """Return (images, labels) for one official split: "train", "val" or "test".

    images: shape (N, 28, 28), whole numbers from 0 (black) to 255 (white)
    labels: shape (N,), 0 = normal, 1 = pneumonia
    """
    # Imported here because medmnist loads PyTorch, which is slow to start.
    from medmnist import PneumoniaMNIST

    DATA_DIR.mkdir(exist_ok=True)
    dataset = PneumoniaMNIST(split=split, download=True, root=str(DATA_DIR))
    # medmnist stores labels as shape (N, 1); flatten to a plain list of N.
    return dataset.imgs, dataset.labels.flatten()


def count_classes(labels):
    """Return [number of normal, number of pneumonia]."""
    return np.bincount(labels, minlength=len(CLASS_NAMES))


def count_shared_images(images_a, images_b):
    """Count images in images_b that also appear, pixel for pixel, in images_a.

    A shared image would be "data leakage": the model could be tested on
    something it has already seen.
    """
    seen = {image.tobytes() for image in images_a}
    return sum(image.tobytes() in seen for image in images_b)


def majority_baseline_accuracy(labels):
    """Return the accuracy of always predicting the most common class.

    Example: labels [0, 1, 1, 1] -> always say 1 -> 3 of 4 correct -> 0.75

    Any useful model has to beat this number.
    """
    counts = count_classes(labels)
    return float(counts.max() / counts.sum())
