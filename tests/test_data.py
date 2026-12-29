"""Tests use tiny hand-made arrays, so they run without the dataset."""

import numpy as np
import pytest

from src.data import (
    count_classes,
    count_shared_images,
    majority_baseline_accuracy,
)


def test_count_classes_order_is_normal_then_pneumonia():
    assert count_classes(np.array([0, 1, 1, 1])).tolist() == [1, 3]


def test_count_classes_when_one_class_is_missing():
    assert count_classes(np.array([1, 1])).tolist() == [0, 2]


def test_count_shared_images():
    black = np.zeros((28, 28), dtype=np.uint8)
    white = np.full((28, 28), 255, dtype=np.uint8)
    almost_black = black.copy()
    almost_black[0, 0] = 1  # one pixel differs, so it is not a duplicate

    train = np.stack([black, white])
    other = np.stack([black, almost_black])
    assert count_shared_images(train, other) == 1


def test_majority_baseline_when_pneumonia_is_common():
    assert majority_baseline_accuracy(np.array([0, 1, 1, 1])) == pytest.approx(0.75)


def test_majority_baseline_when_normal_is_common():
    assert majority_baseline_accuracy(np.array([0, 0, 0, 0, 1])) == pytest.approx(0.8)
