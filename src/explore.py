"""Stage 1: look at the data before modelling.

Run from the project folder:  python -m src.explore
Writes two plots and one JSON file to results/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files; no window needed
import matplotlib.pyplot as plt
import numpy as np

from src.data import (
    CLASS_NAMES,
    SPLITS,
    count_classes,
    count_shared_images,
    load_split,
    majority_baseline_accuracy,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COLORS = ("#257de0", "#f47230")  # normal, pneumonia
SEED = 42


def plot_class_balance(counts, path):
    """Draw the share of each class in each split, labelled with the counts."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(SPLITS))
    width = 0.36
    for label, name in enumerate(CLASS_NAMES):
        number = np.array([counts[split][label] for split in SPLITS])
        total = np.array([sum(counts[split]) for split in SPLITS])
        percent = 100 * number / total
        # Put the two bars of each split side by side with a small gap.
        offset = (label - 0.5) * (width + 0.02)
        bars = ax.bar(x + offset, percent, width, color=COLORS[label], label=name)
        texts = [f"{p:.1f}%\n({n:,})" for p, n in zip(percent, number)]
        ax.bar_label(bars, texts, padding=3, fontsize=9)

    ax.set_xticks(x, SPLITS)
    ax.set_ylabel("Share of split (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Class balance in the official splits", loc="left", pad=28)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_samples(images, labels, path, per_class=6):
    """Draw random images, one row per class."""
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, per_class, figsize=(1.5 * per_class, 3.6))
    for label, name in enumerate(CLASS_NAMES):
        indices = np.flatnonzero(labels == label)
        chosen = rng.choice(indices, size=per_class, replace=False)
        for ax, index in zip(axes[label], chosen):
            ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
        axes[label, 0].set_title(name, loc="left", fontsize=11)
    fig.suptitle("Random training images (28 x 28 pixels)", x=0.125, ha="left")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    data = {split: load_split(split) for split in SPLITS}
    train_images, train_labels = data["train"]

    # From the test split we only count labels and check for duplicates.
    # We do not view its images or make any modelling choice from it.
    counts = {split: count_classes(data[split][1]).tolist() for split in SPLITS}

    summary = {
        "image_shape": list(train_images.shape[1:]),
        "pixel_type": str(train_images.dtype),
        "train_pixel_min": int(train_images.min()),
        "train_pixel_max": int(train_images.max()),
        "class_counts": {
            split: dict(zip(CLASS_NAMES, counts[split])) for split in SPLITS
        },
        "val_majority_baseline_accuracy": round(
            majority_baseline_accuracy(data["val"][1]), 4
        ),
        "exact_duplicates": {
            "val_images_also_in_train": count_shared_images(
                train_images, data["val"][0]
            ),
            "test_images_also_in_train": count_shared_images(
                train_images, data["test"][0]
            ),
            "test_images_also_in_val": count_shared_images(
                data["val"][0], data["test"][0]
            ),
        },
    }

    plot_class_balance(counts, RESULTS_DIR / "class_balance.png")
    plot_samples(train_images, train_labels, RESULTS_DIR / "sample_images.png")
    text = json.dumps(summary, indent=2)
    (RESULTS_DIR / "data_summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
