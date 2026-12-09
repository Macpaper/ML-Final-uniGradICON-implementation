'''
loads images, splits datasets, and generates registration pairs.
The important part is split_groups(). We divide the individual images into training, validation, and testing sets before generating pairs
'''

from pathlib import Path
from itertools import combinations
from collections import defaultdict
import random

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset


def load_image(path):

    image = Image.open(path).convert("L")

    image = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    return torch.from_numpy(image).unsqueeze(0)


def load_groups(root):

    root = Path(root)
    groups = defaultdict(list)

    for path in sorted(root.rglob("*.png")):

        if ".ipynb_checkpoints" in path.parts:
            continue

        group = str(path.parent.relative_to(root))

        groups[group].append(path)

    return dict(groups)


def split_groups(groups, seed=42):

    rng = random.Random(seed)

    train = {}
    val = {}
    test = {}

    for group, paths in sorted(groups.items()):

        paths = list(paths)
        rng.shuffle(paths)

        n = len(paths)

        # Small subtypes cannot be divided into
        # three splits containing distinct pairs.
        if n < 6:
            train[group] = paths
            continue

        n_val = max(2, round(n * 0.15))
        n_test = max(2, round(n * 0.15))

        n_train = n - n_val - n_test

        train[group] = paths[:n_train]

        val[group] = paths[
            n_train:n_train + n_val
        ]

        test[group] = paths[
            n_train + n_val:
        ]

    return train, val, test


def make_pairs(groups, ordered=False):

    pairs = []

    for group, paths in sorted(groups.items()):

        for a, b in combinations(paths, 2):

            pairs.append((a, b, group))

            if ordered:
                pairs.append((b, a, group))

    return pairs


class DrawingDataset(Dataset):

    def __init__(self, groups, ordered=False):

        self.pairs = make_pairs(groups, ordered)

        # Cache images in memory.
        self.images = {}

        for a, b, group in self.pairs:

            for path in (a, b):

                if path not in self.images:
                    self.images[path] = load_image(path)

    def __len__(self):

        return len(self.pairs)

    def __getitem__(self, index):

        fixed_path, moving_path, group = self.pairs[index]

        fixed = self.images[fixed_path]
        moving = self.images[moving_path]

        return fixed, moving


if __name__ == "__main__":

    mnist = load_groups(
        "../uniGradICON/datasets/mnist"
    )

    train, val, test = split_groups(mnist)

    for name, groups in [
        ("Training", train),
        ("Validation", val),
        ("Testing", test)
    ]:

        dataset = DrawingDataset(groups)

        print(
            name,
            "images:", sum(map(len, groups.values())),
            "pairs:", len(dataset)
        )

    google = load_groups(
        "../uniGradICON/datasets/google_draw"
    )

    google_dataset = DrawingDataset(google)

    print(
        "Google Draw pairs:",
        len(google_dataset)
    )

    fixed, moving = google_dataset[0]

    print("Fixed shape:", fixed.shape)
    print("Moving shape:", moving.shape)
    print("Intensity range:", fixed.min(), fixed.max())
