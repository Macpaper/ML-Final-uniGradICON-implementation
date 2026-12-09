'''
FILE NOT ACTUALLY IMPORTANT TO UNDERSTAND JUST FOR LOOKING AT IMAGES
python inspect_drawings.py ../uniGradICON/datasets/mnist
python inspect_drawings.py ../uniGradICON/datasets/google_draw
'''
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import sys

root = Path(sys.argv[1])

groups = {}

for path in sorted(root.rglob("*.png")):

    if ".ipynb_checkpoints" in path.parts:
        continue

    group = str(path.parent.relative_to(root))

    groups.setdefault(group, []).append(path)

print("Total images:", sum(map(len, groups.values())))

sizes = Counter()
modes = Counter()

for paths in groups.values():
    for path in paths:
        with Image.open(path) as img:
            sizes[img.size] += 1
            modes[img.mode] += 1

print("Image sizes:", sizes)
print("Image modes:", modes)

fig, axes = plt.subplots(
    len(groups), 5,
    figsize=(10, 2 * len(groups)),
    squeeze=False
)

for row, (group, paths) in enumerate(groups.items()):

    print(group, len(paths))

    for col in range(5):

        ax = axes[row, col]
        ax.axis("off")

        if col >= len(paths):
            continue

        img = Image.open(paths[col]).convert("L")

        ax.imshow(img, cmap="gray", vmin=0, vmax=255)

        if col == 0:
            ax.set_title(group, fontsize=9)
        else:
            ax.set_title(paths[col].name, fontsize=9)

plt.tight_layout()

output = root.name + "_preview.png"

plt.savefig(output, dpi=120)
plt.close()

print("Saved:", output)

