"""Step 1: how many images per class, and what they look like."""

import matplotlib.pyplot as plt
import numpy as np

from data import ROOT, load_images, split_indices

images, labels, classes = load_images()
print("Images:", tuple(images.shape), images.dtype)
for name, n in zip(classes, np.bincount(labels.numpy())):
    print(f"  {name:<22}{n}")
train, val, test = split_indices(labels.numpy())
print("Train / val / test:", len(train), len(val), len(test))

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for c, ax in enumerate(axes.ravel()):
    first = int((labels == c).nonzero()[0])
    ax.imshow(images[first].permute(1, 2, 0))
    ax.set_title(classes[c], fontsize=9)
    ax.axis("off")
(ROOT / "figures").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "examples.png", dpi=120)
