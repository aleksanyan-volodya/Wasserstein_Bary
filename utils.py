import numpy as np
import matplotlib.pyplot as plt

SEED = 0

def load_image(name):
    return plt.imread(f"data/{name}.png")[:, :, :3]


def image_mask(name):
    return load_image(name).mean(axis=2)<0.5


def points_from_mask(mask, N, rng):
    rows, cols = np.nonzero(mask)

    idx = rng.choice(len(rows), size=N, replace=False)
    size = max(mask.shape)

    x = cols[idx] / size
    y = 1 - rows[idx] / size
    return np.stack([x, y], axis=1)
