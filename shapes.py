import numpy as np
import matplotlib.pyplot as plt


def points_from_mask(mask, N, rng):
    """
    N points tirés au hasard parmi les pixels 1 du masque, dans [0,1]²
    """
    rows, cols = np.nonzero(mask)
    idx = rng.choice(len(rows), size=N, replace=False)
    size = max(mask.shape)
    x = cols[idx] / size
    y = 1 - rows[idx] / size 
    return np.stack([x, y], axis=1)


def duck_mask(path="data/duck.png"):
    """pixels noirs de l'image"""
    img = plt.imread(path)[:, :, :3]
    return img.mean(axis=2) < 0.5


def ring_mask(size=500, r_in=0.35, r_out=0.45):
    """anneau centré, épaisseur r_out - r_in"""
    y, x = np.mgrid[0:size, 0:size] / size
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    return (r > r_in) & (r < r_out)
