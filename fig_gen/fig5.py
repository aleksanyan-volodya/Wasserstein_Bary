"""
Figure 5 of the paper : mixing 3 textures with the first order model (section 4.2)
The 3 textures are on the corners of a triangle, like in the fig 2
"""
import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, load_image
from textures import modele_mix, synthese

rng = np.random.default_rng(SEED)

# same values as fig4 as the paper deosn't give
n_bary = 20 # sgd iterations for the barycenters
n_iter = 5 # synthesis rounds
n_proj = 10 # sgd iterations for each projection

# top, bottom left and bottom right of the triangle
imgs = [load_image("textures/" + n) 
        for n in ["01_gravel", "03_grass", "04a_dead_leaves"]]

# We put the images in 3x5 grid and leave some boxes empty,
# Thus it looks like a triangle :)
# each spot is (weights, row, column)
# honnetement flemme d'écrire une fonction pour faire le triangle
spots = [
                                ([1, 0, 0], 0, 2),
    ([1/2, 1/2, 0], 1, 1), ([1/3, 1/3, 1/3], 1, 2), ([1/2, 0, 1/2], 1, 3),
([0, 1, 0], 2, 0),      ([0, 1/2, 1/2], 2, 2),              ([0, 0, 1], 2, 4),
]

fig, axes = plt.subplots(3, 5, figsize=(10, 6))
for ax in axes.flat:
    ax.axis("off")



for rhos, row, col in spots:
    # first the Bary of each band and of the pixels
    Y_bands, Y_pixels = modele_mix(imgs, rhos, n_bary, rng)
    # then start from a noise and we project to Barys
    f = synthese(Y_bands, Y_pixels, imgs[0].shape, n_iter, n_proj, rng)
    print(rhos)

    axes[row, col].imshow(f.clip(0, 1))




plt.savefig("figures/fig5.png", dpi=150)
