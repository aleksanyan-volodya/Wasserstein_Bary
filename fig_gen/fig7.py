import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, load_image
from textures import modele_mix, modele_blocks, synthese

rng = np.random.default_rng(SEED)


n_bary = 20 # sgd iterations for the barycenters
n_iter = 5 # synthesis rounds
n_proj = 10 # sgd iterations for each projection

# textures with some structure, where the 4.2 was bad
pairs = [("10_bricks", "01_gravel"), ("12a_fabric_red", "10_bricks")]

T=[0,.25,.5,.75,1]

fig, axes = plt.subplots(len(pairs), len(T), figsize=(10, 4.5))

for row, mix in enumerate(pairs):
    A = load_image("textures/" + mix[0])
    B = load_image("textures/" + mix[1])

    for col, t in enumerate(T):
        # Barys like in 4.2 + the barys of the blocks
        Y_bands, Y_pixels = modele_mix([A, B], [1 - t, t], n_bary, rng)
        Y_blocks = modele_blocks([A, B], [1 - t, t], n_bary, rng)

        f = synthese(Y_bands, Y_pixels, A.shape, n_iter, n_proj, rng, Y_blocks=Y_blocks)
        print(mix[0], mix[1], "t=", t)

        axes[row, col].imshow(f.clip(0, 1))
        axes[row, col].set_title(f"t={t}")
        axes[row, col].axis("off")




plt.savefig("figures/fig7.png", dpi=150)
