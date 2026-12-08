import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, load_image
from textures import modele_mix, synthese

rng = np.random.default_rng(SEED)

# tjs pas donné dans le papier :(
n_bary = 20 # itérations de sgd pour les barycenytes
n_iter = 5 # tours de synthèses
n_proj = 10 # itérations de sgd pour chaque projec

pairs = [("03_grass", "04a_dead_leaves"), ("01_gravel", "02_sand")]

T=[0,.25,.5,.75,1]

fig, axes = plt.subplots(len(pairs), len(T), figsize=(10, 4.5))

for row, (a, b) in enumerate(pairs):
    A = load_image("textures/" + a)
    B = load_image("textures/" + b)

    for col, t in enumerate(T):
        Y_bands, Y_pixels = modele_mix([A, B], [1 - t, t], n_bary, rng)
        f = synthese(Y_bands, Y_pixels, A.shape, n_iter, n_proj, rng)
        print(a, b, "t =", t)

        axes[row, col].imshow(f.clip(0, 1))
        axes[row, col].set_title(f"t={t}")
        axes[row, col].axis("off")



plt.savefig("figures/fig4.png", dpi=150)
