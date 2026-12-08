"""
Le papier prend 4 échelles et 4 orientations pour la pyramide, sans dire pq
Ici on change ca pour voir si c'est important :
    - 4 orientations et 2, 3, 4, 5 échelles
    - 4 échelles et 2, 4, 6 orientations
On fait la synthèse 4.2 d'une texture en 128x128 (pas de mélange, pas de blocs) pour que ca illle plus vite.
Plus d'échelles = on voit des choses plus grandes, plus d'orientations = plus de directions de traits.
"""
import numpy as np
import matplotlib.pyplot as plt
import pyramid
from utils import SEED, load_image
from pyramid import decompose
from textures import synthese

rng = np.random.default_rng(SEED)

# tjs pas donné dans le papier :(
n_iter = 5 # tours de synthèse
n_proj = 10 # itérations de sgd pour chaque projection

debug = True

# (nb d'échelles, nb d'orientations)
reglages = [(2, 4), (3, 4), (4, 4), (5, 4), (4, 2), (4, 6)]

names = ["10_bricks", "01_gravel"]

plt.rcParams["font.size"] = 14  # les figures vont dans le rapport, faut que ce soit lisible
fig, axes = plt.subplots(len(names), 1 + len(reglages), figsize=(14, 6.2))

for row, name in enumerate(names):
    # le milieu de l'image en 128x128 pour aller plus vite
    img = load_image("textures/" + name)[64:192, 64:192]
    axes[row, 0].imshow(img)
    axes[row, 0].set_title("original")
    axes[row, 0].axis("off")

    for col, (echelles, orientations) in enumerate(reglages, start=1):
        # on change les réglages dans pyramid.py (ORDER = nb d'orientations - 1)
        pyramid.HEIGHT = echelles
        pyramid.ORDER = orientations - 1

        bands = decompose(img)
        f = synthese(bands, img.reshape(-1, 3), img.shape, n_iter, n_proj, rng)
        if debug:
            print(name, echelles, "échelles", orientations, "orientations,", len(bands), "bandes")

        axes[row, col].imshow(f.clip(0, 1))
        axes[row, col].set_title(f"{echelles} scales\n{orientations} orient.")
        axes[row, col].axis("off")

# on remet comme le papier
pyramid.HEIGHT = 4
pyramid.ORDER = 3
plt.tight_layout()
plt.savefig("figures/exp_reglages_pyramide.png", dpi=150)
