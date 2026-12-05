import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, points_from_mask, image_mask
from wasserstein import sliced_bary

rng = np.random.default_rng(SEED)
N = 1000
n_iter = 200

# une sorte de triangle
left = [image_mask(n) for n in ["circle", "plus", "square"]]
right = [image_mask(n) for n in ["Z", "Y", "X"]]



coins = np.array([[0.5, 0.87], [0, 0], [1, 0]])
spots = [
    ([1, 0, 0], "red"), ([0, 1, 0], "blue"), ([0, 0, 1], "green"),
    ([1/2, 1/2, 0], "magenta"), ([1/2, 0, 1/2], "cyan"), ([0, 1/2, 1/2], "gold"),
    ([1/3, 1/3, 1/3], "black"),
]
scale = 0.25 # la taille sur le dessin

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, masks in zip(axes, [left, right]):
    Ys = [points_from_mask(m, N, rng) for m in masks]

    for rhos, color in spots:
        X0 = Ys[np.argmax(rhos)]  
        if max(rhos) == 1:
            X = X0
        else:
            X, E = sliced_bary(Ys, rhos, X0, n_iter, rng)

        P = scale * (X-.5) + (np.array(rhos) @ coins) # la postition
        ax.scatter(P[:, 0], P[:, 1], s=1, c=color)

    ax.set_aspect("equal")
    ax.axis("off")


######
plt.savefig("figures/fig2.png", dpi=150)
