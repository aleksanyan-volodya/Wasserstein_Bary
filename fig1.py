import numpy as np
import matplotlib.pyplot as plt
from shapes import points_from_mask, image_mask, ring_mask
from wasserstein import W2, sliced_bary

rng = np.random.default_rng(0)
N = 600  # Fig 1
n_iter = 300  # pas donné dans le papier

Y1 = points_from_mask(ring_mask(), N, rng)
Y2 = points_from_mask(image_mask("data/duck.png"), N, rng)
ts = [0.2, 0.4, 0.6, 0.8]  # poids du canard (Y2)

colors = np.arctan2(Y1[:, 1] - 0.5, Y1[:, 0] - 0.5)

# assignment exact cercle into canard (eq 3)
_, sigma = W2(Y1, Y2)


def draw(ax, X, c):
    ax.scatter(X[:, 0], X[:, 1], s=3, c=c, cmap="hsv")
    ax.set_aspect("equal")
    ax.axis("off")




fig, axes = plt.subplots(2, 6, figsize=(12, 4))
for row in range(2):
    draw(axes[row, 0], Y1, "k")
    draw(axes[row, 5], Y2, "k")

for col, t in enumerate(ts, start=1):
    # haut : barycentre sliced (eq 8), init = cercle (p.5)
    Xs, E = sliced_bary([Y1, Y2], [1 - t, t], Y1, n_iter, rng)
    draw(axes[0, col], Xs, colors)
    # bas : avec barycentre exact
    Xe = (1 - t) * Y1 + t * Y2[sigma]
    draw(axes[1, col], Xe, colors)
    print("t =", t, " Et :", E[0], "->", E[-1])

plt.savefig("figures/fig1.png", dpi=150)
