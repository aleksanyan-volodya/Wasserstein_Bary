import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, points_from_mask, image_mask
from wasserstein import W2, sliced_bary

rng = np.random.default_rng(SEED)
N = 600
n_iter = 300


Y1 = points_from_mask(image_mask("circle"), N, rng) # cercle
Y2 = points_from_mask(image_mask("duck"), N, rng) # canard
ts = [0.2, 0.4, 0.6, 0.8]  # les poids de passage

center = Y1.mean(axis=0)  # couleur = angle autour du centre du cercle
colors = np.arctan2(Y1[:, 1] - center[1], Y1[:, 0] - center[0])

# eq 3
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
    # barycenter sliced (eq 8)
    Xs, E = sliced_bary([Y1, Y2], [1 - t, t], Y1, n_iter, rng)
    draw(axes[0, col], Xs, colors)
    # avec barycentre exact
    Xe = (1 - t) * Y1 + t * Y2[sigma]
    draw(axes[1, col], Xe, colors)
    print("t =", t, " Et :", E[0], "->", E[-1])

plt.savefig("figures/fig1.png", dpi=150)
