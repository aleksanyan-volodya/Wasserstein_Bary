import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, points_from_mask, image_mask
from wasserstein import W2, proj, proj_sliced

rng = np.random.default_rng(SEED)

N = 600
n_iter = 3000  # pas donné dans le papier. plateau puis chute entre 300 et 2000 iter en fonction la seed

X = points_from_mask(image_mask("circle"), N, rng)
Y = points_from_mask(image_mask("duck"), N, rng)

Ps, E = proj_sliced(X, Y, n_iter, rng)  # eq 12
Pe = proj(X, Y)  # eq 11

print("Et final :", E[-1], " W2(sliced, Y) :", W2(Ps, Y)[0])
print("moyenne ||sliced - exact|| :", np.linalg.norm(Ps - Pe, axis=1).mean())
print("moyenne ||X - exact|| :", np.linalg.norm(X - Pe, axis=1).mean())

same = np.isclose(Ps, Pe).all(axis=1)
print("points identiques (sliced = exact) :", same.mean())

center = X.mean(axis=0)
colors = np.arctan2(X[:, 1] - center[1], X[:, 0] - center[0])
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, P in zip(axes, [X, Ps, Pe]):
    ax.scatter(P[:, 0], P[:, 1], s=4, c=colors, cmap="hsv")
    ax.set_aspect("equal")
    ax.axis("off")
plt.savefig("figures/fig3.png", dpi=150)
