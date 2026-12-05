import numpy as np
import matplotlib.pyplot as plt
from shapes import points_from_mask, image_mask, ring_mask
from wasserstein import W2, proj_exact, proj_sliced

rng = np.random.default_rng(0)
N = 600  # pas donné pour la Fig 3, on garde celui de la Fig 1
n_iter = 3000  # pas donné dans le papier. plateau puis chute entre 300 et 2000 it selon la seed

X = points_from_mask(ring_mask(), N, rng)
Y = points_from_mask(image_mask("data/duck.png"), N, rng)

Ps, E = proj_sliced(X, Y, n_iter, rng)  # eq 12
Pe = proj_exact(X, Y)  # eq 11

print("Et final :", E[-1], " W2(sliced, Y) :", W2(Ps, Y)[0])
print("moyenne ||sliced - exact|| :", np.linalg.norm(Ps - Pe, axis=1).mean())
print("moyenne ||X - exact||      :", np.linalg.norm(X - Pe, axis=1).mean())
print("points identiques (sliced = exact) :", np.all(np.isclose(Ps, Pe), axis=1).mean())

colors = np.arctan2(X[:, 1] - 0.5, X[:, 0] - 0.5)
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, P in zip(axes, [X, Ps, Pe]):
    ax.scatter(P[:, 0], P[:, 1], s=4, c=colors, cmap="hsv")
    ax.set_aspect("equal")
    ax.axis("off")
plt.savefig("figures/fig3.png", dpi=150)
