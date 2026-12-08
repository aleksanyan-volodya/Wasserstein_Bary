"""
Combien de directions faut prendre pour sgd ? (|Omega_k|)
Le papier dit pas. on a pris une base orthonormale random (d directions).
Ici on compare pour 1, d, 2d directions random et la base orthonormale
en dimension 2, 3 et 48 (48 = les blocs 4x4 du 4.3)

On projette X sur Y, donc Et devrait aller vers 0.
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import SEED
from wasserstein import stokastik_step, random_direction, random_orthonormal_base, E_sliced

rng = np.random.default_rng(SEED)
N = 200
n_iter = 300

debug = True

plt.rcParams["font.size"] = 14  # les figures vont dans le rapport, faut que ce soit lisible
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, d in zip(axes, [2, 3, 48]):
    Y = rng.normal(size=(N, d)) + 2
    X0 = rng.uniform(size=(N, d))

    for n_dirs in [1, d, 2*d, "base ortho"]:
        X = X0.copy()
        E = [E_sliced(X, [Y], [1])]

        for i in range(n_iter):
            if n_dirs == "base ortho":
                thetas = random_orthonormal_base(d, rng)
            else:
                thetas = np.array([random_direction(d, rng) for _ in range(n_dirs)])


            X = stokastik_step(X, [Y], [1], thetas)
            E.append(E_sliced(X, [Y], [1]))

        if debug:
            print("d =", d, " directions :", n_dirs, " Et/Et0 final :", E[-1]/E[0])
        if n_dirs == "base ortho":
            label = "orthonormal basis"
        else:
            label = f"{n_dirs} random dir."
        ax.semilogy(np.array(E) / E[0], label=label)

    ax.set_title(f"$d = {d}$")
    ax.set_xlabel("iteration $k$")
    ax.legend(fontsize=11)


axes[0].set_ylabel(r"$\tilde{E}(X^{(k)}) \,/\, \tilde{E}(X^{(0)})$")  # Et/Et0 avec la notation du papier (eq 8)
plt.tight_layout()


plt.savefig("figures/exp_n_directions.png", dpi=150)
