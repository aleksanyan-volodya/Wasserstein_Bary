"""
à quel point le bary sliced est proche du vrai Bary ?
Dans fig2 on voit que le sliced remplit les trous, alors que l'exact les garde
dcp onn prend 2 formes et on compare:
    - les 2 nuages (W2 exact entre eux)
    - l'énergie exacte  E(X)  = sum_j rho_j W(X, Y^j)²    (eq 7)
    - l'énergie sliced  Et(X) = sum_j rho_j Wt(X, Y^j)²   (eq 8)
normalelemnt l'exact doit gagner sur E et le sliced sur Et
tant qu'à faire on regarde aussi si ca change avec N
"""
import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, points_from_mask, image_mask
from wasserstein import W2, sliced_bary, E_sliced


rng = np.random.default_rng(SEED)
n_iter = 200

debug = True
pairs = [("circle", "duck"), ("circle", "square"), ("plus", "square")]


def E_exact(X, Ys, rhos):
    # l'equation 7 en generateur
    return sum(rho * W2(X, Y)[0] for Y, rho in zip(Ys, rhos))


plt.rcParams["font.size"] = 14  # les figures vont dans le rapport, faut que ce soit lisible
fig, axes = plt.subplots(2, len(pairs), figsize=(9, 6))

for N in [100, 300, 600]:
    if debug:
        print("N =", N)

    for col, mix in enumerate(pairs):
        a, b = mix
        Y1 = points_from_mask(image_mask(a), N, rng)
        Y2 = points_from_mask(image_mask(b), N, rng)

        # le sliced avec le sgd
        Xs, _ = sliced_bary([Y1, Y2], [0.5, 0.5], Y1, n_iter, rng, track=False)
        # l'exact
        _, sigma = W2(Y1, Y2)
        Xe = (Y1+Y2[sigma])/2

        # on divise par N pour pouvoir comparer
        if debug:
            print(a, "+", b)
            print("W2(sliced, exact) :",
                W2(Xs, Xe)[0] / N)
            print("E exact : sliced",
                E_exact(Xs, [Y1, Y2], [.5, .5]) / N, "exact", E_exact(Xe, [Y1, Y2], [.5, .5]) / N)
            print("Et sliced : sliced",
                E_sliced(Xs, [Y1, Y2], [.5, .5]) / N, "exact", E_sliced(Xe, [Y1, Y2], [.5, .5]) / N)

        # on dessine que pour le N=600
        if N==600:
            for row, X in enumerate([Xs, Xe]):
                axes[row, col].scatter(X[:, 0], X[:, 1], s=2)
                axes[row, col].set_aspect("equal")
                axes[row, col].axis("off")
            axes[0, col].set_title(f"{a} + {b}")


axes[0, 0].text(-0.2, 0.5, "sliced", rotation=90, transform=axes[0, 0].transAxes)
axes[1, 0].text(-0.2, 0.5, "exact", rotation=90, transform=axes[1, 0].transAxes)


plt.savefig("figures/exp_sliced_vs_exact.png", dpi=150)
