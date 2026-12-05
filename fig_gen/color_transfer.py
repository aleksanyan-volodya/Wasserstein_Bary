import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from wasserstein import proj_sliced, stokastik_step, random_basis
from utils import SEED, load_image

rng = np.random.default_rng(SEED)
n_iter = 100


def color_transfer(A, B, shuffle=False):
    X, Y = A.reshape(-1, 3), B.reshape(-1, 3)

    perm = rng.permutation(len(X)) if shuffle else np.arange(len(X))  # l'odre des pixels
    Xp, E = proj_sliced(X[perm], Y, n_iter, rng)

    out = np.empty_like(Xp)
    out[perm] = Xp  # chaque pixel reprend sa place
    print("Et :", E[0], "->", E[-1])
    return out.reshape(A.shape)

def show(rows, path):
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 1.6 * len(rows)), squeeze=False)
    for row, imgs in zip(axes, rows):
        for ax, img in zip(row, imgs):
            ax.imshow(img.clip(0, 1))
            ax.axis("off")
    plt.savefig(path, dpi=150)


mountains, forest = load_image("algeria_mountains"), load_image("armenia_forest")
alg, arm = load_image("flag_algeria"), load_image("flag_armenia")

show([(mountains, forest, color_transfer(mountains, forest)),
      (forest, mountains, color_transfer(forest, mountains))], "figures/color_transfer_paysages.png")
show([(alg, arm, color_transfer(alg, arm)),
      (arm, alg, color_transfer(arm, alg))], "figures/color_transfer_drapeaux.png")
show([(alg, arm, color_transfer(alg, arm, shuffle=True))], "figures/color_transfer_bruit.png")



# faire un gif pour que ca soit plus stylé
# les djebels prennent petit à petit les couleurs de antars blblblblbl
X, Y = mountains.reshape(-1, 3), forest.reshape(-1, 3)
fig, ax = plt.subplots(figsize=(4, 2.3))
ax.axis("off")
writer = PillowWriter(fps=3)

with writer.saving(fig, "figures/color_transfer.gif", dpi=100):
    for k in range(51):
        if k in [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50]:
            ax.imshow(X.reshape(mountains.shape).clip(0, 1))
            ax.set_title(f"itération {k}")
            writer.grab_frame()
        X = stokastik_step(X, [Y], [1], random_basis(3, rng))
