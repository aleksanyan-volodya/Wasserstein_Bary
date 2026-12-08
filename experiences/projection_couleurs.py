"""
Dans 4.3 ils disent juste que l'image est "reconstructed using (14)"
sans dire si on fait encore la projection des couleurs à la fin comme en 4.2.
On la fait cmome ca en tout cas. donc le but ici serait de regarder ce que ca change si on l'enlève, en 4.2 et en 4.3.
Pour avoir un chiffre on mesure Et entre les couleurs du résultat et celles de l'original
"""
import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, load_image
from pyramid import decompose
from textures import synthese, to_blocks
from wasserstein import E_sliced

rng = np.random.default_rng(SEED)

# tjs pas donné dans le papier :(
n_iter = 5 # tours de synthèse
n_proj = 10 # itérations de sgd pour chaque projection

debug = True

names = ["10_bricks", "04a_dead_leaves", "20_face_astronaut"]
titles = ["original", "4.2 with", "4.2 without", "4.3 with", "4.3 without"]  # avec / sans la projection des couleurs

plt.rcParams["font.size"] = 14  # les figures vont dans le rapport, faut que ce soit lisible
fig, axes = plt.subplots(len(names), 5, figsize=(12, 10.5))

for row, name in enumerate(names):
    # le milieu de l'image en 128x128 pour aller plus vite
    img = load_image("textures/" + name)[64:192, 64:192]
    bands = decompose(img)
    pixels = img.reshape(-1, 3)
    Y_blocks = {}
    for l in bands:
        Y_blocks[l] = to_blocks(bands[l])

    imgs = [img]
    imgs.append(synthese(bands, pixels, img.shape, n_iter, n_proj, rng, couleurs=True))
    imgs.append(synthese(bands, pixels, img.shape, n_iter, n_proj, rng, couleurs=False))
    imgs.append(synthese(bands, pixels, img.shape, n_iter, n_proj, rng, Y_blocks=Y_blocks, couleurs=True))
    imgs.append(synthese(bands, pixels, img.shape, n_iter, n_proj, rng, Y_blocks=Y_blocks, couleurs=False))

    if debug:
        print(name)
    for col in range(5):
        # est ce que les couleurs sont les bonnes ?
        Et = E_sliced(imgs[col].reshape(-1, 3), [pixels], [1])
        if debug:
            print("  ", titles[col], " Et couleurs :", Et)

        axes[row, col].imshow(imgs[col].clip(0, 1))
        axes[row, col].set_title(titles[col] + "\n" + r"$\tilde{W}^2$" + f" = {Et:.2f}")  # avec J = 1, Et c'est juste Wt² (eq 6)
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig("figures/exp_projection_couleurs.png", dpi=150)
