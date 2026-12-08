"""
les auteurs prennent des blocs de 4x4 pour la 4.3 snans raison apparante
dcp on essaie 2x2, 4x4 et 8x8 (points dans R^12, R^48, R^192) et on compare avec le sans blocs
on fait juste la synthèse d'une texture, donc pas de mélange, en 128x128 pour que ca aille un peu plus vite
J'ai peur que avec de gros block ca soit juste recopiage...
"""
import numpy as np
import matplotlib.pyplot as plt
import textures
from utils import SEED, load_image
from pyramid import decompose
from textures import synthese, to_blocks


rng = np.random.default_rng(SEED)

# tjs pas donné dans le papier :(
n_iter = 5 # tours de synthèse
n_proj = 10 # itérations de sgd pour chaque projection

debug = True
tailles = [2, 4, 8]

names = ["10_bricks", "12a_fabric_red"]


plt.rcParams["font.size"] = 14  # les figures vont dans le rapport, faut que ce soit lisible
fig, axes = plt.subplots(len(names), 2+len(tailles), figsize=(12, 5.5))

for row, name in enumerate(names):
    # le milieu de l'image en 128x128 pour aller plus vite
    img = load_image("textures/" + name)[64:192, 64:192]
    bands = decompose(img)
    pixels = img.reshape(-1, 3)

    imgs = [img]
    titles = ["original"]

    # sans blocs
    imgs.append(synthese(bands, pixels, img.shape, n_iter, n_proj, rng))
    titles.append("no blocks")

    for b in tailles:
        # on change la taille des blocs dans textures.py
        textures.B = b # en vrai ca se fait normalement vu ue variable global mais au point où j'en suis :P
        Y_blocks = {}
        for l in bands:
            Y_blocks[l] = to_blocks(bands[l])

        imgs.append(synthese(bands, pixels, img.shape, n_iter, n_proj, rng, Y_blocks=Y_blocks))
        titles.append(f"{b}x{b} blocks")
        if debug:
            print(name, "blocs", b, "ok")

    for col in range(len(imgs)):
        axes[row, col].imshow(imgs[col].clip(0, 1))
        axes[row, col].set_title(titles[col])
        axes[row, col].axis("off")

textures.B = 4  # on remet comme avant (c'est pour que j'aime pas modifier ce genre de choses...)
plt.tight_layout()
plt.savefig("figures/exp_taille_blocs.png", dpi=150)
