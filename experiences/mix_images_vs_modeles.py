"""
le but est de voir si le bary de was est vraiment bien?
On compare à t=1/2 des facons plus simple de le faire :
    1. juste avez une moyenne des images par pixel
    2. synthèse de la moyenne càd on prend (A+B)/2 comme une texture et on fait la 4.2 dessus
    3. on fait un melange random où pour chaque bande, la moitié des coefs vient de A, l'autre de B
       (donc sans passer par le transport juste un mélange des distributions)
    4. notre bary du 4.2
"""
import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, load_image
from pyramid import decompose
from textures import modele_mix, synthese

rng = np.random.default_rng(SEED)

# tjs pas donné dans le papier :(
n_bary = 20 # itérations de sgd pour les barycentres
n_iter = 5 # tours de synthèse
n_proj = 10 # itérations de sgd pour chaque projection

debug = True

pairs = [("03_grass", "04a_dead_leaves"), ("12a_fabric_red", "12b_fabric_blue")]
titles = ["A", "B", "pixel\naverage", "synthesis of\nthe average", "random\nmixture", "barycenter"]


plt.rcParams["font.size"] = 14  # les figures vont dans le rapport, faut que ce soit lisible
fig, axes = plt.subplots(len(pairs), 6, figsize=(12, 5))

for row, mix in enumerate(pairs):
    A = load_image("textures/" + mix[0])
    B = load_image("textures/" + mix[1])

    # 1. la moyenne des images
    moyenne = (A+B)/2

    # 2. la synthèse de la moyenne, comme si c'était une texture
    Y_bands, Y_pixels = modele_mix([moyenne], [1], n_bary, rng)
    synth_moyenne = synthese(Y_bands, Y_pixels, A.shape, n_iter, n_proj, rng)


    # 3. melange au hasard
    bandsA = decompose(A)
    bandsB = decompose(B)

    Y_bands = {}
    for l in bandsA:
        if debug:
            print("l", l, "bandsA[l].shape", bandsA[l].shape, "bandsB[l].shape", bandsB[l].shape)
        moitie = rng.uniform(size=bandsA[l].shape[:2]) < 1/2

        Y_bands[l] = np.where(moitie[:, :, None], bandsA[l], bandsB[l])
        if debug:
            print("l", l, "Y_bands[l].shape", Y_bands[l].shape)


    moitie = rng.uniform(size=A.shape[:2]) < 1/2
    Y_pixels = np.where(moitie[:, :, None], A, B).reshape(-1, 3)

    melange = synthese(Y_bands, Y_pixels, A.shape, n_iter, n_proj, rng)

    # 4. le barycentre (4.2)
    Y_bands, Y_pixels = modele_mix([A, B], [0.5, 0.5], n_bary, rng)
    bary = synthese(Y_bands, Y_pixels, A.shape, n_iter, n_proj, rng)

    if debug:
        print(mix[0], mix[1], "ok")

    imgs = [A, B, moyenne, synth_moyenne, melange, bary]
    for col in range(6):
        axes[row, col].imshow(imgs[col].clip(0, 1))
        axes[row, col].axis("off")
        axes[0, col].set_title(titles[col])


plt.tight_layout()
plt.savefig("figures/exp_mix_images_vs_modeles.png", dpi=150)
