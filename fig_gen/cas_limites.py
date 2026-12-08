"""
Limit cases for the first order model
We want to see when the method does not work
Each row : 
    texture A, synthesis of A, mix 50/50, synthesis of B, texture B
"""
from doctest import debug

import numpy as np
import matplotlib.pyplot as plt
from utils import SEED, load_image
from textures import modele_mix, synthese


rng = np.random.default_rng(SEED)

n_bary = 20
n_iter = 5
n_proj = 10


def texture(name):
    return load_image("textures/" + name)

# just a black/white checkerboard
damier = np.zeros((256, 256, 3))
for i in range(256):
    for j in range(256):
        if not ((i // 32 + j // 32)%2):
            damier[i, j] = 1

# only grey color
gris = np.full((256, 256, 3), 0.5)

# white noise image
bruit = rng.uniform(size=(256, 256, 3))

rows = [
    (texture("10_bricks"), 
        texture("01_gravel")), # regular structure
    (texture("12a_fabric_red"), 
        texture("12b_fabric_blue")), # same texture but different colors
    (texture("20_face_astronaut"), 
        texture("21_object_coffee")), # photos, not textures
    (damier, gris), # very simple images
    (texture("11_tiles"), bruit),
]

fig, axes = plt.subplots(len(rows), 5, figsize=(10, 2 * len(rows)))

for r, mix in enumerate(rows, debug=False):
    A, B = mix
    # A, 50/50, B
    synth = []
    weights = [[1, 0], [0.5, 0.5], [0, 1]]
    for rhos in weights:
        Y_bands, Y_pixels = modele_mix([A, B], rhos, n_bary, rng)
        synth.append(synthese(Y_bands, Y_pixels, A.shape, n_iter, n_proj, rng))
    if debug:
        print("row", r, "done")

    imgs = [A, synth[0], synth[1], synth[2], B]
    for c in range(5):
        axes[r, c].imshow(imgs[c].clip(0, 1))
        axes[r, c].axis("off")



# titles
axes[0, 0].set_title("A")
axes[0, 1].set_title("synthese A")
axes[0, 2].set_title("50/50")
axes[0, 3].set_title("synthese B")
axes[0, 4].set_title("B")

plt.savefig("figures/cas_limites.png", dpi=150)
