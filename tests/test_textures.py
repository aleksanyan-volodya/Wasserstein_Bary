import numpy as np
from textures import to_blocks, from_blocks, modele_mix, synthese
from pyramid import decompose
from utils import SEED

rng = np.random.default_rng(SEED)
img = rng.uniform(size=(64, 64, 3))


# couper en blocs 4x4 puis recoller doit redonner la même bande
c = rng.normal(size=(16, 32, 3))
blocks = to_blocks(c)
assert blocks.shape == (32, 48)
assert np.array_equal(from_blocks(blocks, c.shape), c)




# avec une seule texture le barycentre c'est la texture elle même
Y_bands, Y_pixels = modele_mix([img], [1], 5, rng)
bands = decompose(img)
for l in bands:
    assert np.allclose(Y_bands[l], bands[l])
assert np.allclose(Y_pixels, img.reshape(-1, 3))






# la synthèse doit tourner et donner une image de la même taille
f = synthese(Y_bands, Y_pixels, img.shape, 1, 5, rng)
assert f.shape == img.shape
print("textures ok")
