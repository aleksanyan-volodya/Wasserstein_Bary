import numpy as np
from pyramid import decompose, reconstruct

rng = np.random.default_rng(0)
img = rng.uniform(size=(128, 128, 3))  # la reconstruction n'est parfaire si j'ia pas un multiple de 16...

bands = decompose(img)
assert len(bands) == 18  # 4 x 4 + passe-haut + passe-bas (p.8)
assert all(b.shape[-1] == 3 for b in bands.values())  # chaque coef est dans R³ (p.9)

# décomposer puis reconstruire redonne l'image (eq 14)
err = np.abs(reconstruct(bands, img.shape) - img).max()
assert err < 1e-4
print("pyramide ok, erreur max =", err)
