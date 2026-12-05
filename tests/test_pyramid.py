import numpy as np
from pyramid import decompose, reconstruct
from utils import SEED



rng = np.random.default_rng(SEED)
img = rng.uniform(size=(128, 128, 3))  # la reconstruction n'est parfaire si j'ia pas un multiple de 16...


bands = decompose(img)
assert len(bands) == 18  # 4 x 4 + passe-haut + passe-bas = 18
assert all(b.shape[-1]==3 for b in bands.values())  # chaque coef doit etre dans R^3

# décomposer puis reconstruire donne l'image
err = np.abs(reconstruct(bands, img.shape) - img).max()
assert err < 1e-4