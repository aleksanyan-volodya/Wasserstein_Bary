import numpy as np
from pyramid import decompose, reconstruct
from wasserstein import proj_sliced, sliced_bary


def modele_mix(imgs, rhos, n_iter, rng):
    """
    début de 4.2
    """
    j0 = np.argmax(rhos)
    all_band = [decompose(img) for img in imgs]

    Y_bands = {}
    for l in all_band[0]:
        Ys = [b[l].reshape(-1, 3) for b in all_band]
        X, _ = sliced_bary(Ys, rhos, Ys[j0], n_iter, rng, track=False)
        Y_bands[l] = X.reshape(all_band[0][l].shape)


    Ys = [img.reshape(-1, 3) for img in imgs]
    Y_pixels, _ = sliced_bary(Ys, rhos, Ys[j0], n_iter, rng, track=False)

    return Y_bands, Y_pixels

    

def synthese(Y_bands, Y_pixels, shape, n_iter, n_proj, rng):
    """
    Y_bands : dict {bande: coefs (h_l, w_l, 3)}, comme decompose()
    Y_pixels : (P, 3)
    n_proj : nombre d'itérs de sgd pour 
    chaque projection (pas d'infor dans le papier)
    """
    f = rng.uniform(size=shape)  # le bruit blanc

    for k in range(n_iter):
        bands = decompose(f)
        
        for l in bands:
            c = bands[l].reshape(-1, 3)
            Y = Y_bands[l].reshape(-1, 3)
            
            c, _ = proj_sliced(c, Y, n_proj, rng, track=False)
            bands[l] = c.reshape(bands[l].shape)

        f = reconstruct(bands, shape)

        pixels, _ = proj_sliced(f.reshape(-1, 3), Y_pixels, n_proj, rng, track=False)
        f = pixels.reshape(shape)

    return f
