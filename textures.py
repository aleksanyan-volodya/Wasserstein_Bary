import numpy as np
from pyramid import decompose, reconstruct
from wasserstein import proj_sliced, sliced_bary

B = 4  # taille des blocs, 4x4 dans le papier (4.3)


def to_blocks(c):
    """
    section 4.3
    on coupe une bande (h, w, 3) en blocs de 4x4
    chaque bloc devient un point de R^48 (4*4*3)
    """
    h, w, d = c.shape
    blocks = []
    for i in range(0, h, B):
        for j in range(0, w, B):
            blocks.append(c[i:i+B, j:j+B].reshape(-1))
    
    return np.array(blocks)


def from_blocks(blocks, shape):
    """
    l'inverse de to_blocks: 
    on remet chaque bloc à sa place"""
    h, w, d = shape
    c = np.zeros(shape)
    k = 0
    
    for i in range(0, h, B):
        for j in range(0, w, B):
            c[i:i+B, j:j+B] = blocks[k].reshape(B, B, 3)
            k += 1
    return c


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

    

def modele_blocks(imgs, rhos, n_iter, rng):
    """
    4.3 : le barycentre des blocs 4x4
    pareil que le modele_mix mais dans R^48
    """
    j0 = np.argmax(rhos)
    all_band = [decompose(img) for img in imgs]

    Y_blocks = {}
    for l in all_band[0]:
        Ys = [to_blocks(b[l]) for b in all_band]
        Y_blocks[l], _ = sliced_bary(Ys, rhos, Ys[j0], n_iter, rng, track=False)

    return Y_blocks


def synthese(Y_bands, Y_pixels, shape, n_iter, n_proj, rng, Y_blocks=None, couleurs=True):
    """
    Y_blocks : dict {bande: blocs (n_blocs, 48)}, si on le donne on fait aussi la 4.3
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

            # pour 4.3 : 
            # ... ensuite on projette les blocs 4 x 4 de la bande
            if Y_blocks is not None:
                blocks = to_blocks(bands[l])
                blocks, _ = proj_sliced(blocks, Y_blocks[l], n_proj, rng, track=False)
                bands[l] = from_blocks(blocks, bands[l].shape)

        f = reconstruct(bands, shape)

        # c'est la projection des couleurs, on peut ptt enlever pour voir si elle sert (avec couleurs=False)
        if couleurs:
            pixels, _ = proj_sliced(f.reshape(-1, 3), Y_pixels, n_proj, rng, track=False)
            f = pixels.reshape(shape)

    return f
