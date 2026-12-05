"""
Pyramide steerable (Section 4.1 du papier, réf [33]).

Je sais pas exactement comment implémenter la pyramide moi-même, donc
j'utilise la référence de base : "pyrtools", licence MIT.
    code : https://github.com/LabForComputationalVision/pyrtools
    [33] Simoncelli, Freeman, Adelson, Heeger. Shiftable multiscale transforms.
         IEEE Trans. Info. Theory 38 (1992) 587-607
"""
import numpy as np
import pyrtools as pt

HEIGHT, ORDER = 4, 3

def decompose(img):
    """
    image couleur (h, w, 3) -> dict {bande: coefs (h_l, w_l, 3)}
    |L| = 4x4 + passe-haut + passe-bas = 18 bandes
    """
    pyrs = []
    for c in range(3):
        pyrs.append(pt.pyramids.SteerablePyramidFreq(img[:, :, c], height=HEIGHT, order=ORDER))

    bands = {}
    for band in pyrs[0].pyr_coeffs:
        bands[band] = np.stack([p.pyr_coeffs[band] for p in pyrs], axis=-1)
    return bands

def reconstruct(bands, shape):
    """
    equation 14
    """
    py = pt.pyramids.SteerablePyramidFreq(np.zeros(shape[:2]), height=HEIGHT, order=ORDER)
    
    channels = []
    for c in range(3):
        for band in bands:
            py.pyr_coeffs[band] = bands[band][:, :, c]
        channels.append(py.recon_pyr())
        
    return np.stack(channels, axis=-1)
