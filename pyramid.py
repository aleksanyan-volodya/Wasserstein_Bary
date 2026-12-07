"""
the authos use somehting called pyramide steerable filters (Section 4.1 of the paper) which were
referenced to a separate research work.For these filters we didn't reimplement them we used the code 
provided in:
"pyrtools", licence MIT.
    code : https://github.com/LabForComputationalVision/pyrtools
    [33] Simoncelli, Freeman, Adelson, Heeger. Shiftable multiscale transforms.
         IEEE Trans. Info. Theory 38 (1992) 587-607
"""
import numpy as np
import pyrtools as pt

HEIGHT, ORDER = 4, 3

def decompose(img):
    """
    color image (h, w, 3) -> dict {bande: coefs (h_l, w_l, 3)}
    |L| = 4x4 + passe-haut + passe-bas = 18 bandes
    """
    pyrs = []
    for c in range(3):
        # `pt.pyramids.SteerablePyramidFreq` is a class that applies the famous filters to the image 
            # and store the result in the returned objects by the constructor
        # Height corresponds to the scale of the filter, 
        # Order+1 correponds to number of the orientations of the filter
        # Here for each color channel of the image we compute the filters and store them as a list of
            # of objects.

        py = pt.pyramids.SteerablePyramidFreq(img[:, :, c], height=HEIGHT, order=ORDER)
        pyrs.append(py)

    bands = {}
    #the attribute pyr_coeffs stores a dictionnary 
    # pyr_coeffs : dict
    # Dictionary containing the coefficients of the pyramid. 
    # Keys are (level, band) tuples and values are 1d or 2d numpy arrays
    # (same number of dimensions as the input image), running from fine to coarse
    keys = pyrs[0].pyr_coeffs.keys()
    for band in keys:
        # This stacks the RGB channels together..
        bands[band] = np.stack([p.pyr_coeffs[band] for p in pyrs], axis=-1)
    return bands

def reconstruct(bands, shape):
    """
    Equation 14 of the paper
    """
    py = pt.pyramids.SteerablePyramidFreq(np.zeros(shape[:2]), height=HEIGHT, order=ORDER)
    
    channels = []
    for c in range(3):
        for band in bands:
            py.pyr_coeffs[band] = bands[band][:, :, c]
        channels.append(py.recon_pyr())
        
    return np.stack(channels, axis=-1)
