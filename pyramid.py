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
            # It's like a cnn layer, but with fixed precomputed filters [33]
        # Height corresponds to the scale of the filter, scale0 = 1*1 pixel to scale4 = (2^s * n) * (2^s * n), 
        # Order+1 correponds to number of the orientations of the filter
        
        # Here we iterate for each color channel of the image and store it's pyramid separatly
        py = pt.pyramids.SteerablePyramidFreq(img[:, :, c], height=HEIGHT, order=ORDER)
        pyrs.append(py)

    bands = {}
    # pyr_coeffs is the dictionnary where the features computed by the filters are stored
    # for each scale and orientation is a key in the discitonnary, in addition to high pass and low pass filters
    # Keys are (level, band) tuples and values are 1d or 2d numpy arrays
    # (same number of dimensions as the input image), running from fine to coarse
    keys = pyrs[0].pyr_coeffs.keys()
    for band in keys:
        # This stacks the RGB channels together gain ...
        # the last dimension forms a list of the three color channel values
        bands[band] = np.stack([p.pyr_coeffs[band] for p in pyrs], axis=-1)
    return bands

def reconstruct(bands, shape):
    """
    Equation 14 of the paper
    """

    # Instead of rebuilding everything from scratch we use the predefined function 
    # `pt.pyramids.SteerablePyramidFreq.recon_pyr` in our advantage, 
    # We create first an empty object of Steerable Pyramids
    py = pt.pyramids.SteerablePyramidFreq(np.zeros(shape[:2]), height=HEIGHT, order=ORDER)

    # We build the color channels one by one
    channels = []
    for c in range(3):
        # For each color channel we fill the py.pyr_coeffs dictionnary so that we use the 
        # reconstruction function py.recon_pyr.
        for band in bands:
            py.pyr_coeffs[band] = bands[band][:, :, c]
        
        f_tilda  = py.recon_pyr()
        channels.append(f_tilda)
        
    return np.stack(channels, axis=-1)
