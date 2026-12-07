"""
This file serves to implmenet all the mathematical functions that we will need to implement  
4.1, 4.2 and 4.3 from the paper.
The catalogue of the functions is: 
    def W2(X, Y)
        Equations 2 and 3 of the paper
        Wasserstein distance for any input dimension, n! complexity!
    def W2_1d(x, y)
        Equations 4 and 5 of the paper
        Sliced version of Wasserstein distance
    
    def bary_1d(Ys, rhos)
        The barycenter when the distirbutions live in 1D, the prior has a closed form
        For the proof and further details check the report

    def random_direction(d, rng)
        Equation 6 of the paper
        Generate a vectore theta of dimension d from the unit sphere uniformly

    def SW2(X, Y, n_dirs, rng)
            Samples theta vectors and computes the 1D Wassertein distances and sums them for
            the batch gradient descent step.

    def stokastik_step(X, Ys, rhos, thetas, eta=1)
    def E_sliced(X, Ys, rhos, n_dirs=100)
        Compute the energy between the texture X and th eprovided textures Ys' using the 
        sliced optimal transport

    def random_orthonormal_base(d, rng)
    def sliced_bary(Ys, rhos, X0, n_iter, rng, track=True)
        Section 3.2
        minimize the quantity E_sliced using SGD

    def proj(X, Y)
        Equation 11 of the paper (Proj_[Y](X)_i = Y_sigma*(i))
        Orthogonal projector of a distibution X to the set of distributions [Y]
        
    def proj_sliced(X, Y, n_iter, rng, track=True)
        Equation 12 of the paper 
        SGD with J = 1 et X0 = X (p.7)
        The projector is not orthogonal as we use sliced OT, what makes the objective non convexe
"""


import numpy as np
from scipy.optimize import linear_sum_assignment


def W2(X, Y):
    """
    equations 2-3 
    X, Y : (N, d)
    Return W(X,Y)² et sigma* (X_i -> Y_sigma(i))
    """
    # TODO verifier les tailles ??
    assert len(X) == len(Y)
    N = len(X)
    C = np.zeros((N, N))

    # pas opti mais j'essaie de coder sans IA :P
    # TODO: optimiser la boucle
    for i in range(N):
        C[i] = ((X[i] - Y) ** 2).sum(axis=1)

    # sigma* qui minimise sum_i C[i, sigma(i)]
    gbg, sigma = linear_sum_assignment(C)
    return ((X - Y[sigma]) ** 2).sum(), sigma


def W2_1d(x, y):
    """
    equations 4-5
    x, y : (N)
    sigma* = sigma_Y o sigma_X^-1
    """
    assert len(x) == len(y)

    sx, sy = np.argsort(x), np.argsort(y)

    sigma = np.empty_like(sx)
    sigma[sx] = sy
    return ((x - y[sigma]) ** 2).sum(), sigma
##########

def bary_1d(Ys, rhos):
    """
    le cas 1D : 
        Bar_i = sum_j rho_j Y^j_{sigma_Yj(i)}
    Ys : liste de J tableaux (N)
    rhos : J poids >= 0, tq somme = 1
    """
    bary = np.zeros(len(Ys[0]))

    for Y, rho in zip(Ys, rhos):
        bary += rho *np.sort(Y)
    return bary

############

def random_direction(d, rng):
    """theta uniforme sur la sphère unité Omega (eq 6)"""
    theta = rng.normal(size=d)
    theta /= np.linalg.norm(theta)

    return theta

def SW2(X, Y, n_dirs, rng):
    """
    Calcul de directions par Monte carlo.
    """
    total = 0
    for i in range(n_dirs):
        theta = random_direction(X.shape[1], rng)
        w, _ = W2_1d(X @ theta, Y @ theta)
        total += w

    # Observation: in the paper they don't devide by n_dirs, but for 
    # computational stability reasons we devide by this quantity to not get overfloats 
    return total/n_dirs



################
def stokastik_step(X, Ys, rhos, thetas, eta=1):
    """
    un pas du SGD (p.5-6)
    thetas : (|Omega_k|, d), une direction par ligne
    grad_i = H X_i - sum_theta t_theta,i theta
    t_theta,i = sum_j rho_j <Y^j_sigma(i), theta> 
        = barycentre 1D au rang de <X_i, theta>
    """
    H = thetas.T @ thetas
    grad = X @ H

    for theta in thetas:
        x = X @ theta
        t = np.empty(len(X))
        t[np.argsort(x)] = bary_1d([Y @ theta for Y in Ys], rhos)
        grad -= np.outer(t, theta)  # ligne i = t_i theta

    return X - eta*grad @ np.linalg.pinv(H)


#########
def E_sliced(X, Ys, rhos, n_dirs=100):
    """
    equation 8
    Et(X) = sum_j rho_j Wt(X, Y^j)²
    """
    rng = np.random.default_rng(0)
    Et = sum(rho * SW2(X, Y, n_dirs, rng) for Y, rho in zip(Ys, rhos))
    
    return Et


def random_orthonormal_base(d, rng):
    """base orthonormale random de R^d, une direction par ligne"""
    
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return Q.T


def sliced_bary(Ys, rhos, X0, n_iter, rng, track=True):
    """
    equation 8 par SGD (p.5)
    on part de X0, à chaque itération on tire
        Omega_k = base orthonormale random
        et on fait un pas

    return X et Et(X) à chaque itération (liste vide si track=False, c'est long à calculer)
    """
    
    X = X0.copy()
    energies = []

    for k in range(n_iter):
        thetas = random_orthonormal_base(X.shape[1], rng)
        X = stokastik_step(X, Ys, rhos, thetas)
        if track:
            energies.append(E_sliced(X, Ys, rhos))

    return X, energies

def proj(X, Y):
    """
    equation 11 : Proj_[Y](X)_i = Y_sigma*(i)
    (le papier écrit X_sigma*(i), mais c'est pas dans [Y]...)
    """
    _, sigma = W2(X, Y)
    return Y[sigma]


def proj_sliced(X, Y, n_iter, rng, track=True):
    """equation 12 : SGD avec J = 1 et X0 = X (p.7)"""
    return sliced_bary([Y], [1], X, n_iter, rng, track)
