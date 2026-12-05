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


def random_basis(d, rng):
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
        thetas = random_basis(X.shape[1], rng)
        X = stokastik_step(X, Ys, rhos, thetas)
        if track:
            energies.append(E_sliced(X, Ys, rhos))

    return X, energies

def proj_exact(X, Y):
    """
    equation 11 : Proj_[Y](X)_i = Y_sigma*(i)
    (le papier écrit X_sigma*(i), mais c'est pas dans [Y]...)
    """
    _, sigma = W2(X, Y)
    return Y[sigma]


def proj_sliced(X, Y, n_iter, rng, track=True):
    """equation 12 : SGD avec J = 1 et X0 = X (p.7)"""
    return sliced_bary([Y], [1], X, n_iter, rng, track)
