import numpy as np
from wasserstein import W2, W2_1d, SW2, bary_1d, stokastik_step, sliced_bary, proj_exact, proj_sliced

rng = np.random.default_rng(0)
N = 200

# j'utilise np.isclose directement  pour les tests

# W(X, X permuté) = 0
X = rng.normal(size=(N, 2))
w, _ = W2(X, X[rng.permutation(N)])
assert np.isclose(w, 0)



# 1D : trier = calcul exact
x = rng.normal(size=N)
y = rng.uniform(size=N)

w_sort, s_sort = W2_1d(x, y)
w_lp, s_lp = W2(x[:, None], y[:, None])
assert np.isclose(w_sort, w_lp)
assert (s_sort == s_lp).all()
print("ok", w_sort, w_lp)




# eq 6 : Wt(X, X permuté) = 0
assert np.isclose(SW2(X, X[rng.permutation(N)], 50, rng), 0)
# eq 6 en 1D : theta = +-1
assert np.isclose(SW2(x[:, None], y[:, None], 10, rng), w_sort)


# convergence de l'estimation
Y = rng.normal(size=(N, 2)) + 1
for n_dirs in [10, 100, 1000, 10000]:
    print("n_dirs =", n_dirs, " Wt² =", SW2(X, Y, n_dirs, rng))



# le barycentre est sur la "ligne droite" entre Y1 et Y2
# W(bary, Y1)² = (1 - rho)² W(Y1, Y2)²
rho = 0.3
bary = bary_1d([x, y], [rho, 1 - rho])
assert np.isclose(W2_1d(bary, x)[0], (1 - rho) ** 2 * w_sort)



# eq 7 : barycentre minimise E(X) = sum_j rho_j W(X, Y^j)²
E = lambda X: rho * W2_1d(X, x)[0] + (1 - rho) * W2_1d(X, y)[0]

for i in range(100):
    assert E(bary) <= E(bary + 0.01 * rng.normal(size=N))
print("bary_1d ok, E(bary) =", E(bary))



# un pas du SGD, J = 1, en 1D (theta = 1) : X devient un réarrangement de Y
X1 = stokastik_step(x[:, None], [y[:, None]], [1], np.array([[1.0]]))
assert np.allclose(np.sort(X1[:, 0]), np.sort(y))
assert np.isclose(W2_1d(X1[:, 0], y)[0], 0)
print("stokastik_step ok")



# SGD avec J = 1 : projection de X sur Y (§3.3), Et doit aller vers 0
Y1 = rng.normal(size=(N, 2)) + 2
X0 = rng.uniform(size=(N, 2))
Xp, Ep = sliced_bary([Y1], [1], X0, n_iter=300, rng=rng)
print("J=1  Et :", Ep[0], "->", Ep[-1])
assert Ep[-1] < 1e-10 * Ep[0]

# SGD avec J = 2, rho = 0.5, init = Y1 (p.5) : Et doit baisser
Y2 = rng.uniform(size=(N, 2)) * 3
Xb, Eb = sliced_bary([Y1, Y2], [0.5, 0.5], Y1, n_iter=300, rng=rng)
print("J=2  Et :", Eb[0], "->", Eb[-1])
for k in [0, 1, 2, 5, 10, 50, 100, 299]:
    print("   it", k, " Et =", Eb[k])



# eq 11
P = proj_exact(X, X[rng.permutation(N)])
assert np.allclose(P, X)

# eq 11 vs eq 12 : la projection sliced doit être dans [Y] (W² = 0)
Ps, Es = proj_sliced(X0, Y1, 1000, rng)
Pe = proj_exact(X0, Y1)
assert np.isclose(W2(Ps, Y1)[0], 0)
print("proj : moyenne ||sliced - exact|| =", np.linalg.norm(Ps - Pe, axis=1).mean(),
      " moyenne ||X0 - exact|| =", np.linalg.norm(X0 - Pe, axis=1).mean())
