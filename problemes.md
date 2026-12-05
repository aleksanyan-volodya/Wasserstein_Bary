Problèmes rencontrés

# P1 : SGD bloque avec |omega_k| = 2 ou 3 directions random, en d = 2
setup: d = 2, N = 200, J = 1, eta = 1, Y1 = gaussienne+2, X0 = uniforme [0,1]², 1000 it, seeds 0 1 2
Et final / Et initial:
    |omega_k| = 1, 5, 10, 50, base ortho -> ~1e-32
    |omega_k| = 2 -> ~1e-3
    |omega_k| = 3 -> ~5e-4
avec |omega_k| = 2: Et pas monotone
eta = 1/k^alpha (p.6), |omega_k| = 2, Et/Et0 à 5000 it:
    alpha = 0 (eta = 1) -> ~1e-3, sauf seed 1 -> 4e-32
    alpha = 0.6 -> ~2e-4, alpha = 0.8 -> ~4e-4, alpha = 1 -> ~9e-4
    baisse régulière mais lente
pas de contradiction avec le papier pcq on ne connait pas leur |omega_k| :(
    Ca correspond aussi un peu à ce qu'ils ont dit comme quoi bcp de choses depénd de l'init

- [] tracer Et à chaque it: stagne ou oscille ?
- [] mesurer à chaque pas angle entre directions, cond(H), variation de Et
- [] partir de X = Y permuté + petit bruit
- [] d = 3, 5 avec |omega_k| = 1 ... 2d
- [] influence de N
# P2 : J = 2, eta = 1, base ortho: Et ne se stabilise pas complètement
setup: d = 2, N = 200, Y1 = gaussienne+2, Y2 = uniforme [0,3]², rho = 0.5, init Y1, seeds 0 1 2
Et it 100 / 300 / 1000 vs Et du vrai barycentre (assignment exact):
    seed 0: 13.99 14.04 14.06  vs 14.01
    seed 1: 9.25 9.28 9.27     vs 9.27
    seed 2: 14.02 14.02 14.01  vs 14.02
bouge de ~0.5% autour du niveau du vrai barycentre

- [] tracer Et à chaque it
- [] comparer avec eta décroissant

# P3 : eq 11, typo X au lieu de Y
Proj_[Y](X) = argmin_{Z dans [Y]} sum ||X_i - Z_i||², Z = Y_tau -> min_tau sum ||X_i - Y_tau(i)||² = eq 2 -> tau = sigma*
donc Proj_[Y](X)_i = Y_sigma*(i). X_sigma*(i) est dans [X], pas dans [Y]
ex 1D: X = {0, 10}, Y = {1, 11}, sigma* = id -> X_sigma* = {0, 10} pas dans [Y]
leur fig 3 montre un canard (= points de Y) donc ils ont bien calculé Y_sigma*(i). C'est ujste une typo d'écriture donc trkl

# P4 : color transfer drapeau -> drapeau
Algérie (46.8% blanc, 44.5% vert, 7.2% rouge) -> Arménie (3 x 33.3%)
pixels de même couleur = même projection pour tout theta -> l'ordre du tri choisit lesquels changent
    pixels dans l'ordre -> bandes horizontales. pixels mélangés -> bruit
dans color_transfer.py (autre état du rng) le vert devient rouge+orange au lieu de bleu+rouge: encore un autre résultat
- [] pourquoi certains runs tombent sur l'optimum et d'autres non ?
- [] est-ce que ça arrive aussi avec des vraies photos (beaucoup de couleurs différentes) ?
Note perosnel: c'est trop stylé de mélanger les couleurs d'une image et demander de transferer :P
