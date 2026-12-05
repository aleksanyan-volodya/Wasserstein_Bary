(24/11/2026) j'ia finis de lire le papier, écris de notes, regardé les artiles simmilaires, essayé d'avoir un regard critique (je pense que quand je vais commecencer à implementer le papier je peux voir pour le coup si c'est bien ce que pense ou pas).
Le but de ce fichier est d'une part une todo list de choses à faire pour implementer le papier tel quel, pour voir les résultats, si tout est bon, etc. D'autre part, c'est une sorte résumé du papier et de ce que j'ai compris de ce dernier. DE cet manière je peux "réviser" me connaissances et voir si j'ai vraiment tout compris et si j'ai pas oublié des points importants.
je vais essayer de ne pas regarder d'autres implementations pour l'instant. 

# 0 le set up (etap 0):
- [] Add libraries: I'm think of numpy, scipy, matplotlib, scikit image (for the moment)
    - pour l'instant juste numpy et scipy (uv add), le reste quand j'en aurai besoin
- [] Data... no evident texture data in the paper, so I'll just dowload myself
    - fig1: duck 
    - fig2: +, square, cirlce, Z, Y, X
    - fig4: gravel/moisty stone, cell-like green-yellow blobs, soil
    - fig5: 3 different textures
    - fig6: brick wall
    - fig 7: chessboard, written text, yellow/green blobs, cracker (biscuit), yellow stripes, brown zizgy bloby strips (mdr)
    Same size !

# 1 Distance de Wasserstein
- [x] eq 2 et 3, W² exact entre deux nuage de points de meme taille N. CALCUL EXACT
    - W2 dans wasserstein.py. la matrice C avec une boucle, et linear_sum_assignment de scipy pour l'eq 3
    - le papier dit juste "linear programming" sans dire comment, donc je garde scipy pour ça
- [x] eq 4 et 5, Faire le cas sur 1D avec sigma* = sigma_Y • sigma_X^(-1)
    - W2_1d, juste des argsort
- [x] tester que sur 1D trier = calcul exact
    - ok, même W² et même sigma. et W(X, X permuté) = 0 aussi
    - tests dans tests/test_wasserstein.py, on lance avec uv run python -m tests.test_wasserstein

# 2 Sliced W. 
- [x] eq 6, integral sur theta sur la spere unité de W(x_theta, y_theta)² estimé par les directions random (=W tilde au carré que j'appelle Wt²)
    - SW2 + random_direction (gaussienne normalisée -> uniforme sur la sphère)
    - le papier dit pas si dtheta est normalisé... j'ai pris la moyenne
    - en 1D Wt² = W² (normal, theta = +-1). en 2D il faut ~1000 directions pour avoir 2 chiffres stables
- [x]eq 8 et 9, update rule avec le pseudo inverse etc)
    - stokastik_step = un seul pas, on lui donne les directions
    - en 1D avec J = 1 un seul pas suffit, X devient exactement Y réarrangé
- [x] Deriver le gradient et comparer avec celui de papier
    - Et_theta(X) = sum_j rho_j sum_i (<X_i,theta> - <Y^j_sigma(i),theta>)²
    - dérivée en X_i : 2 [ theta theta^T X_i - sum_j rho_j <Y^j_sigma(i),theta> theta ]  (avec sum rho_j = 1)
    - somme sur Omega_k : 2 [ H X_i - sum_theta t_theta,i theta ], où t_theta,i = barycentre 1D au rang de <X_i,theta>
    - pareil que le papier à un facteur 2 près. le 2 c'est normal: la hessienne c'est 2H, donc eta = 1 = pas de Newton
    - vérifié avec des différences finies, ça colle
    - avec une base ortho H = I, donc on remplace juste chaque coordonnée par sa cible 1D. c'est l'algo de Pitié
- [] parameters: eta = 1, init x_0 = l'un des Y_j et |omega_k| sidrections par etape
    - pas de valeur pour |omega_k| donc j'ai choisit la base orthonormale random (random_basis dans sliced_bary)
    - J = 2 en 2D: Et(sliced) ~ Et(vrai barycentre) à +-0.5% dès 100 iter
    - ni the nombre d'iterations ni le stopping rule. Ploter les Et(X) par iteration pour en choisir
- [x] typos vus: eq 9 sans rho_j ni le carré, formule du gradient (p.6) mélange un theta et la somme sur theta, eq 11 X au lieu de Y
- [x] Section 3.1 cas 1D: barycentre = moyenne pondérée des Y_j triés (rang par rang). c'est la brique de base du SGD
    - bary_1d, ça renvoie le barycentre trié
    - testé: le barycentre est bien sur la "ligne droite" entre Y1 et Y2, et c'est bien un min de l'eq 7
- [x] tester |omega_k| = d (base orthonormale random, QR) vs directions random. avec J = 1 + base ortho = algo de Pitié [3] (p.6)
    - 2D, J = 1: avec 1, 5, 10, 50 directions ou la base ortho ça converge (Et ~ 1e-32). avec 2 ou 3 directions random ça bloque vers 1e-3 ??
    - j'ai mis ça dans problemes.md (P1), à creuser plus tard
- [x] vérifier le claim "eta = 1 converge tjs" (p.6)
    - ok, sauf avec 2-3 directions random en 2D (cf P1)
- [] vérifier que le résultat dépend de X_0 (p.6): init = Y_1, Y_2, bruit

## Fig 1
- [x] cercle <-> canard, N = 600 points dans R², 6 valeurs de rho entre 0 et 1
    - canard dans data/duck.png (wikimedia, CC BY-SA 4.0, crédité dans le README). cercle = data/circle.png aussi
    - utils.py: image -> masque -> N points au hasard dans [0,1]²
    - fig_gen/fig1.py -> figures/fig1.png. ressemble bien à leur fig 1 !
- [x] en haut: barycentre sliced Bar_t(rho, Y1, 1-rho, Y2)
    - init = cercle, 300 it (Et ne bouge plus après ~100 it)
- [x] en bas: barycentre exact
    - ils disent pas comment ils le calculent. pour 2 mesures: assignment exact (eq 3) puis rho*Y1 + (1-rho)*Y2_sigma
    - c'est quoi rho = 0, le cercle ou le canard ?? pas clair
- [x] les couleurs = correspondances entre points. pas expliqué, je colorie selon l'angle sur le cercle de départ
    - on retrouve les mêmes couleurs aux mêmes endroits que eux (magenta en haut, rouge à gauche...)

## Fig 2
- [x] 2 triangles: (cercle en haut "+" en bas à gauche, carré en bas à droite) et (Z, Y, X)
- [x] milieux des côtés: poids (1/2,1/2,0), (1/2,0,1/2), (0,1/2,1/2). centre: (1/3,1/3,1/3)
- [x] les lettres: les dessiner et prendre les pixels noirs comme points
    - formes en png dans data/ (image_mask dans utils.py), plus simple pour en rajouter
    - N pas donné, j'ai pris 1000. 200 it

# 3 Projection sur une distribution (Section 3.3)
- [x] eq 11: projection exacte Proj_[Y](X)_i = X_sigma*(i), avec l'assignment exact de la partie 1
    - typo: c'est Y_sigma*(i), X_sigma*(i) n'est pas dans [Y]
- [x] eq 12: projection sliced = algo de la partie 2 avec J = 1 et X_0 = X
- [x] Fig 3: cercle -> canard, 3 images: départ / sliced / exact
- [x] ils disent "très proche de l'exact" (p.8): mettre un chiffre dessus
- [] minima locaux avec Et > 0 "rarely the case" (p.7): compter sur plusieurs runs
    - pour l'instant 0 sur 9 runs (5 gaussiennes + 4 cercle -> canard), mais il faut assez d'it
- [x] petit bonus: color transfer [3], projeter les couleurs d'une image sur celles d'une autre. c'est ce qu'on fera en partie 5 donc bon test
    - fig_gen/color_transfer.py -> figures/color_transfer_paysages.png, _drapeaux.png, _bruit.png et color_transfer.gif. ça marche
    - 100 it: Et/Et0 ~ 5e-5 (paysages), pas encore 0. 5 min, surtout le calcul de Et à chaque it :)

# 4 Pyramide steerable (Section 4.1)
- [x] steerable wavelet tight frame [33]: 4 échelles x 4 orientations + passe-bas + passe-haut = 18 bandes
- [x] lib (pyrtools / plenoptic) ou la coder moi-même (filtres dans Fourier)
    - pyrtools (labo de Simoncelli = [33]), marche avec python 3.13. je sais pas la coder moi-même
- [x] sur chaque canal RGB -> chaque coef est dans R³ -> chaque bande = un nuage de points dans R³ (p.9)
- [x] tester décomposer puis recomposer = image de départ (tight frame)
    - tests/test_pyramid.py: erreur ~7e-6. mais côtés multiples de 16 sinon erreur ~1e-2 -> textures en 128x128 ou 256x256
- [] attention les bandes n'ont pas la même taille donc N change selon la bande (mais pareil entre textures si même taille d'image)

# 5 Mixing ordre 1 (Section 4.2)
- [] modèle: pour chaque bande l et texture j, Y^{l,j} = coefs de la bande (3D). + couleurs des pixels f^j (3D)
- [] avant tout: barycentres Y^l = Bar_t(rho_j, Y^{l,j}) pour chaque bande, + Y = Bar_t(rho_j, f^j) pour les couleurs
- [] boucle de synthèse:
    1. f_0 = bruit blanc couleur
    2. décomposer, pour chaque l projection sliced sur Y^l (eq 13)
    3. reconstruire (eq 14). typo: somme sur l ∈ L, pas k ∈ K
    4. projection sliced des couleurs des pixels sur Y
    5. on recommence à 2
    - pas dit: nb d'itérations (fig 6 dit 100, fig 4-5 rien), nb de pas SGD par projection, quel bruit, quelle init pour les barycentres
- [] d'abord J = 1 (une seule texture): ça doit redonner Heeger-Bergen [18] mais en couleur
- [] Fig 4: 2 textures, 2 exemples, rho = 0.1 ... 1 par pas de 0.1 + originaux aux bouts
- [] Fig 5: 3 textures sur un triangle, 3 chemins avec rho = 0, 0.2, ..., 1
- [] rho = 1 doit ressembler à une synthèse de f², pas à un mélange

# 6 Ordre supérieur (Section 4.3)
- [] en plus de Y^{l,j}: distribution jointe C^{l,j} = voisinages 4x4 de coefs 3D -> points dans R^48 (p.12)
- [] avant tout: barycentres C^l = Bar_t(rho_j, C^{l,j}) dans R^48
- [] boucle: après eq 13, regrouper en blocs 4x4, projection sliced sur C^l, reconstruire (eq 14), puis projection des couleurs
    - le plus gros flou du papier:
    - blocs qui se chevauchent ou pas ?
    - comment on remet les blocs dans l'image ? moyenne ?
    - aussi sur passe-bas / passe-haut ?
    - nb de pas SGD en 48D
- [] Fig 6: mur de briques. (a) original (b) Heeger-Bergen = ma partie 5 avec 100 it (c) Portilla-Simoncelli [20] si j'ai le temps (d) méthode 4x4, 100 it
- [] Fig 7: 3 exemples (damier <-> texte, cellules <-> biscuit, rayures <-> bosses marron), mêmes rho que la figure

# 7 Bilan
- [] mes figures à côté des leurs: proche ou pas ?
- [] tout ce qui manque dans le papier + les typos
- [] quels claims tiennent, lesquels non
- [] quels choix "pas dits" changent le plus les résultats
- [] au final: est-ce qu'on peut refaire le papier juste en le lisant ?

# 8 Aller plus loin (seulement quand on a les mêmes résultats !)
- [] des chiffres au lieu de "ça a l'air bien"
- [] jouer sur les trous du papier (|omega_k|, eta, blocs)
- [] sliced vs vrai barycentre (POT, cas gaussien)
