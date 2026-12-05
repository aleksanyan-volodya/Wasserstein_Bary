Implémentation de "Wasserstein Barycenter and its Application to Texture Mixing" (Rabin, Peyré, Delon, Bernot, SSVM 2011) : https://hal.science/hal-00476064

- tests : `uv run python -m tests.test_wasserstein` et `uv run python -m tests.test_pyramid`
- figures : `uv run python -m fig_gen.fig1` (pareil pour `fig2`, `fig3`, `color_transfer`), résultats dans `figures/`

## Crédits
- pyramide steerable (Section 4.1 du papier): nous utilisons la référence donnée par le papier, [33] Simoncelli, Freeman, Adelson, Heeger, "Shiftable multiscale transforms", IEEE Trans. Info. Theory 38 (1992), via le code de leur labo : pyrtools (https://github.com/LabForComputationalVision/pyrtools), licence MIT. On l'applique à chaque chanel rgb
- `data/duck.png` : "Duck vector" par Thekenoshin, 2016, https://commons.wikimedia.org/wiki/File:Duck_vector.png, licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Fichier renommé, pas modifié.
- les autres silouhettes de `data/` (cercle, +, carré, X, Y, Z) : dessinées par nous avec Excalidraw.
- `data/algeria_mountains.png` (Garet el Djenoun, Teffedest, Algeria) : Linus Wolf, CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/), via Wikimedia Commons.
- `data/armenia_forest.png` (Geghard landscape, Armenia) : © Vyacheslav Argenberg, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via Wikimedia Commons.
- `data/flag_algeria.png` : Original: National Liberation Front of Algeria, Vector: SKopp, domaine public, via Wikimedia Commons.
- `data/flag_armenia.png` : Original: Stepan Malkhasyants, Vector: SKopp, domaine public, via Wikimedia Commons.
- ces 4 images : miniatures 330 px de Wikimedia, renommées et recadrées au centre en 330x165.
