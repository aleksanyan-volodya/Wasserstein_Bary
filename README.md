This repository is an implementation of the ideas proposed by "Wasserstein Barycenter and its Application to Texture Mixing" (Rabin, Peyré, Delon, Bernot, SSVM 2011).  
Link to the paper: https://hal.science/hal-00476064  
In this README file we will talk briefly about what their paper is about, for more details checkout the report, this file is more to understand the code's structure and what are we implementing.

## After clonning the repo, this is what you should do:
- inintialise the environement: go to the root then `uv sync; `
- tests : `uv run python -m tests.test_wasserstein` (same for `test_pyramid`, `test_textures`)
- figures : `uv run python -m fig_gen.fig1` (same for `fig2`, `fig3`, `color_transfer`, `fig4`, `fig5`, `cas_limites`, `fig7`), result to be found in `figures/`. The texture ones take some minutes (5 to 10 min)

## Some contexte
The paper we are studying doesn't provide any implementation or direct to ay github repository, in the paper, the discuss about texture synthesis. They first showed the different methods to do the latter, their method enters particularly in the **statistical texture synthesis branch**. 
They present in their paper three usecases of their idea in texture synthesis, and we tried to implement each one of them:
  - Multiscale Oriented Decompositions (ref section 4.1 of the paper)  
  **Remark:**
      For this part, we need to build pyramide steerable filters which were referenced to a previous work `[33] Simoncelli, Freeman, Adelson, Heeger, "Shiftabl multiscale transforms", IEEE Trans. Info. Theory 38 (1992), via le code de leur labo :  pyrtools (https://github.com/LabForComputationalVision/pyrtools), licence MIT`. The code is available to the public for this paper, therefore, we used that directly without having the need to reimplement it.
  - First Order Statistical Mixing (ref section 4.2 of the paper)
  - Higher Order Statistical Mixing (ref section 4.3 of the paper)

# The code structuring
- `wasserstein.py` : the maths of the paper, W2, sliced W2, barycenters with the SGD, projections (sections 2 and 3)
- `pyramid.py` : the steerable pyramid with pyrtools, decompose and reconstruct an image (section 4.1)
- `textures.py` : the texture mixing, first order (4.2) and with the 4x4 blocks (4.3)
- `utils.py` : small things, load an image, image -> points
- `fig_gen/` : one script per figure, they save the result in `figures/`
- `tests/` : simple asserts to check the code does what we think
- `data/` : our images (shapes, photos, flags, textures)

## Crédits

- `data/duck.png` : "Duck vector" par Thekenoshin, 2016, https://commons.wikimedia.org/wiki/File:Duck_vector.png, licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Fichier renommé, pas modifié.
- les autres silouhettes de `data/` (cercle, +, carré, X, Y, Z) : dessinées par nous avec Excalidraw.
- `data/algeria_mountains.png` (Garet el Djenoun, Teffedest, Algeria) : Linus Wolf, CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/), via Wikimedia Commons.
- `data/armenia_forest.png` (Geghard landscape, Armenia) : © Vyacheslav Argenberg, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via Wikimedia Commons.
- `data/flag_algeria.png` : Original: National Liberation Front of Algeria, Vector: SKopp, domaine public, via Wikimedia Commons.
- `data/flag_armenia.png` : Original: Stepan Malkhasyants, Vector: SKopp, domaine public, via Wikimedia Commons.
- ces 4 images : miniatures 330 px de Wikimedia, renommées et recadrées au centre en 330x165.
- `data/textures/` : textures de ambientCG.com (CC0), coupées en 256x256. Le tissu rouge et le bleu c'est le même (Fabric019) qu'on a just recoloré. L'astronaute et la tasse de café viennent de scikit-image (`skimage.data`).