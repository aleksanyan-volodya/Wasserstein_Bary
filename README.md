This repository is an implementation of the ideas proposed by "Wasserstein Barycenter and its Application to Texture Mixing" (Rabin, Peyré, Delon, Bernot, SSVM 2011).  
Link to the paper: https://hal.science/hal-00476064  
In this README file we will talk briefly about what their paper is about, for more details checkout the report, this file is more to understand the code's structure and what are we implementing.

## How to run it
- install the environment by going to the root of the repo then `uv sync`
- for tests `uv run python -m tests.test_wasserstein` (do the same for `test_pyramid` and `test_textures`)
- to obtain figures `uv run python -m fig_gen.fig1` (idem for `fig2`, `fig3`, `color_transfer`, `fig4`, `fig5`, `cas_limites`, `fig7`)
- for our extra experiments `uv run python -m experiences.n_directions` (idem for `sliced_vs_exact`, `mix_images_vs_modeles`, `taille_blocs`, `projection_couleurs`, `reglages_pyramide`)

The `figures/` folder is empty now, but every script for figures save its image in it. The point clouds ones take a few seconds, the texture ones take a few minutes (fig4, fig5 and fig7 around 5-10min each).

## Some context
The paper doesn't come with any code or github repo, so everything here was written from the paper only and from scratch (except the pyramid, see below).
The paper is about texture synthesis and their method belongs to the **statistical texture synthesis** family. After the maths part (Wasserstein distance, sliced Wasserstein, barycenters with a SGD, projections), they show three uses of it and we tried to implement each one :
  - Multiscale Oriented Decompositions (section 4.1)
    **Remark:** for this part we need the steerable pyramid, which comes from a previous work : Simoncelli, Freeman, Adelson, Heeger, "Shiftable multiscale transforms", IEEE Trans. Info. Theory 38 (1992). Their lab made the code public (pyrtools, https://github.com/LabForComputationalVision/pyrtools, MIT licence), so we used it directly instead of rewriting it.
  - First Order Statistical Mixing (section 4.2)
  - Higher Order Statistical Mixing (section 4.3)

Some parameters are not given in the paper (like number of directions per step, number of iterations, how the 4x4 blocks are cut...). Our choices are written in the comments of the code and discussed in the report.

\section{Our implementation and reproduction}
\label{sec:experiments}
\label{sec:exp-implementation}

The authors did not provide any code, so we implemented the point cloud methods of the paper (Sections~2 and~3 of~\cite{rabin2011wasserstein}) from scratch in Python, and used them to reproduce Figs.~1-3, color transfer and texture mixing (Section~4 of the paper). The code is available at \url{https://github.com/aleksanyan-volodya/Wasserstein_Bary/tree/v2}.
\begin{itemize}
  \item SGD and the projector.
  \item \textbf{Exact references:} the exact distance and projection that use the standard Wasserstein distance are computed with \texttt{linear\_sum\_assignment} of \texttt{scipy} instead of the linear program of the paper.
  \item \textbf{Steerable pyramid:} we used the library \texttt{pyrtools}~\cite{simoncelli2026pyrtools}, which implements the pyramid used by the paper~\cite{simoncelli1992shiftable}.
\end{itemize}

## The code structure
- `wasserstein.py` : the maths of the paper, W2, sliced W2, barycenters with the SGD, projections (sections 2 and 3)
- `pyramid.py` : the steerable pyramid with pyrtools, decompose and reconstruct an image (section 4.1)
- `textures.py` : the texture mixing, first order (4.2) and with the 4x4 blocks (4.3)
- `utils.py` : small things, load an image, image -> points
- `fig_gen/` : one script per figure of the paper (+ the color transfer and the limit cases)
- `experiences/` : things the paper doesn't show, to test its limits (number of directions, sliced vs exact barycenter, block size, ...). The comment at the top of each script says what we test
- `tests/` : simple asserts to check the code does what we think
- `data/` : our images (shapes, photos, flags, textures)
- `figures/` : where the scripts save the results

## Credits
- `data/duck.png` : "Duck vector" by Thekenoshin, 2016, https://commons.wikimedia.org/wiki/File:Duck_vector.png, licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Renamed, not modified.
- the other shapes in `data/` (circle, plus, square, X, Y, Z) : drawn by us with Excalidraw.
- `data/algeria_mountains.png` (Garet el Djenoun, Teffedest, Algeria) : Linus Wolf, CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/), via Wikimedia Commons.
- `data/armenia_forest.png` (Geghard landscape, Armenia) : © Vyacheslav Argenberg, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via Wikimedia Commons.
- `data/flag_algeria.png` : Original: National Liberation Front of Algeria, Vector: SKopp, domaine public, via Wikimedia Commons.
- `data/flag_armenia.png` : Original: Stepan Malkhasyants, Vector: SKopp, domaine public, via Wikimedia Commons.
- ces 4 images : miniatures 330 px de Wikimedia, renommées et recadrées au centre en 330x165.
- `data/textures/` : textures de ambientCG.com (CC0), coupées en 256x256. Le tissu rouge et le bleu c'est le même (Fabric019) qu'on a just recoloré. L'astronaute et la tasse de café viennent de scikit-image (`skimage.data`).