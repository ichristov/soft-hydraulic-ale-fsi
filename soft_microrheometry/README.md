# Soft microrheometry of shear-thinning fluids

This folder accompanies the manuscript "Toward soft microrheometry of shear-thinning fluids" by I. C. Christov
and S. D. Pande (in preparation); table, figure and equation numbers refer to it.

[`soft_microrheometry.ipynb`](soft_microrheometry.ipynb) [![nbviewer][nbv]](https://nbviewer.org/github/ichristov/soft-hydraulic-ale-fsi/blob/main/soft_microrheometry/soft_microrheometry.ipynb)

The notebook reproduces Figs. 2–6 (written to `figures/`), Tables 1 and 2, and every number the paper quotes; its last appendix lists them with the cell that computes each. Run all cells from a fresh kernel, in the repository's `fenicsx` conda environment or after `pip install -r requirements.txt jupyterlab` (Python 3.11); it takes about a minute.

**Data.** The flow rate–pressure drop measurements and the rheometer flow curve of the xanthan-gum solution are those of Chun et al., [Phys. Rev. Fluids 9, 043302 (2024)](https://doi.org/10.1103/PhysRevFluids.9.043302), entered in the notebook. `data/` holds the output of the 2D fluid–structure interaction simulations of Figs. 4 and 5, written by two scripts that run the steady solver [`ALE-FSIx_2D_steady.ipynb`](../ALE-FSIx_2D_steady.ipynb) of this repository:

| Command, from this folder | Writes | Run time |
| --- | --- | --- |
| `python fenicsx/run_prf_rheometer.py` | `data/PRF_channel_rheometer_flowcurve.csv` (Fig. 4) | minutes |
| `python fenicsx/run_fig5_sweeps.py all` | `data/fig5_fenicsx_beta1e-04_n0.2.csv`, `_n0.5.csv` (Fig. 5) | tens of minutes |

The scripts need the conda environment (dolfinx, ufl, petsc4py, mpi4py, gmsh; see [`environment.yml`](../environment.yml)); `requirements.txt` covers the notebook only.

**Citation.** Please cite the paper, "Toward soft microrheometry of shear-thinning fluids" (in preparation; reference to follow), and this repository.

[nbv]: https://raw.githubusercontent.com/jupyter/design/master/logos/Badges/nbviewer_badge.svg
