# Oscillatory flows in compliant channels and tubes

Theory notebooks on elastoinertial rectification: the steady (cycle-averaged) response to an oscillatory flow in a weakly deformable conduit.

| Notebook | Description |
| --- | --- |
| [`oscillatory_FSI_channel_streaming.ipynb`](oscillatory_FSI_channel_streaming.ipynb)<br>[![nbviewer][nbv]](https://nbviewer.org/github/ichristov/soft-hydraulic-ale-fsi/blob/main/theory_oscillatory/oscillatory_FSI_channel_streaming.ipynb) | Streaming pressure in a 2D channel: reduced pressure PDE (numerical and perturbation solutions) and effective-slip theory, compared with ALE-FSI simulation data |
| [`oscillatory_FSI_tube_streaming.ipynb`](oscillatory_FSI_tube_streaming.ipynb)<br>[![nbviewer][nbv]](https://nbviewer.org/github/ichristov/soft-hydraulic-ale-fsi/blob/main/theory_oscillatory/oscillatory_FSI_tube_streaming.ipynb) | The same for an axisymmetric tube, compared with svFSI simulation data |
| [`oscillatory_FSI_channel_RT.ipynb`](oscillatory_FSI_channel_RT.ipynb)<br>[![nbviewer][nbv]](https://nbviewer.org/github/ichristov/soft-hydraulic-ale-fsi/blob/main/theory_oscillatory/oscillatory_FSI_channel_RT.ipynb) | Rectified flow in a 2D channel by the reciprocal theorem |
| [`oscillatory_FSI_channel_RT_3D.ipynb`](oscillatory_FSI_channel_RT_3D.ipynb)<br>[![nbviewer][nbv]](https://nbviewer.org/github/ichristov/soft-hydraulic-ale-fsi/blob/main/theory_oscillatory/oscillatory_FSI_channel_RT_3D.ipynb) | Rectified flow in a 3D rectangular channel by the reciprocal theorem, from the shallow limit to arbitrary aspect ratio |

The first three notebooks run in the repository's [`fenicsx` environment](../environment.yml). The 3D notebook needs a complex-valued build of DOLFINx, which that environment does not provide; it was run with DOLFINx 0.10 and the complex build of PETSc 3.25 from conda-forge.

`cache_3D/` holds saved results of the slow computations in the 3D notebook, which loads them instead of recomputing; see "How to use this notebook" there.

The 2D channel notebooks build on "Theory and simulation of elastoinertial rectification of oscillatory flows in two-dimensional deformable rectangular channels," _Phys. Rev. Fluids_ **11** (2026) 074102, [doi:10.1103/zk9v-13sn](https://doi.org/10.1103/zk9v-13sn). The 3D notebook accompanies a manuscript in preparation. Full references are listed at the end of each notebook.

[nbv]: https://raw.githubusercontent.com/jupyter/design/master/logos/Badges/nbviewer_badge.svg
