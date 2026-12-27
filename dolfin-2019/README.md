# Legacy solvers (DOLFIN 2019)

⚠️ **Not actively updated.** For new work, use the DOLFINx solvers `ALE-FSIx_*.ipynb` at the root of the repository.

| File | Description |
| --- | --- |
| [`ALE-FSI_2D.ipynb`](ALE-FSI_2D.ipynb) | Transient 2D solver |
| [`ALE-FSI_2D_steady.ipynb`](ALE-FSI_2D_steady.ipynb) | Steady 2D solver (monolithic) |
| [`build_mesh_with_gmsh.py`](build_mesh_with_gmsh.py) | Mesh helper used by both; needs `gmsh` and `meshio` |

These need their own Conda environment; see the [note on DOLFIN versions](../README.md#cautionary-note-for-dolfin-version). Start the notebooks from this folder, so that they find the mesh helper.
