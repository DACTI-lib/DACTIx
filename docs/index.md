# DACTIx

DACTIx is a C++ library for compressible flow on adaptive tree meshes. It pairs
**adaptive mesh refinement** (AMR) with **ACTI**, adaptive conservative time
integration: every cell advances on its own power-of-two *time level*, so fine
cells take small steps and coarse cells large ones, while mass, momentum and
energy stay conserved across the interfaces between levels.

## What it solves

- the Euler and Navier-Stokes-Fourier equations
- two-phase flow: Allaire's five-equation model, and a six-equation model with
  stiff pressure relaxation; surface tension
- quadtree and octree meshes in 2-D and 3-D, adapted to the flow as it evolves
- immersed slip and no-slip walls on bodies loaded from STL
- MUSCL-Hancock, SSP-RK2 and ACTI time integration

Results are written as VTK files (`.htg`, `.vtu`) for ParaView, or as CSV for
one-dimensional cases.

## Where to start

1. [Install](getting-started/install.md) the dependencies and build a first case.
2. [Run a case](getting-started/running.md): options and output.
3. Try [a first case](getting-started/first-case.md), a one-dimensional
   two-phase shock tube that runs in under a second.
4. Work through the tutorials, three cases that between them cover most of
   the library:
    - [Shock meets a gas bubble](tutorials/shock-bubble.md): two-phase flow,
      interface compression, ACTI
    - [Flow past a cylinder](tutorials/cylinder.md): viscous flow around an
      immersed no-slip body on an adapted mesh
    - [The ONERA M6 wing](tutorials/onera-m6.md): 3-D flow around a wing loaded
      from STL
5. Browse the [examples](examples.md), from benchmarks to verification studies.

## Citing

If you use DACTIx, please cite

> Y. Wang, J. Luther, D. Jenny, P. Jenny. Dynamic space-time adaptive
> volume-of-fluid method for compressible two-phase flows. *Computer Methods in
> Applied Mechanics and Engineering* 449, 118514 (2026).
> [doi:10.1016/j.cma.2025.118514](https://doi.org/10.1016/j.cma.2025.118514)

DACTIx is released under the GNU General Public License v3.0.
