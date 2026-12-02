# DACTIx

©2026 ETH Zurich
Created by: Yijun Wang, Kira Luther, David Jenny

## Requirements

- a C++20 compiler (Clang or GCC)
- CMake 3.20 or newer
- VTK 9.4
- an MPI implementation (Open MPI or MPICH)

toml++, spdlog and libigl are downloaded by CMake during configuration.

## Examples

| Case | What it shows |
|---|---|
| `shock_tube_multi` | a shock in water striking a water/air interface (1-D, two-phase) |
| `double_mach` | double Mach reflection of a Mach 10 shock (Woodward & Colella 1984) |
| `entropy_wave` | an entropy spot carried across a periodic box: AMR + ACTI against an exact solution |
| `mms` | manufactured solution for the compressible Navier-Stokes equations, with convergence studies |
| `thin_plate` | supersonic flow over a thin flat plate: lift and drag against shock-expansion theory |
| `flow_past_cylinder` | laminar flow past a cylinder at Re = 20, 40, 100 (steady wake and vortex shedding) |
| `shock_bubble_gas` | a Mach 1.22 shock striking an R22 or helium cylinder (Haas & Sturtevant 1987) |
| `droplet_osc` | the mode-2 capillary oscillation of a droplet |
| `onera_m6` | the ONERA M6 wing at M = 0.8395, 3-D and MPI |
