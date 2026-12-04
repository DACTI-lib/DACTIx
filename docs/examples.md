# Examples

Each example is one directory under `example/`, built with
`-DTARGET_NAME=<case>`. Its options are listed at the top of
`example/<case>/<case>.cpp`.

## One dimension

| Case | What it shows |
|---|---|
| `shock_tube_multi` | a shock in water striking a water/air interface, on either two-phase model ([first case](getting-started/first-case.md)) |

## Two dimensions

| Case | What it shows |
|---|---|
| `double_mach` | double Mach reflection of a Mach 10 shock, against Woodward & Colella (1984) |
| `entropy_wave` | an entropy spot carried across a periodic box: AMR + ACTI against an exact solution |
| `mms` | a manufactured solution for the compressible Navier-Stokes equations, with convergence studies |
| `thin_plate` | supersonic flow over a thin flat plate: lift and drag against shock-expansion theory |
| `flow_past_cylinder` | laminar flow past a cylinder at Re = 20, 40 and 100: steady wake and vortex shedding ([tutorial](tutorials/cylinder.md)) |
| `shock_bubble_gas` | a Mach 1.22 shock striking an R22 or helium cylinder, against Haas & Sturtevant (1987) ([tutorial](tutorials/shock-bubble.md)) |
| `droplet_osc` | the mode-2 capillary oscillation of a droplet, against its closed-form period |

## Three dimensions

| Case | What it shows |
|---|---|
| `onera_m6` | the ONERA M6 wing at M = 0.8395, α = 3.06°: lift, drag and surface pressure ([tutorial](tutorials/onera-m6.md)) |
