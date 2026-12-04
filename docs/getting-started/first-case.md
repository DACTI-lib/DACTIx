# Shock tube with a water/air interface

A one-dimensional two-phase problem that runs in seconds: a strong shock in
water strikes an interface with air. It shows how the mesh follows the waves,
and how the two two-phase models of DACTIx compare.

## The problem

A tube of length 2 m, \(x \in [-1, 1]\), holds three states:

| Region | Fluid | \(\rho\) (kg/m³) | \(u\) (m/s) | \(p\) |
|---|---|---|---|---|
| \(x < -0.3\) | water, behind the shock | 1094 | 149 | 260 MPa |
| \(-0.3 < x < 0.5\) | water, at rest | 1000 | 0 | 0.1 MPa |
| \(x > 0.5\) | air, at rest | 1.0 | 0 | 0.1 MPa |

The left state is the Rankine-Hugoniot partner of the water at rest, so the
first discontinuity is a shock running right at 1739 m/s. The second one shares
its pressure and velocity, so it is a contact at rest until the shock arrives,
at \(t = 4.6 \times 10^{-4}\) s.

Water meeting air is an impedance drop of nearly four orders of magnitude. The
pressure at the interface collapses from 260 MPa to 278 kPa, a strong
rarefaction runs back into the water, and the interface is thrown forward at
300 m/s. The run ends at \(t = 7 \times 10^{-4}\) s, with every wave still
inside the tube.

Both fluids use the stiffened-gas equation of state.

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=release -DTARGET_NAME=shock_tube_multi
cmake --build build -j
./build/example/shock_tube_multi
```

The run takes well under a second. At the end the case prints the exact wave
pattern and measures the computed one against it:

```text
shock tube (water into air) -- measured at t = 7.0000e-04, 279 cells
                               measured          exact      error
  p* air side [Pa]           2.7825e+05     2.7825e+05      0.00%
  rho air behind shock           2.0148         2.0148      0.00%
  u* [m/s]                       299.63         299.63      0.00%
  interface [m]                  0.5719         0.5719      0.02%
  transmitted shock [m]          0.6432         0.6427      0.33%
```

The pressure and velocity at the interface are exact to the digits shown; the
interface sits within 0.02 % of its exact position.

## What the mesh does

The mesh starts uniform at the refinement cap, level 13 (8192 cells if it
stayed uniform). The first adaptation coarsens the flat regions away, and every
four steps the mesh refines again where the waves arrive. At the end of the run
it holds 279 cells, fewer than the 512 of a uniform mesh at level 9, yet with
the resolution of level 13 at every wave.

To see the difference, run the same case on a uniform mesh:

```bash
./build/example/shock_tube_multi --uniform              # 512 cells
./build/example/shock_tube_multi --uniform --level=11   # 2048 cells
```

## The two models

| Option | Model |
|---|---|
| `--model=5` (default) | Allaire's five-equation model: one pressure for both phases, a volume fraction that is advected |
| `--model=6` | the six-equation model: a pressure per phase, relaxed to equilibrium every step |

```bash
./build/example/shock_tube_multi --model=6
```

!!! warning
    Run the six-equation model with `muscl_hancock` (the default) or `acti`
    only. With `ssprk2` or `forward_euler` its answer is wrong by orders of
    magnitude, on any mesh.

## Local time stepping

With `--evolve=acti`, every cell takes the time step of its own mesh level
instead of the smallest one in the domain:

```bash
./build/example/shock_tube_multi --evolve=acti
```

The output then also records each cell's time level (`acti_level`), and the
run reports the work saved against a global time step:

```text
acti: 2.0544e+06 cell updates, 3.4555e+06 for global dt, ideal gain 1.68, 3 time levels at the end
```

## The output

Each run writes 21 frames, from `_0000` (the initial state) to `_0020` (the
end), evenly spaced in flow time, as CSV files to
`example/shock_tube_multi/out/`. Each frame is one profile along the tube:

| Column | Meaning |
|---|---|
| `x` | cell center (m) |
| `rho`, `u`, `T`, `p` | mixture density, velocity, temperature, pressure |
| `alpha` | volume fraction of water |
| `rho_water`, `rho_air` | partial densities |
| `p_water`, `p_air` | phasic pressures (`--model=6` only) |
| `level` | mesh level |
| `acti_level` | time level (`--evolve=acti` only) |

The file names record every option that differs from its default, for example
`shock_tube_multi_m6_acti_0020.csv`. To plot the last frame of the default run:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("example/shock_tube_multi/out/shock_tube_multi_0020.csv")

fig, ax = plt.subplots(2, 1, sharex=True)
ax[0].plot(df["x"], df["p"])
ax[0].set_ylabel("p (Pa)")
ax[1].step(df["x"], df["level"], where="mid")
ax[1].set_ylabel("mesh level")
ax[1].set_xlabel("x (m)")
plt.show()
```

The lower panel shows the mesh: fine at the shock, the rarefaction and the
interface, coarse everywhere else.
