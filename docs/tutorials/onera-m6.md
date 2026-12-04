# The ONERA M6 wing

The ONERA M6 is a swept wing tested in a transonic wind tunnel, and one of
the most widely used checks for 3-D flow solvers. Here it flies at Mach 0.8395
and 3.06° angle of attack, and the surface pressure is compared with the
wind-tunnel taps of Schmitt & Charpin (1979). The case shows DACTIx in three
dimensions, around a body loaded from a file.

!!! abstract "What this case shows"
    - the **Euler** equations in **3-D**, on an octree
    - a body loaded from an **STL** file, with a **slip wall**
    - a mesh **refined toward the body** when it is built, and kept fixed
    - a **symmetry plane** at the wing root, and **far-field** boundaries
    - **value observers** for the lift and drag, and the surface pressure
      written at seven span stations

## The problem

| | |
|---|---|
| wing | semi-span 1.196, root chord 0.806, leading edge swept 30°, ONERA D section; from `example/onera_m6/onera_m6.stl` |
| domain | 16 × 8 × 16, about 20 root chords across; the wing root on the symmetry plane |
| flow | inviscid air, Mach 0.8395, angle of attack 3.06° (the free stream turns, the wing stays on the grid) |
| end | 20 root chords of flow travelled |

At this Mach number the flow over the upper surface turns supersonic and ends
in shocks. On the M6 they form the well-known lambda pattern: two shocks near
the root that merge into one toward the tip.

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=release -DTARGET_NAME=onera_m6
cmake --build build -j
./build/example/onera_m6
```

The default level, 9, puts cells of 1/64 at the wing, 52 along the root
chord. The mesh holds about 29,500 cells, and the 20 chords take about two
minutes on one core. The run writes into its own directory,
`example/onera_m6/out/onera_m6/`.

## How the case is written

The source is `example/onera_m6/onera_m6.cpp`.

**Equation and mesh.** The mesh is an octree over the box. The wing is read
from the STL file and added as an object, shifted so that its root sits on the
box's −y face. `build` refines the mesh toward the object's surface:

```cpp
auto eqn = eq_t{phy::make_fluid("air", "ideal")};    // phy::Euler<3>

Mesh<ND> mesh(args.level, {LX, LY, LZ});
const int wing = mesh.add_object(mesh::Object("example/onera_m6/onera_m6.stl", {.offset = WING.offset}));
mesh.build();
```

**Solver.** The free stream is set at the angle of attack. The −y face is the
symmetry plane through the wing root, and the wing itself is a slip wall:

```cpp
const eq_t::prim_t W_inf = eq_t::prim_t::make(RHO, {u_inf * std::cos(ALPHA), 0.0, u_inf * std::sin(ALPHA)}, P_INF);

Solver<eq_t> solver(eqn, mesh);
solver.set_initial([W_inf](const vect<ND> &) { return W_inf; });
solver.set_limiter("venkatakrishnan");
solver.set_convect("hllc");

solver.set_domain_bc({X_NEG, Y_POS, Z_NEG, Z_POS}, phy::bc::prescribed<eq_t>(W_inf));
solver.set_domain_bc(X_POS, phy::bc::far_field<eq_t>(P_INF));
solver.set_domain_bc(Y_NEG, "reflective");
solver.set_object_bc(wing, "free_slip");
```

**Observers.** A value observer computes one number per output step. The
library's `pressure_force` integrates the wall pressure along one axis; the
case turns the body-axis forces into lift and drag on the wind axes:

```cpp
const auto cx = driver::observer::pressure_force<eq_t>("Cx", q_inf, S_REF, X).fn;
const auto cz = driver::observer::pressure_force<eq_t>("Cz", q_inf, S_REF, Z).fn;
driver.add_value_observer({"CL", [=](const Solver<eq_t> &s) { return cz(s) * std::cos(ALPHA) - cx(s) * std::sin(ALPHA); }});
driver.add_value_observer({"CD", [=](const Solver<eq_t> &s) { return cx(s) * std::cos(ALPHA) + cz(s) * std::sin(ALPHA); }});
```

After the run, `write_cp` samples the pressure coefficient on the wing at the
seven span stations of the experiment, η = y/b = 0.20 to 0.99.

## Results

The run prints CL and CD at every frame. They overshoot after the start and
settle within about 10 chords; after 20:

| | DACTIx, level 9 | inviscid reference |
|---|---:|---:|
| CL | 0.266 | about 0.27 |
| CD | 0.0052 | about 0.01 |

The lift is close. The drag comes out at about half the reference: on an
inviscid wing it is the small difference of large pressure forces, and the
hardest number to resolve. One level coarser,
`--level=8`, gives CL 0.236 and a drag that is slightly negative; level 9 is
the coarsest at which the forces are meaningful.

To compare a station with the experiment (station 1 is η = 0.20, station 7
η = 0.99; the files `cp<n>u.ex` and `cp<n>l.ex` hold the upper and lower
surface taps as x/c, −Cp):

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

run = pd.read_csv("example/onera_m6/out/onera_m6/cp_stations.csv")
n, eta = 3, 0.65

for side, mark in (("upper", "o"), ("lower", "s")):
    s = run[(run.eta == eta) & (run.side == side)]
    plt.plot(s.x_c, s.cp, mark, ms=3, label=f"DACTIx, {side}")
    ref = np.loadtxt(f"example/onera_m6/ref/cp{n}{side[0]}.ex")
    plt.plot(ref[:, 0], -ref[:, 1], "k^" if side == "upper" else "kv", ms=5, label=f"experiment, {side}")

plt.gca().invert_yaxis()
plt.xlabel("x/c"); plt.ylabel("Cp"); plt.title(f"η = {eta}"); plt.legend(); plt.show()
```

The computed pressure follows the taps at all seven stations. The shocks sit
where the experiment has them: at η = 0.65 the two legs of the lambda, near
x/c = 0.15 and 0.45, and farther out the single shock they merge into, which
moves forward toward the tip. The suction peak at the leading edge comes out a
little low at the outer stations, where the chord is short and the wing has
the fewest cells across its nose.

## The output

| File | Contents |
|---|---|
| `onera_m6/onera_m6_NNNN.htg` | a frame every 2 root chords: density, velocity, pressure, `mach`, `cp` |
| `onera_m6/cp_stations.csv` | `eta, x_c, side, cp` at the seven stations |

In ParaView, a slice at constant y through the frame shows the shock on the
upper surface; a contour of `mach` = 1 outlines the supersonic region.

## Things to try

| Command | What changes |
|---|---|
| `--level=10` | cells half as wide at the wing, about 100 along the root chord, and about four times the cells |
| `--evolve=acti` | ACTI local time stepping, with the time levels in the frames |
| `--adapt=4` | the mesh follows the pressure gradient (the shocks and the leading edge), adapted every 4 steps |
