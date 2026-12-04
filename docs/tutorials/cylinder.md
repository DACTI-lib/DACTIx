# Flow past a cylinder

Air flows past a circular cylinder at a Reynolds number of 40. Behind it a
steady pair of eddies forms, whose length and the drag on the cylinder are
compared with experiments and reference simulations. The case shows the
viscous side of DACTIx and a body inside the mesh.

!!! abstract "What this case shows"
    - the **Navier-Stokes-Fourier** equations, with a viscosity chosen to give
      the Reynolds number exactly
    - an **immersed body**: a circle added to the mesh, with a **no-slip**,
      adiabatic wall
    - a mesh **adapted to the velocity gradient**, with a **level cap** that
      depends on position and a **level floor**
    - **ACTI** with a large travel budget, so the far field takes long steps
    - **far-field boundaries**, and the **wall force** measured every 0.05 D/U

## The problem

| | |
|---|---|
| domain | 128 D × 64 D, the cylinder 32 D from the inflow and 32 D from each side |
| fluid | air, ideal gas, 300 K and 1 atm, Mach 0.2 |
| Reynolds number | U D / ν = 40, set by the viscosity |
| cylinder | diameter D, at rest, no-slip and adiabatic |
| boundaries | inflow and sides: the free stream; outflow: the free-stream pressure held |
| start | the free stream everywhere: the cylinder starts impulsively |
| end | 120 D/U, long after the wake has settled |

Below Re ≈ 47 the wake is steady: two eddies sit behind the cylinder, and
their length grows with Re. Above it they break away in turn, and the wake
sheds vortices.

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=release -DTARGET_NAME=flow_past_cylinder
cmake --build build -j
./build/example/flow_past_cylinder
```

This is the longest of the tutorials: about a quarter of an hour on one core.
The wall cells are D/64 wide; the mesh grows from 13,500 cells at the start to
19,600 at the end, where a uniform mesh at that size would need 33.5 million.

## How the case is written

The source is `example/flow_past_cylinder/flow_past_cylinder.cpp`.

**Equation.** The fluid comes from the library's table, with the viscosity
replaced by the constant that gives the requested Reynolds number:

```cpp
phy::Fluid air       = phy::make_fluid("air", "ideal");
const scalar rho_inf = air.density(P_INF, T_INF);
const scalar u_inf   = MACH * air.sound_speed(rho_inf, P_INF);
air.viscosity_fn     = phy::transport::tabulated;
air.visc0            = rho_inf * u_inf * D / args.re;
auto eqn             = eq_t{air};    // phy::NavierStokes<2>
```

**Mesh.** The cylinder is an object of the mesh, a circle of radius D/2. Its
handle is used later for the wall condition:

```cpp
Mesh<ND> mesh(level, {box.lx, box.ly});
const int cylinder = mesh.add_object({mesh::geom::Circle(0.5 * D), {.offset = {box.c[0], box.c[1], 0.0}}});
mesh.build();
```

**Solver.** The viscous flux is switched on with a scheme for the gradients
at the faces. The indicator measures the velocity jump across a cell against
the free-stream speed, which finds the wall layer, the shear layers and the
wake. Two functions bound the levels: the cap lets only the cells within 1.5 D
of the cylinder reach the finest level, and the floor keeps every cell at
most nine levels coarser (8 D):

```cpp
solver.set_limiter("barth_jespersen");
solver.set_convect("hllc");
solver.set_viscous("weighted_corrected_average");
solver.set_indicator(scheme::indicator::velocity_gradient<eq_t>(u_inf));
solver.set_level_cap([c = box.c, level](const vect<ND> &x) { return amr_cap(x, c, level); });
solver.set_level_floor(level - AMR_DEPTH);

solver.set_domain_bc({X_NEG, Y_NEG, Y_POS}, phy::bc::prescribed<eq_t>(W_inf));
solver.set_domain_bc(X_POS, phy::bc::far_field<eq_t>(P_INF));
solver.set_object_bc(cylinder, "no_slip");
```

**Driver.** ACTI gives each cell the time step of its own level. The travel
budget, `acti_cell_travel`, sets how many of the finest cells the fastest wave
may cross in one step of the coarsest time level; the library's default is 3.
A large budget, as here, lets the far field step much less often than the wall:

```cpp
driver.set_adapt(ADAPT_INTERVAL, REFINE_TOL, COARSEN_TOL);
driver.set_evolve("acti");
driver.acti_cell_travel = TRAVEL;    // 32
```

**Observers.** Besides the Mach number and the time level, a field observer
computes the vorticity from the solver's gradients, and `on_step` records the
force on the wall:

```cpp
driver.add_field_observer({"vorticity_x_D_over_U", [&solver, t_ref](size_t i, const eq_t::prim_t &, const eq_t &) {
    const auto &g = solver.grad_arr[i];
    return (g.u(0, 1) - g.u(1, 0)) * t_ref;
}});
driver.on_step = [&](scalar t, int) { ... wall_force(solver) ... };
```

## Results

At the end the run prints the drag coefficient, split into its pressure and
friction parts, the length of the recirculation behind the cylinder, L_w, and
the angle at which the flow separates:

```text
cylinder Re = 40.0, Ma = 0.20, h = D/64, t = 120.0 D/U
  Cd = 1.5507 (pressure 1.0590, friction 0.4918), Cl = +1.31e-14
  L_w/D = 2.250, separation at 129.1 deg from the front (50.9 from the rear)
```

| | Cd | L_w/D | separation, from the front |
|---|---:|---:|---:|
| DACTIx | 1.551 | 2.25 | 129.1° |
| experiment: Tritton (1959); Coutanceau & Bouard (1977) | 1.48 | 2.13 | 126.2° |
| reference simulation: Gautier et al. (2013) | 1.49 | 2.24 | 126.4° |
| immersed boundary: Taira & Colonius (2007) | 1.54 | 2.30 | 126.3° |

The eddy length matches the reference simulation, and the drag is within the
spread of published values, 1.48 to 1.62 (Gautier et al. compile 17 studies);
by 120 D/U it has settled to the fourth digit. The lift is zero to rounding,
as the steady wake is symmetric. The separation angle is taken where the
tangential velocity first reverses, 1.5 cells off the wall, which places it a
little downstream of the separation point on the wall itself.

## The output

| File | Contents |
|---|---|
| `flow_past_cylinder_NNNN.htg` | a frame every 5 D/U: `mach`, `vorticity_x_D_over_U`, `acti_level` |
| `flow_past_cylinder_forces.csv` | `t_D_over_U, Cd, Cl, Cd_pressure` every 0.05 D/U |

The force history shows the start-up: the drag peaks right after the impulsive
start and settles as the eddies grow. To plot it:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("example/flow_past_cylinder/out/flow_past_cylinder_forces.csv")
plt.plot(df["t_D_over_U"], df["Cd"], label="total")
plt.plot(df["t_D_over_U"], df["Cd_pressure"], label="pressure")
plt.xlabel("t U / D"); plt.ylabel("Cd"); plt.ylim(0, 4); plt.legend(); plt.show()
```

## Things to try

| Command | What changes |
|---|---|
| `--re=100` | vortex shedding: the run lasts 250 D/U and reports the Strouhal number, the mean drag and the lift amplitude |
| `--re=20` | a shorter steady wake |
| `--mesh=static` | a fixed mesh graded by distance from the cylinder, in a 64 D × 32 D box, instead of the adapted one |
