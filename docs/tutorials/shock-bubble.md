# Shock meets a gas bubble

A Mach 1.22 shock in air strikes a cylinder of heavy gas, R22, and is
compared with the shock-tube experiment of Haas & Sturtevant (1987). The case
shows the two-phase side of DACTIx in two dimensions.

!!! abstract "What this case shows"
    - two-phase flow on Allaire's **five-equation model**, or the
      **six-equation model** with stiff pressure relaxation, picked at run time
    - **interface compression**, which keeps the gas boundary sharp
    - a mesh **adapted to the density gradient**, following the shocks and the
      interface
    - **ACTI** local time stepping, with each cell's time level in the output
    - a custom **inflow boundary** and **observers**, including a tracker that
      writes wave positions to CSV every 2 µs

## The problem

The experiment holds a cylinder of R22, 50 mm across, inside a thin membrane in
an 89 mm shock tube. The flow is symmetric about the tube's
axis, so the case solves only the upper half: the axis is the bottom boundary,
the tube wall the top one.

| | |
|---|---|
| domain | 356 mm × 44.5 mm, half the tube |
| bubble | radius 25 mm, centered on the axis 100 mm from the inflow |
| gases | air (γ = 1.4) and R22 (γ = 1.249, 3.169 times as dense as air at the same p and T), both ideal |
| shock | Mach 1.22, starting 5 mm ahead of the bubble; it runs at 419 m/s |
| end | 1 ms after the shock reaches the bubble |

R22 is heavier than air, so the bubble acts as a converging lens. The shock
slows inside it, the part that passes around it runs ahead, and the waves
focus behind the bubble while its upstream side is pushed in.

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=release -DTARGET_NAME=shock_bubble_gas
cmake --build build -j
./build/example/shock_bubble_gas
```

The run takes about three minutes on one core. At the finest level, 9, a cell is
87 µm wide; a uniform mesh at that size would hold 2.1 million cells, while the
adapted one grows from 18,800 cells at the start to 56,400 at the end.

## How the case is written

The source, `example/shock_bubble_gas/shock_bubble_gas.cpp`, sets up the case
in the same steps as every DACTIx example. The function `run` is a template on
the equation, so one source serves both two-phase models:

```cpp
return args.model == 6 ? run<phy::Multi6<ND>>(args) : run<phy::Multi5<ND>>(args);
```

**Equation.** The model takes the two fluids. Phase 1 is the bubble gas, so
the volume fraction α marks the bubble:

```cpp
auto eqn           = EQ{bubble_fluid(gas), air_fluid()};
eqn.viscous_on     = false;
eqn.compression_on = args.compression;
```

**Mesh.** A quadtree over the half tube, built uniform at the finest level
and then coarsened to the initial condition:

```cpp
Mesh<ND> mesh(args.level, {LX, LY});
mesh.build_uniform();
```

**Solver.** The initial state is a function of position: the bubble, the
shocked air behind the shock, and air at rest ahead of it. The mesh refines
where the density changes from one cell to the next:

```cpp
Solver<EQ> solver(eqn, mesh);
solver.set_initial([rho_gas, W_post](const vect<ND> &x) { ... });
solver.set_limiter("minmod");
solver.set_convect("hllc");
solver.set_indicator("density_gradient");

solver.set_domain_bc(X_NEG, inflow(eqn, W_post));
solver.set_domain_bc(X_POS, "outflow");
solver.set_domain_bc({Y_NEG, Y_POS}, "reflective");

solver.adapt_to_initial(REFINE_TOL, COARSEN_TOL);
```

The inflow is written in the case itself: it feeds the post-shock state, but
takes the pressure from inside while the flow there is subsonic, so that waves
reflected back to the inflow can leave.

**Driver.** The driver runs the time loop: it adapts the mesh every 4 steps,
writes a frame every 50 µs and advances with ACTI:

```cpp
Driver driver(solver);
driver.end_time = t_hit + T_AFTER;
driver.dt_write = DT_WRITE;
driver.set_adapt(ADAPT_INTERVAL, REFINE_TOL, COARSEN_TOL);
driver.set_writer("htg");
driver.set_evolve("acti");
```

**Observers.** A field observer adds a field to every frame, here α and the
time level. `on_step` runs after every step; here it samples the wave positions
along the axis and the wall into the tracks file:

```cpp
driver.add_field_observer({"alpha", [](size_t, const prim_t<EQ> &W, const EQ &) { return W.a(); }});
driver.add_field_observer("acti_level");
driver.on_step = [&](scalar t, int) { ... write_track(csv, ...); };
```

## Results

The script next to the case fits a straight line to each track over the time
window used in the literature, and compares the slopes with the experiment:

```bash
python3 example/shock_bubble_gas/fit_velocities.py
```

Velocities in m/s, the windows in µs after the shock meets the bubble:

| Velocity | Wave | Window | DACTIx | Experiment | Difference |
|---|---|---|---:|---:|---:|
| V_s | incident shock | 0–172 | 418.6 | 415 | +0.9 % |
| V_R | refracted shock, inside the bubble | 5–172 | 242.7 | 240 | +1.1 % |
| V_T | transmitted shock, behind the bubble | 199–290 | 515.4 | 540 | −4.5 % |
| V_ui | upstream interface, early | 0–172 | 71.9 | 73 | −1.5 % |
| V_uf | upstream interface, late | 376–506 | 89.6 | 90 | −0.5 % |
| V_di | downstream interface, early | 199–269 | 128.5 | 78 | +64.7 % |

The incident, refracted and transmitted shocks and the upstream interface agree
with the experiment within its uncertainty of about 10 %.

The early velocity of the downstream interface, V_di, comes out too high. That
edge first decelerates sharply, and the 199–269 µs window sits on the steepest
part of the deceleration. Fitted over later windows, the same edge settles to
the measured 78 m/s after about 400 µs, at level 9 and at level 10 alike.

## Looking at the frames

The run writes to `example/shock_bubble_gas/out/`:

| File | Contents |
|---|---|
| `shock_bubble_gas_NNNN.htg` | a frame every 50 µs: density, velocity, pressure, `alpha`, `acti_level` |
| `shock_bubble_gas_tracks.csv` | the wave positions every 2 µs: `x_shock_mm`, `x_front_mm`, `x_up_mm`, `x_down_mm`, `x_trans_mm` |

In ParaView, open the frames as one series and color by `alpha` to follow the
bubble, or by `acti_level` to see the time levels: the cells at the shocks and
the interface take the smallest steps.

## Things to try

| Command | What changes |
|---|---|
| `--gas=helium` | a light bubble (helium with 28 % air): it acts as a diverging lens, and an air jet pierces it |
| `--model=6` | the six-equation model, with a pressure per phase relaxed to equilibrium |
| `--compression=off` | no interface compression: the interface smears over time |
| `--level=10` | cells of 43 µm, about six times the run time |

Each option changes the output names, so runs never overwrite each other;
`fit_velocities.py` takes several run names at once, for example
`shock_bubble_gas shock_bubble_gas_nocomp`.
