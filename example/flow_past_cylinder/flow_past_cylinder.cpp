// ----------------------------------------------------------------------------
// Laminar flow past a circular cylinder at Re = 20, 40 and 100
//
// Validation case for the Navier-Stokes-Fourier module and the no-slip immersed
// boundary: a steady wake below Re = 47, periodic shedding above it. Air at
// Mach 0.2, its viscosity set to give the Reynolds number exactly; ACTI.
//
//   --re=<Re>        Reynolds number U D / nu, default 40
//   --mesh=<name>    amr (default): a 128 D x 64 D box, the mesh following the
//                    velocity gradient; static: a 64 D x 32 D box, graded by
//                    position and not adapted. h = D/64 at the cylinder in both
//
// Writes htg frames <name>_NNNN.htg, with the Mach number, the vorticity and the
// ACTI time level, and the force history <name>_forces.csv to
// example/flow_past_cylinder/out, the name flow_past_cylinder[_re<Re>][_static],
// each part only off its default; reports the drag and the wake (Re < 47) or the
// Strouhal number and the force statistics (shedding).
// ----------------------------------------------------------------------------

#include <fstream>

#include "driver.hpp"
#include "flow_past_cylinder_report.hpp"
#include "options.hpp"

using namespace dacti;

namespace {
	// ===== physics ===============================================================
	constexpr int ND = 2;

	using eq_t   = phy::NavierStokes<ND>;
	using prim_t = eq_t::prim_t;

	// the free stream: air at 300 K and one atmosphere
	constexpr scalar T_INF       = 300.0;
	constexpr scalar P_INF       = 101325.0;
	constexpr scalar MACH        = 0.2;
	constexpr scalar RE_CRITICAL = 47.0;    // onset of shedding

	// ===== case setup ============================================================
	// In cylinder diameters: a box centred on the origin, twice as long as wide,
	// the cylinder a quarter of its length from the inflow and half its width
	// from each side. Static: 64 D x 32 D; amr: 128 D x 64 D
	// The run lasts T_STEADY or T_SHEDDING, in D/U.
	// =============================================================================
	constexpr scalar D          = 1.0;
	constexpr scalar T_STEADY   = 120.0;
	constexpr scalar T_SHEDDING = 250.0;

	struct Box {
		scalar lx, ly;
		vect<ND> c;    // the cylinder's centre, mesh coordinates
	};
	inline Box box_of(bool amr) {
		return amr ? Box{128.0 * D, 64.0 * D, {-32.0 * D, 0.0}}
		           : Box{64.0 * D, 32.0 * D, {-16.0 * D, 0.0}};
	}

	// ===== numerical setup =======================================================
	constexpr int LEVEL_STATIC   = 11;    // h = D/64 on the 32 D roots
	constexpr int LEVEL_AMR      = 12;    // h = D/64 on the 64 D roots
	constexpr scalar CFL         = 0.4;
	constexpr scalar REFINE_TOL  = 0.08;    // on h |grad u| / U
	constexpr scalar COARSEN_TOL = 0.02;
	constexpr int ADAPT_INTERVAL = 4;
	constexpr scalar TRAVEL      = 32.0;
	constexpr int AMR_DEPTH      = 9;    // levels below the finest the adaptive mesh may fall to: h = 8 D

	// ----- the graded static mesh: finest at the wall, one level less per region --
	// Every cell is refined up to the cap of its position (the indicator always
	// asks), so the mesh is set by these boxes alone.
	inline int static_cap(const vect<ND> &x, const vect<ND> &c, int finest) {
		const scalar dx = x[0] - c[0], dy = x[1] - c[1];
		if (std::hypot(dx, dy) < 1.5 * D) return finest;                                    // h = D/64
		if (dx > -1.5 * D && dx < 12.0 * D && std::abs(dy) < 2.5 * D) return finest - 1;    // near wake
		if (dx > -4.0 * D && dx < 25.0 * D && std::abs(dy) < 5.0 * D) return finest - 2;    // far wake
		if (dx > -8.0 * D && dx < 40.0 * D && std::abs(dy) < 9.0 * D) return finest - 3;
		return finest - 5;    // h = D/2
	}

	// ----- the adaptive mesh: the cap on the velocity-gradient sensor --------------
	// the wall layer may reach the finest level, the wake one less
	inline int amr_cap(const vect<ND> &x, const vect<ND> &c, int finest) {
		return std::hypot(x[0] - c[0], x[1] - c[1]) < 1.5 * D ? finest : finest - 1;
	}

	// ===== command line args =====================================================
	struct Args {
		scalar re        = 40.0;
		std::string mesh = "amr";
		std::string name;    // flow_past_cylinder[_re<Re>][_static], off the defaults
		std::string out;     // example/flow_past_cylinder/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("re", a.re);
		opt.get("mesh", a.mesh, {"amr", "static"});
		opt.done();

		a.name = opt.name + example::tag("re", a.re, 40.0) + example::tag("", a.mesh, std::string("amr"));
		a.out  = opt.out;
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args   = parse(argc, argv);
	const bool amr    = args.mesh == "amr";
	const bool steady = args.re < RE_CRITICAL;
	const Box box     = box_of(amr);
	const int level   = amr ? LEVEL_AMR : LEVEL_STATIC;

	// ===== EQUATION ==============================================================
	// air, with a constant viscosity that sets Re exactly
	phy::Fluid air       = phy::make_fluid("air", "ideal");
	const scalar rho_inf = air.density(P_INF, T_INF);
	const scalar u_inf   = MACH * air.sound_speed(rho_inf, P_INF);
	air.viscosity_fn     = phy::transport::tabulated;
	air.visc0            = rho_inf * u_inf * D / args.re;
	auto eqn             = eq_t{air};

	// ===== MESH ==================================================================
	Mesh<ND> mesh(level, {box.lx, box.ly});
	const int cylinder = mesh.add_object({mesh::geom::Circle(0.5 * D), {.offset = {box.c[0], box.c[1], 0.0}}});
	mesh.build();    // refined toward the cylinder; the regions follow below

	const scalar h_min = box.ly / (1 << level);    // the roots are ly on a side

	// ===== SOLVER ================================================================
	const eq_t::prim_t W_inf = eq_t::prim_t::make(rho_inf, {u_inf, 0.0}, P_INF);

	Solver<eq_t> solver(eqn, mesh);
	solver.set_initial([W_inf, u_inf, re = args.re, c = box.c](const vect<ND> &x) {
		eq_t::prim_t W = W_inf;
		// past the onset of shedding, a small asymmetric kick in the near wake so
		// that the shedding does not wait for round-off to start it
		if (re > RE_CRITICAL) {
			const scalar dx = x[0] - (c[0] + 2.0 * D), dy = x[1] - c[1];
			W.u(1) = 0.05 * u_inf * std::exp(-(dx * dx + dy * dy) / (D * D));
		}
		return W;
	});
	solver.set_limiter("barth_jespersen");
	solver.set_convect("hllc");
	solver.set_viscous("weighted_corrected_average");
	if (amr) {
		// the velocity jump across a cell over the free-stream speed: the wall
		// layer, the shear layers and the vortices, wherever they go
		solver.set_indicator(scheme::indicator::velocity_gradient<eq_t>(u_inf));
		solver.set_level_cap([c = box.c, level](const vect<ND> &x) { return amr_cap(x, c, level); });
		solver.set_level_floor(level - AMR_DEPTH);
	} else {
		solver.set_indicator("prescribed");
		solver.set_level_cap([c = box.c, level](const vect<ND> &x) { return static_cap(x, c, level); });
	}

	// ----- boundary conditions --------------------------
	// a Riemann problem against the free stream; a subsonic outlet that holds the
	// pressure; the cylinder at rest, no-slip and adiabatic
	solver.set_domain_bc({X_NEG, Y_NEG, Y_POS}, phy::bc::prescribed<eq_t>(W_inf));
	solver.set_domain_bc(X_POS, phy::bc::far_field<eq_t>(P_INF));
	solver.set_object_bc(cylinder, "no_slip");

	// ----- initial conditions ---------------------------
	// static: every region up to its cap; amr: what the free stream and the kick
	// ask for, the wall layer following once it forms
	if (amr)
		solver.adapt_to_initial(REFINE_TOL, COARSEN_TOL);
	else
		solver.adapt_to_initial(0.5, 0.1);

	const scalar t_ref = D / u_inf;
	const scalar q_ref = 0.5 * rho_inf * u_inf * u_inf * D;    // per unit span

	spdlog::info("cylinder: Re = {:.1f}, Ma = {:.2f}, U = {:.2f} m/s, nu = {:.4e} m^2/s, h = D/{} at the wall, {} cells",
	             args.re,
	             MACH,
	             u_inf,
	             air.visc0 / rho_inf,
	             static_cast<int>(std::lround(D / h_min)),
	             mesh.num_active_leaves());

	// ===== DRIVER ================================================================
	Driver driver(solver);
	driver.simulation_name = args.name;
	driver.results_out_dir = args.out;
	driver.cfl             = CFL;
	driver.end_time        = (steady ? T_STEADY : T_SHEDDING) * t_ref;
	driver.max_time_steps  = 100000000;
	driver.print_interval  = 1000;
	driver.dt_write        = 5.0 * t_ref;
	driver.set_writer("htg");
	driver.set_evolve("acti");
	if (amr) {
		driver.set_adapt(ADAPT_INTERVAL, REFINE_TOL, COARSEN_TOL);
		driver.acti_cell_travel = TRAVEL;
		driver.add_value_observer("leaves");
	}

	// ----- observers ------------------------------------
	driver.add_field_observer("mach");
	driver.add_field_observer({"vorticity_x_D_over_U", [&solver, t_ref](size_t i, const eq_t::prim_t &, const eq_t &) {
		                           const auto &g = solver.grad_arr[i];
		                           return (g.u(0, 1) - g.u(1, 0)) * t_ref;
	                           }});
	driver.add_field_observer("acti_level");

	// the force history, every 0.05 D/U
	const std::string csv_path = args.out + "/" + args.name + "_forces.csv";
	io::check_path(csv_path);
	std::ofstream csv(csv_path);
	csv << "t_D_over_U,Cd,Cl,Cd_pressure\n";
	std::vector<scalar> ts, cds, cls;
	scalar t_next  = 0.0;
	driver.on_step = [&](scalar t, int) {
		if (t < t_next) return;
		t_next          = t + 0.05 * t_ref;
		const auto f    = flow_past_cylinder::wall_force(solver);
		const scalar tt = t / t_ref, cd = f.fx / q_ref, cl = f.fy / q_ref;
		csv << tt << ',' << cd << ',' << cl << ',' << f.fx_p / q_ref << '\n';
		ts.push_back(tt);
		cds.push_back(cd);
		cls.push_back(cl);
	};

	// ----------------------------------------------------
	driver.run();    // RUN THE SIMULATION
	// ----------------------------------------------------

	// ===== REPORT ================================================================
	csv.close();
	const auto f = flow_past_cylinder::wall_force(solver);
	spdlog::info("cylinder Re = {:.1f}, Ma = {:.2f}, h = D/{}, t = {:.1f} D/U",
	             args.re,
	             MACH,
	             static_cast<int>(std::lround(D / h_min)),
	             driver.time / t_ref);
	if (steady) {
		spdlog::info("  Cd = {:.4f} (pressure {:.4f}, friction {:.4f}), Cl = {:+.2e}",
		             f.fx / q_ref,
		             f.fx_p / q_ref,
		             (f.fx - f.fx_p) / q_ref,
		             f.fy / q_ref);
		const scalar th = flow_past_cylinder::separation_angle(solver, box.c, D, h_min);
		spdlog::info("  L_w/D = {:.3f}, separation at {:.1f} deg from the front ({:.1f} from the rear)",
		             flow_past_cylinder::wake_length(solver, box.c, D, h_min),
		             th,
		             180.0 - th);
	} else {
		const auto sh = flow_past_cylinder::shedding(ts, cds, cls);
		spdlog::info("  over the last half: St = {:.4f} ({} periods), mean Cd = {:.4f}, Cl amplitude = {:.4f}",
		             sh.st,
		             sh.periods,
		             sh.cd_mean,
		             sh.cl_amp);
	}
	spdlog::info("  force history in {}", csv_path);
	return 0;
}
