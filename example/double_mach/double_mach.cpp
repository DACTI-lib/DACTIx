// ----------------------------------------------------------------------------
// Double Mach reflection of a Mach 10 shock -- Woodward & Colella (1984)
//
// Benchmark against published high-resolution solutions. The classical frame:
// the wall along the grid, on y = 0 from x = 1/6, and the incident shock
// inclined at 60 deg to it.
//
//   --level=<n>      resolution, h = 1/2^n; default 8 (h = 1/256; W&C used
//                    1/120 - 1/480)
//   --travel=<x>     ACTI: finest cells the fastest wave may cross per reference
//                    step (Driver::acti_cell_travel); default the library's 3
//   --interval=<n>   steps between adapts; default 4
//
// Writes htg frames double_mach[_L<level>][_travel<x>]_NNNN.htg to
// example/double_mach/out, the level and travel in the name only off their
// defaults. The frames carry each cell's ACTI time level, acti_level.
// ----------------------------------------------------------------------------

#include "driver.hpp"
#include "options.hpp"

using namespace dacti;

namespace {
	// ===== physics ===============================================================
	constexpr int ND = 2;

	using eq_t   = phy::Euler<ND>;
	using prim_t = eq_t::prim_t;

	// ===== case setup ============================================================
	// x in [0, 4], y in [0, 1], the mesh centred on the origin. The wall runs along
	// y = 0 from X_WALL; the incident shock meets it there at t = 0, inclined at
	// 60 deg, and moves at Mach 10 into air at rest. The run ends at T_END.
	// =============================================================================
	constexpr scalar LX     = 4.0;
	constexpr scalar LY     = 1.0;
	constexpr scalar X_WALL = 1.0 / 6.0;
	constexpr scalar SQRT3  = 1.7320508075688772;
	constexpr scalar T_END  = 0.2;

	// pre-/post-shock states, the post-shock flow normal to the shock
	inline prim_t W_pre_shock() { return prim_t::make(1.4, {0.0, 0.0}, 1.0); }
	inline prim_t W_post_shock() { return prim_t::make(8.0, {8.25 * 0.5 * SQRT3, -8.25 * 0.5}, 116.5); }

	// the incident shock at height y and time t, in the frame above
	inline scalar shock_x(scalar y, scalar t) { return X_WALL + (y + 20.0 * t) / SQRT3; }

	// ===== numerical setup =======================================================
	constexpr int LEVEL          = 8;
	constexpr scalar CFL         = 0.4;
	constexpr int ADAPT_INTERVAL = 4;
	constexpr scalar REFINE_TOL  = 0.05;
	constexpr scalar COARSEN_TOL = 0.01;
	constexpr int N_FRAMES       = 20;
	constexpr scalar TRAVEL      = driver::evolve::MAX_CELL_TRAVEL;

	// ===== command line args =====================================================
	struct Args {
		int level     = LEVEL;
		scalar travel = TRAVEL;
		int interval  = ADAPT_INTERVAL;
		std::string name;    // double_mach[_L<level>][_travel<x>], off the defaults
		std::string out;     // example/double_mach/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("level", a.level);
		opt.get("travel", a.travel);
		opt.get("interval", a.interval);
		opt.done();

		a.name = opt.name + example::tag("L", a.level, LEVEL) + example::tag("travel", a.travel, TRAVEL);
		a.out  = opt.out;
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv);

	// ===== EQUATION ==============================================================
	auto eqn = eq_t{phy::make_fluid("air", "ideal")};

	// ===== MESH ==================================================================
	Mesh<ND> mesh(args.level, vect<ND>{LX, LY});
	mesh.build_uniform();

	// ===== SOLVER ================================================================
	Solver<eq_t> solver(eqn, mesh);
	solver.set_limiter("barth_jespersen");
	solver.set_convect("hllc");
	solver.set_indicator("density_gradient");
	solver.set_initial([](const vect<ND> &x) {
		return x[0] + 0.5 * LX < shock_x(x[1] + 0.5 * LY, 0.0) ? W_post_shock() : W_pre_shock();
	});

	// ----- boundary conditions --------------------------
	// BC left: supersonic inflow behind the shock;
	// BC right: outflow
	solver.set_domain_bc(X_NEG, phy::bc::prescribed<eq_t>(W_post_shock()));
	solver.set_domain_bc(X_POS, "outflow");

	// BC bottom: inflow ahead of the wall, reflecting on it.
	BC<eq_t> bottom;
	bottom.open = [wall = phy::bc::reflective<eq_t>()](const eq_t::prim_t &W,
	                                                   const vect<ND> &n,
	                                                   const vect<ND> &x,
	                                                   scalar t) {
		return x[0] + 0.5 * LX < X_WALL ? W_post_shock() : wall.open(W, n, x, t);
	};
	solver.set_domain_bc(Y_NEG, bottom);

	// BC top: the exact moving shock.
	solver.set_domain_bc(Y_POS,
	                     phy::bc::prescribed<eq_t>(std::function<eq_t::prim_t(const vect<ND> &, scalar)>(
	                         [](const vect<ND> &x, scalar t) {
		                         return x[0] + 0.5 * LX < shock_x(LY, t) ? W_post_shock() : W_pre_shock();
	                         })));

	// ----- initial conditions ---------------------------
	solver.adapt_to_initial(REFINE_TOL, COARSEN_TOL);

	// ===== DRIVER ================================================================
	Driver driver(solver);
	driver.simulation_name  = args.name;
	driver.results_out_dir  = args.out;
	driver.cfl              = CFL;
	driver.end_time         = T_END;
	driver.max_time_steps   = 1000000;
	driver.print_interval   = 200;
	driver.dt_write         = T_END / N_FRAMES;
	driver.acti_cell_travel = args.travel;

	driver.set_adapt(args.interval, REFINE_TOL, COARSEN_TOL);
	driver.set_writer("htg");
	driver.set_evolve("acti");

	// ----- observers ------------------------------------
	driver.add_value_observer("leaves");
	driver.add_field_observer("acti_level");

	// ----------------------------------------------------
	driver.run();    // RUN THE SIMULATION
	// ----------------------------------------------------

	// ===== REPORT ================================================================
	spdlog::info("double Mach reflection, h = 1/{}, t = {:.4f}", 1 << args.level, driver.time);
	return 0;
}
