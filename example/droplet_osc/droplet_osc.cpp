// ----------------------------------------------------------------------------
// An oscillating droplet -- the mode-2 capillary oscillation, two dimensions
//
// A droplet deformed into r(theta) = R (1 + eps cos 2 theta) rings about the
// circle at the mode-2 capillary frequency, on a mesh adapted to its interface.
// Scored against closed form (period, peak kinetic energy) and against zero
// (amplitude decay, centroid); droplet_osc_report.hpp has the measurements.
//
//   --level=<n>      finest level, h = 2/2^n; default 8 (32 cells per radius)
//   --evolve=<name>  acti (default), muscl_hancock
//   --travel=<x>     ACTI: finest cells the fastest wave may cross per reference
//                    step (Driver::acti_cell_travel); default 8
//   --interval=<n>   steps between adapts; default 20
//
// Writes htg frames droplet_osc[_L<level>][_<evolve>][_travel<x>]_NNNN.htg and
// the history <name>_history.csv to example/droplet_osc/out, the level, evolve
// and travel in the name only off their defaults. The frames carry alpha, the
// curvature kappa and, under ACTI, each cell's time level.
// ----------------------------------------------------------------------------

#include "driver.hpp"
#include "droplet_osc_report.hpp"
#include "options.hpp"

using namespace dacti;

namespace {
	// ===== physics ===============================================================
	constexpr int ND = 2;

	using eq_t   = phy::Multi5<ND>;
	using prim_t = eq_t::prim_t;

	// the two fluids, inviscid: the old solver's oscDrop constants
	inline phy::Fluid liquid() {
		phy::Fluid f = phy::make_fluid("water", "stiff");
		f.gamma      = 4.0;
		f.p_inf      = 999.0;
		f.R          = 1.0;
		f.visc0      = 0.0;
		f.cond0      = 0.0;
		return f;
	}

	inline phy::Fluid gas() {
		phy::Fluid f = phy::make_fluid("air", "stiff");
		f.gamma      = 2.0;
		f.p_inf      = 0.0;
		f.R          = 1.0;
		f.visc0      = 0.0;
		f.cond0      = 0.0;
		return f;
	}

	constexpr scalar SIGMA = 0.1;    // surface tension coefficient

	// ===== case setup ============================================================
	// [-1, 1]^2, the droplet at the centre: liquid inside, gas outside, at rest,
	// the interior raised by the Laplace jump of the equal-area circle so that
	// only the mode-2 part of the curvature drives anything. The run lasts
	// N_PERIOD periods of the mode.
	// =============================================================================
	constexpr scalar BOX_L    = 2.0;
	constexpr scalar R        = 0.25;    // unperturbed radius
	constexpr scalar EPS      = 0.10;    // mode-2 amplitude
	constexpr scalar RHO_L    = 1.0;     // droplet
	constexpr scalar RHO_G    = 0.05;    // ambient
	constexpr scalar P_AMB    = 1.0;
	constexpr scalar IC_WIDTH = 1.5;    // initial interface width, in finest cells
	constexpr scalar N_PERIOD = 3.0;

	const droplet_osc::Droplet DROPLET{R, RHO_L, RHO_G, SIGMA, EPS};

	// a tanh profile of the given width across r = R (1 + EPS cos 2 theta)
	inline prim_t W_initial(const vect<ND> &x, scalar width) {
		const scalar r  = std::sqrt(x[0] * x[0] + x[1] * x[1]);
		const scalar rs = R * (1.0 + EPS * std::cos(2.0 * std::atan2(x[1], x[0])));
		const scalar a  = 0.5 * (1.0 - std::tanh((r - rs) / width));
		return prim_t::make(a, RHO_L, RHO_G, {0.0, 0.0}, P_AMB + a * SIGMA / DROPLET.eq_radius());
	}

	// ===== numerical setup =======================================================
	constexpr int LEVEL          = 8;
	constexpr scalar CFL         = 0.4;
	constexpr int ADAPT_INTERVAL = 20;
	constexpr scalar REFINE_TOL  = 0.012;
	constexpr scalar COARSEN_TOL = 0.004;
	constexpr int N_FRAMES       = 24;    // eight per period
	constexpr int SAMPLE_EVERY   = 20;    // steps between history samples
	constexpr scalar TRAVEL      = 8.0;
	constexpr const char *EVOLVE = "acti";

	// ----- refinement: the interface band and the mode's own flow ----------------
	// h |grad alpha| puts the whole band on the finest level at any depth; the
	// velocity sensor is scaled by the capillary velocity, not |u| + c, which the
	// liquid's sound speed makes blind
	inline scheme::indicator_t<eq_t> refine_indicator() {
		using namespace scheme::indicator;
		const scalar u_cap = std::sqrt(SIGMA / (RHO_L * R));
		return max_of<eq_t>({volume_fraction_gradient<eq_t>(), velocity_gradient<eq_t>(u_cap)});
	}

	// ===== command line args =====================================================
	struct Args {
		int level          = LEVEL;
		std::string evolve = EVOLVE;
		scalar travel      = TRAVEL;
		int interval       = ADAPT_INTERVAL;
		std::string name;    // droplet_osc[_L<level>][_<evolve>][_travel<x>], off the defaults
		std::string out;     // example/droplet_osc/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("level", a.level);
		opt.get("evolve", a.evolve, {"acti", "muscl_hancock"});
		opt.get("travel", a.travel);
		opt.get("interval", a.interval);
		opt.done();

		a.name = opt.name + example::tag("L", a.level, LEVEL) + example::tag("", a.evolve, std::string(EVOLVE)) +
		         example::tag("travel", a.travel, TRAVEL);
		a.out = opt.out;
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv);

	// ===== EQUATION ==============================================================
	auto eqn            = eq_t{liquid(), gas()};
	eqn.surface_tension = SIGMA;
	eqn.viscous_on      = false;    // the exact answer has no decay in it

	// ===== MESH ==================================================================
	Mesh<ND> mesh(args.level, BOX_L);
	mesh.build_uniform();    // the first adapt coarsens away from the interface

	// ===== SOLVER ================================================================
	const scalar width = IC_WIDTH * BOX_L / (1 << args.level);

	Solver<eq_t> solver(eqn, mesh);
	solver.set_limiter("barth_jespersen");
	solver.set_convect("hllc");
	solver.set_indicator(refine_indicator());
	solver.set_initial([width](const vect<ND> &x) { return W_initial(x, width); });

	// ----- boundary conditions --------------------------
	// four radii from the droplet the mode's flow has fallen off as r^-3: the
	// boundaries only have to avoid reflecting
	solver.set_domain_bc({X_NEG, X_POS, Y_NEG, Y_POS}, "outflow");

	// ===== DRIVER ================================================================
	const scalar t_end = N_PERIOD * DROPLET.period();

	Driver driver(solver);
	driver.simulation_name  = args.name;
	driver.results_out_dir  = args.out;
	driver.cfl              = CFL;
	driver.end_time         = t_end;
	driver.max_time_steps   = 2000000;
	driver.print_interval   = 2000;
	driver.dt_write         = t_end / N_FRAMES;
	driver.acti_cell_travel = args.travel;

	driver.set_adapt(args.interval, REFINE_TOL, COARSEN_TOL);
	driver.set_writer("htg");
	driver.set_evolve(args.evolve);

	// ----- observers ------------------------------------
	driver.add_field_observer({"alpha", [](size_t, const eq_t::prim_t &W, const eq_t &) { return W.a(); }});
	driver.add_field_observer({"kappa", [&solver](size_t i, const eq_t::prim_t &, const eq_t &) {
		                           const auto k = solver.kappa_view();
		                           return k.empty() ? 0.0 : k[i];
	                           }});
	if (args.evolve == "acti") driver.add_field_observer("acti_level");

	// the history the period and decay are read off, denser than the frames
	std::vector<droplet_osc::Sample> history;
	driver.on_step = [&](scalar t, int it) {
		if (it == 1 || it % SAMPLE_EVERY == 0) history.push_back(droplet_osc::sample(solver, t, DROPLET));
	};

	// ----------------------------------------------------
	driver.run();    // RUN THE SIMULATION
	// ----------------------------------------------------

	// ===== REPORT ================================================================
	droplet_osc::write_history(args.out + "/" + args.name + "_history.csv", history);
	droplet_osc::report_mesh(mesh, args.level);
	droplet_osc::report_exact(DROPLET);
	droplet_osc::report_measured(history, droplet_osc::fit_history(history), DROPLET, width);
	return 0;
}
