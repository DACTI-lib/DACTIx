// ----------------------------------------------------------------------------
// Entropy spot in two dimensions: AMR + ACTI against an exact solution
//
// A Gaussian spot of light gas, density 0.5 at its centre in a stream of
// density 8, carried obliquely across a periodic box at uniform pressure: an
// exact solution of the Euler equations, the density advected unchanged. The
// mesh follows the spot, graded from the finest level L down to L - 6, so the
// mesh levels set ACTI's time levels. One run of the case in entropy_wave.hpp;
// the convergence study over levels and runs is entropy_wave_study.cpp.
//
//   --level=<n>      finest level, h = 1/2^n; default 8, at least 7
//   --run=<name>     acti (default): ACTI on the graded mesh; amr: a global
//                    step on it; uniform: a global step on the uniform mesh at
//                    the level; acti_nosync: ACTI without the gradient
//                    synchronisation
//
// Writes htg frames entropy_wave[_L<level>][_<run>]_NNNN.htg to
// example/entropy_wave/out, the level and run in the name only off their
// defaults, with each cell's ACTI time level; reports the drift of the totals
// the periodic box conserves. The error against the exact solution is the
// study's.
// ----------------------------------------------------------------------------

#include "entropy_wave.hpp"
#include "driver/verify.hpp"
#include "options.hpp"

using namespace entropy_wave;

namespace {
	// ===== numerical setup =======================================================
	constexpr int LEVEL    = 8;
	constexpr int N_FRAMES = 10;

	// ===== command line args =====================================================
	struct Args {
		int level       = LEVEL;
		std::string run = "acti";
		std::string name;    // entropy_wave[_L<level>][_<run>], off the defaults
		std::string out;     // example/entropy_wave/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("level", a.level);
		opt.get("run", a.run, {"acti", "amr", "uniform", "acti_nosync"});
		opt.done();
		if (a.level <= DEPTH) {
			spdlog::error("--level must be above {}: the coarsest level L - {} must be at least 1", DEPTH, DEPTH);
			std::exit(1);
		}

		a.name = opt.name + example::tag("L", a.level, LEVEL) + example::tag("", a.run, std::string("acti"));
		a.out  = opt.out;
		return a;
	}

	Run run_of(const std::string &name) {
		for (Run r: {Run::uniform, Run::amr, Run::acti, Run::acti_nosync})
			if (name == run_name(r)) return r;
		return Run::acti;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv);
	const Run run   = run_of(args.run);

	// ===== EQUATION ==============================================================
	auto eqn = eq_t{gas()};

	// ===== MESH ==================================================================
	Mesh<ND> mesh(args.level, BOX_L);
	build_mesh(mesh);

	// ===== SOLVER ================================================================
	Solver<eq_t> solver(eqn, mesh);
	setup_solver(solver, run);    // the exact solution at t = 0, the graded mesh on it

	// ===== DRIVER ================================================================
	Driver driver(solver);
	driver.simulation_name = args.name;
	driver.results_out_dir = args.out;
	driver.print_interval  = 200;
	driver.dt_write        = T_END / N_FRAMES;
	setup_driver(driver, run);

	// ----- observers ------------------------------------
	driver.add_field_observer("acti_level");
	driver.add_value_observer("leaves");

	driver::verify::Conservation<eq_t> conservation(solver);
	driver.on_step  = [&](scalar t, int) { conservation.record(solver, t); };
	driver.on_adapt = [&]() { conservation.after_adapt(solver); };

	// ----------------------------------------------------
	driver.run();    // RUN THE SIMULATION
	// ----------------------------------------------------

	// ===== REPORT ================================================================
	spdlog::info("entropy spot, {} at level {} (h = 1/{}), t = {:.4f}, {} cells",
	             args.run,
	             args.level,
	             1 << args.level,
	             driver.time,
	             mesh.num_active_leaves());
	spdlog::info("  largest drift of mass, momentum and energy: {:.1e}; by the adapts alone {:.1e}",
	             conservation.worst().max(),
	             conservation.by_adapts().max());
	return 0;
}
