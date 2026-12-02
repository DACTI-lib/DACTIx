// ----------------------------------------------------------------------------
// A shock in water striking a water/air interface, one dimension, on either
// two-phase model: adapted (the case proper, ~320 cells against the 512 uniform
// ones it replaces, every error at or under 0.01 %) or held on a uniform mesh,
// where the scheme's own behaviour can be measured without adaptation in the
// way.
//
//   --model=<5|6>      Allaire's five-equation model (default) or the
//                      six-equation model with stiff pressure relaxation
//   --uniform          a uniform mesh instead of the adapted one
//   --level=<n>        the refinement cap, default 13 (8192 cells if uniform);
//                      with --uniform, cells = 2^n, default 9 (512)
//   --evolve=<name>    muscl_hancock (default), acti, ssprk2, forward_euler. DO
//                      NOT run multi6 on ssprk2 or forward_euler: both are wrong
//                      by orders of magnitude on it, on any mesh
//
// Writes csv frames <name>_NNNN.csv, one profile per frame with alpha, both
// partial densities, multi6's two phasic pressures, the mesh level and, under
// ACTI, the time level, to example/shock_tube_multi/out, the name
// shock_tube_multi[_m6][_uniform][_L<level>][_<evolve>], each part only off its
// default; reports against the exact answer.
// ----------------------------------------------------------------------------

#include "options.hpp"
#include "shock_tube_multi_report.hpp"

using namespace shock_tube_multi;

namespace {
	// ===== command line args =====================================================
	struct Args {
		int model          = 5;
		bool uniform       = false;
		int level          = AMR_LEVEL;    // UNI_LEVEL with --uniform
		std::string evolve = EVOLVE;
		std::string name;    // shock_tube_multi[_m6][_uniform][_L<level>][_<evolve>], off the defaults
		std::string out;     // example/shock_tube_multi/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("model", a.model, {5, 6});
		opt.get("uniform", a.uniform);
		const int level0 = a.uniform ? UNI_LEVEL : AMR_LEVEL;
		a.level          = level0;
		opt.get("level", a.level);
		opt.get("evolve", a.evolve);
		opt.done();

		a.name = opt.name + example::tag("m", a.model, 5) + (a.uniform ? "_uniform" : "") + example::tag("L", a.level, level0) +
		         example::tag("", a.evolve, std::string(EVOLVE));
		a.out = opt.out;
		return a;
	}

	// ===== the case, on either model =============================================
	template<typename EQ>
	int run(const Args &args) {
		// ===== MESH ==================================================================
		// adapted, it is built uniform at the cap: the first adapt coarsens the flat
		// regions away and later ones refine back where the waves arrive
		Mesh<ND> mesh(args.level, BOX_L);
		mesh.build_uniform();

		// ===== EQUATION ==============================================================
		auto eqn           = EQ{water(), air()};
		eqn.viscous_on     = false;
		eqn.compression_on = true;
		if constexpr (is_multi6<EQ>) eqn.relax_on = true;

		// ===== SOLVER ================================================================
		Solver<EQ> solver(eqn, mesh);
		configure(solver);

		// ===== DRIVER ================================================================
		Driver driver(solver);
		driver.simulation_name = args.name;
		driver.results_out_dir = args.out;
		driver.cfl             = CFL;
		driver.end_time        = T_END;
		driver.max_time_steps  = 400000;
		driver.print_interval  = 200;
		// on flow time: it also caps dt on each write time, which changes the
		// answer at the finest uniform levels
		driver.dt_write = T_END / static_cast<scalar>(N_FRAMES);

		if (!args.uniform) driver.set_adapt(ADAPT_INTERVAL, REFINE_TOL, COARSEN_TOL);
		driver.set_writer("csv");
		driver.set_evolve(args.evolve);

		// ----- observers ------------------------------------
		add_observers(driver);
		driver.add_field_observer(
		    {"level", [&mesh](size_t i, const auto &, const auto &) { return static_cast<scalar>(mesh.tree[static_cast<idtype>(i)].level); }});
		if (args.evolve == "acti") driver.add_field_observer("acti_level");

		// ----------------------------------------------------
		driver.run();    // RUN THE SIMULATION
		// ----------------------------------------------------

		// ===== REPORT ================================================================
		spdlog::info("multi{}, {} level {} ({} cells{}), evolve {}",
		             args.model,
		             args.uniform ? "uniform" : "adapted to",
		             args.level,
		             1 << args.level,
		             args.uniform ? "" : " if uniform",
		             args.evolve);
		report_exact();
		report_measured(solver, driver.time);
		if (args.evolve == "acti") report_acti(solver);
		return 0;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv);
	return args.model == 6 ? run<phy::Multi6<ND>>(args) : run<phy::Multi5<ND>>(args);
}
