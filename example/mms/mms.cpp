// ----------------------------------------------------------------------------
// Manufactured solution for the compressible Navier-Stokes equations -- one run
// of the case in mms.hpp through the Driver, htg frames and an error history
// every quarter convective time. The studies (convergence, truncation error,
// the frozen graded mesh, the temporal order) are mms_study.cpp.
//
//   --level=<n>        mesh level, default 6 (64 x 64)
//   --times=<x>        convective times L / u0 to run, default 3
//   --evolve=<name>    muscl_hancock (default), acti, ssprk2, forward_euler
//   --mu=<x>           dynamic viscosity [Pa s], default 1
//   --cfl=<x>          default 0.4
//   --speed=<x>        c: the pattern travels at this speed [m/s], default 0
//   --inviscid         Euler: viscous flux off, and the source without it
//   --point            the source at the cell centre rather than its 2 x 2
//                      Gauss average (Case::source_cell)
//   --graded           on the frozen graded mesh
//   --depth=<k>        --graded: coarsest level is finest - k, default 2
//
// Writes htg frames mms[_L<level>][_graded<k>][_mu<x>|_inviscid][_c<speed>]
// [_<evolve>][_cfl<x>][_point]_NNNN.htg, with the error of each field, and the
// error history <name>_history.csv to example/mms/out, each part only off its
// default.
// ----------------------------------------------------------------------------

#include <fstream>

#include "mms.hpp"
#include "mms_report.hpp"
#include "options.hpp"

using namespace mms;

namespace {
	// ===== command line args =====================================================
	struct Args {
		int level          = LEVEL;
		scalar times       = TIMES;
		std::string evolve = EVOLVE;
		scalar mu          = MU;
		scalar cfl         = CFL;
		scalar speed       = 0.0;
		bool inviscid      = false;
		bool point         = false;
		bool graded        = false;
		int depth          = GRADED_DEPTH;
		std::string name;    // see the header
		std::string out;     // example/mms/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("level", a.level);
		opt.get("times", a.times);
		opt.get("evolve", a.evolve);
		opt.get("mu", a.mu);
		opt.get("cfl", a.cfl);
		opt.get("speed", a.speed);
		opt.get("inviscid", a.inviscid);
		opt.get("point", a.point);
		opt.get("graded", a.graded);
		opt.get("depth", a.depth);
		opt.done();
		a.name = opt.name;    // the tags follow in main, from the case
		a.out  = opt.out;
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	Args args = parse(argc, argv);
	Case cs(args.mu, args.speed, args.inviscid);
	if (args.point) cs.quad = 1;
	const Graded g  = args.graded ? Graded{args.depth} : Graded{};
	args.name      += example::tag("L", args.level, LEVEL) + (g.on() ? "_" + g.tag() : "") + cs.tag() + cs.travel_tag() +
	             example::tag("", args.evolve, std::string(EVOLVE)) + example::tag("cfl", args.cfl, CFL) + (args.point ? "_point" : "");

	// ===== MESH ==================================================================
	Mesh<ND> mesh = make_mesh(args.level);

	// ===== EQUATION ==============================================================
	auto eqn = make_equation(cs);

	// ===== SOLVER ================================================================
	Solver<eq_t> solver(eqn, mesh);
	configure(solver, cs);
	freeze_graded(solver, mesh, args.level, g);

	// ===== DRIVER ================================================================
	const scalar dt_sample = cs.t_conv / SAMPLES;

	Driver driver(solver);
	driver.simulation_name = args.name;
	driver.results_out_dir = args.out;
	driver.cfl             = args.cfl;
	driver.end_time        = args.times * cs.t_conv;
	driver.max_time_steps  = 100000000;
	driver.print_interval  = 1000;
	driver.dt_write        = dt_sample;
	driver.set_writer("htg");
	driver.set_evolve(args.evolve);
	if (args.evolve == "acti") driver.acti_max_level = 2 * g.depth + 1;    // dt ~ h^2: two time levels per mesh level

	// ----- observers ------------------------------------
	driver.add_field_observer("acti_level");
	const scalar *clock = &driver.time;
	for (int k = 0; k < 4; k++)
		driver.add_field_observer({std::string("error_") + Error::name[k], [&mesh, &cs, clock, k](size_t idx, const eq_t::prim_t &W, const eq_t &) {
			                           const eq_t::prim_t ex = cs.exact(mesh.cell_center(static_cast<idtype>(idx)), *clock);
			                           return (W[k] - ex[k]) / cs.scale[k];
		                           }});

	// the error every quarter convective time
	struct Sample {
		scalar t;
		Error e;
	};
	std::vector<Sample> history{{0.0, measure(solver, mesh, cs, 0.0)}};
	driver.on_step = [&](scalar t, int) {
		const int k = static_cast<int>(history.size());
		if (std::abs(t - k * dt_sample) > 1e-9 * dt_sample) return;
		history.push_back({t, measure(solver, mesh, cs, t)});
		print_error("mms:", t / cs.t_conv, history.back().e);
	};

	spdlog::info("mms: {}, mu = {} Pa s, c = {} m/s, level {} ({} cells per side){}, {:.1f} convective times, evolve {}",
	             cs.name(),
	             cs.P.mu,
	             cs.P.c,
	             args.level,
	             1 << args.level,
	             g.on() ? ", graded down to level " + std::to_string(args.level - g.depth) : "",
	             args.times,
	             args.evolve);
	const Totals start = verify::totals(solver);
	const Totals net   = net_source(solver, mesh, cs, 0.0);

	// ----------------------------------------------------
	driver.run();    // RUN THE SIMULATION
	// ----------------------------------------------------

	// ===== REPORT ================================================================
	print_conservation(net, drift(verify::totals(solver), start, cs), driver.time / cs.t_conv);
	if (g.on()) print_breakdown(solver, mesh, cs, driver.time, args.level - g.depth, args.level);

	const std::string csv = args.out + "/" + args.name + "_history.csv";
	io::check_path(csv);
	std::ofstream f(csv);
	f << "t,t_conv,l2_rho,l2_u,l2_v,l2_p,linf_rho,linf_u,linf_v,linf_p\n";
	for (const Sample &s: history) {
		f << spdlog::fmt_lib::format("{:.8e},{:.4f}", s.t, s.t / cs.t_conv);
		for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", s.e.l2[k]);
		for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", s.e.linf[k]);
		f << "\n";
	}
	spdlog::info("mms: wrote {}", csv);
	return 0;
}
