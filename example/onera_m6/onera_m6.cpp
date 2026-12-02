// ----------------------------------------------------------------------------
// ONERA M6 wing, inviscid, at M = 0.8395 and alpha = 3.06 deg: CL, CD and the
// surface pressure at the seven measured span stations. Serial or over MPI.
//
//   --level=<n>      finest mesh level, default 9 (h = 8 / 2^n, root chord / 52)
//   --t-end=<t>      flow time in root chords travelled, default 20
//   --evolve=<name>  muscl_hancock (default), acti, ssprk2
//   --adapt=<n>      adapt every n steps (0: the object-refined mesh stays), default 0
//   --indicator=<s>  what an adapting mesh follows, default pressure_gradient: the
//                    shock and the leading edge, not the density sheet the wall sheds
//   --recut=<x>      distributed, adapting: the cells stay on their ranks while the
//                    fullest rank holds no more than x times the mean work, and
//                    the curve is cut afresh beyond; default 1.05, 1: at every adapt
//   --out=<dir>      the run's directory, default
//                    example/onera_m6/out/onera_m6[_L<level>][_<evolve>][_a<adapt>][_mpi],
//                    each part only off its default
//   --steps=<n>      a timed run for the scaling study: n steps without output, one
//                    record in the log and in <out>/timing.csv, a line per rank
//                    in <out>/timing_ranks.csv (driver/profile.hpp), and then
//                    one frame of the state it ended in
//   --warmup=<n>     steps of a timed run left out of the measurement, default 10
//   --repeat=<k>     which repeat of the run this is, for the record; default 1
//   --monitor=<n>    every n steps, a line in the log for the extreme states and
//                    the wall cell densest against its image point; default 0, none
//
// Writes into the run's directory the frames onera_m6_NNNN.htg (serial) or .pvtu
// with a .vtu piece per rank (MPI), with the Mach number, Cp and, under ACTI, the
// time level, and the surface pressure at the stations, cp_stations.csv.
// ----------------------------------------------------------------------------

#include "driver.hpp"
#include "driver/profile.hpp"
#include "onera_m6_report.hpp"
#include "options.hpp"

using namespace dacti;

namespace {
	// ===== physics ===============================================================
	constexpr int ND = 3;

	using eq_t   = phy::Euler<ND>;
	using prim_t = eq_t::prim_t;

	// the free stream: rho = 1, c = 1
	constexpr scalar GAMMA = 1.4;
	constexpr scalar RHO   = 1.0;
	constexpr scalar P_INF = RHO / GAMMA;
	constexpr scalar MACH  = 0.8395;
	constexpr scalar ALPHA = 3.06 * PI / 180.0;    // the free stream turns through it in the x-z plane

	// ===== case setup ============================================================
	// The wing of onera_m6.stl (x downstream, y along the span, z up, the root
	// leading edge at the origin) in a 16 x 8 x 16 box, about 20 root chords
	// across. The mesh is centred on the origin, so the wing is shifted onto the
	// -y face, the symmetry plane, dipping a hair through it so that no vertex of
	// the root cap lies exactly on a mesh face.
	// =============================================================================
	constexpr scalar LX = 16.0, LY = 8.0, LZ = 16.0;

	constexpr scalar SPAN   = 1.1963;     // semi-span b
	constexpr scalar C_ROOT = 0.80611;    // from the MAC 0.64607 and the taper 0.562
	constexpr scalar C_TIP  = 0.45303;
	constexpr scalar S_REF  = 0.5 * SPAN * (C_ROOT + C_TIP);    // half-wing planform area

	const onera_m6::Wing WING{SPAN, C_ROOT, C_TIP, 0.57735026918962576 /* tan 30 deg, the leading-edge sweep */, {-0.5, -0.5 * LY - 1e-6, 0.0}};

	// ===== numerical setup =======================================================
	constexpr int LEVEL          = 9;
	constexpr scalar CFL         = 0.4;
	constexpr scalar T_END       = 20.0;    // in root chords travelled
	constexpr scalar DT_WRITE    = 2.0;     // in root chords travelled
	constexpr scalar REFINE_TOL  = 0.05;    // when adapting
	constexpr scalar COARSEN_TOL = 0.01;
	constexpr const char *EVOLVE = "muscl_hancock";

	// ===== command line args =====================================================
	struct Args {
		int level             = LEVEL;
		scalar t_end          = T_END;
		std::string evolve    = EVOLVE;
		int adapt             = 0;
		std::string indicator = "pressure_gradient";
		scalar recut          = 1.05;
		int steps             = 0;    // > 0: a timed run
		int warmup            = 10;
		int repeat            = 1;
		int monitor           = 0;    // > 0: log the extreme states every so many steps
		std::string name;             // onera_m6, the frames' name
		std::string out;              // the run's directory
	};

	Args parse(int argc, char **argv, bool distributed) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("level", a.level);
		opt.get("t-end", a.t_end);
		opt.get("evolve", a.evolve);
		opt.get("adapt", a.adapt);
		opt.get("indicator", a.indicator);
		opt.get("recut", a.recut);
		opt.get("out", a.out);
		opt.get("steps", a.steps);
		opt.get("warmup", a.warmup);
		opt.get("repeat", a.repeat);
		opt.get("monitor", a.monitor);
		opt.done();

		// every run in a directory of its own, as the job scripts lay them out
		a.name = opt.name;
		if (a.out.empty())
			a.out = opt.out + "/" + opt.name + example::tag("L", a.level, LEVEL) + example::tag("", a.evolve, std::string(EVOLVE)) +
			        example::tag("a", a.adapt, 0) + (distributed ? "_mpi" : "");
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	parallel::MPISession mpi(argc, argv);
	const bool distributed = mpi.comm.size > 1;

	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv, distributed);
	if (mpi.comm.is_rank0()) std::filesystem::create_directories(args.out);
	spdlog::info("onera_m6 | build commit {}", driver::profile::build_commit());    // the job scripts put it into the run's manifest

	const scalar u_inf = MACH;    // c = 1
	const scalar q_inf = 0.5 * RHO * u_inf * u_inf;

	// ===== EQUATION ==============================================================
	auto eqn = eq_t{phy::make_fluid("air", "ideal")};

	// ===== MESH ==================================================================
	const double t_mesh0 = parallel::mpi_clock();
	Mesh<ND> mesh(args.level, {LX, LY, LZ}, mpi.comm);
	const int wing = mesh.add_object(mesh::Object("example/onera_m6/onera_m6.stl", {.offset = WING.offset}));
	mesh.build();
	if (mesh.slice) mesh.slice->recut_beyond = args.recut;
	const double mesh_time = parallel::mpi_clock() - t_mesh0;    // this rank's; the record takes the slowest

	// ===== SOLVER ================================================================
	// the wing stays on the grid and the free stream turns through alpha
	const eq_t::prim_t W_inf = eq_t::prim_t::make(RHO, {u_inf * std::cos(ALPHA), 0.0, u_inf * std::sin(ALPHA)}, P_INF);

	Solver<eq_t> solver(eqn, mesh);
	solver.set_initial([W_inf](const vect<ND> &) { return W_inf; });
	solver.set_limiter("venkatakrishnan");
	solver.set_convect("hllc");
	solver.set_indicator(args.indicator);

	// ----- boundary conditions --------------------------
	solver.set_domain_bc({X_NEG, Y_POS, Z_NEG, Z_POS}, phy::bc::prescribed<eq_t>(W_inf));
	solver.set_domain_bc(X_POS, phy::bc::far_field<eq_t>(P_INF));
	solver.set_domain_bc(Y_NEG, "reflective");    // the symmetry plane at the root
	solver.set_object_bc(wing, "free_slip");

	// ===== DRIVER ================================================================
	const scalar t_ref = C_ROOT / u_inf;

	Driver driver(solver);
	driver.simulation_name = args.name;
	driver.results_out_dir = args.out;
	driver.cfl             = CFL;
	driver.end_time        = args.t_end * t_ref;
	driver.max_time_steps  = 100000000;
	driver.print_interval  = 100;
	driver.dt_write        = DT_WRITE * t_ref;

	driver.set_writer(distributed ? "vtu" : "htg");
	driver.set_evolve(args.evolve);
	if (args.adapt > 0) driver.set_adapt(args.adapt, REFINE_TOL, COARSEN_TOL);

	// ----- observers ------------------------------------
	// lift and drag on the wind axes, from the body-axis pressure force
	const auto cx = driver::observer::pressure_force<eq_t>("Cx", q_inf, S_REF, X).fn;
	const auto cz = driver::observer::pressure_force<eq_t>("Cz", q_inf, S_REF, Z).fn;
	driver.add_value_observer({"CL", [=](const Solver<eq_t> &s) { return cz(s) * std::cos(ALPHA) - cx(s) * std::sin(ALPHA); }});
	driver.add_value_observer({"CD", [=](const Solver<eq_t> &s) { return cx(s) * std::cos(ALPHA) + cz(s) * std::sin(ALPHA); }});
	driver.add_value_observer("leaves");

	if (args.monitor > 0)
		driver.on_step = [&solver, every = args.monitor](scalar t, int it) {
			if (it % every == 0) onera_m6::monitor(solver, t, it);
		};

	driver.add_field_observer("mach");
	if (args.evolve == "acti") driver.add_field_observer("acti_level");
	driver.add_field_observer({"cp", [q_inf](size_t, const eq_t::prim_t &W, const eq_t &) { return (W.p() - P_INF) / q_inf; }});

	if (args.steps <= 0) {
		// ----------------------------------------------------
		driver.run();    // RUN THE SIMULATION
		// ----------------------------------------------------

		// ===== REPORT ================================================================
		onera_m6::write_cp(solver, WING, P_INF, q_inf, args.out + "/cp_stations.csv");
		return 0;
	}

	// ===== a timed run, for the scaling study ====================================
	driver::profile::Timed<eq_t> record(driver, {.steps = args.steps, .warmup = args.warmup});
	record.mesh_time = mesh_time;
	driver.run();
	record.write(args.out,
	             {{"case", "onera_m6"},
	              {"level", std::to_string(args.level)},
	              {"scheme", args.evolve},
	              {"adapt", std::to_string(args.adapt)},
	              {"repeat", std::to_string(args.repeat)}});

	// the state the timed steps ended in, written after the measurement: the
	// mesh, and with vtu each rank's piece, which is the partition
	driver.set_writer(distributed ? "vtu" : "htg");
	driver.write(1, driver.time);
	return 0;
}
