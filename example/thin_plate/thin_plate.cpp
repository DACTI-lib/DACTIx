// ----------------------------------------------------------------------------
// Supersonic flow over an infinitely thin flat plate -- Cl and Cd against
// shock-expansion theory. One run of the case in thin_plate.hpp, serial or over
// MPI (mpirun -n <ranks>); the convergence and ACTI studies are
// thin_plate_study.cpp.
//
//   --level=<n>      finest mesh level, default 8 (chord / h = 128)
//   --alpha=<deg>    angle of attack, default 30
//   --evolve=<name>  muscl_hancock (default), acti, ssprk2
//   --travel=<c>     ACTI: finest cells a wave may cross per step
//                    (Driver::acti_cell_travel); default the library's 3
//
// Writes frames thin_plate[_L<level>][_alpha<a>][_<evolve>][_travel<c>][_mpi]_NNNN
// (htg serial, vtu pieces over MPI) to example/thin_plate/out, each part only
// off its default, with Cl, Cd and, under ACTI, the time level; reports the
// exact answer.
// ----------------------------------------------------------------------------

#include "thin_plate.hpp"
#include "options.hpp"
#include "thin_plate_analytical.hpp"

using namespace thin_plate;

namespace {
	constexpr int N_FRAMES = 20;

	// ===== command line args =====================================================
	struct Args {
		int level          = LEVEL;
		scalar alpha       = ALPHA;
		std::string evolve = EVOLVE;
		scalar travel      = TRAVEL;
		std::string name;    // thin_plate[_L<level>][_alpha<a>][_<evolve>][_travel<c>][_mpi], off the defaults
		std::string out;     // example/thin_plate/out
	};

	Args parse(int argc, char **argv, bool distributed) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("level", a.level);
		opt.get("alpha", a.alpha);
		opt.get("evolve", a.evolve);
		opt.get("travel", a.travel);
		opt.done();

		a.name = opt.name + example::tag("L", a.level, LEVEL) + example::tag("alpha", a.alpha, ALPHA) +
		         example::tag("", a.evolve, std::string(EVOLVE)) + example::tag("travel", a.travel, TRAVEL) + (distributed ? "_mpi" : "");
		a.out = opt.out;
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	parallel::MPISession mpi(argc, argv);
	const bool distributed = mpi.comm.size > 1;

	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv, distributed);

	// ===== MESH ==================================================================
	Mesh<ND> mesh(args.level, L, mpi.comm);

	// ===== EQUATION ==============================================================
	auto eqn = eq_t{phy::make_fluid("air", "ideal")};

	// ===== SOLVER ================================================================
	Solver<eq_t> solver(eqn, with_plate(mesh, args.alpha));
	configure(solver);

	// ===== DRIVER ================================================================
	Driver driver(solver);
	driver.simulation_name  = args.name;
	driver.results_out_dir  = args.out;
	driver.cfl              = CFL;
	driver.end_time         = T_END;
	driver.max_time_steps   = 10000000;
	driver.print_interval   = 500;
	driver.dt_write         = T_END / static_cast<scalar>(N_FRAMES);
	driver.acti_cell_travel = args.travel;

	driver.set_writer(distributed ? "vtu" : "htg");    // htg has no parallel form
	driver.set_evolve(args.evolve);
	driver.set_adapt(ADAPT_INTERVAL, REFINE_TOL, COARSEN_TOL);

	// ----- observers ------------------------------------
	driver.add_value_observer("leaves");
	driver.add_value_observer(driver::observer::lift_coefficient(eqn, Q_REF, CHORD));
	driver.add_value_observer(driver::observer::drag_coefficient(eqn, Q_REF, CHORD));
	if (args.evolve == "acti") driver.add_field_observer("acti_level");

	// ----------------------------------------------------
	driver.run();    // RUN THE SIMULATION
	// ----------------------------------------------------

	// ===== REPORT ================================================================
	if (mpi.comm.is_rank0()) report_exact(args.alpha);
	return 0;
}
