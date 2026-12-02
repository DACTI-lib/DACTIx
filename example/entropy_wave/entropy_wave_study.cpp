// ----------------------------------------------------------------------------
// Entropy spot: the convergence study of AMR + ACTI against the exact solution
//
// Four runs of the case in entropy_wave.hpp per finest level L, each to T_END at
// its own CFL step: uniform (global dt, uniform mesh at L), amr (global dt on the
// graded mesh, adapting at ACTI's flow times so both adapt equally often), acti,
// and acti_nosync (without the gradient synchronisation). Every run is measured
// against the exact solution and tracks the totals the periodic box conserves.
//
//   --levels=<lo>,<hi>   finest mesh levels to run, default 7,9
//
// Results go to example/entropy_wave/out: <TAG>.csv with a row per level and
// run, and under <TAG>/level<n>/ the initial and final state of each run with
// its error_rho and acti_level fields, <run>_0000.htg and <run>_0001.htg, and
// its drift of the four totals after every step, <run>_history.csv.
// ----------------------------------------------------------------------------

#include <chrono>
#include <fstream>

#include "driver/verify.hpp"
#include "entropy_wave.hpp"
#include "options.hpp"

using namespace entropy_wave;

namespace {
	namespace verify = driver::verify;

	constexpr int LEVEL_LO = 7;    // L - DEPTH >= 1: a periodic box needs two cells per side
	constexpr int LEVEL_HI = 9;

	const std::string TAG = "amr6_follow_tol1.2-0.12_grade3_travel32_spot_rho0.5-8";    // names the parameters

	// ===== error against the exact solution ======================================
	// The density error over the spot's depth; volume-weighted L1 and L2 and
	// L-infinity, the norm that sees a level interface (a defect on a curve weighs
	// O(h) less in an integral norm).
	// =============================================================================
	scalar error_of(const Solver<eq_t> &solver, idtype c, scalar t) {
		return (solver.W_arr[c].rho() - rho_exact(solver.mesh.cell_center(c), t)) / AMP;
	}

	struct Error {
		scalar l1 = 0.0, l2 = 0.0, linf = 0.0;
		int linf_mesh_level = 0;     // of the L-infinity cell
		int linf_time_level = 0;     // ... and its time level, 0 for global dt
		vect<ND> linf_at    = {};    // ... and its centre
	};

	// levels: the ACTI time level of each cell (empty under global dt)
	Error measure(const Solver<eq_t> &solver, scalar t, const std::vector<int> &levels) {
		const auto n   = verify::norms(solver, [&](idtype c) { return error_of(solver, c, t); });
		const idtype c = n.linf_cell;
		return {n.l1, n.l2, n.linf, solver.mesh.tree[c].level, levels.empty() ? 0 : levels[c], solver.mesh.cell_center(c)};
	}

	// ----- the fields every run writes: the error, and the time levels -----------
	// The time levels are the last full step's, which the driver keeps; 0 under a
	// global step (the library's acti_level field writes -1 there).
	void add_observers(Driver<eq_t> &driver, const Solver<eq_t> &solver) {
		const scalar *clock = &driver.time;
		driver.add_field_observer({"error_rho", [&solver, clock](size_t i, const eq_t::prim_t &, const eq_t &) {
			                           return error_of(solver, static_cast<idtype>(i), *clock);
		                           }});
		driver.add_field_observer({"acti_level", [&levels = driver.acti_levels](size_t i, const eq_t::prim_t &, const eq_t &) {
			                           return levels.empty() ? 0.0 : static_cast<scalar>(levels[i]);
		                           }});
	}

	// ===== what one run measured ==================================================
	// Cost is counted in cell updates: a cell on time level l is integrated 2^l
	// times per ACTI step, and every cell once per global step.
	// =============================================================================
	using Drift = verify::conv_drift_t<eq_t>;

	struct Result {
		Error e;
		int steps    = 0;
		int adapts   = 0;
		int t_levels = 1;               // most time levels in any step
		long cells   = 0;               // active cells at the end
		scalar work  = 0.0;             // cell updates
		Drift drift_max;                // worst step of the run, per total
		Drift drift_end;                // at T_END
		Drift drift_adapt;              // what the adapts alone moved, summed over the run
		double wall = 0.0;              // [s]
		std::vector<scalar> adapt_t;    // flow times it adapted at
	};

	// ===== one run ===============================================================
	// To T_END by the library's Driver, which writes the initial and the final
	// state, <run>_0000.htg and <run>_0001.htg in dir; the drift of the totals
	// after every step goes beside them, <run>_history.csv. adapt_at: adapt at
	// these flow times rather than after every step.
	// =============================================================================
	Result advance(int level, Run run, const std::string &dir, const std::vector<scalar> &adapt_at = {}) {
		Mesh<ND> mesh(level, BOX_L);
		build_mesh(mesh);

		auto eqn = eq_t{gas()};
		Solver<eq_t> solver(eqn, mesh);
		setup_solver(solver, run);

		Driver<eq_t> driver(solver);
		driver.simulation_name = run_name(run);
		driver.results_out_dir = dir;
		driver.print_interval  = 1 << 30;
		driver.dt_write        = T_END;    // the initial and the final state only
		setup_driver(driver, run);
		driver.adapt_times = adapt_at;

		Result r;
		verify::Conservation<eq_t> conservation(solver);    // after the initial coarsening, which re-samples

		driver.on_step = [&](scalar t, int) {
			r.steps++;
			r.work += verify::cell_updates(solver, acti(run));
			if (acti(run)) r.t_levels = std::max(r.t_levels, verify::time_levels(solver.acti_level_arr));
			conservation.record(solver, t);
		};
		driver.on_adapt = [&]() {
			conservation.after_adapt(solver);
			r.adapt_t.push_back(driver.time);
			r.adapts++;
		};
		add_observers(driver, solver);

		const auto t0 = std::chrono::steady_clock::now();
		driver.run();
		r.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

		r.drift_max   = conservation.worst();
		r.drift_end   = conservation.last();
		r.drift_adapt = conservation.by_adapts();
		r.e           = measure(solver, driver.time, driver.acti_levels);
		r.cells       = mesh.num_active_leaves();
		conservation.write_history(dir + "/" + run_name(run) + "_history.csv", {"mass", "momentum_x", "momentum_y", "energy"});
		return r;
	}

	// ===== the study =============================================================
	constexpr int N_RUNS          = 4;
	constexpr Run RUNS[N_RUNS]    = {Run::uniform, Run::amr, Run::acti, Run::acti_nosync};
	constexpr const char *TITLE[] = {"global dt, uniform", "global dt, AMR", "ACTI, AMR", "ACTI, AMR, gradients not synchronised"};

	struct Row {
		int level;
		Result r[N_RUNS];
	};

	void report_level(const std::vector<Row> &rows) {
		const Row &row = rows.back();
		spdlog::info("level {}: {} uniform cells, {} graded; ACTI {} time levels, {} adapts",
		             row.level,
		             row.r[0].cells,
		             row.r[2].cells,
		             row.r[2].t_levels,
		             row.r[2].adapts);
		spdlog::info("  {:<40} {:<11} {:<11} {:<11} {:<22} {:<9} {:<9} {}", "run", "L1", "L2", "Linf", "Linf at", "drift", "by adapt", "updates");
		for (int k = 0; k < N_RUNS; k++) {
			const Result &r      = row.r[k];
			const std::string at = spdlog::fmt_lib::format("m{} t{} ({:.3f}, {:.3f})",
			                                               r.e.linf_mesh_level,
			                                               r.e.linf_time_level,
			                                               r.e.linf_at[0],
			                                               r.e.linf_at[1]);
			std::string order;
			if (rows.size() > 1) {
				const Error &p = rows[rows.size() - 2].r[k].e;
				order          = spdlog::fmt_lib::format("   order {:.2f} / {:.2f} / {:.2f}",
                                        std::log2(p.l1 / r.e.l1),
                                        std::log2(p.l2 / r.e.l2),
                                        std::log2(p.linf / r.e.linf));
			}
			spdlog::info("  {:<40} {:.4e}  {:.4e}  {:.4e}  {:<22} {:<9.1e} {:<9.1e} {:.3f}{}",
			             TITLE[k],
			             r.e.l1,
			             r.e.l2,
			             r.e.linf,
			             at,
			             r.drift_max.max(),
			             r.drift_adapt.max(),
			             r.work / row.r[0].work,
			             order);
		}
	}

	void write_csv(const std::string &path, const std::vector<Row> &rows) {
		io::check_path(path);
		std::ofstream f(path);
		f << "level,h,run,steps,adapts,time_levels,cells,updates,l1,l2,linf,linf_mesh_level,linf_time_level,linf_x,linf_y,"
		     "drift,drift_mass,drift_momentum_x,drift_momentum_y,drift_energy,drift_end,drift_adapt,wall\n";
		for (const Row &row: rows)
			for (int k = 0; k < N_RUNS; k++) {
				const Result &r = row.r[k];
				f << spdlog::fmt_lib::format("{},{:.8e},{},{},{},{},{},{:.8e},{:.8e},{:.8e},{:.8e},{},{},{:.5f},{:.5f},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3f}\n",
				                             row.level,
				                             BOX_L / static_cast<scalar>(1 << row.level),
				                             run_name(RUNS[k]),
				                             r.steps,
				                             r.adapts,
				                             r.t_levels,
				                             r.cells,
				                             r.work,
				                             r.e.l1,
				                             r.e.l2,
				                             r.e.linf,
				                             r.e.linf_mesh_level,
				                             r.e.linf_time_level,
				                             r.e.linf_at[0],
				                             r.e.linf_at[1],
				                             r.drift_max.max(),
				                             r.drift_max.rel[0],
				                             r.drift_max.rel[1],
				                             r.drift_max.rel[2],
				                             r.drift_max.rel[3],
				                             r.drift_end.max(),
				                             r.drift_adapt.max(),
				                             r.wall);
			}
		spdlog::info("entropy spot: wrote {}", path);
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	int level_lo = LEVEL_LO, level_hi = LEVEL_HI;
	example::Options opt(argc, argv);
	opt.get("levels", level_lo, level_hi);
	opt.done();
	if (level_lo <= DEPTH || level_hi < level_lo) {
		spdlog::error("need {} < lo <= hi: the coarsest level L - {} must be at least 1", DEPTH, DEPTH);
		return 1;
	}

	spdlog::info("entropy spot: rho {} in a stream of {}, (u, v) = ({}, {}), t = {}; mesh graded from level L - {} to L "
	             "(refine {}, coarsen {}, grade {}), travel budget {}; each run at its own CFL step",
	             RHO_LO,
	             RHO_HI,
	             U0,
	             V0,
	             T_END,
	             DEPTH,
	             REFINE,
	             COARSEN,
	             GRADE,
	             TRAVEL);

	// ===== the runs, level by level ==============================================
	// amr adapts at the flow times acti did, so it runs after acti
	const std::string dir = opt.out + "/" + TAG;
	std::vector<Row> rows;
	for (int l = level_lo; l <= level_hi; l++) {
		Row row{l, {}};
		const std::string where = dir + "/level" + std::to_string(l);
		row.r[0]                = advance(l, Run::uniform, where);
		row.r[2]                = advance(l, Run::acti, where);
		row.r[1]                = advance(l, Run::amr, where, row.r[2].adapt_t);
		row.r[3]                = advance(l, Run::acti_nosync, where);
		rows.push_back(row);
		report_level(rows);
	}

	// ===== REPORT ================================================================
	write_csv(dir + ".csv", rows);
	return 0;
}
