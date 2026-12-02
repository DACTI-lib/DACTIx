#include <algorithm>
#include <cmath>
#include <spdlog/spdlog.h>

#include "../driver.hpp"
#include "io/checkpoint.hpp"

namespace dacti {
	template<typename EQ>
	bool Driver<EQ>::check() {
		bool ok = solver.check();

		if (writer == nullptr) {
			spdlog::error("Writer not set");
			ok = false;
		}
		if (evolve == nullptr) {
			spdlog::error("Time integration scheme (evolve) not set");
			ok = false;
		}
		if (cfl <= 0.0) {
			spdlog::error("CFL number must be positive, got {}", cfl);
			ok = false;
		}
		if (end_time <= 0.0) {
			spdlog::error("End time must be positive, got {}", end_time);
			ok = false;
		}
		if (max_time_steps <= 0) {
			spdlog::error("max_time_steps must be positive, got {}", max_time_steps);
			ok = false;
		}
		if (dt_write <= 0.0 && write_interval <= 0) {
			spdlog::error("write_interval must be positive when dt_write is not set");
			ok = false;
		}
		if (print_interval <= 0) {
			spdlog::error("print_interval must be positive, got {}", print_interval);
			ok = false;
		}

		// AMR settings, only when the driver is actually going to adapt
		if (adapts()) {
			if (solver.indicator == nullptr) {
				spdlog::error("Refinement indicator not set, required by adapt_interval > 0 or adapt_times");
				ok = false;
			}
			// a cell above refine_tol must not also be coarsenable, or the two
			// passes fight each other and the mesh oscillates
			if (!(refine_tol > coarsen_tol) || coarsen_tol < 0.0) {
				spdlog::error("Need refine_tol > coarsen_tol >= 0, got {} and {}",
				              refine_tol,
				              coarsen_tol);
				ok = false;
			}
			if (!std::is_sorted(adapt_times.begin(), adapt_times.end())) {
				spdlog::error("adapt_times must be ascending");
				ok = false;
			}

			// ----- the refined margin a moving feature needs ---------------------
			// Buffer sized to the finest cells the fastest wave crosses between adapts,
			// capped at MAX_AUTO_BUFFER (beyond that, adapt more often); adapt_times
			// without an explicit buffer takes the cap.
			// ---------------------------------------------------------------------
			constexpr int MAX_AUTO_BUFFER = 3;
			const bool is_acti            = evolve == driver::evolve::make<EQ>("acti");
			const scalar per_step         = is_acti ? std::min(acti_cell_travel,
                                                 static_cast<scalar>(1 << acti_max_level) * cfl)
			                                        : cfl;
			const scalar travel           = adapt_interval * per_step;

			if (!adapt_times.empty()) {
				if (adapt_buffer < 0) adapt_buffer = MAX_AUTO_BUFFER;
			} else if (adapt_buffer < 0)
				adapt_buffer = std::min(MAX_AUTO_BUFFER, static_cast<int>(std::ceil(travel)));
			if (adapt_times.empty() && adapt_buffer < travel)
				spdlog::warn("amr: a feature travels {:.1f} fine cells between adapts "
				             "(adapt_interval {} * {:.1f} per step), past the {} cells of "
				             "refined buffer. Raise adapt_buffer or adapt more often.",
				             travel,
				             adapt_interval,
				             per_step,
				             adapt_buffer);
		}
		return ok;
	}


	template<typename EQ>
	void Driver<EQ>::write(int frame, scalar time) {
		if (format == "none") return;    // a timed run: no frames, and no line claiming one

		std::string filename = spdlog::fmt_lib::format(
		    "{}/{}_{:04d}.{}",
		    results_out_dir,
		    simulation_name,
		    frame,
		    format);

		writer(filename, solver, field_observers);
		if (!solver.mpi.is_rank0())
			return;    // every rank wrote its own piece; one line is enough
		if (frame == 0)
			spdlog::info("Wrote initial frame {}", filename);
		else
			spdlog::info("Wrote result at flow time {:.2e} to {}", time, filename);
	}


	template<typename EQ>
	void Driver<EQ>::run(int frame_start, scalar time_start) {
		// ===== check driver and solver settings ==================================
		if (!check()) {
			spdlog::error("Configuration check failed, simulation not started");
			return;
		}
		// ===== apply initial condtion ============================================
		if (frame_start == 0)
			solver.apply_initial();
		write(frame_start, time_start);

		// ===== main time loop ====================================================
		int frame  = frame_start;
		auto start = std::chrono::high_resolution_clock::now();
		time       = time_start;

		parallel::mpi_stats.reset();

		adapt_time       = 0.0;
		repartition_time = 0.0;

		// next scheduled output time; only used when write_dt > 0
		scalar t_write = time_start + dt_write;

		// The step the scheme last took when nothing capped it
		scalar dt_raw = 0.0;

		size_t next_adapt = 0;    // into adapt_times

		// collapse guard for blown-up state
		constexpr scalar DT_COLLAPSE = 1e-6;
		scalar dt_peak               = 0.0;

		// A time is "reached" once the step lands near it. Then step is capped to land exactly
		const auto reached = [](scalar t, scalar target) {
			return t >= target - EPSILON * std::max(scalar{1}, std::abs(target));
		};

		// the work of the run, for the summary: ACTI tallies its own in the solver
		const scalar acti_start   = solver.acti_updates;
		const scalar global_start = solver.acti_updates_global;
		scalar updates            = 0.0;    // under a global step: active cells, summed over the steps

		for (int it = 1; it <= max_time_steps; it++) {
			// ----- cap the time step ---------------------------------------------
			scalar dt_cap = end_time - time;
			if (dt_write > 0.0)
				dt_cap = std::min(dt_cap, t_write - time);

			// split one step into two halves rather than a full one and a tiny remainder
			if (dt_raw > 0.0 && dt_cap > dt_raw && dt_cap < 2.0 * dt_raw)
				dt_cap *= 0.5;

			// ----- advance solver ------------------------------------------------
			const scalar acti_before = solver.acti_updates;
			const scalar dt          = evolve(solver, cfl, time, dt_cap, {.max_level = acti_max_level, .cell_travel = acti_cell_travel});
			if (solver.acti_updates == acti_before)
				for (const idtype i: solver.cell_view_own()) updates += solver.mesh.is_active(i) ? 1.0 : 0.0;
			time            += dt;
			step_dt          = dt;
			step_capped      = dt >= dt_cap * (1.0 - 1e-12);
			const bool last  = reached(time, end_time);
			if (!step_capped || acti_levels.size() != solver.acti_level_arr.size())
				acti_levels = solver.acti_level_arr;

			if (on_step) on_step(time, it);

			// ----- report in case time step collapsed ----------------------------
			if (dt < dt_cap * (1.0 - 1e-12)) {
				dt_raw = dt;

				dt_peak = std::max(dt_peak, dt_raw);

				// collective across ranks, avoid deadlock hanging
				if (solver.mpi.any(dt_raw < dt_peak * DT_COLLAPSE)) {
					spdlog::critical("step {}: dt has collapsed to {:.3e} from a peak of {:.3e} "
					                 "at flow time {:.6e} of {:.6e}. The state is diverging -- "
					                 "check for vacuum or NaN.",
					                 it,
					                 dt_raw,
					                 dt_peak,
					                 time,
					                 end_time);
					throw std::runtime_error("driver: time step collapsed, run is not progressing");
				}
			}

			// ----- AMR mesh adaptation -------------------------------------------
			// at most one adapt per step, however many scheduled times it passed
			bool adapt_due = false;
			if (adapt_times.empty())
				adapt_due = adapt_interval > 0 && it % adapt_interval == 0;
			else
				for (; next_adapt < adapt_times.size() && reached(time, adapt_times[next_adapt]); next_adapt++)
					adapt_due = true;

			if (adapt_due && !last) {
				const double t0 = parallel::mpi_clock();
				const double r0 = solver.repartition_time;
				// the remap carries the solver's levels onto the new mesh: give it
				// the full step's, which also weight the cells for load balance
				if (step_capped) solver.acti_level_arr = acti_levels;
				solver.adapt(time, refine_tol, coarsen_tol, adapt_buffer);
				acti_levels = solver.acti_level_arr;

				const double dr   = solver.repartition_time - r0;
				adapt_time       += parallel::mpi_clock() - t0 - dr;
				repartition_time += dr;

				if (on_adapt) on_adapt();
			}

			// ----- write result frames and save checkpoints ----------------------
			if (last) {
				frame++;
				write(frame, time);
				break;
			}

			const bool due = dt_write > 0.0 ? reached(time, t_write)
			                                : (it % write_interval < 1);
			if (dt_write > 0.0 && due)
				t_write += dt_write;

			if (due) {
				frame++;
				if (solver.mpi.is_rank0()) spdlog::info("{}", std::string(60, '-'));

				write(frame, time);

				/// TODO: checkpoint is serial only for now
				if (solver.mpi.size <= 1)
					io::dump(results_out_dir + "/checkpoint.bin", solver, time, frame);
				else if (frame == frame_start + 1 && solver.mpi.is_rank0())
					spdlog::warn("checkpointing is not implemented for distributed runs; "
					             "no checkpoint.bin will be written");

				// call observers
				for (const auto &ob: value_observers) {
					const scalar v = solver.mpi.reduce(ob.fn(solver), ob.reduce);
					if (solver.mpi.is_rank0())
						spdlog::info("Observer {}: {:.6e}", ob.name, v);
				}

				if (solver.mpi.is_rank0()) spdlog::info("{}", std::string(60, '-'));
			}

			// ----- print simulation info -----------------------------------------
			if (it % print_interval < 1 || it == max_time_steps) {
				auto now = std::chrono::high_resolution_clock::now();

				std::chrono::duration<double> duration = now - start;

				// A rank's own wait says as much about its neighbours' load as
				// about the network, so report the spread: the mean is what
				// overlapping could hide, the max is where the imbalance is.
				const scalar elapsed = static_cast<scalar>(duration.count());
				scalar wait_mean = 0.0, wait_max = 0.0, xchg_mean = 0.0, coll_mean = 0.0;
				if (solver.mpi.size > 1) {
					const scalar w = static_cast<scalar>(parallel::mpi_stats.wait);
					const scalar x = static_cast<scalar>(parallel::mpi_stats.exchange);
					const scalar c = static_cast<scalar>(parallel::mpi_stats.collective);
					wait_mean      = solver.mpi.sum(w) / static_cast<scalar>(solver.mpi.size);
					wait_max       = solver.mpi.max(w);
					xchg_mean      = solver.mpi.sum(x) / static_cast<scalar>(solver.mpi.size);
					coll_mean      = solver.mpi.sum(c) / static_cast<scalar>(solver.mpi.size);
				}

				if (solver.mpi.is_rank0()) {
					if (solver.mpi.size > 1 && elapsed > 0.0)
						spdlog::info("time step {} | flow time: {:.2e} s | CPU time: {:.2f} s | "
						             "comm {:.1f}% (wait {:.1f}%, worst rank {:.1f}%) | collectives {:.1f}%",
						             it,
						             time,
						             elapsed,
						             100.0 * xchg_mean / elapsed,
						             100.0 * wait_mean / elapsed,
						             100.0 * wait_max / elapsed,
						             100.0 * coll_mean / elapsed);
					else
						spdlog::info("time step {} | flow time: {:.2e} s | CPU time: {:.2f} s",
						             it,
						             time,
						             elapsed);
				}
			}
		}

		// ====== profiling ========================================================

		auto end_time = std::chrono::high_resolution_clock::now();

		std::chrono::duration<double> duration = end_time - start;

		// collective, so outside the is_rank0 test below
		const scalar elapsed   = static_cast<scalar>(duration.count());
		const scalar wait_sum  = solver.mpi.sum(static_cast<scalar>(parallel::mpi_stats.wait));
		const scalar xchg_sum  = solver.mpi.sum(static_cast<scalar>(parallel::mpi_stats.exchange));
		const scalar wait_max  = solver.mpi.max(static_cast<scalar>(parallel::mpi_stats.wait));
		const scalar coll_sum  = solver.mpi.sum(static_cast<scalar>(parallel::mpi_stats.collective));
		const scalar coll_max  = solver.mpi.max(static_cast<scalar>(parallel::mpi_stats.collective));
		const long msgs        = solver.mpi.sum(parallel::mpi_stats.messages);
		const long bytes       = solver.mpi.sum(parallel::mpi_stats.bytes);
		const scalar adapt_avg = solver.mpi.sum(static_cast<scalar>(adapt_time)) /
		                         static_cast<scalar>(solver.mpi.size);
		const scalar repart_avg = solver.mpi.sum(static_cast<scalar>(repartition_time)) /
		                          static_cast<scalar>(solver.mpi.size);

		// Inner ghosts are computed (gradient and predictor for partition faces):
		// pure parallel overhead. Outer ghosts only hold state (Faces::drop_outer).
		const long n_all  = solver.mpi.sum(static_cast<long>(solver.cell_view_all().size()));
		const long n_near = solver.mpi.sum(static_cast<long>(solver.cell_view_near().size()));
		const long n_own  = solver.mpi.sum(static_cast<long>(solver.cell_view_own().size()));

		// ----- the work: cell updates, and ACTI's ideal gain over a global step --
		// The gain is observer::acti_gains over the whole run. Ideal, as it counts
		// cell updates only; the wall time gain is this less ACTI's overhead.
		const scalar updates_sum = solver.mpi.sum(updates);
		const scalar acti_sum    = solver.mpi.sum(solver.acti_updates - acti_start);
		const scalar global_sum  = solver.mpi.sum(solver.acti_updates_global - global_start);
		const long n_levels      = solver.mpi.max(static_cast<long>(solver.acti_level_cells.size()));
		std::vector<scalar> level_cells(n_levels, 0.0);
		for (long l = 0; l < n_levels; l++)
			level_cells[l] = solver.mpi.sum(static_cast<size_t>(l) < solver.acti_level_cells.size() ? solver.acti_level_cells[l] : scalar{0});

		if (solver.mpi.is_rank0()) {
			spdlog::info("Simulation ended. | Total flow time: {:.2e} | Total CPU time: {:.2f}s",
			             time,
			             duration.count());

			if (updates_sum > 0.0) spdlog::info("global step: {:.6e} cell updates", updates_sum);
			if (acti_sum > 0.0) {
				scalar all = 0.0;
				for (const scalar n: level_cells) all += n;
				std::string shares;
				for (const scalar n: level_cells) shares += fmt::format("{}{:.1f}", shares.empty() ? "" : " / ", 100.0 * n / all);
				spdlog::info("acti: {:.6e} cell updates against {:.6e} under a global step, ideal gain {:.3f}",
				             acti_sum,
				             global_sum,
				             global_sum / acti_sum);
				spdlog::info("      cells on time level 0 to {}: {} %", n_levels - 1, shares);
			}

			if (solver.mpi.size > 1 && elapsed > 0.0) {
				const scalar P = static_cast<scalar>(solver.mpi.size);
				spdlog::info("MPI: {:.2f}s exchange, {:.2f}s of it waiting ({:.1f}% / {:.1f}% of "
				             "{:.2f}s, worst rank {:.1f}%) over {} messages, {:.1f} MB",
				             xchg_sum / P,
				             wait_sum / P,
				             100.0 * (xchg_sum / P) / elapsed,
				             100.0 * (wait_sum / P) / elapsed,
				             elapsed,
				             100.0 * wait_max / elapsed,
				             msgs,
				             static_cast<scalar>(bytes) / 1.048576e6);

				spdlog::info("     collectives {:.2f}s ({:.1f}%, worst rank {:.1f}%): reductions, gathers "
				             "and count exchanges, where load skew lands",
				             coll_sum / P,
				             100.0 * (coll_sum / P) / elapsed,
				             100.0 * coll_max / elapsed);
				spdlog::info("     ghost work {:.1f}% ({} cells computed for {} owned; {} more hold state only)",
				             100.0 * static_cast<scalar>(n_near - n_own) / static_cast<scalar>(n_own),
				             n_near,
				             n_own,
				             n_all - n_near);
			}

			if (adapts() && elapsed > 0.0) {
				spdlog::info("adapt {:.2f}s ({:.1f}%) + repartition {:.2f}s ({:.1f}%) of {:.2f}s",
				             adapt_avg,
				             100.0 * adapt_avg / elapsed,
				             repart_avg,
				             100.0 * repart_avg / elapsed,
				             elapsed);
				if (solver.mpi.size > 1)
					spdlog::info("     {} repartitions cut the curve afresh; worst drift before "
					             "one was {:.3f}",
					             parallel::mpi_stats.recuts,
					             parallel::mpi_stats.drift);
			}
		}
	}

	template struct Driver<phy::Euler<1>>;
	template struct Driver<phy::Euler<2>>;
	template struct Driver<phy::Euler<3>>;
	template struct Driver<phy::NavierStokes<1>>;
	template struct Driver<phy::NavierStokes<2>>;
	template struct Driver<phy::NavierStokes<3>>;
	template struct Driver<phy::Multi5<1>>;
	template struct Driver<phy::Multi5<2>>;
	template struct Driver<phy::Multi5<3>>;
	template struct Driver<phy::Multi6<1>>;
	template struct Driver<phy::Multi6<2>>;
	template struct Driver<phy::Multi6<3>>;
}    // namespace dacti