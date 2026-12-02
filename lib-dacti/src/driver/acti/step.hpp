#pragma once

#include <algorithm>
#include <bit>
#include <cassert>

#include "schedule.hpp"

// ----- ACTI: adaptive conservative time integration ------------------------------
// Local time stepping:
// 		each cell steps at dt_glob / 2^level.
// Second order at level interfaces:
// 		per-cell clocks in the flux predictor and the gradient synchronization.
// MPI:
// 		identical schedule on all ranks;
// 		ghosts of level >= l_min are refreshed after each substep.
// ---------------------------------------------------------------------------------

namespace dacti::driver::evolve {

	namespace _intern {
		// ----- what a step leaves behind besides the state -----------------------
		// dW/dt over the cell's own step (for gradient time sync) and its clock.
		// Shared by owner and ghost: must stay one function for bit-identical MPI.
		// -------------------------------------------------------------------------
		template<typename EQ>
		void record_step(Solver<EQ> &solver, idtype i, const prim_t<EQ> &W_old, scalar dt_l) {
			solver.dWdt_arr[i]  = (solver.W_arr[i] - W_old) / dt_l;
			solver.t_arr[i]    += dt_l;
		}
	}    // namespace _intern

	template<typename EQ>
	scalar acti_step(Solver<EQ> &solver,
	                 scalar cfl,
	                 scalar t_global,
	                 scalar dt_want,
	                 const ActiLimits &limits = {}) {
		using solu_t = solu_t<EQ>;

		const auto acti       = ACTI<EQ::ND>::build(solver, cfl, dt_want, limits.max_level, limits.cell_travel);
		solver.acti_level_arr = acti.cell_levels;

		// ----- count the cell updates, for observer::acti_gains ------------------
		// inactive cells (level -1, inside a solid) are no work under either scheme
		const cell_view_t own = solver.cell_view_own();
		scalar n_active       = 0.0;
		if (solver.acti_level_cells.size() <= static_cast<size_t>(acti.max_level))
			solver.acti_level_cells.resize(acti.max_level + 1, 0.0);
		for (const idtype i: own)
			if (acti.cell_levels[i] >= 0) {
				solver.acti_updates                          += static_cast<scalar>(1 << acti.cell_levels[i]);
				solver.acti_level_cells[acti.cell_levels[i]] += 1.0;
				n_active                                     += 1.0;
			}
		solver.acti_updates_global += n_active * acti.dt_glob / acti.dt_least;

		const int max_level = acti.max_level;
		const int n_sub     = 1 << max_level;
		const scalar dt_min = acti.dt_glob / static_cast<scalar>(n_sub);

		std::vector<solu_t> dU(solver.U_arr.size(), solu_t{});    // dUdt * dt_own
		auto &t_cell = solver.t_arr;                              // per cell clock
		t_cell.assign(solver.U_arr.size(), t_global);

		// ----- surface tension ---------------------------------------------------
		bool capillary  = false;
		bool force_form = false;
		if constexpr (phy::HasCapillary<EQ>) {
			capillary  = solver.eqn.surface_tension > 0.0;
			force_form = capillary && solver.eqn.capillary == phy::Capillary::force;
		}
		const auto dummy = solver.dummy_view();
		if (capillary)
			for (const idtype i: solver.cell_view_all()) dummy.grad_alpha[i] = {};

		// ----- ACTI sub step loop ------------------------------------------------
		// schedule: highest level first, periodic synchronization
		// e.g. max_level = 2, n_sub = 4
		//  	s = 1: l_min = 2, process level 2,
		//  	s = 2: l_min = 1, process level 2, 1
		//  	s = 3: l_min = 2, process level 2
		//  	s = 4: l_min = 0, process level 2, 1, 0
		// -------------------------------------------------------------------------
#ifndef NDEBUG
		// A level-l face fires 2^l times per call, each weighing dt_glob / 2^l
		std::vector<int> fired(static_cast<size_t>(max_level) + 1, 0);
#endif

		for (int s = 1; s <= n_sub; s++) {
			const int l_min = std::max(0, max_level - std::countr_zero(static_cast<unsigned>(s)));

			const scalar t_sub = t_global + static_cast<scalar>(s - 1) * dt_min;

			// ----- gradients, once for the whole due set -------------------------
			assert(acti.grad_closure_holds(l_min));

			const auto cells_grad = l_min > 0 ? acti.cells_from_ring(l_min - 1) : acti.cells_from(0);
			const auto faces_grad = l_min > 0 ? acti.faces_from_ring(l_min - 1) : acti.faces_from(0);
			solver.clear_grad(cells_grad);
			solver.compute_grad(t_sub, faces_grad, cells_grad);

			// ----- curvature, for the force form of surface tension --------------
			// Over the whole mesh, from every cell's current state: its stencil is
			// alpha_smooth_iter + 2 cells wide, past any ring the schedule keeps.
			if (force_form)
				solver.compute_kappa(t_sub, solver.mesh.face_view(), solver.cell_view_all());

			// ----- process cells from each level in descending order -------------
			for (int l = max_level; l >= l_min; l--) {
				// time step size for this level
				const scalar dt_l = acti.dt_glob / static_cast<scalar>(1 << l);
				// current time for this level
				const scalar t_l = t_global + static_cast<scalar>(s - (n_sub >> l)) * dt_min;

				// ----- flux computation ------------------------------------------
				// level l, and the ring of level l - 1: all a level-l face touches
				const auto cells_flux = acti.cells_flux(l);
				const auto faces_due  = acti.faces_at(l);

				assert(acti.flux_closure_holds(l));
#ifndef NDEBUG
				fired[l]++;
#endif
				solver.clear_dUdt(cells_flux);
				solver.compute_flux(t_l, dt_l, faces_due, cells_flux);

				// accumulate flux
				for (const idtype i: cells_flux)
					dU[i] += solver.dUdt_arr[i] * dt_l;

				// ----- capillary cell source, over the cell's own step -----------
				if constexpr (phy::HasCapillary<EQ>)
					if (capillary)
						for (const idtype i: acti.cells_at(l)) {
							vect<EQ::ND> grad_a = dummy.grad_alpha[i];
							for (int d = 0; d < EQ::ND; d++) grad_a[d] /= dt_l;
							dU[i] += solver.eqn.capillary_rhs(solver.W_arr[i],
							                                  dummy.kappa[i],
							                                  grad_a,
							                                  solver.grad_arr[i]) *
							         dt_l;
							dummy.grad_alpha[i] = {};
						}

				// ----- cell local operations -------------------------------------
				const auto cells_due = acti.cells_at(l);
				if (solver.sources) {
					solver.clear_dUdt(cells_due);
					solver.apply_sources(t_l, cells_due, dt_l);    // at the half step, as the fluxes
					for (const idtype i: cells_due)
						dU[i] += solver.dUdt_arr[i] * dt_l;
				}

				// ----- integrate the due cells --------------------------------------
				for (const idtype i: cells_due) {
					// a ghost has no complete flux sum; its owner integrates it and
					// the refresh below brings the result
					if (!solver.mesh.is_owned(i)) {
						dU[i] = solu_t{};
						continue;
					}

					const auto W_old = solver.W_arr[i];

					solver.update_solution(i, dU[i], dt_l);    // with the linear source, over the cell's own step
					solver.compute_primitive(i);
					dU[i] = solu_t{};

					_intern::record_step(solver, i, W_old, dt_l);    // W is now valid at t_l + dt_l
				}
			}

			// ----- ghosts of the levels that just fired --------------------------
			// the only cells this substep changed, and a suffix of every message
			if (solver.mesh.slice)
				parallel::exchange_from_level(
				    acti.halo,
				    l_min,
				    solver.W_arr,
				    parallel::mpi_point_to_point<prim_t<EQ>>(solver.mpi),
				    [&](idtype i, const prim_t<EQ> &W_new) {
					    const scalar dt_l = acti.dt_glob / static_cast<scalar>(1 << acti.cell_levels[i]);
					    const auto W_old  = solver.W_arr[i];

					    solver.W_arr[i] = W_new;
					    _intern::record_step(solver, i, W_old, dt_l);
				    });
		}

#ifndef NDEBUG
		for (int l = 0; l <= max_level; l++)
			assert(fired[static_cast<size_t>(l)] == (1 << l) &&
			       "acti: a time level did not fire 2^l times, so its faces did not "
			       "deliver a full dt_glob of flux to their cells");
#endif

		// Every level fired 2^l times, so the clocks must agree. Tolerance is
		// relative to |t|, not dt_glob alone (rounding grows with t).
		assert(std::all_of(acti.cell_ids.begin(),
		                   acti.cell_ids.end(),
		                   [&](idtype i) {
			                   const scalar t_end = t_global + acti.dt_glob;
			                   return std::abs(t_cell[i] - t_end) <=
			                          1e-12 * (std::abs(acti.dt_glob) + std::abs(t_end));
		                   }) &&
		       "acti: cell clocks did not resynchronise at the end of the step");

		return acti.dt_glob;
	}

}    // namespace dacti::driver::evolve
