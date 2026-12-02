#pragma once
#include <cmath>

#include "../solver.hpp"

namespace dacti {
	// ----- Apply initial conditions ----------------------------------------------
	template<typename EQ>
	void Solver<EQ>::apply_initial() {
		for (idtype i = 0; i < mesh.tree.size(); ++i) {
			auto xc  = mesh.cell_center(i);
			W_arr[i] = initial(xc);
			U_arr[i] = eqn.to_solution(W_arr[i]);
		}
	}

	// ----- Compute the state dependent source (linear form) ----------------------
	template<typename EQ>
	typename EQ::solu_t Solver<EQ>::linear_source(idtype i) const {
		solu_t S{};

		if (source_arr.empty())
			return S;

		const auto &[a, b, c] = source_arr[i];
		for (int var = 0; var < NE; var++)
			S[var] = a[var] * U_arr[i][var] + b[var];
		for (int var = 1; var < NE; var++)
			S[var] += c[var] * U_arr[i][0];

		return S;
	}

	// ----- fill the linear source from its callback, on the present mesh ---------
	template<typename EQ>
	void Solver<EQ>::fill_linear_source() {
		source_arr.clear();
		if (!linear_source_fn) return;

		source_arr.assign(static_cast<size_t>(mesh.tree.size()), {});
		for (const idtype i: cell_view_own()) {
			if (!mesh.is_active(i)) continue;
			source_arr[i] = linear_source_fn(i, mesh.cell_center(i));
		}
	}


	// ----- compute primitives per cell (optionally: relax and clamp) -------------
	template<typename EQ>
	void Solver<EQ>::compute_primitive(idtype i) {
		if constexpr (phy::HasRelaxation<EQ>)
			eqn.relaxation(U_arr[i]);

		W_arr[i] = eqn.to_primitive(U_arr[i]);

		if constexpr (phy::HasClamp<EQ>)
			if (eqn.clamp(W_arr[i]))
				U_arr[i] = eqn.to_solution(W_arr[i]);
	}


	// ----- update primitives for a given cell set --------------------------------
	template<typename EQ>
	void Solver<EQ>::update_primitive(cell_view_t cells) {
		for (const idtype i: cells)
			compute_primitive(i);
	}


	// ----- update solutions per cell ---------------------------------------------
	// For state dependent source:
	// 		explicit:	U^{n+1} = U^n + dt (dUdt + a U^n + c U_0^n + b)
	// 		implicit:	U^{n+1} = (U^n + dt (dUdt + c U_0^{n+1} + b)) / (1 - dt a)
	// -----------------------------------------------------------------------------
	template<typename EQ>
	void Solver<EQ>::update_solution(idtype i, const solu_t &dU, scalar dt) {
		if (source_arr.empty()) {
			U_arr[i] += dU;
			return;
		}

		const auto &[a, b, c] = source_arr[i];
		solu_t &U             = U_arr[i];

		if (linear_source_implicit) {
			U[0] = (U[0] + dU[0] + dt * b[0]) / (1.0 - dt * a[0]);
			for (int var = 1; var < NE; var++)
				U[var] = (U[var] + dU[var] + dt * (c[var] * U[0] + b[var])) / (1.0 - dt * a[var]);
		} else {
			const scalar U0  = U[0];
			U[0]            += dU[0] + dt * (a[0] * U0 + b[0]);
			for (int var = 1; var < NE; var++)
				U[var] += dU[var] + dt * (a[var] * U[var] + c[var] * U0 + b[var]);
		}
	}


	// ----- update solution and primitive variables for all cells -----------------
	template<typename EQ>
	void Solver<EQ>::update_cell(scalar dt) {
		for (const idtype i: cell_view_own())
			update_solution(i, dUdt_arr[i] * dt, dt);

		update_primitive(cell_view_own());
	}


	// ----- compute time step size for global time stepping -----------------------
	template<typename EQ>
	scalar Solver<EQ>::min_time_step(scalar cfl) const {
		scalar dt_min   = MAX_VAL;
		idtype tightest = -1;
		std::vector<idtype> bad;
		for (const idtype i: cell_view_own()) {
			const scalar h  = mesh.cell_size(i);
			const scalar dt = eqn.time_step_size(W_arr[i], h) * cfl;

			// a NaN state has no wave speed, so its dt comes out inf or NaN; std::min
			// would pass over it and the run would finish on a broken state
			if (!(dt > 0.0) || !std::isfinite(dt)) {
				bad.push_back(i);
				continue;
			}
			if (dt < dt_min) dt_min = dt, tightest = i;
		}

		// Every rank must step by the same dt or the fluxes on a shared face
		// disagree and conservation goes with them. Ghosts are excluded above
		// because their owner already contributes them to this reduction.
		const scalar dt_mine = dt_min;
		dt_min               = mpi.min(dt_min);

		// a verdict on global numbers, so every rank stops or none does
		if (mpi.any(!bad.empty())) stop_broken(bad, dt_mine == dt_min ? tightest : -1, "min_time_step");
		return dt_min;
	}
}    // namespace dacti
