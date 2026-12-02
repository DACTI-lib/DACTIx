#pragma once

#include "../solver.hpp"
#include "acti/step.hpp"
#include <algorithm>

namespace dacti::driver {
	// -----------------------------------------------------------------------------
	// A time integration scheme: advance the solver one step from t, return the
	// step actually taken.
	//
	//	dt_max		caps the step (<= 0: uncapped), to land on output/end times;
	//             	under ACTI a shorter dt_glob may use fewer time levels
	//	limits		ACTI only: level cap and travel budget (evolve::ActiLimits,
	//        		Driver::acti_max_level, Driver::acti_cell_travel); {} = defaults
	// -----------------------------------------------------------------------------
	template<typename EQ>
	using evolve_t = scalar (*)(Solver<EQ> &, scalar cfl, scalar t, scalar dt_max, const evolve::ActiLimits &limits);
}    // namespace dacti::driver

namespace dacti::driver::evolve {

	namespace _intern {
		inline scalar capped(scalar dt, scalar dt_max) noexcept {
			return dt_max > 0.0 ? std::min(dt, dt_max) : dt;
		}
	}    // namespace _intern

	// ----- Forward Euler ---------------------------------------------------------
	template<typename EQ>
	scalar forward_euler(Solver<EQ> &solver, scalar cfl, scalar t, scalar dt_max, const ActiLimits & /*acti only*/) {

		scalar dt = _intern::capped(solver.min_time_step(cfl), dt_max);
		solver.compute_dUdt(t);    // dt = 0: no half-step predictor
		solver.update_cell(dt);

		return dt;
	}

	// ----- MUSCL-Hancock ---------------------------------------------------------
	template<typename EQ>
	scalar muscl_hancock(Solver<EQ> &solver, scalar cfl, scalar t, scalar dt_max, const ActiLimits & /*acti only*/) {

		scalar dt = _intern::capped(solver.min_time_step(cfl), dt_max);
		solver.compute_dUdt(t, dt);    // dt > 0: half-step predictor on
		solver.update_cell(dt);

		return dt;
	}

	// ----- SSP-RK2 ---------------------------------------------------------------
	template<typename EQ>
	scalar ssprk2(Solver<EQ> &solver, scalar cfl, scalar t, scalar dt_max, const ActiLimits & /*acti only*/) {

		scalar dt     = _intern::capped(solver.min_time_step(cfl), dt_max);
		auto &U       = solver.U_arr;
		auto &W       = solver.W_arr;
		const auto U0 = U;    // snapshot of the initial stage

		// stage 1: U1 = U0 + dt * L(U0)
		solver.compute_dUdt(t);
		solver.update_cell(dt);

		// stage 2: U = 0.5 * U0 + 0.5 * (U1 + dt * L(U1))
		solver.compute_dUdt(t + dt);
		solver.update_cell(dt);
		for (size_t i = 0; i < U.size(); ++i) {
			U[i] = 0.5 * (U0[i] + U[i]);
			W[i] = solver.eqn.to_primitive(U[i]);
		}

		return dt;
	}

	// ----- runtime selection -----------------------------------------------------
	template<typename EQ>
	evolve_t<EQ> make(const std::string &name) {
		if (name == "forward_euler") return forward_euler<EQ>;
		if (name == "muscl_hancock") return muscl_hancock<EQ>;
		if (name == "ssprk2") return ssprk2<EQ>;
		if (name == "acti") return acti_step<EQ>;
		throw std::invalid_argument("unknown evolve (time integration scheme): " + name);
	}

}    // namespace dacti::driver::evolve
