#pragma once

#include <functional>
#include <optional>

#include "algebra.hpp"
#include "variable.hpp"

// =================================================================================
// Sources: a general dU/dt(U, x, t), and a linear one per cell and row,
//   dU/dt += a U + c U_0 + b,
// taken point-implicitly (Solver::update_solution). Its callback is asked per
// owned active cell when set and after every adapt; Solver::set_relaxation builds
// the common case, relaxation towards a target state.
// =================================================================================
namespace dacti {

	// ----- state-dependent sources (linear) --------------------------------------
	template<typename EQ>
	struct LinearSource {
		solu_t<EQ> a, b, c;
	};

	// ----- relaxation towards a target state -------------------------------------
	// At rate [1/s], per equation:
	//   conserved   dU/dt += rate (U_ref - U)           a = -rate, b = rate U_ref
	//   specific    dU/dt += rate U_0 (phi_ref - phi)   a = -rate, c = rate U_ref / U_ref_0
	// Mass: off or conserved. Rows are a single-phase model's: rho, rho u, rho E.
	// -----------------------------------------------------------------------------
	enum class Relax {
		off,
		conserved,
		specific
	};

	struct RelaxPerEq {
		Relax mass     = Relax::off;
		Relax momentum = Relax::specific;
		Relax energy   = Relax::specific;
	};

	// the coefficients of one cell relaxing towards U_ref
	template<typename EQ>
	LinearSource<EQ> relax_coefficients(scalar rate, const solu_t<EQ> &U_ref, RelaxPerEq per_eq) {
		static_assert(EQ::NE == EQ::ND + 2, "relaxation: a single-phase model's rows (rho, rho u, rho E)");

		LinearSource<EQ> s;
		const auto relax_row = [&](int var, Relax how) {
			if (how == Relax::off) return;
			s.a[var] = -rate;
			if (how == Relax::specific)
				s.c[var] = rate * U_ref[var] / U_ref[0];
			else
				s.b[var] = rate * U_ref[var];
		};

		if (per_eq.mass == Relax::conserved) relax_row(0, Relax::conserved);
		for (int d = 0; d < EQ::ND; d++) relax_row(1 + d, per_eq.momentum);
		relax_row(EQ::ND + 1, per_eq.energy);
		return s;
	}
}    // namespace dacti

namespace dacti::scheme {

	// ----- state-independent sources: (W, x, t) -> dU/dt -------------------------
	template<typename EQ>
	using sources_t = std::function<solu_t<EQ>(const prim_t<EQ> &,
	                                           const vect_t<EQ> &,
	                                           scalar)>;

	// ----- the linear source: (cell, centre) -> its coefficients -----------------
	template<typename EQ>
	using linear_source_t = std::function<LinearSource<EQ>(idtype,
	                                                       const vect_t<EQ> &)>;

	// ----- a relaxation target: (cell, centre) -> its primitive state, or none ---
	template<typename EQ>
	using relax_target_t = std::function<std::optional<prim_t<EQ>>(idtype,
	                                                               const vect_t<EQ> &)>;
}    // namespace dacti::scheme
