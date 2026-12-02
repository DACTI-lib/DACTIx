#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

#include "algebra.hpp"

namespace dacti::scheme {
	// ----- limiter Signature -----------------------------------------------------
	// Inputs:
	//		delta1 	= U_max_i - U_i  (if delta2 > 0)
	//         		= U_min_i - U_i  (if delta2 < 0)
	// 		delta2 	= grad_U_i \dot offset
	//			h   = local length scale (cell size or volume^(1/d))
	// Returns:
	// 		psi in [0, 1]
	// -----------------------------------------------------------------------------
	using limiter_t = scalar (*)(scalar delta1, scalar delta2, scalar h);
}    // namespace dacti::scheme

namespace dacti::scheme::limiter {
	inline scalar unlimited(scalar, scalar, scalar) noexcept { return 1.0; }

	inline scalar first_order(scalar, scalar, scalar) noexcept { return 0.0; }

	// ----- Barth–Jespersen (1989): exact monotonicity preservation ---------------
	inline scalar barth_jespersen(scalar delta1, scalar delta2, scalar) noexcept {
		return std::min(1.0, delta1 / delta2);
	}

	// ----- minmod -----------------------------------------------------------------
	inline scalar minmod(scalar delta1, scalar delta2, scalar) noexcept {
		return std::min(1.0, 0.5 * delta1 / delta2);
	}

	// ----- Venkatakrishnan (1993) ------------------------------------------------
	// K is a tunable constant; typical range [1, 5]. K = 0 reduces to BJ
	// -----------------------------------------------------------------------------
	template<int K = 5>
	inline scalar venkatakrishnan(scalar delta1, scalar delta2, scalar h) noexcept {
		scalar eps2        = (K * h) * (K * h) * (K * h);
		scalar delta1_sq   = delta1 * delta1;
		scalar delta2_sq   = delta2 * delta2;
		scalar numerator   = (delta1_sq + eps2) * delta2 + 2 * delta2_sq * delta1;
		scalar denominator = delta1_sq + 2 * delta2_sq + (delta1 * delta2) + eps2;

		return numerator / denominator / delta2;
	}

	// ----- runtime indicator selection -------------------------------------------
	inline limiter_t make_limiter(const std::string &name) {
		if (name == "unlimited") return unlimited;
		if (name == "first_order") return first_order;
		if (name == "barth_jespersen") return barth_jespersen;
		if (name == "minmod") return minmod;
		if (name == "venkatakrishnan") return venkatakrishnan<>;
		throw std::invalid_argument("unknown limiter: " + name);
	}
}    // namespace dacti::scheme::limiter