#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "algebra.hpp"
#include "variable.hpp"

namespace dacti::scheme {
	// ----- Unified refinement indicator signature --------------------------------
	// Inputs:
	//		W	:	 primitive state of the cell
	//		grad:	 gradient of the primitive state
	//		h	:    local cell size
	// 		eqn	:    physical equations (e.g. Euler)
	// Returns:
	// 		scalar:  a non-negative number, larger means more refinement
	// -----------------------------------------------------------------------------
	template<typename EQ>
	using indicator_t = std::function<scalar(const prim_t<EQ> &W,
	                                         const grad_t<EQ> &grad,
	                                         scalar h,
	                                         const EQ &eqn)>;
}    // namespace dacti::scheme

namespace dacti::scheme::indicator {
	// ===== sensors: the jump of a quantity across a cell, h |grad q| / s =========
	// Across a discontinuity the jump does not shrink with h (refined to the cap); in
	// smooth regions it halves per level. Scale s: local (scale = 0) or fixed
	// (scale > 0) where the local one misleads (velocity in a stiff liquid).
	// =============================================================================

	// ----- the mixture pressure gradient, however the model stores pressure ------
	// One pressure: a row of grad. Per-phase pressures (multi6): the model supplies
	// the gradient of alpha p_1 + (1 - alpha) p_2.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	scalar _dp(const prim_t<EQ> &W, const grad_t<EQ> &grad, int dim, const EQ &eqn) noexcept {
		if constexpr (requires { grad.p(dim); })
			return grad.p(dim);
		else
			return eqn.pressure_gradient(W, grad, dim);
	}

	// ----- density: h |grad rho| / s, s = rho by default -------------------------
	template<typename EQ>
	indicator_t<EQ> density_gradient(scalar scale = 0.0) {
		return [scale](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &) {
			scalar g2 = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim)
				g2 += grad.rho(dim) * grad.rho(dim);
			return h * std::sqrt(g2) / (scale > 0.0 ? scale : std::abs(W.rho()) + EPSILON);
		};
	}

	// ----- pressure: h |grad p| / s, s = p by default ----------------------------
	template<typename EQ>
	indicator_t<EQ> pressure_gradient(scalar scale = 0.0) {
		return [scale](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			scalar g2 = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim) {
				const scalar dp  = _dp<EQ>(W, grad, dim, eqn);
				g2              += dp * dp;
			}
			return h * std::sqrt(g2) / (scale > 0.0 ? scale : std::abs(W.p()) + EPSILON);
		};
	}

	// ----- pressure over acoustic stiffness: h |grad p| / (rho c^2) --------------
	// The pressure sensor for a stiff phase, where p is no measure of how far a
	// pressure wave moves the state: a rarefaction in water sweeps p by 1e7 Pa
	// while rho moves a fraction of a percent per cell.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> acoustic_gradient() {
		return [](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			scalar g2 = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim) {
				const scalar dp  = _dp<EQ>(W, grad, dim, eqn);
				g2              += dp * dp;
			}
			const scalar c = eqn.sound_speed(W);
			return h * std::sqrt(g2) / (W.rho() * c * c + EPSILON);
		};
	}

	// ----- velocity divergence: h |div u| / s, s = |u| + c by default ------------
	// Compression sensor: strong at shocks, quiet at contacts and shear
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> velocity_divergence(scalar scale = 0.0) {
		return [scale](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			scalar div = 0.0;
			scalar u2  = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim) {
				div += grad.u(dim, dim);
				u2  += W.u(dim) * W.u(dim);
			}
			const scalar ref = scale > 0.0 ? scale : std::sqrt(u2) + eqn.sound_speed(W) + EPSILON;
			return h * std::abs(div) / ref;
		};
	}

	// ----- full velocity gradient: h |grad u|_F / s, s = |u| + c by default ------
	// Sees shear and vorticity as well as compression
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> velocity_gradient(scalar scale = 0.0) {
		return [scale](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			scalar g2 = 0.0;
			scalar u2 = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim) {
				for (int i = 0; i < EQ::ND; ++i)
					g2 += grad.u(dim, i) * grad.u(dim, i);
				u2 += W.u(dim) * W.u(dim);
			}
			const scalar ref = scale > 0.0 ? scale : std::sqrt(u2) + eqn.sound_speed(W) + EPSILON;
			return h * std::sqrt(g2) / ref;
		};
	}

	// ----- volume fraction: h |grad alpha| / s, s = 1 by default -----------------
	// The interface of a multiphase model, whose alpha is already in [0, 1]
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> volume_fraction_gradient(scalar scale = 1.0) {
		return [scale](const prim_t<EQ> &, const grad_t<EQ> &grad, scalar h, const EQ &) {
			scalar g2 = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim)
				g2 += grad.a(dim) * grad.a(dim);
			return h * std::sqrt(g2) / scale;
		};
	}

	// ----- partial density of phase 1 or 2: h |grad (alpha rho)_k| / s -----------
	// A fixed scale only: a phase's partial density vanishes where it is absent.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> partial_density_gradient(int phase, scalar scale) {
		if (phase != 1 && phase != 2)
			throw std::invalid_argument("partial_density_gradient: phase is 1 or 2");
		if (!(scale > 0.0))
			throw std::invalid_argument("partial_density_gradient: scale must be positive");
		return [phase, scale](const prim_t<EQ> &, const grad_t<EQ> &grad, scalar h, const EQ &) {
			scalar g2 = 0.0;
			for (int dim = 0; dim < EQ::ND; ++dim) {
				const scalar g  = phase == 1 ? grad.rho1(dim) : grad.rho2(dim);
				g2             += g * g;
			}
			return h * std::sqrt(g2) / scale;
		};
	}

	// ----- prescribed: every cell asks to refine ---------------------------------
	// The mesh is then set by the level cap alone, for a case whose mesh is fixed
	// by position (Solver::set_level_cap) rather than by the flow.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> prescribed() {
		return [](const prim_t<EQ> &, const grad_t<EQ> &, scalar, const EQ &) {
			return std::numeric_limits<scalar>::infinity();
		};
	}

	// ===== combinators ===========================================================
	// Several sensors, for a flow whose features no one quantity sees: a contact
	// moves rho and not p, a rarefaction in a stiff phase p and hardly rho.
	// =============================================================================

	// ----- the largest of the sensors --------------------------------------------
	template<typename EQ>
	indicator_t<EQ> max_of(std::vector<indicator_t<EQ>> sensors) {
		return [sensors = std::move(sensors)](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			scalar m = 0.0;
			for (const auto &s: sensors) m = std::max(m, s(W, grad, h, eqn));
			return m;
		};
	}

	// ----- their Euclidean norm, sqrt(sum s_k^2) ---------------------------------
	template<typename EQ>
	indicator_t<EQ> norm_of(std::vector<indicator_t<EQ>> sensors) {
		return [sensors = std::move(sensors)](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			scalar n2 = 0.0;
			for (const auto &s: sensors) {
				const scalar v  = s(W, grad, h, eqn);
				n2             += v * v;
			}
			return std::sqrt(n2);
		};
	}

	// ----- graded: the indicator times (h / h_min)^k -----------------------------
	// Graded, a smooth-region sensor falls by 2^(1 + k) per level, so levels nest in
	// bands. The refinement threshold must exceed 2^(1 + k) times the coarsening one,
	// or a cell refined in one adapt coarsens in the next.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	indicator_t<EQ> graded(indicator_t<EQ> sensor, scalar k, scalar h_min) {
		return [sensor = std::move(sensor), k, h_min](const prim_t<EQ> &W, const grad_t<EQ> &grad, scalar h, const EQ &eqn) {
			return sensor(W, grad, h, eqn) * std::pow(h / h_min, k);
		};
	}

	// ----- runtime indicator selection, each sensor at its default scale ---------
	template<typename EQ>
	inline indicator_t<EQ> make_indicator(const std::string &name) {
		if (name == "density_gradient") return density_gradient<EQ>();
		if (name == "pressure_gradient") return pressure_gradient<EQ>();
		if (name == "acoustic_gradient") return acoustic_gradient<EQ>();
		if (name == "velocity_divergence") return velocity_divergence<EQ>();
		if (name == "velocity_gradient") return velocity_gradient<EQ>();
		if (name == "volume_fraction_gradient") {
			if constexpr (requires(const grad_t<EQ> &g) { g.a(0); })
				return volume_fraction_gradient<EQ>();
			else
				throw std::invalid_argument("volume_fraction_gradient: the model has no volume fraction");
		}
		if (name == "prescribed") return prescribed<EQ>();
		throw std::invalid_argument("unknown refinement indicator: " + name);
	}
}    // namespace dacti::scheme::indicator
