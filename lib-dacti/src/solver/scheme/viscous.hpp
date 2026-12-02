#pragma once

#include <stdexcept>
#include <string>

#include "../../physics/concepts.hpp"
#include "../../variable.hpp"

namespace dacti::scheme {
	// -------------------------------------------------
	// universal viscous flux function signature
	// (WL, WR, dWL, dWR, dim, eq) -> viscous flux
	// -------------------------------------------------
	template<typename EQ>
	using viscous_t = solu_t<EQ> (*)(const prim_t<EQ> &WL,
	                                 const prim_t<EQ> &WR,
	                                 const grad_t<EQ> &dWL,
	                                 const grad_t<EQ> &dWR,
	                                 const vect_t<EQ> &offset_L,
	                                 const vect_t<EQ> &offset_R,
	                                 const int dim,
	                                 const EQ &);
}    // namespace dacti::scheme

namespace dacti::scheme::viscous {

	// Averaged cell-centered gradients — leads to checkerboard decoupling.
	template<typename EQ>
	solu_t<EQ> simple_average(const prim_t<EQ> &WL,
	                          const prim_t<EQ> &WR,
	                          const grad_t<EQ> &dWL,
	                          const grad_t<EQ> &dWR,
	                          const vect_t<EQ> &,
	                          const vect_t<EQ> &,
	                          const int dim,
	                          const EQ &eqn) {
		if constexpr (phy::HasViscous<EQ>) {
			prim_t<EQ> Wf = 0.5 * (WL + WR);
			grad_t<EQ> dWf;

			for (int d = 0; d < EQ::ND; d++)
				dWf[d] = 0.5 * (dWL[d] + dWR[d]);

			return eqn.viscous_flux(Wf, dWf, dim);
		} else {
			return solu_t<EQ>{};
		}
	}

	// Inverse-distance weighted average with compact normal gradient.
	template<typename EQ>
	solu_t<EQ> corrected_average(const prim_t<EQ> &WL,
	                             const prim_t<EQ> &WR,
	                             const grad_t<EQ> &dWL,
	                             const grad_t<EQ> &dWR,
	                             const vect_t<EQ> &offset_L,
	                             const vect_t<EQ> &offset_R,
	                             const int dim,
	                             const EQ &eqn) {
		if constexpr (phy::HasViscous<EQ>) {
			scalar dist_L = norm(offset_L);
			scalar dist_R = norm(offset_R);
			scalar w_L    = dist_R / (dist_L + dist_R);
			scalar w_R    = dist_L / (dist_L + dist_R);

			prim_t<EQ> Wf = w_L * WL + w_R * WR;
			grad_t<EQ> dWf;

			// distance-weighted tangential gradients
			for (int d = 0; d < EQ::ND; d++)
				dWf[d] = w_L * dWL[d] + w_R * dWR[d];

			// compact normal gradient — avoids checkerboard
			dWf[dim] = (WR - WL) / (dist_L + dist_R);

			return eqn.viscous_flux(Wf, dWf, dim);
		} else {
			return solu_t<EQ>{};
		}
	}

	template<typename EQ>
	solu_t<EQ> weighted_corrected_average(const prim_t<EQ> &WL,
	                                      const prim_t<EQ> &WR,
	                                      const grad_t<EQ> &dWL,
	                                      const grad_t<EQ> &dWR,
	                                      const vect_t<EQ> &offset_L,
	                                      const vect_t<EQ> &offset_R,
	                                      const int dim,
	                                      const EQ &eqn) {
		if constexpr (phy::HasViscous<EQ>) {
			// estimate face value using gradient extrapolation from both sides
			prim_t<EQ> grad_dot_offset_L{}, grad_dot_offset_R{};
			for (int d = 0; d < EQ::ND; d++) {
				for (int var = 0; var < EQ::NE; var++) {
					grad_dot_offset_L[var] += dWL[d][var] * offset_L[d];
					grad_dot_offset_R[var] += dWR[d][var] * offset_R[d];
				}
			}
			prim_t<EQ> Wf = 0.5 * ((WL + grad_dot_offset_L) + (WR + grad_dot_offset_R));

			// estimate gradients at the face using inverse-distance weighting
			scalar dist_L = norm(offset_L);
			scalar dist_R = norm(offset_R);
			scalar w_L    = dist_R / (dist_L + dist_R);
			scalar w_R    = dist_L / (dist_L + dist_R);

			grad_t<EQ> dWf;
			for (int d = 0; d < EQ::ND; d++)
				dWf[d] = w_L * dWL[d] + w_R * dWR[d];

			// correction: replace normal gradient with compact difference to avoid checkerboard
			vect_t<EQ> e   = offset_L - offset_R;
			scalar dist_LR = norm(e);

			e = e / dist_LR;    // unit vector from L to R

			prim_t<EQ> dW_e = (WR - WL) / dist_LR;
			prim_t<EQ> dWf_dot_e{};
			for (int d = 0; d < EQ::ND; d++)
				for (int var = 0; var < EQ::NE; var++)
					dWf_dot_e[var] += dWf[d][var] * e[d];

			for (int d = 0; d < EQ::ND; d++)
				dWf[d] += (dW_e - dWf_dot_e) * e[d];

			return eqn.viscous_flux(Wf, dWf, dim);
		} else {
			return solu_t<EQ>{};
		}
	}

	template<typename EQ>
	viscous_t<EQ> make_viscous(const std::string &name) {
		if (name == "simple_average") return simple_average<EQ>;
		if (name == "weighted_corrected_average") return weighted_corrected_average<EQ>;
		throw std::invalid_argument("unknown viscous flux solver: " + name);
	}
}    // namespace dacti::scheme::viscous