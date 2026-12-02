#pragma once

#include "algebra.hpp"
#include "variable.hpp"
#include <stdexcept>
#include <string>

namespace dacti::scheme {
	// ----- a flux solver returns the face flux and the face state ----------------
	template<typename EQ>
	struct FaceValue {
		solu_t<EQ> F;
		prim_t<EQ> Wf;
	};

	// ------ flux solver signature: (WL, WR, dim, eq) -> flux + face state --------
	template<typename EQ>
	using convect_t = FaceValue<EQ> (*)(const prim_t<EQ> &,
	                                    const prim_t<EQ> &,
	                                    const int,
	                                    const EQ &);
}    // namespace dacti::scheme

namespace dacti::scheme::convect {
	// ----- Rusanov (local Lax-Friedrichs) ----------------------------------------
	//  F = 0.5*(FL + FR) - 0.5*s*(UR - UL)   s = max wave speed
	// -----------------------------------------------------------------------------
	template<typename EQ>
	FaceValue<EQ> rusanov(const prim_t<EQ> &WL,
	                      const prim_t<EQ> &WR,
	                      const int dim,
	                      const EQ &eq) noexcept {
		using solu_t = solu_t<EQ>;

		const scalar sL = eq.max_wave_speed(WL, dim);
		const scalar sR = eq.max_wave_speed(WR, dim);
		const scalar s  = std::max(sL, sR);

		const solu_t FL = eq.convective_flux(WL, dim);
		const solu_t FR = eq.convective_flux(WR, dim);
		const solu_t UL = eq.to_solution(WL);
		const solu_t UR = eq.to_solution(WR);

		solu_t F;
		for (int i = 0; i < EQ::NE; ++i)
			F[i] = 0.5 * (FL[i] + FR[i]) - 0.5 * s * (UR[i] - UL[i]);

		return {F, prim_t<EQ>{(WL + WR) * 0.5}};
	}

	// ----- Harten-Lax-van Leer Contact (HLLC) ------------------------------------
	//  Three-wave estimate:  S_L ---- S* ---- S_R
	//
	//  HLLC flux:
	//    S_L > 0       -> F_L
	//    S_L ≤ 0 ≤ S*  -> F_L + S_L*(U*_L - U_L)
	//    S* ≤ 0 ≤ S_R  -> F_R + S_R*(U*_R - U_R)
	//    S_R < 0       -> F_R
	// -----------------------------------------------------------------------------
	template<typename EQ>
	FaceValue<EQ> hllc(const prim_t<EQ> &WL,
	                   const prim_t<EQ> &WR,
	                   const int dim,
	                   const EQ &eq) noexcept {

		const auto s = EQ::HLLCSpeeds::from(eq, WL, WR, dim);

		const prim_t<EQ> Wf = s.upwind_left    ? WL
		                      : s.upwind_right ? WR
		                                       : (s.Ss > 0.0 ? eq.star_state(WL, s.SL, s.Ss, dim)
		                                                     : eq.star_state(WR, s.SR, s.Ss, dim));

		return {eq.convective_flux(Wf, dim), Wf};
	}

	// ----- Harten-Lax-van Leer (HLL) ---------------------------------------------
	//  Two-wave estimate: F = (S_R*F_L - S_L*F_R + S_L*S_R*(U_R - U_L)) / (S_R - S_L)
	//  The face state is the same average, so a non-conservative term sees the
	//  velocity the flux advected with.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	FaceValue<EQ> hll(const prim_t<EQ> &WL,
	                  const prim_t<EQ> &WR,
	                  const int dim,
	                  const EQ &eq) noexcept {
		using solu_t = solu_t<EQ>;

		const auto s = EQ::HLLCSpeeds::from(eq, WL, WR, dim);
		if (s.upwind_left) return {eq.convective_flux(WL, dim), WL};
		if (s.upwind_right) return {eq.convective_flux(WR, dim), WR};

		const solu_t FL = eq.convective_flux(WL, dim);
		const solu_t FR = eq.convective_flux(WR, dim);
		const solu_t UL = eq.to_solution(WL);
		const solu_t UR = eq.to_solution(WR);

		const scalar inv = 1.0 / (s.SR - s.SL);

		solu_t F;
		for (int i = 0; i < EQ::NE; ++i)
			F[i] = (s.SR * FL[i] - s.SL * FR[i] + s.SL * s.SR * (UR[i] - UL[i])) * inv;

		return {F, prim_t<EQ>{(WL * s.SR - WR * s.SL) * inv}};
	}

	// ----- The dissipative partner of a flux solver, for the carbuncle fix -------
	// A contact-resolving solver has no dissipation on the shear and entropy waves
	// that run ALONG a grid-aligned shock, and the front goes unstable across it.
	// This works together with a shock sensor in kernel/flux.hpp.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	convect_t<EQ> make_dissipative_partner(const std::string &name) {
		if (name == "hllc") return hll<EQ>;
		return nullptr;
	}

	// ----- Runtime selection -----------------------------------------------------
	template<typename EQ>
	convect_t<EQ> make_convect(const std::string &name) {
		if (name == "rusanov") return rusanov<EQ>;
		if (name == "hllc") return hllc<EQ>;
		throw std::invalid_argument("unknown convective flux solver: " + name);
	}

}    // namespace dacti::scheme::convect
