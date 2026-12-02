#pragma once

#include "thin_plate.hpp"

// =================================================================================
// What the plate is scored against: shock-expansion theory, the exact inviscid
// answer for a flat plate. Each surface sits at one pressure, the lower behind
// the oblique shock and the upper behind the expansion fan, so the force is
// normal to the plate.
// =================================================================================
namespace thin_plate {

	// ----- Prandtl-Meyer function ---------------------------------------------------
	inline scalar nu(scalar M) noexcept {
		const scalar k = std::sqrt((GAMMA + 1.0) / (GAMMA - 1.0));
		const scalar b = std::sqrt(M * M - 1.0);
		return k * std::atan(b / k) - std::atan(b);
	}

	// ----- invert it: the Mach number that has turned by this much ------------------
	inline scalar mach_from_nu(scalar nu_target) noexcept {
		scalar lo = 1.0, hi = 30.0;
		for (int i = 0; i < 200; i++) {
			const scalar mid                = 0.5 * (lo + hi);
			(nu(mid) < nu_target ? lo : hi) = mid;
		}
		return 0.5 * (lo + hi);
	}

	// ----- upper surface: isentropic expansion through the angle of attack ----------
	inline scalar p_expansion(scalar M1, scalar p1, scalar turn) noexcept {
		const scalar M2 = mach_from_nu(nu(M1) + turn);
		const scalar t1 = 1.0 + 0.5 * (GAMMA - 1.0) * M1 * M1;
		const scalar t2 = 1.0 + 0.5 * (GAMMA - 1.0) * M2 * M2;
		return p1 * std::pow(t1 / t2, GAMMA / (GAMMA - 1.0));
	}

	// ----- lower surface: attached oblique shock through the same angle -------------
	// the weak root of the theta-beta-M relation, then the normal-shock pressure
	// jump across the wave angle
	inline scalar p_oblique(scalar M1, scalar p1, scalar turn) noexcept {
		const auto theta_of = [&](scalar beta) {
			const scalar m = M1 * std::sin(beta);
			return std::atan(2.0 / std::tan(beta) * (m * m - 1.0) / (M1 * M1 * (GAMMA + std::cos(2.0 * beta)) + 2.0));
		};

		// between the Mach angle and the maximum-turn angle, where theta is monotone
		scalar lo = std::asin(1.0 / M1), hi = 0.5 * PI;
		for (int i = 0; i < 200; i++) {
			const scalar mid                 = 0.5 * (lo + hi);
			(theta_of(mid) < turn ? lo : hi) = mid;
		}
		const scalar beta = 0.5 * (lo + hi);
		const scalar mn   = M1 * std::sin(beta);
		return p1 * (1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (mn * mn - 1.0));
	}

	// ===== the answer ============================================================
	struct Exact {
		scalar p_lower;    // behind the oblique shock
		scalar p_upper;    // behind the expansion fan
		scalar cl, cd;
	};

	inline Exact exact(scalar alpha) noexcept {
		const scalar turn = alpha * DEG;
		Exact e;
		e.p_lower       = p_oblique(MACH, P_INF, turn);
		e.p_upper       = p_expansion(MACH, P_INF, turn);
		const scalar cn = (e.p_lower - e.p_upper) * CHORD / (Q_REF * CHORD);    // plate-normal
		e.cl            = cn * std::cos(turn);
		e.cd            = cn * std::sin(turn);
		return e;
	}

	inline void report_exact(scalar alpha) {
		const Exact e = exact(alpha);
		spdlog::info("flat plate, Mach {:.1f} at {} deg -- shock-expansion theory", MACH, alpha);
		spdlog::info("  lower surface (oblique shock)  p/p_inf = {:.4f}", e.p_lower / P_INF);
		spdlog::info("  upper surface (expansion fan)  p/p_inf = {:.4f}", e.p_upper / P_INF);
		spdlog::info("  exact                          Cl = {:.4f}   Cd = {:.4f}", e.cl, e.cd);
	}
}    // namespace thin_plate
