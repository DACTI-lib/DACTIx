#pragma once

#include <utility>

#include "shock_tube_multi.hpp"

// =================================================================================
// What the shock tube is scored against, and how: the exact answer -- two Riemann
// problems in sequence, the first over one stiffened fluid and the second across
// two different ones -- and each model's measurements of the run and its
// scorecard.
//
// What this case found, twice. It was set up while the volume fraction was still
// advected by its conservative flux alone, and showed that the alpha div(u) half
// of the advection equation could not be left out: alpha compressed through the
// incident shock like a density, reaching the compression ratio 1.094. The term
// is wired now and the run reports the drift as zero; the line is kept as the
// cheapest check that it stays that way. Then, once the interface compression
// went in, it found the alpha = 1e-5 cutoff that term had been transcribed with:
// an impedance drop of this size is exactly where a flux step too small to see on
// the water side is large on the air side. See `compression_flux`.
// =================================================================================
namespace shock_tube_multi {

	// ===== the exact solution ====================================================
	// One Riemann solver over two stiffened fluids that need not be the same. The
	// wave relations are the ideal-gas ones (Toro ch. 4) with every pressure read as
	// p + p_inf, which is the whole of what the stiffening changes.
	// =============================================================================

	// the velocity change across the wave joining state (rho, p) to pressure p*,
	// and its derivative, for Newton
	inline std::pair<scalar, scalar> wave_fn(const phy::Fluid &f, scalar rho, scalar p_k, scalar p) {
		const scalar g  = f.gamma;
		const scalar Pk = p_k + f.p_inf;    // stiffened pressures
		const scalar P  = p + f.p_inf;

		if (p > p_k) {    // shock
			const scalar A = 2.0 / ((g + 1.0) * rho);
			const scalar B = (g - 1.0) / (g + 1.0) * Pk;
			const scalar q = std::sqrt(A / (P + B));
			return {(p - p_k) * q, q * (1.0 - 0.5 * (p - p_k) / (P + B))};
		}

		const scalar c = f.sound_speed(rho, p_k);
		const scalar e = (g - 1.0) / (2.0 * g);
		return {2.0 * c / (g - 1.0) * (std::pow(P / Pk, e) - 1.0), std::pow(P / Pk, -(g + 1.0) / (2.0 * g)) / (rho * c)};
	}

	struct Star {
		scalar p, u;         // the pressure and velocity both sides share
		scalar S_left;       // left wave: shock speed, or rarefaction head
		scalar S_right;      // right wave: shock speed, or rarefaction head
		scalar rho_left;     // density just left of the contact
		scalar rho_right;    // and just right of it
	};

	// ----- the state behind one wave ---------------------------------------------------
	inline scalar star_density(const phy::Fluid &f, scalar rho, scalar p_k, scalar p) {
		const scalar g = f.gamma;
		const scalar r = (p + f.p_inf) / (p_k + f.p_inf);

		if (p > p_k) {    // shock: the Hugoniot density ratio
			const scalar m = (g - 1.0) / (g + 1.0);
			return rho * (r + m) / (m * r + 1.0);
		}
		return rho * std::pow(r, 1.0 / g);    // rarefaction: isentropic
	}

	// ----- the speeds of the left and right waves: the shock, or the rarefaction's head
	inline scalar left_speed(const phy::Fluid &f, scalar rho, scalar p_k, scalar u_k, scalar p) {
		const scalar c = f.sound_speed(rho, p_k);
		if (p > p_k) {
			const scalar g = f.gamma;
			const scalar r = (p + f.p_inf) / (p_k + f.p_inf);
			return u_k - c * std::sqrt((g + 1.0) / (2.0 * g) * r + (g - 1.0) / (2.0 * g));
		}
		return u_k - c;
	}

	inline scalar right_speed(const phy::Fluid &f, scalar rho, scalar p_k, scalar u_k, scalar p) {
		const scalar c = f.sound_speed(rho, p_k);
		if (p > p_k) {
			const scalar g = f.gamma;
			const scalar r = (p + f.p_inf) / (p_k + f.p_inf);
			return u_k + c * std::sqrt((g + 1.0) / (2.0 * g) * r + (g - 1.0) / (2.0 * g));
		}
		return u_k + c;
	}

	// ----- Newton on the pressure function ---------------------------------------------
	// A stiffened fluid can be pulled down to -p_inf before it cavitates, so the
	// iterate is floored at the softer side's limit rather than at zero.
	inline Star riemann(const phy::Fluid &fL, scalar rhoL, scalar pL, scalar uL, const phy::Fluid &fR, scalar rhoR, scalar pR, scalar uR) {
		const scalar floor = -std::min(fL.p_inf, fR.p_inf) + 1.0;

		scalar p = std::max(0.5 * (pL + pR), floor);
		for (int it = 0; it < 200; it++) {
			const auto [fl, dfl] = wave_fn(fL, rhoL, pL, p);
			const auto [fr, dfr] = wave_fn(fR, rhoR, pR, p);

			const scalar res = fl + fr + (uR - uL);
			const scalar dp  = res / (dfl + dfr);
			const scalar pn  = std::max(p - dp, floor);

			if (std::abs(pn - p) < 1e-12 * std::abs(pn)) {
				p = pn;
				break;
			}
			p = pn;
		}

		const auto [fl, dfl] = wave_fn(fL, rhoL, pL, p);
		const auto [fr, dfr] = wave_fn(fR, rhoR, pR, p);

		return {.p         = p,
		        .u         = 0.5 * (uL + uR) + 0.5 * (fr - fl),
		        .S_left    = left_speed(fL, rhoL, pL, uL, p),
		        .S_right   = right_speed(fR, rhoR, pR, uR, p),
		        .rho_left  = star_density(fL, rhoL, pL, p),
		        .rho_right = star_density(fR, rhoR, pR, p)};
	}

	// ----- stage 1: the shock running through the water --------------------------------
	inline Star incident() {
		const phy::Fluid w = water();
		return riemann(w, RHO_POST, P_POST, U_POST, w, RHO_WATER, P_AMBIENT, 0.0);
	}

	// ----- stage 2: that shock arriving at the interface -------------------------------
	// the state that arrives is the star state of stage 1, for these numbers the
	// post-shock state itself to four digits
	inline Star impact() {
		const Star in = incident();
		return riemann(water(), in.rho_left, in.p, in.u, air(), RHO_AIR, P_AMBIENT, 0.0);
	}

	inline scalar impact_time() { return (X_INTERFACE - X_SHOCK) / incident().S_right; }

	// ----- where each wave is, at time t -------------------------------------------------
	struct Waves {
		scalar rarefaction;    // head of the wave reflected back into the water
		scalar tail;           // its tail, where the star region begins
		scalar interface;      // the water/air contact
		scalar shock;          // the shock transmitted into the air
	};

	inline Waves waves_at(scalar t) {
		const Star im   = impact();
		const scalar dt = t - impact_time();

		// the tail travels at u* - c, evaluated on the water side of the contact
		const scalar c_star = water().sound_speed(im.rho_left, im.p);

		return {X_INTERFACE + im.S_left * dt, X_INTERFACE + (im.u - c_star) * dt, X_INTERFACE + im.u * dt, X_INTERFACE + im.S_right * dt};
	}

	// ----- how hard the water side is to get right ---------------------------------------
	// p + p_inf = rho c^2 / gamma, and after the impact p is 141 kPa against a p_inf
	// of 343 MPa, so d(p)/p per d(rho)/rho is rho c^2 / p, about fifteen thousand:
	// the density has to be right to a few parts in a hundred thousand before the
	// pressure is right to a per cent. A property of the problem, not the scheme.
	inline scalar water_pressure_sensitivity() {
		const Star im  = impact();
		const scalar c = water().sound_speed(im.rho_left, im.p);
		return im.rho_left * c * c / im.p;
	}

	inline void report_exact() {
		const Star in   = incident();
		const Star im   = impact();
		const scalar t1 = impact_time();
		const Waves w   = waves_at(T_END);

		spdlog::info("shock tube (water into air) -- exact");
		spdlog::info("  incident shock in water   speed {:.1f} m/s, reaches the interface at t = {:.4e} s", in.S_right, t1);
		spdlog::info("                            behind it: rho {:.2f}, u {:.2f} m/s, p {:.4e} Pa", in.rho_left, in.u, in.p);
		spdlog::info("  at impact                 p* = {:.4e} Pa (down by a factor of {:.0f}), u* = {:.2f} m/s", im.p, in.p / im.p, im.u);
		spdlog::info("                            water side rho {:.2f}, air side rho {:.4f}", im.rho_left, im.rho_right);
		spdlog::info("  reflected into the water  rarefaction head at {:.1f} m/s", im.S_left);
		spdlog::info("  transmitted into the air  shock at {:.1f} m/s", im.S_right);
		spdlog::info("  at t = {:.1e} s          rarefaction {:+.4f} .. {:+.4f} | interface {:+.4f} | shock {:+.4f}", T_END, w.rarefaction, w.tail, w.interface, w.shock);
		spdlog::info("  water is stiff            1% error in its density is {:.0f}% error in its pressure", water_pressure_sensitivity());
	}

	// ===== measurements ==========================================================
	// The star region is sampled on both sides of the contact, midway between it
	// and the wave beyond -- inside the plateau for the whole run on either side.
	// The two are reported separately because they are not equally hard: the air
	// side is a plain gas and the water side carries the stiffness above. The two
	// columns only multi6 has: the interface width (cells with 0.01 < alpha < 0.99,
	// what the compression flux holds down) and how far out of equilibrium the
	// worst cell is (|p1 - p2| / p, round-off when the relaxation works).
	// =============================================================================
	struct Measured {
		scalar p_water;        // star pressure on the water side of the contact
		scalar p_air;          // and on the air side, where it is well conditioned
		scalar rho_air;        // the compressed air behind the transmitted shock
		scalar u_star;         // the interface velocity, read from the air side
		scalar interface;      // where alpha crosses one half
		scalar shock;          // where the air first compresses, going leftward
		scalar alpha_drift;    // how far alpha has left {0, 1} away from the interface
		// multi6 only
		int width;          // cells with 0.01 < alpha < 0.99
		scalar dp_relax;    // worst |p1 - p2| / p left in a cell
		int relax_fail;     // cells whose state the relaxation cannot solve
		scalar worst_x;     // and where the worst of them sits
		scalar worst_a;
	};

	template<typename EQ>
	Measured measure(const Solver<EQ> &solver, scalar t) {
		const auto &mesh = solver.mesh;
		const Waves w    = waves_at(t);
		Measured m{};

		const auto probe = [&](scalar x) { return mesh.find_leaf_index({x}); };

		const idtype cw = probe(0.5 * (w.tail + w.interface));
		if (cw >= 0) m.p_water = solver.W_arr[cw].p();

		const idtype ca = probe(0.5 * (w.interface + w.shock));
		if (ca >= 0) {
			m.p_air   = solver.W_arr[ca].p();
			m.u_star  = solver.W_arr[ca].u(0);
			m.rho_air = solver.W_arr[ca].rho2();
		}

		// ----- the interface: where alpha crosses one half ------------------------
		// interpolated between the two cells that straddle the crossing: it moves 72
		// mm over the run, fourteen cells, so a cell-granular answer would carry a
		// 7 % quantisation
		m.interface    = X_INTERFACE;
		scalar best    = -BOX_L;
		const auto own = solver.cell_view_own();
		for (size_t k = 0; k + 1 < own.size(); k++) {
			const idtype i = own[k], j = own[k + 1];
			const scalar ai = solver.W_arr[i].a(), aj = solver.W_arr[j].a();
			if (!(ai > 0.5 && aj <= 0.5)) continue;

			const scalar xi = mesh.cell_center(i)[0], xj = mesh.cell_center(j)[0];
			const scalar x = xi + (xj - xi) * (ai - 0.5) / (ai - aj);
			if (x > best) {
				best        = x;
				m.interface = x;
			}
		}

		// ----- the transmitted shock: the rightmost compressed air -----------------
		// its pressure ratio is only 1.4, so the air's density is the cleaner signal
		m.shock = X_INTERFACE;
		for (const idtype i: solver.cell_view_own()) {
			const auto &W = solver.W_arr[i];
			if (W.a() < 0.01 && W.rho2() > 1.05 * RHO_AIR) m.shock = std::max(m.shock, mesh.cell_center(i)[0]);
		}

		// ----- how pure the two phases have stayed, and multi6's equilibrium -------
		// over the whole domain: the alpha div(u) term acts wherever the flow
		// compresses or expands, not only at the contact
		for (const idtype i: solver.cell_view_own()) {
			const auto &W  = solver.W_arr[i];
			const scalar x = mesh.cell_center(i)[0];

			if constexpr (requires { W.p1(); }) {
				if (W.a() > 0.01 && W.a() < 0.99) m.width++;

				// a cell the relaxation cannot solve keeps two pressures
				auto U = solver.U_arr[i];
				if (!solver.eqn.relaxation(U)) m.relax_fail++;

				const scalar p   = std::max(std::abs(W.p()), 1.0);
				const scalar gap = std::abs(W.p1() - W.p2()) / p;
				if (gap > m.dp_relax) {
					m.dp_relax = gap;
					m.worst_x  = x;
					m.worst_a  = W.a();
				}
			}

			if (std::abs(x - m.interface) < 0.05) continue;    // the real interface
			m.alpha_drift = std::max(m.alpha_drift, std::min(std::abs(W.a()), std::abs(1.0 - W.a())));
		}
		return m;
	}

	// ===== the scorecard =========================================================
	template<typename EQ>
	void report_measured(const Solver<EQ> &solver, scalar t) {
		constexpr bool multi6 = is_multi6<EQ>;
		const Star im         = impact();
		const Waves w_ex      = waves_at(t);
		const Measured m      = measure(solver, t);

		spdlog::info("shock tube (water into air) -- {}measured at t = {:.4e}, {} cells", multi6 ? "multi6, " : "", t, static_cast<int>(solver.mesh.tree.size()));
		spdlog::info("  {:<22} {:>14} {:>14} {:>10}", "", "measured", "exact", "error");
		spdlog::info("  {:<22} {:>14.4e} {:>14.4e} {:>9.2f}%", "p* air side [Pa]", m.p_air, im.p, 100.0 * (m.p_air - im.p) / im.p);
		spdlog::info("  {:<22} {:>14.4f} {:>14.4f} {:>9.2f}%", "rho air behind shock", m.rho_air, im.rho_right, 100.0 * (m.rho_air - im.rho_right) / im.rho_right);
		spdlog::info("  {:<22} {:>14.2f} {:>14.2f} {:>9.2f}%", "u* [m/s]", m.u_star, im.u, 100.0 * (m.u_star - im.u) / im.u);
		spdlog::info("  {:<22} {:>14.4f} {:>14.4f} {:>9.2f}%", "interface [m]", m.interface, w_ex.interface, 100.0 * (m.interface - w_ex.interface) / (w_ex.interface - X_INTERFACE));
		spdlog::info("  {:<22} {:>14.4f} {:>14.4f} {:>9.2f}%", "transmitted shock [m]", m.shock, w_ex.shock, 100.0 * (m.shock - w_ex.shock) / (w_ex.shock - X_INTERFACE));

		// the water side, with the conditioning that makes it hard, so the number is
		// read for what it is rather than as a per cent next to the others
		spdlog::info("  {:<22} {:>14.4e} {:>14.4e} {:>9.0f}x", "p* water side [Pa]", m.p_water, im.p, m.p_water / im.p);
		if (!multi6)
			spdlog::info("      water's pressure carries {:.0f} times the relative error of its density, so the density here is off by {:.2e}",
			             water_pressure_sensitivity(),
			             (m.p_water - im.p) / im.p / water_pressure_sensitivity());

		// zero where the alpha equation is complete; 0.0939, the shock's compression
		// ratio, before the alpha div(u) source was wired
		spdlog::info("  {:<22} {:>14.4f}   (0 when alpha is advected, not conserved)", "alpha drift", m.alpha_drift);
		if (multi6) {
			spdlog::info("  {:<22} {:>14}   cells with 0.01 < alpha < 0.99", "interface width", m.width);
			spdlog::info("  {:<22} {:>14.2e}   worst |p1 - p2| / p, at x = {:+.4f} where alpha = {:.3e}", "out of equilibrium", m.dp_relax, m.worst_x, m.worst_a);
			spdlog::info("  {:<22} {:>14}   cells the relaxation could not solve", "relaxation failures", m.relax_fail);
		}
	}

	// ----- ACTI's work against a global-dt run on the same meshes, over the whole run
	template<typename EQ>
	void report_acti(const Solver<EQ> &solver) {
		int top = 0;
		for (int l: solver.acti_level_arr) top = std::max(top, l);
		spdlog::info("acti: {:.4e} cell updates, {:.4e} for global dt, ideal gain {:.2f}, {} time levels at the end", solver.acti_updates, solver.acti_updates_global, solver.acti_updates_global / solver.acti_updates, top + 1);
	}
}    // namespace shock_tube_multi
