#pragma once

#include "driver.hpp"

// =================================================================================
// A shock in water striking a water/air interface, one dimension, on either
// two-phase model. Ported from the old solver's cases/shockTube.toml, which is
// two initial discontinuities rather than one:
//
// 		x < -0.3      water, moving   rho = 1094, u = 149 m/s, p = 260 MPa
// 		-0.3 .. 0.5   water, at rest  rho = 1000, u = 0,       p = 0.1 MPa
// 		x > 0.5       air,   at rest  rho = 1.0,  u = 0,       p = 0.1 MPa
//
// The first pair is a shock (the left state is the Rankine-Hugoniot partner of
// the water at rest, so it translates at 1739 m/s); the second shares its
// pressure and velocity, so it is a stationary contact until the shock arrives,
// at t = 4.6e-4 s. Water meeting air is an impedance drop of nearly four orders
// of magnitude: the pressure at the interface collapses from 260 MPa to 278 kPa,
// a strong rarefaction runs back into the water, and the interface is thrown
// forward at 300 m/s. The end time leaves 2.4e-4 s of that, every wave still
// inside the tube. The original case had the air at rho = 0.1; at 1.0 it is
// ordinary air, and the case is unchanged in kind.
//
// The two models: MULTI5, Allaire's five-equation model, one pressure for both
// phases and a volume fraction that is advected and never recomputed; MULTI6,
// the six-equation model with stiff pressure relaxation, a pressure per phase
// and a volume fraction the relaxation rebuilds every step out of the two
// phasic energy rows.
// =================================================================================
namespace shock_tube_multi {
	using namespace dacti;

	// ===== physics ===============================================================
	constexpr int ND = 1;

	template<typename EQ>
	constexpr bool is_multi6 = std::is_same_v<EQ, phy::Multi6<ND>>;

	inline phy::Fluid water() { return phy::make_fluid("water", "stiff"); }
	inline phy::Fluid air() { return phy::make_fluid("air", "stiff"); }

	// ===== case setup ============================================================
	constexpr scalar BOX_L       = 2.0;     // tube length; the domain is [-1, 1]
	constexpr scalar X_SHOCK     = -0.3;    // the shock, at t = 0
	constexpr scalar X_INTERFACE = 0.5;     // the water/air contact, at t = 0

	constexpr scalar RHO_POST = 1094.0;    // water behind the shock
	constexpr scalar U_POST   = 149.0;
	constexpr scalar P_POST   = 2.6e8;

	constexpr scalar RHO_WATER = 1000.0;    // water ahead of it, at rest
	constexpr scalar RHO_AIR   = 1.0;       // air beyond the interface, at rest
	constexpr scalar P_AMBIENT = 1.0e5;

	constexpr scalar T_END = 7.0e-4;

	// ----- states: the two mass rows are PARTIAL densities, the absent phase zero --
	// multi6 gives each phase the pressure p, which agree exactly in an
	// equilibrium state, as every state built here is
	template<typename EQ>
	typename EQ::prim_t W_state(scalar rho_water, scalar rho_air, scalar u, scalar p, scalar a) {
		return EQ::prim_t::make(a, rho_water, rho_air, {u}, p);
	}

	template<typename EQ>
	typename EQ::prim_t W_initial(const vect<ND> &x) {
		if (x[0] > X_INTERFACE) return W_state<EQ>(RHO_WATER, RHO_AIR, 0.0, P_AMBIENT, 0.0);
		if (x[0] < X_SHOCK) return W_state<EQ>(RHO_POST, RHO_AIR, U_POST, P_POST, 1.0);
		return W_state<EQ>(RHO_WATER, RHO_AIR, 0.0, P_AMBIENT, 1.0);
	}

	// ===== numerical setup =======================================================
	// The adapted mesh is the case proper; a uniform one is where each scheme's
	// behaviour on this problem is studied.
	//
	// The original case pinned its levels equal, and so did this one until the
	// pressure undershoot at the rarefaction tail was tracked down: a start-up
	// error at the impact (cell by cell p - p* = -rho c (u - u*), a 0.15 % velocity
	// overshoot that rho c = 1.5e6 reports as -4e5 Pa), removed by resolving the
	// impact. Adapted to level 13 the case runs on ~320 cells, fewer than the
	// uniform 512 it replaces, with every error at or under 0.01 %.
	// =============================================================================
	constexpr scalar CFL          = 0.5;
	constexpr int AMR_LEVEL       = 13;    // refinement cap, 8192 cells if uniform
	constexpr int ADAPT_INTERVAL  = 4;     // steps
	constexpr scalar REFINE_TOL   = 0.001;
	constexpr scalar COARSEN_TOL  = 0.0002;
	constexpr int UNI_LEVEL       = 9;     // 512 cells over the 2 m tube
	constexpr int N_FRAMES        = 20;    // on flow time: the only way to be sure of catching both sides of the impact
	constexpr const char *EVOLVE  = "muscl_hancock";
	constexpr const char *LIMITER = "barth_jespersen";

	// ----- refinement indicator ----------------------------------------------------
	// Two sensors, because neither finds both features. The interface is a contact
	// -- rho and alpha jump, p does not -- so only the density gradient sees it; on
	// the pressure sensor alone the interface coarsens away and its position error
	// goes to 5.8 %. The rarefaction is the opposite: rho moves 0.2 % per cell there
	// while p sweeps 7.8e6 Pa, so only a pressure sensor sees it, and it has to be
	// normalised by rho c^2 rather than by p. multi6 has no single pressure row to
	// differentiate and supplies `pressure_gradient` for exactly this.
	template<typename EQ>
	scheme::indicator_t<EQ> refine_indicator() {
		using namespace scheme::indicator;
		return max_of<EQ>({density_gradient<EQ>(), acoustic_gradient<EQ>()});
	}

	// ----- the solver ----------------------------------------------------------------
	template<typename EQ>
	void configure(Solver<EQ> &solver) {
		solver.set_initial(W_initial<EQ>);
		// "minmod" is the more diffusive choice, and it is what the old solver
		// limited with. On a uniform 512 it is the difference between p dipping to
		// -4.3e5 at the rarefaction tail and staying positive at +2.8e4, paid for
		// with one cell on the transmitted shock and 6x on the water's density.
		// Adapted, the two are within a few 1e-7 of each other.
		solver.set_limiter(LIMITER);
		solver.set_convect("hllc");
		solver.set_indicator(refine_indicator<EQ>());

		// Both fluids carry their real viscosity and conductivity; at this scale the
		// diffusive step limit comes out six orders of magnitude above the acoustic
		// one, so they change nothing, and the case does not have to claim them away.
		if constexpr (!is_multi6<EQ>) solver.set_viscous("weighted_corrected_average");

		// zero-gradient at both ends: no wave reaches them inside the run
		solver.set_domain_bc({X_NEG, X_POS}, "outflow");
	}

	// ----- the fields: alpha, the two partial densities, and multi6's two pressures --
	// the pair is the whole of what multi6 adds, and the only way to see the
	// relaxation work
	template<typename EQ>
	void add_observers(Driver<EQ> &driver) {
		using prim_t = typename EQ::prim_t;
		driver.add_field_observer({"alpha", [](size_t, const prim_t &W, const EQ &) { return W.a(); }});
		driver.add_field_observer({"rho_water", [](size_t, const prim_t &W, const EQ &) { return W.rho1(); }});
		driver.add_field_observer({"rho_air", [](size_t, const prim_t &W, const EQ &) { return W.rho2(); }});
		if constexpr (is_multi6<EQ>) {
			driver.add_field_observer({"p_water", [](size_t, const prim_t &W, const EQ &) { return W.p1(); }});
			driver.add_field_observer({"p_air", [](size_t, const prim_t &W, const EQ &) { return W.p2(); }});
		}
	}
}    // namespace shock_tube_multi
