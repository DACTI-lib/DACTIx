#pragma once

#include "driver.hpp"

// =================================================================================
// Supersonic flow over an infinitely thin flat plate at angle of attack: the case
// the single run (thin_plate.cpp) and the studies (thin_plate_study.cpp) share.
// A zero-thickness plate of unit chord inclined to a Mach 3 free stream; the
// lower surface turns the flow behind an attached oblique shock, the upper
// through a Prandtl-Meyer fan.
// =================================================================================
namespace thin_plate {
	using namespace dacti;

	// ===== physics ===============================================================
	constexpr int ND = 2;

	using eq_t = phy::Euler<ND>;

	// the free stream: gamma p / rho = 1, so the sound speed is 1 and u is the Mach number
	constexpr scalar MACH    = 3.0;
	constexpr scalar RHO_INF = 1.4;
	constexpr scalar P_INF   = 1.0;
	constexpr scalar GAMMA   = 1.4;
	constexpr scalar Q_REF   = 0.5 * RHO_INF * MACH * MACH;    // dynamic pressure, for the coefficients

	inline eq_t::prim_t W_freestream() { return eq_t::prim_t::make(RHO_INF, {MACH, 0.0}, P_INF); }

	// ===== case setup ============================================================
	// A square domain of side L centred on the origin, the plate's centre at the
	// origin. The run lasts T_END, steady by t ~ 3 at every level.
	// =============================================================================
	constexpr scalar L     = 2.0;
	constexpr scalar CHORD = 1.0;
	constexpr scalar ALPHA = 30.0;    // angle of attack, degrees (default)
	constexpr scalar DEG   = PI / 180.0;
	constexpr scalar T_END = 5.0;

	// ----- the plate ---------------------------------------------------------------
	// normalize = false so CHORD is the length in mesh units. -alpha: the plate
	// DESCENDS going downstream, so the free stream along +x is turned down by alpha
	// and the fluid beneath it is compressed -- shock below, expansion above, lift
	// up.
	inline mesh::Object plate(scalar alpha) { return {mesh::geom::Line(CHORD), {.angles = {0.0, 0.0, -alpha}}}; }

	// ===== numerical setup =======================================================
	constexpr int LEVEL          = 8;    // chord / h = 128
	constexpr scalar CFL         = 0.4;
	constexpr int ADAPT_INTERVAL = 4;
	constexpr scalar REFINE_TOL  = 0.05;
	constexpr scalar COARSEN_TOL = 0.01;
	constexpr scalar TRAVEL      = driver::evolve::MAX_CELL_TRAVEL;
	constexpr const char *EVOLVE = "muscl_hancock";

	// ----- the mesh with the plate in it ---------------------------------------------
	// build() rather than build_uniform(): the object path refines toward the plate
	// so the zero-thickness surface is resolved before the run starts (adapt()
	// freezes object-adjacent cells, so AMR alone could not). uniform: every cell at
	// the finest level, for the uniform reference.
	inline Mesh<ND> &with_plate(Mesh<ND> &mesh, scalar alpha, bool uniform = false) {
		mesh.add_object(plate(alpha));
		if (uniform)
			mesh.build_uniform();
		else
			mesh.build();
		return mesh;
	}

	// ----- the solver: scheme, initial state, boundaries -----------------------------
	inline void configure(Solver<eq_t> &solver) {
		solver.set_limiter("barth_jespersen");
		// The shock carbuncle fix stays off: the plate's shock is oblique and the
		// fix only fires on the tip cell, where the transverse pressure gradient is
		// geometric, not a front instability. On it moves the tip pressure and the
		// coarse-level Cl and Cd (rerun of 2026-10-22).
		solver.set_convect("hllc", false);
		solver.set_indicator("density_gradient");

		solver.set_initial([](const vect<ND> &) { return W_freestream(); });

		// supersonic inflow: every characteristic points in, so the whole state is
		// imposed; at Mach 3 the shock and fan leave through the other three sides
		solver.set_domain_bc(X_NEG, phy::bc::prescribed<eq_t>(W_freestream()));
		solver.set_domain_bc({X_POS, Y_POS, Y_NEG}, "outflow");
		solver.set_object_bc(0, "free_slip");    // inviscid wall
	}
}    // namespace thin_plate
