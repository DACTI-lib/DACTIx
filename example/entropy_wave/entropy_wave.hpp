#pragma once

#include "driver.hpp"

// =================================================================================
// The entropy spot: a Gaussian spot of light gas carried obliquely across a
// periodic box at uniform pressure, an exact solution of the Euler equations
// with the density advected unchanged. The case, shared by the single run
// (entropy_wave.cpp) and the convergence study (entropy_wave_study.cpp): the
// spot and its exact solution, the mesh that follows it, and how one run is
// set up.
// =================================================================================
namespace entropy_wave {
	using namespace dacti;

	// ===== physics ===============================================================
	constexpr int ND = 2;

	using eq_t   = phy::Euler<ND>;
	using prim_t = eq_t::prim_t;

	inline phy::Fluid gas() { return phy::make_fluid("argon", "ideal"); }

	// ===== case setup ============================================================
	// [-0.5, 0.5]^2, periodic both ways. The stream less the spot, in units of
	// the box and the pressure; the run ends at T_END.
	// =============================================================================
	constexpr scalar BOX_L  = 1.0;
	constexpr scalar P0     = 1.0;
	constexpr scalar U0     = 0.3;    // the stream, oblique to the mesh
	constexpr scalar V0     = 0.2;
	constexpr scalar RHO_LO = 0.5;                // at the spot's centre
	constexpr scalar RHO_HI = 8.0;                // the stream
	constexpr scalar SIGMA  = BOX_L / 16.0;       // the spot's width
	constexpr scalar AMP    = RHO_HI - RHO_LO;    // the spot's depth, what the errors are measured against
	constexpr scalar T_END  = 1.0;

	// ----- the exact solution ----------------------------------------------------
	inline scalar rho_exact(const vect<ND> &x, scalar t) {
		const scalar dx = x[0] - U0 * t,
		             dy = x[1] - V0 * t;

		scalar sum = 0.0;
		for (int i = -1; i <= 1; i++)
			for (int j = -1; j <= 1; j++) {
				const scalar rx = dx - i * BOX_L, ry = dy - j * BOX_L;
				sum += std::exp(-0.5 * (rx * rx + ry * ry) / (SIGMA * SIGMA));
			}
		return RHO_HI - AMP * sum;
	}

	inline prim_t W_exact(const vect<ND> &x, scalar t) { return prim_t::make(rho_exact(x, t), {U0, V0}, P0); }

	// ===== numerical setup =======================================================
	// Graded from the finest level L on the spot down to L - DEPTH in the
	// background, a level per factor 2^GRADE in the indicator; REFINE has to stay
	// above 2^GRADE COARSEN or cells flip between two levels on alternate adapts.
	// TRAVEL raises ACTI's budget to cover the mesh's spread of 2^DEPTH (a budget
	// of c allows c / CFL);
	// =============================================================================
	constexpr scalar CFL     = 0.4;
	constexpr int DEPTH      = 6;
	constexpr scalar REFINE  = 1.2;
	constexpr scalar COARSEN = 0.12;
	constexpr scalar GRADE   = 3.0;
	constexpr scalar TRAVEL  = 32.0;
	static_assert(REFINE > 8.0 * COARSEN, "refine must exceed 2^GRADE coarsen");

	// ----- the four runs ---------------------------------------------------------
	//   uniform      global dt on the uniform mesh at L      the reference
	//   amr          global dt on the graded mesh            the coarse cells' error
	//   acti         ACTI on the same mesh                   ... plus local time stepping
	//   acti_nosync  ... without the gradient synchronisation (Solver::acti_sync_grad)
	// -----------------------------------------------------------------------------
	enum class Run { uniform,
		               amr,
		               acti,
		               acti_nosync };

	inline const char *run_name(Run run) {
		constexpr const char *NAME[] = {"uniform", "amr", "acti", "acti_nosync"};
		return NAME[static_cast<int>(run)];
	}
	inline bool graded(Run run) { return run != Run::uniform; }
	inline bool acti(Run run) { return run == Run::acti || run == Run::acti_nosync; }

	// ----- the mesh that follows the spot ------------------------------------------
	inline scheme::indicator_t<eq_t> spot_indicator(scalar h_min) {
		const scalar grad_scale = AMP * std::exp(-0.5) / SIGMA;    // the spot's steepest density gradient
		return [h_min, grad_scale](const prim_t &W,
		                           const eq_t::grad_t &dW,
		                           scalar h,
		                           const eq_t &) {
			return std::max(std::hypot(dW.rho(0), dW.rho(1)) / grad_scale, (RHO_HI - W.rho()) / AMP) *
			       std::pow(h / h_min, GRADE);
		};
	}

	// ===== one run ===============================================================

	// ----- mesh ------------------------------------------------------------------
	inline void build_mesh(Mesh<ND> &mesh) {
		for (int d = 0; d < ND; d++) mesh.set_periodic(static_cast<Dim>(d), true);
		mesh.build_uniform();
	}

	// ----- the solver ------------------------------------------------------------
	inline void setup_solver(Solver<eq_t> &solver, Run run) {
		solver.set_convect("hllc");
		solver.set_limiter("unlimited");
		solver.set_initial([](const vect<ND> &x) { return W_exact(x, 0.0); });
		solver.apply_initial();
		solver.acti_sync_grad = run != Run::acti_nosync;
		if (graded(run)) {
			solver.set_indicator(spot_indicator(solver.mesh.h_min));
			solver.set_level_floor(solver.mesh.tree.max_level - DEPTH);
			solver.adapt_to_initial(REFINE, COARSEN, DEPTH + 1);
		}
	}

	// ----- the driver ------------------------------------------------------------
	inline void setup_driver(Driver<eq_t> &driver, Run run) {
		driver.cfl              = CFL;
		driver.end_time         = T_END;
		driver.max_time_steps   = 1 << 30;
		driver.acti_cell_travel = TRAVEL;
		driver.set_writer("htg");
		driver.set_evolve(acti(run) ? "acti" : "muscl_hancock");
		if (graded(run)) {
			driver.set_adapt(1, REFINE, COARSEN);
			driver.adapt_buffer = 0;
		}
	}
}    // namespace entropy_wave
