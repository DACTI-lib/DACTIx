#pragma once

#include <bit>
#include <unordered_map>

#include "driver.hpp"
#include "mms_source.hpp"
#include "options.hpp"

// =================================================================================
// Manufactured solution for the compressible Navier-Stokes equations: the case
// the single run (mms.cpp) and the studies (mms_study.cpp) share. A smooth,
// periodic field of density, velocity and pressure is prescribed (derive.py),
// and the source that makes it an exact solution is added through
// Solver::set_sources (mms_source.hpp), so the discretisation error is measured
// against the prescribed field directly.
// =================================================================================
namespace mms {
	using namespace dacti;

	// ===== physics ===============================================================
	constexpr int ND = 2;

	using eq_t   = phy::NavierStokes<ND>;
	using prim_t = eq_t::prim_t;
	using solu_t = eq_t::solu_t;

	// the gas
	constexpr scalar P0    = 1.0e5;     // [Pa]
	constexpr scalar T0    = 300.0;     // [K]
	constexpr scalar GAMMA = 1.4;       // [-]
	constexpr scalar R_GAS = 287.15;    // [J/(kg K)]
	constexpr scalar PR    = 0.72;      // [-]
	constexpr scalar MU    = 1.0;       // [Pa s]; Roy et al.'s balance of viscous to inviscid terms

	// ===== case setup: the manufactured field ====================================
	// Roy et al. 2004, subsonic set, with the density amplitudes scaled to rho0 and
	// the wavenumbers made whole so the box, of side BOX_L centred on the origin,
	// is periodic. Mach is 0.2 to 0.4.
	// =============================================================================
	constexpr scalar BOX_L = 0.1;    // [m]

	struct Case {
		mms::Params P{};
		bool viscous = true;
		scalar t_conv;                  // L / u0
		std::array<scalar, 4> scale;    // amplitude of each field, for the norms

		// The cell average of the source, by 2 x 2 Gauss points (quad = 2), or its
		// value at the centre (quad = 1). The exact source integrates to zero over
		// the periodic box, and a finite-volume scheme conserves what its cells'
		// sources sum to: the midpoint sum is exact on a uniform mesh, but on a
		// graded mesh the sub-grids meet at the interfaces and the sum is O(h^2)
		// off, a net source that drifts the totals for as long as the run lasts.
		int quad = 2;

		Case(scalar mu, scalar speed, bool inviscid) :
		    viscous(!inviscid) {
			const scalar rho0 = P0 / (R_GAS * T0);
			P.L = BOX_L, P.c = speed, P.gamma = GAMMA, P.R = R_GAS, P.Pr = PR;
			P.mu   = inviscid ? 0.0 : mu;
			P.rho0 = rho0, P.u0 = 70.0, P.v0 = 90.0, P.p0 = P0;
			P.rho_x = 0.15 * rho0, P.rho_y = -0.10 * rho0;
			P.u_x = 5.0, P.u_y = -7.0;
			P.v_x = -15.0, P.v_y = 8.5;
			P.p_x = 0.2e5, P.p_y = 0.5e5;
			P.a_rx = 1, P.a_ry = 1;
			P.a_ux = 2, P.a_uy = 1;
			P.a_vx = 1, P.a_vy = 1;
			P.a_px = 2, P.a_py = 1;

			t_conv = BOX_L / P.u0;
			scale  = {std::abs(P.rho_x) + std::abs(P.rho_y), std::abs(P.u_x) + std::abs(P.u_y), std::abs(P.v_x) + std::abs(P.v_y), std::abs(P.p_x) + std::abs(P.p_y)};
		}

		prim_t exact(const vect<ND> &x, scalar t) const {
			const auto f = mms::exact(x[0], x[1], t, P);
			return prim_t::make(f[0], {f[1], f[2]}, f[3]);
		}

		solu_t source(const vect<ND> &x, scalar t) const {
			const auto s = mms::source(x[0], x[1], t, P);
			solu_t S;
			for (int k = 0; k < 4; k++) S[k] = s[k];
			return S;
		}

		solu_t source_cell(const vect<ND> &x, scalar h, scalar t) const {
			if (quad == 1) return source(x, t);
			constexpr scalar G = 0.28867513459481287;    // 1 / (2 sqrt 3): the Gauss points of [-1/2, 1/2]
			solu_t S{};
			for (const scalar sx: {-G, G})
				for (const scalar sy: {-G, G}) S += source({x[0] + sx * h, x[1] + sy * h}, t);
			return S * 0.25;
		}

		// another viscosity is another study: its own files
		std::string tag() const { return viscous ? example::tag("mu", P.mu, MU) : "_inviscid"; }
		// a travelling field is another study: its own files
		std::string travel_tag() const { return example::tag("c", P.c, 0.0); }
		const char *name() const { return viscous ? "Navier-Stokes" : "Euler"; }
	};

	// ===== numerical setup =======================================================
	constexpr scalar CFL         = 0.4;
	constexpr int LEVEL          = 6;
	constexpr scalar TIMES       = 3.0;    // convective times L / u0
	constexpr int SAMPLES        = 4;      // error samples per convective time
	constexpr const char *EVOLVE = "muscl_hancock";

	// ----- the frozen graded mesh -----------------------------------------------------
	// The field has no feature to refine on, so the mesh is prescribed: the finest
	// level inside a disc about the origin, finest - depth outside, and the tree's
	// 2:1 balance grades the levels between. It is set once and never adapted
	// again: a fixed non-uniform mesh with both orientations of level interface and
	// their corners, which is what the viscous flux across an interface is
	// verified on.
	constexpr int GRADED_DEPTH     = 2;
	constexpr scalar GRADED_RADIUS = 0.3;    // of L

	struct Graded {
		int depth = 0;    // 0: uniform

		bool on() const { return depth > 0; }
		std::string tag() const { return "graded" + std::to_string(depth); }
	};

	// ===== the equation, the mesh and the solver of one run ======================
	inline eq_t make_equation(const Case &cs) {
		auto fluid         = phy::make_fluid("air", "ideal");
		fluid.R            = R_GAS;
		fluid.Pr           = PR;
		fluid.viscosity_fn = phy::transport::tabulated;    // constant mu, as derived
		fluid.visc0        = cs.P.mu;
		fluid.cond0        = fluid.visc0 * fluid.heat_capacity() / fluid.Pr;
		eq_t eqn{fluid};
		eqn.viscous_on = cs.viscous;
		return eqn;
	}

	inline scalar h_min = 0.0;                                              // of the mesh in use, set by make_mesh; for cell_size_at
	inline std::unordered_map<unsigned long long, solu_t> steady_source;    // per cell, see configure; not thread-safe

	inline Mesh<ND> make_mesh(int level) {
		Mesh<ND> mesh(level, BOX_L);
		for (int d = 0; d < ND; d++) mesh.set_periodic(static_cast<Dim>(d), true);
		mesh.build_uniform();
		h_min = mesh.h_min;
		steady_source.clear();
		return mesh;
	}

	// ----- a cell's size and key from its centre --------------------------------------
	// The source callback gets a position, not a cell. On the quadtree a cell of
	// size 2^d h_min has its centre at an odd multiple of 2^(d-1) h_min from the box
	// corner, so d is the number of trailing zero bits of 2 (x + L/2) / h_min.
	inline scalar cell_size_at(const vect<ND> &x) {
		const auto m = static_cast<unsigned long long>(std::llround(2.0 * (x[0] + 0.5 * BOX_L) / h_min));
		return h_min * static_cast<scalar>(1ull << std::countr_zero(m));
	}

	// a cell's centre in half-cells of the finest level, x and y packed: one key per cell
	inline unsigned long long cell_key(const vect<ND> &x) {
		const auto mx = static_cast<unsigned long long>(std::llround(2.0 * (x[0] + 0.5 * BOX_L) / h_min));
		const auto my = static_cast<unsigned long long>(std::llround(2.0 * (x[1] + 0.5 * BOX_L) / h_min));
		return mx << 32 | my;
	}

	// ----- the solver: unlimited, the field is smooth and a limiter would clip it -----
	// The steady field's source is the same at every step and is the costly part
	// of one (four evaluations of a long expression, twice a step), so it is kept
	// per cell.
	inline void configure(Solver<eq_t> &solver, const Case &cs) {
		solver.set_convect("hllc");
		solver.set_limiter("unlimited");
		solver.set_viscous("weighted_corrected_average");
		solver.set_initial([&cs](const vect<ND> &x) { return cs.exact(x, 0.0); });
		solver.set_sources([&cs](const prim_t &, const vect<ND> &x, scalar t) {
			if (cs.P.c != 0.0) return cs.source_cell(x, cell_size_at(x), t);
			const auto [it, fresh] = steady_source.try_emplace(cell_key(x));
			if (fresh) it->second = cs.source_cell(x, cell_size_at(x), t);
			return it->second;
		});
		solver.apply_initial();
	}

	// ----- the graded mesh, frozen: adapt moves a cell one level per call --------------
	inline void freeze_graded(Solver<eq_t> &solver, Mesh<ND> &mesh, int level, const Graded &g) {
		if (!g.on()) return;
		const scalar r2 = GRADED_RADIUS * BOX_L * GRADED_RADIUS * BOX_L;
		solver.set_indicator("prescribed");    // every cell asks to refine, and the level cap says how far
		solver.set_level_cap([=](const vect<ND> &x) { return x[0] * x[0] + x[1] * x[1] < r2 ? level : level - g.depth; });

		for (int pass = 0; pass <= g.depth + 2; pass++) {
			const idtype before = mesh.tree.size();
			solver.apply_initial();
			solver.adapt(0.0, 0.5, 0.0);
			if (mesh.tree.size() == before) break;
		}
		solver.apply_initial();    // the point value at every centre, as on the uniform mesh
	}

	inline long count_at_level(const Mesh<ND> &mesh, int level) {
		long n = 0;
		for (idtype i = 0; i < static_cast<idtype>(mesh.tree.size()); i++)
			if (mesh.is_active(i) && mesh.tree[i].level == level) n++;
		return n;
	}
}    // namespace mms
