#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "../algebra.hpp"
#include "../variable.hpp"
#include "concepts.hpp"

namespace dacti {
	// ----- Robin boundary condition in general form ------------------------------
	// On the fluid side at the boundary:
	//		phi_g = value + length * dphi/dn, n the boundary normal into the fluid
	//
	// For Dirichlet: 	length = 0;
	// For Neumann:		value  = 0, length is ignored
	// -----------------------------------------------------------------------------
	struct Robin {
		static constexpr scalar NEUMANN = std::numeric_limits<scalar>::infinity();

		scalar value  = 0.0;
		scalar length = 0.0;

		static Robin dirichlet(scalar val) noexcept { return {val, 0.0}; }
		static Robin neumann() noexcept { return {0.0, NEUMANN}; }
		bool is_neumann() const noexcept { return std::isinf(length); }
	};

	// ----- wall condition given at a face in general Robin form ------------------
	template<int ND>
	struct WallRobin {
		std::array<Robin, ND> u{};    // velocity, componentwise;
		std::optional<Robin> T{};     // temperature; none: adiabatic, no heat flux
	};

	// ----- wall condition input --------------------------------------------------
	template<int ND>
	struct WallInput {
		idtype idx;         // the boundary cell index
		scalar t;           // time
		scalar p_w;         // wall pressure
		scalar T_g;         // fluid temperature at the face, current estimate
		vect<ND> normal;    // wall normal, into the fluid
		vect<ND> x;         // face center
		vect<ND> dT_t;      // tangential temperature gradient at the wall; zero where unknown
	};


	// ----- BC struct: boundary conditions ----------------------------------------
	// A boundary is one of two kinds:
	//
	//	open: Waves cross it. inflow, outflow, far field, symmetry plane.
	//
	// 		convective flux: Riemann solve against the ghost state
	// 		gradients & viscous flux: take the ghost of cell's own state
	//
	//	wall: impermeable.
	//
	// 		convective flux: wall pressure p_w alone.
	// 		viscous flux: take the fluid's velocity and temperature at wall face
	// 					  (u_g, T_g), given by the wall in Robin form.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	struct BC {
		static constexpr int ND = EQ::ND;
		using vect_t            = vect<ND>;

		// ----- open BC callback, directly called in flux and gradient kernels ----
		using open_t = std::function<prim_t<EQ>(const prim_t<EQ> &W,     // boundary cell state
		                                        const vect_t &normal,    // normal, into the fluid
		                                        const vect_t &x,         // face centre
		                                        scalar t)>;              // time
		open_t open  = nullptr;

		// ----- wall BC callback, called in wall_face in wall.hpp -----------------
		using wall_t = std::function<WallRobin<ND>(const WallInput<ND> &)>;
		wall_t wall  = nullptr;

		// ----- wall's own velocity and temperature -------------------------------
		vect_t u_w{};
		std::optional<scalar> T_w{};    // none: adiabatic

		// ----- configuration -----------------------------------------------------
		bool is_set() const { return static_cast<bool>(open) || static_cast<bool>(wall); }
		bool is_wall() const { return static_cast<bool>(wall); }

		// ----- boundary state for inter-/extrapolation ---------------------------
		// For walls:	u, T = u_w, T_w; rho = rho(p_cell, T_w)
		// For opens:	the ghost state
		// -------------------------------------------------------------------------
		prim_t<EQ> interpolation_state(const EQ &eqn,
		                               const prim_t<EQ> &W,
		                               const vect_t &normal,
		                               const vect_t &x,
		                               scalar t) const {
			if (!is_wall()) return open(W, normal, x, t);

			prim_t<EQ> W_wall = W;
			for (int d = 0; d < ND; d++)
				W_wall.u(d) = u_w[d];
			if constexpr (phy::HasSingleFluid<EQ>) {
				if (T_w) W_wall.rho() = eqn.density(W.p(), *T_w);
			} else {
				if (T_w) throw std::invalid_argument("BC: a wall temperature needs a single-fluid model");
			}
			return W_wall;
		}
	};
}    // namespace dacti

namespace dacti::phy::bc {
	// ----- Outflow: zero-gradient extrapolation, ghost = inner -------------------
	template<typename EQ>
	BC<EQ> outflow() {
		return {.open = [](const prim_t<EQ> &W,
		                   const vect_t<EQ> &,
		                   const vect_t<EQ> &,
		                   scalar) {
			return W;
		}};
	}

	// ----- Far field: with a prescribed pressure ---------------------------------
	template<typename EQ>
	BC<EQ> far_field(scalar p) {
		return {.open = [p](const prim_t<EQ> &W,
		                    const vect_t<EQ> &,
		                    const vect_t<EQ> &,
		                    scalar) {
			prim_t<EQ> G = W;
			G.p()        = p;
			return G;
		}};
	}

	// ----- Reflective: a symmetry plane, u_ghost = u_inner - 2(u_inner · n) n ----
	template<typename EQ>
	BC<EQ> reflective() {
		return {.open = [](const prim_t<EQ> &W,
		                   const vect_t<EQ> &normal,
		                   const vect_t<EQ> &,
		                   scalar) {
			prim_t<EQ> W_ghost   = W;
			const scalar u_dot_n = inner(W.u(), normal);
			for (int d = 0; d < EQ::ND; d++)
				W_ghost.u(d) -= 2.0 * u_dot_n * normal[d];
			return W_ghost;
		}};
	}

	// ----- Prescribed: constant ghost state, set at construction -----------------
	template<typename EQ>
	BC<EQ> prescribed(prim_t<EQ> state) {
		auto fn = [state](const prim_t<EQ> &, const vect_t<EQ> &, const vect_t<EQ> &, scalar) {
			return state;
		};
		return {.open = fn};
	}

	// ----- Prescribed unsteady: ghost state is a function of (x, t) --------------
	template<typename EQ>
	BC<EQ> prescribed(std::function<prim_t<EQ>(const vect_t<EQ> &, scalar)> fn) {
		auto wrapped = [fn](const prim_t<EQ> &, const vect_t<EQ> &, const vect_t<EQ> &x, scalar t) {
			return fn(x, t);
		};
		return {.open = wrapped};
	}

	// ----- Free-slip wall: no shear, adiabatic -----------------------------------
	template<typename EQ>
	BC<EQ> free_slip() {
		return {.wall = [](const WallInput<EQ::ND> &) {
			WallRobin<EQ::ND> w;
			w.u.fill(Robin::neumann());
			return w;
		}};
	}

	// ----- No-slip wall: wall at rest, adiabatic ---------------------------------
	template<typename EQ>
	BC<EQ> no_slip() {
		return {.wall = [](const WallInput<EQ::ND> &) { return WallRobin<EQ::ND>{}; }};
	}

	// ----- Isothermal wall: (u_g, T_g) = (u_w, T_w) ------------------------------
	template<typename EQ>
	BC<EQ> isothermal_wall(const EQ &, scalar T_wall, vect_t<EQ> U_wall) {
		constexpr int ND = EQ::ND;

		WallRobin<ND> d;
		for (int i = 0; i < ND; i++)
			d.u[i] = Robin::dirichlet(U_wall[i]);
		d.T = Robin::dirichlet(T_wall);

		return {.wall = [d](const WallInput<ND> &) { return d; }, .u_w = U_wall, .T_w = T_wall};
	}

	// ----- Maxwell-Smoluchowski wall ---------------------------------------------
	// First-order velocity slip and temperature jump
	//
	//    u_g,t = u_w,t + (2 - chi_v) / chi_v * lambda * du_t/dn
	// 					+  mu / (2 Pr rho T) * dT/dt
	//    T_g   = T_w   + (2 - chi_T) / chi_T * lambda * dT/dn
	// 										  * 2 gamma / (gamma + 1) / Pr
	//
	// lambda -> 0	: isothermal wall
	// lambda -> inf: free-slip wall
	// -----------------------------------------------------------------------------
	template<typename EQ>
	BC<EQ> maxwell_smoluchowski_wall(const EQ &eqn,
	                                 scalar T_wall,
	                                 vect_t<EQ> U_wall,
	                                 scalar chi_v = 1.0,
	                                 scalar chi_T = 1.0) {
		constexpr int ND = EQ::ND;

		if (chi_v <= 0 || chi_v > 1 || chi_T <= 0 || chi_T > 1)
			throw std::invalid_argument("maxwell_smoluchowski_wall: accommodation coefficients must be in (0, 1]");

		const scalar A_v = (2.0 - chi_v) / chi_v;
		const scalar A_T = (2.0 - chi_T) / chi_T;

		auto fluid = [&eqn, T_wall, U_wall, A_v, A_T](const WallInput<ND> &w) {
			const auto &fluid   = eqn.fluid;
			const scalar rho    = eqn.density(w.p_w, w.T_g);
			const scalar mu     = fluid.viscosity(w.T_g);
			const scalar lambda = fluid.mean_free_path(rho);
			const scalar creep  = mu / (2.0 * fluid.Pr * rho * w.T_g);
			const scalar jump   = A_T * 2.0 * fluid.gamma / (fluid.gamma + 1.0) / fluid.Pr;

			WallRobin<ND> d;
			for (int i = 0; i < ND; i++) d.u[i] = {U_wall[i] + creep * w.dT_t[i], A_v * lambda};
			d.T = Robin{T_wall, jump * lambda};
			return d;
		};

		return {.wall = fluid, .u_w = U_wall, .T_w = T_wall};
	}

	// -----------------------------------------------------------------------------
	//  Runtime selection for BCs that require no user input
	// -----------------------------------------------------------------------------
	template<typename EQ>
	BC<EQ> make_bc(const std::string &name) {
		if (name == "outflow") return outflow<EQ>();
		if (name == "reflective") return reflective<EQ>();
		if (name == "no_slip") return no_slip<EQ>();
		if (name == "free_slip") return free_slip<EQ>();
		throw std::invalid_argument("unknown BC type: " + name);
	}
}    // namespace dacti::phy::bc
