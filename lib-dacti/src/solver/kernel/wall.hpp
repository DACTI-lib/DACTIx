#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>

#include "../../mesh.hpp"
#include "../../physics/boundary.hpp"
#include "../../physics/concepts.hpp"

// ====== Wall: the numerics =======================================================
// Turns a wall condition's Robin conditions (BC::wall, physics/boundary.hpp)
// into the fluid-side face state and the ghost cell the kernels need:
//   WallStencil: the boundary cell (and, with Mesh::quadratic_wall, the second
//                cell along the face axis); wall-gradient weights, Robin solve.
//   wall_face  : face state, ghost state and slip flag of a boundary face.
//   wall_ghost : the ghost alone, for cell-centered stencils (gradient, curvature).
// Flux (solver/kernel/flux.hpp): Riemann solve against the mirror about the true
// wall normal; on a thin body (BoundaryFace::thin) the tangential stream is shut
// over the solid share (BoundaryFace::fluid_fraction). Viscous: face state plus
// the compact cell/ghost difference.
// =================================================================================
namespace dacti::kernel {
	template<typename EQ>
	struct WallStencil {
		static constexpr int ND = EQ::ND;

		using prim_t = prim_t<EQ>;
		using grad_t = grad_t<EQ>;

		bool has_W2;    // false: the linear versions apply

		idtype idx;           // boundary cell
		prim_t W1;            // boundary cell state
		prim_t W2;            // 2nd boundary cell state
		scalar d1;            // distance from the boundary cell center to the wall
		scalar r;             // d2 / d1, d2 that of the second cell center
		const grad_t *dW1;    // boundary cell gradient; nullptr in the pass that builds it
		vect<ND> normal;      // wall normal, into the fluid
		vect<ND> x;           // face centre
		scalar t;             // time

		WallStencil() = default;

		// ----- construct the wall stencil of a boundary face ---------------------
		template<typename StateAt>
		WallStencil(const Mesh<ND> &mesh,
		            const mesh::BoundaryFace<ND> &bf,
		            const prim_t &W,       // boundary cell state
		            const grad_t *dW,      // boundary cell gradient
		            StateAt &&state_at,    // neighboring cells state (synced)
		            scalar time) :
		    has_W2(false),
		    idx(bf.inner),
		    W1(W),
		    W2(W),
		    d1(0.5 * mesh.cell_size(bf.inner)),
		    r(3.0),
		    dW1(dW),
		    normal(bf.normal),
		    x(mesh.face_center(bf)),
		    t(time) {

			prim_t W_sum{};
			int n = 0;
			for (const idtype j: bf.inner2) {
				if (j < 0) break;
				W_sum += state_at(j);
				n++;
			}
			if (n == 0) return;

			W2     = W_sum / static_cast<scalar>(n);
			has_W2 = true;
			r      = 2.0 + mesh.cell_size(bf.inner2[0]) / mesh.cell_size(bf.inner);
		}

		// ----- gradient at wall: dphi / dn ---------------------------------------
		// slope at the wall of the parabola through phi_g, phi_1, phi_2:
		//   dphi/dn = c_g phi_g + c_1 phi_1 + c_2 phi_2
		// phi_g is the wall value (given for Dirichlet, else solved for).
		// uniform mesh: (-8 phi_g + 9 phi_1 - phi_2) / (3h); linear: (phi_1 - phi_g) / (h/2)
		// -------------------------------------------------------------------------
		scalar coeff_g() const { return has_W2 ? -(1.0 + r) / (r * d1) : -1.0 / d1; }
		scalar coeff_1() const { return has_W2 ? r / ((r - 1.0) * d1) : 1.0 / d1; }
		scalar coeff_2() const { return has_W2 ? -1.0 / (r * (r - 1.0) * d1) : 0.0; }

		// ----- wall value that leads to Neumann bc, i.e., d phi/dn = 0 -----------
		scalar value_for_neumann(scalar phi1, scalar phi2) const {
			return has_W2 ? (r * r * phi1 - phi2) / (r * r - 1.0) : phi1;
		}

		// ----- wall value under a Robin condition --------------------------------
		// phi_g = value + length * (c_g phi_g + c_1 phi_1 + c_2 phi_2), solved for
		// phi_g; a Dirichlet condition gives its value, a Neumann one the value
		// with no wall gradient
		// -------------------------------------------------------------------------
		scalar robin_solve(const Robin &rob, scalar phi1, scalar phi2) const {
			if (rob.is_neumann()) return value_for_neumann(phi1, phi2);
			return (rob.value + rob.length * (coeff_1() * phi1 + coeff_2() * phi2)) / (1.0 - rob.length * coeff_g());
		}

		// ----- ghost value at -d1, extrapolated from phi_g, phi_1, phi_2 ---------
		scalar value_at_ghost(scalar phi_g, scalar phi1, scalar phi2) const {
			if (!has_W2) return 2.0 * phi_g - phi1;
			return (2.0 * (1.0 + r) * (r - 1.0) * phi_g - r * (1.0 + r) * phi1 + 2.0 * phi2) / (r * (r - 1.0));
		}

		// ----- value linearly extrapolated to the wall from phi_1 and phi_2 ------
		scalar value_at_wall(scalar phi1, scalar phi2) const {
			return has_W2 ? r / (r - 1.0) * phi1 - 1.0 / (r - 1.0) * phi2 : phi1;
		}

		// ----- pressure at the wall, guarded -------------------------------------
		scalar p_wall() const {
			const scalar pw = value_at_wall(W1.p(), W2.p());
			return pw > 0.5 * W1.p() ? pw : W1.p();
		}

		// ----- pressure at the ghost center --------------------------------------
		scalar p_ghost() const {
			if (!has_W2) return W1.p();
			return (r + 1.0) / (r - 1.0) * W1.p() - 2.0 / (r - 1.0) * W2.p();
		}
	};


	// ----- what wall_face returns ---------------------------------------------
	template<typename EQ>
	struct WallFace {
		prim_t<EQ> face;     // fluid-side state at the face
		prim_t<EQ> ghost;    // ghost state extrapolated from the cells
		bool slip;           // every velocity component Neumann: the wall exerts no shear
	};

	template<typename EQ>
	WallFace<EQ> wall_face(const EQ &eqn,
	                       const WallStencil<EQ> &ws,
	                       const BC<EQ> &bc) {
		constexpr int ND  = EQ::ND;
		const vect<ND> &n = ws.normal;

		// ----- wall inputs -------------------------------------------------------
		WallInput<ND> wi{};    // zeroed: p_w, T_g and dT_t stay zero where unknown
		wi.idx    = ws.idx;
		wi.normal = n;
		wi.x      = ws.x;
		wi.t      = ws.t;

		scalar T1 = 0.0, T2 = 0.0;
		if constexpr (phy::HasSingleFluid<EQ>) {
			const auto &fluid = eqn.fluid;

			T1     = fluid.temperature(ws.W1.rho(), ws.W1.p());
			T2     = fluid.temperature(ws.W2.rho(), ws.W2.p());
			wi.p_w = ws.p_wall();
			wi.T_g = T1;

			if (ws.dW1) {    // tangential temperature gradient of the boundary cell
				vect<ND> dT{};
				for (int d = 0; d < ND; d++)
					dT[d] = fluid.temperature_gradient(ws.W1.rho(), ws.W1.p(), ws.dW1->rho(d), ws.dW1->p(d));
				wi.dT_t = dT - inner(dT, n) * n;
			}
		}

		WallRobin<ND> wr = bc.wall(wi);

		bool slip = true;
		for (int i = 0; i < ND; i++) slip = slip && wr.u[i].is_neumann();

		// ----- temperature -------------------------------------------------------
		// For Maxwell-Smoluchowski, needs an iterative solve since robin.length
		// depends on temperature
		// -------------------------------------------------------------------------
		const bool adiabatic = !wr.T;
		if constexpr (phy::HasSingleFluid<EQ>) {
			if (wr.T) {
				for (int iter = 0; iter < 50; iter++) {
					scalar T_n = ws.robin_solve(*wr.T, T1, T2);

					if (!(T_n > 0)) T_n = wr.T->value;

					const bool converged = std::abs(T_n - wi.T_g) <= 1e-13 * wi.T_g;
					wi.T_g               = T_n;
					if (converged) break;

					wr = bc.wall(wi);
				}
			} else {
				// guarded as p_wall: across a strong shock the extrapolation goes negative
				const scalar T_n = ws.value_for_neumann(T1, T2);
				wi.T_g           = T_n > 0.5 * T1 ? T_n : T1;
			}
		} else {
			if (wr.T) throw std::invalid_argument("wall_face: a wall temperature needs a single-fluid model");
		}
		const scalar T_g = wi.T_g;

		// ----- velocity, only the tangential part --------------------------------
		// the tangential component is extrapolated
		// the normal component equals to that of the wall, u_w . n
		// -------------------------------------------------------------------------
		vect<ND> v{};
		for (int i = 0; i < ND; i++) v[i] = wr.u[i].value;
		const scalar vn   = inner(v, n);
		const scalar un_w = inner(bc.u_w, n);
		const scalar un_1 = inner(ws.W1.u(), n);
		const scalar un_2 = inner(ws.W2.u(), n);

		vect<ND> u_g{};
		for (int i = 0; i < ND; i++) {
			const Robin rob_tangent{v[i] - vn * n[i], wr.u[i].length};
			u_g[i] = ws.robin_solve(rob_tangent, ws.W1.u(i) - un_1 * n[i], ws.W2.u(i) - un_2 * n[i]) + un_w * n[i];
		}

		prim_t<EQ> face_state = ws.W1,
		           cell_ghost = ws.W1;
		for (int d = 0; d < ND; d++) {
			face_state.u(d) = u_g[d];
			cell_ghost.u(d) = ws.value_at_ghost(u_g[d], ws.W1.u(d), ws.W2.u(d));
		}

		// ----- density and pressure ----------------------------------------------
		if constexpr (phy::HasSingleFluid<EQ>) {
			face_state.p()   = wi.p_w;
			face_state.rho() = eqn.density(face_state.p(), T_g);
			if (adiabatic) return {face_state, cell_ghost, slip};

			scalar T0 = ws.value_at_ghost(T_g, T1, T2);
			scalar p0 = ws.p_ghost();
			if (T0 <= 0 || p0 <= 0) {    // linear fallback
				for (int d = 0; d < ND; d++)
					cell_ghost.u(d) = 2.0 * u_g[d] - ws.W1.u(d);
				T0 = 2.0 * T_g - T1;
				if (T0 <= 0) T0 = T_g;
				p0 = ws.W1.p();
			}
			cell_ghost.p()   = p0;
			cell_ghost.rho() = eqn.density(p0, T0);
		}
		return {face_state, cell_ghost, slip};
	}


	template<typename EQ, typename StateAt>
	prim_t<EQ> wall_ghost(const EQ &eqn,
	                      const Mesh<EQ::ND> &mesh,
	                      const mesh::BoundaryFace<EQ::ND> &bf,
	                      const prim_t<EQ> &W,
	                      StateAt &&state_at,
	                      scalar t,
	                      const BC<EQ> &bc) {
		const WallStencil<EQ> s(mesh, bf, W, nullptr, std::forward<StateAt>(state_at), t);
		return wall_face(eqn, s, bc).ghost;
	}
}    // namespace dacti::kernel
