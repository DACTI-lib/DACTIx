#pragma once

#include "driver.hpp"
#include "solver/kernel/wall.hpp"

// =================================================================================
// What the flow past a cylinder is measured on: the force on the cylinder, and
// from it the drag, the lift and the shedding frequency; the recirculation
// length and the separation angle of a steady wake. The cylinder has diameter d
// and centre c, in mesh coordinates.
// =================================================================================
namespace flow_past_cylinder {
	using namespace dacti;

	// ===== the force on the cylinder: pressure and viscous stress =================
	// On every wall face, the wall pressure and the viscous stress the flux kernel
	// uses there (kernel/flux.hpp, wall_flux): the wall state from the stencil, and
	// the face-axis derivative from the boundary cell and its ghost.
	// =============================================================================
	struct Force {
		scalar fx = 0.0, fy = 0.0, fx_p = 0.0;    // total x, total y, pressure x
	};

	template<typename EQ>
	Force wall_force(const Solver<EQ> &s) {
		Force f;
		const auto &mesh    = s.mesh;
		const auto state_at = [&](idtype j) { return s.W_arr[j]; };
		for (const auto &bf: mesh.faces.object) {
			if (!mesh.is_owned(bf.inner)) continue;
			const idtype i = bf.inner;
			const int dim  = bf.dim();
			const int sgn  = bf.sgn();

			const kernel::WallStencil<EQ> ws(mesh, bf, s.W_arr[i], &s.grad_arr[i], state_at, 0.0);
			const auto [W_wall, W_ghost, slip] = kernel::wall_face(s.eqn, ws, s.object_bc[bf.tag]);

			typename EQ::grad_t dW = s.grad_arr[i];
			dW[dim]                = (W_ghost - s.W_arr[i]) * (sgn / norm(mesh.face_offset(bf)) / 2.0);
			const auto tau         = s.eqn.viscous_flux(W_wall, dW, dim);

			// the momentum the fluid loses through the face is the force on the body
			const scalar area  = mesh.face_area(bf.h);
			const scalar p     = W_wall.p();
			f.fx              += sgn * area * ((dim == 0 ? p : 0.0) - tau.rho_u(0));
			f.fy              += sgn * area * ((dim == 1 ? p : 0.0) - tau.rho_u(1));
			if (dim == 0) f.fx_p += sgn * area * p;
		}
		f.fx   = s.mpi.sum(f.fx);
		f.fy   = s.mpi.sum(f.fy);
		f.fx_p = s.mpi.sum(f.fx_p);
		return f;
	}

	// ===== the steady wake =======================================================
	template<typename EQ>
	prim_t<EQ> sample(const Solver<EQ> &s, const vect<2> &x) {
		const idtype c = s.mesh.find_leaf_index(x);
		return (c >= 0 && s.mesh.is_active(c)) ? s.W_arr[c] : prim_t<EQ>{};
	}

	// ----- from the rear of the cylinder to where u turns positive on the axis, in d
	template<typename EQ>
	scalar wake_length(const Solver<EQ> &s, const vect<2> &c, scalar d, scalar h) {
		bool reversed = false;
		for (scalar xi = 0.5 * d + 0.5 * h; xi < 30.0 * d; xi += 0.25 * h) {
			const scalar u = sample(s, {c[0] + xi, c[1] + 0.25 * h}).u(0);
			if (u < 0.0) reversed = true;
			if (reversed && u >= 0.0) return xi / d - 0.5;
		}
		return 0.0;
	}

	// ----- the first sign change of the tangential velocity just off the upper ----
	// surface, in degrees from the front stagnation point
	template<typename EQ>
	scalar separation_angle(const Solver<EQ> &s, const vect<2> &c, scalar d, scalar h) {
		const scalar r = 0.5 * d + 1.5 * h;
		for (scalar deg = 5.0; deg < 180.0; deg += 0.1) {
			const scalar th = deg * PI / 180.0;
			const auto W    = sample(s, {c[0] - r * std::cos(th), c[1] + r * std::sin(th)});
			const scalar ut = W.u(0) * std::sin(th) + W.u(1) * std::cos(th);    // front -> rear
			if (ut < 0.0) return deg;
		}
		return 180.0;
	}

	// ===== shedding: the Strouhal number and the force statistics ================
	// over the last half of the history; t in units of d / U
	// =============================================================================
	struct Shedding {
		scalar st = 0.0, cd_mean = 0.0, cl_amp = 0.0;
		int periods = 0;
	};

	inline Shedding shedding(const std::vector<scalar> &t, const std::vector<scalar> &cd, const std::vector<scalar> &cl) {
		Shedding sh;
		const size_t n0 = t.size() / 2;
		if (t.size() < 8) return sh;

		scalar cl_mean = 0.0, cl_max = -1e30, cl_min = 1e30;
		for (size_t k = n0; k < t.size(); k++) {
			sh.cd_mean += cd[k];
			cl_mean    += cl[k];
			cl_max      = std::max(cl_max, cl[k]);
			cl_min      = std::min(cl_min, cl[k]);
		}
		sh.cd_mean /= static_cast<scalar>(t.size() - n0);
		cl_mean    /= static_cast<scalar>(t.size() - n0);
		sh.cl_amp   = 0.5 * (cl_max - cl_min);

		// upward zero crossings of Cl - mean, linearly interpolated
		scalar t_first = -1.0, t_last = -1.0;
		for (size_t k = n0 + 1; k < t.size(); k++) {
			const scalar a = cl[k - 1] - cl_mean, b = cl[k] - cl_mean;
			if (a < 0.0 && b >= 0.0) {
				const scalar tc = t[k - 1] + (t[k] - t[k - 1]) * (-a) / (b - a);
				if (t_first < 0.0)
					t_first = tc;
				else
					sh.periods++;
				t_last = tc;
			}
		}
		if (sh.periods > 0) sh.st = sh.periods / (t_last - t_first);
		return sh;
	}
}    // namespace flow_past_cylinder
