// solver/kernel/curvature.hpp
#pragma once

#include "../../mesh.hpp"
#include "view.hpp"
#include "wall.hpp"

#include <cmath>

// ----- interface normal and curvature, for surface tension ----------------------
// kappa = -div(n), n = grad(alpha)/|grad(alpha)|, both as face sums. Three passes,
// each needing the previous one done on every cell:
//   1. alpha_s   alpha, Jacobi-smoothed alpha_smooth_iter times
//   2. normal    grad(alpha_s), normalized per cell
//   3. kappa     -div(normal), then smoothed kappa_smooth_iter times
// Both smoothing counts default to 0.
// -------------------------------------------------------------------------------
namespace dacti::kernel {

	// A gradient below this fraction of 1/h is roundoff; its normal is zeroed (safe:
	// kappa only multiplies grad(alpha), which is zero there).
	inline constexpr scalar TOL_NORMAL = 1e-8;

	template<typename EQ>
	struct CurvatureKernel {
		static constexpr int ND = EQ::ND;
		using vect_t            = vect<ND>;

		const EQ &eqn;
		const Mesh<ND> &mesh;
		const face_view_t<EQ> &faces;
		cell_view_t cells;
		FieldView<EQ> field;
		DummyView<EQ> dummy;
		bc_view_t<EQ> domain_bc;
		bc_view_t<EQ> object_bc;
		scalar t;

		// ----- a face sum over one scalar per cell -> a vector per cell ----------
		// (1/V) sum_f q_f n A, with q_f the plain face average. The boundary uses
		// the ghost value, so a droplet touching a wall gets its normal from the
		// boundary condition rather than from a one-sided difference.
		template<typename CellValue>
		void face_gradient(CellValue &&cell_value, std::span<vect_t> out) const {
			for (const idtype i: cells) out[i] = vect_t{};

			for (const auto &fc: faces.inside) {
				if (!mesh.is_owned(fc.L) && !mesh.is_owned(fc.R)) continue;

				const scalar q_area = 0.5 * (cell_value(fc.L) + cell_value(fc.R)) *
				                      mesh.face_area(fc.h);
				out[fc.L][fc.dim] += q_area / mesh.cell_volume(fc.L);
				out[fc.R][fc.dim] -= q_area / mesh.cell_volume(fc.R);
			}

			auto boundary = [&](const mesh::BoundaryFace<ND> &bf, const BC<EQ> &bc) {
				const idtype idx = bf.inner;
				if (!mesh.is_owned(idx)) return;

				const auto state_of       = [&](idtype j) -> prim_t<EQ> { return field.W[j]; };
				const prim_t<EQ> W_ghost  = bc.is_wall() ? wall_ghost(eqn, mesh, bf, field.W[idx], state_of, t, bc)
				                                         : bc.open(field.W[idx], bf.normal, mesh.face_center(bf), t);
				const scalar q_face       = 0.5 * (cell_value(idx) + W_ghost.a());
				out[idx][bf.dim()]       += bf.sgn() * q_face * mesh.face_area(bf.h) /
				                      mesh.cell_volume(idx);
			};
			for (const auto &bf: faces.domain) boundary(bf, domain_bc[bf.dir]);
			for (const auto &bf: faces.object) boundary(bf, object_bc[bf.tag]);
		}

		// ----- a Jacobi smooth pass over one scalar per cell ---------------------
		void smooth(std::span<scalar> q, std::span<scalar> acc, int iters) const {
			for (int it = 0; it < iters; ++it) {
				for (const idtype i: cells) acc[i] = 0.0;

				for (const auto &fc: faces.inside) {
					const scalar area  = mesh.face_area(fc.h);
					acc[fc.L]         += area * q[fc.R];
					acc[fc.R]         += area * q[fc.L];
				}
				// a boundary face reflects the cell's own value, so the stencil
				// stays a weighted average and a flat field stays flat
				for (const auto &bf: faces.domain)
					acc[bf.inner] += mesh.face_area(bf.h) * q[bf.inner];
				for (const auto &bf: faces.object)
					acc[bf.inner] += mesh.face_area(bf.h) * q[bf.inner];

				for (const idtype i: cells) {
					const scalar total = 2.0 * static_cast<scalar>(ND) *
					                     mesh.cell_volume(i) / mesh.cell_size(i);
					q[i] = 0.5 * q[i] + 0.5 * acc[i] / total;
				}
			}
		}

		// ----- alpha_s, the normal, then kappa -----------------------------------
		void run() const {
			// ----- 1. the field the normal is built from -----------------------------
			for (const idtype i: cells) dummy.alpha_s[i] = field.W[i].a();
			smooth(dummy.alpha_s, dummy.kappa, eqn.alpha_smooth_iter);    // kappa as scratch

			// ----- 2. the normal ----------------------------------------------------
			face_gradient([&](idtype i) { return dummy.alpha_s[i]; }, dummy.normal);

			for (const idtype i: cells) {
				scalar n2 = 0.0;
				for (int d = 0; d < ND; ++d) n2 += dummy.normal[i][d] * dummy.normal[i][d];

				// Zero the noise-direction normal away from the interface, or it shows up as
				// curvature in the divergence below.
				const scalar g_min = TOL_NORMAL / mesh.cell_size(i);
				if (n2 < g_min * g_min) {
					dummy.normal[i] = vect_t{};
				} else {
					const scalar inv = 1.0 / std::sqrt(n2);
					for (int d = 0; d < ND; ++d) dummy.normal[i][d] *= inv;
				}
			}

			// ----- 3. the curvature -------------------------------------------------
			for (const idtype i: cells) dummy.kappa[i] = 0.0;

			for (const auto &fc: faces.inside) {
				if (!mesh.is_owned(fc.L) && !mesh.is_owned(fc.R)) continue;

				const scalar n_area = 0.5 * (dummy.normal[fc.L][fc.dim] + dummy.normal[fc.R][fc.dim]) *
				                      mesh.face_area(fc.h);
				dummy.kappa[fc.L] -= n_area / mesh.cell_volume(fc.L);
				dummy.kappa[fc.R] += n_area / mesh.cell_volume(fc.R);
			}
			// The normal is not a state variable and has no boundary condition; a
			// boundary face contributes the cell's own normal, i.e. no divergence
			// across it, which leaves a wall neutral rather than curved.

			if (eqn.kappa_smooth_iter > 0) {
				for (const idtype i: cells) dummy.alpha_s[i] = 0.0;    // alpha_s as scratch
				smooth(dummy.kappa, dummy.alpha_s, eqn.kappa_smooth_iter);
			}
		}
	};

}    // namespace dacti::kernel
