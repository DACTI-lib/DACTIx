#pragma once

#include "../../mesh.hpp"
#include "../scheme/limiter.hpp"
#include "view.hpp"
#include "wall.hpp"

namespace dacti::kernel {

	// ===== Gradient Kernel =======================================================
	// Least-squares gradients of the primitive state, their neighbourhood extrema,
	// and the limiter built from the two. What one evaluation reads, and the
	// per-face pieces it is made of; run() does the passes in order.
	// =============================================================================
	template<typename EQ>
	struct GradKernel {
		static constexpr int ND = EQ::ND;
		static constexpr int NE = EQ::NE;

		using vect_t = vect<ND>;
		using prim_t = prim_t<EQ>;
		using grad_t = grad_t<EQ>;

		const EQ &eqn;
		const Mesh<ND> &mesh;
		const face_view_t<EQ> &faces;
		cell_view_t cells;
		FieldView<EQ> field;
		DummyView<EQ> dummy;
		scheme::limiter_t limiter;
		bc_view_t<EQ> domain_bc;
		bc_view_t<EQ> object_bc;
		scalar t;

		// neighbours on their own clocks are brought to a common one (ACTI)
		bool sync = field.sync_grad && !field.t.empty();

		// physical models needs to sync gradients
		static constexpr bool need_grad_sync = phy::HasViscous<EQ> ||
		                                       phy::HasInterfaceCompression<EQ> ||
		                                       phy::HasCapillary<EQ>;
		bool sync_grad = sync && need_grad_sync;

		// ===== Interior faces ====================================================
		void interior_face(idtype i) const {
			const auto &fc   = faces.inside[i];
			const vect_t &wL = faces.weight.inside[i].L;
			const vect_t &wR = faces.weight.inside[i].R;

			const scalar t_diff   = sync ? field.t[fc.R] - field.t[fc.L] : 0.0;
			const bool same_clock = (t_diff == 0.0);

			const prim_t W_R_at_L = same_clock ? field.W[fc.R]
			                                   : field.W[fc.R] - field.dWdt[fc.R] * t_diff;
			const prim_t W_L_at_R = same_clock ? field.W[fc.L]
			                                   : field.W[fc.L] + field.dWdt[fc.L] * t_diff;

			const prim_t W_diff_L = W_R_at_L - field.W[fc.L];
			const prim_t W_diff_R = field.W[fc.R] - W_L_at_R;

			for (int dim = 0; dim < ND; dim++) {
				field.grad[fc.L][dim] += wL[dim] * W_diff_L;
				field.grad[fc.R][dim] -= wR[dim] * W_diff_R;
			}

			// the same scatter over dWdt gives grad(dW/dt) = d(grad W)/dt
			if (sync_grad) {
				const prim_t dWdt_diff = field.dWdt[fc.R] - field.dWdt[fc.L];
				for (int dim = 0; dim < ND; dim++) {
					dummy.grad_dWdt[fc.L][dim] += wL[dim] * dWdt_diff;
					dummy.grad_dWdt[fc.R][dim] -= wR[dim] * dWdt_diff;
				}
			}

			for (int var = 0; var < NE; var++) {
				dummy.W_max[fc.L][var] = std::max(dummy.W_max[fc.L][var], W_R_at_L[var]);
				dummy.W_min[fc.L][var] = std::min(dummy.W_min[fc.L][var], W_R_at_L[var]);
				dummy.W_max[fc.R][var] = std::max(dummy.W_max[fc.R][var], W_L_at_R[var]);
				dummy.W_min[fc.R][var] = std::min(dummy.W_min[fc.R][var], W_L_at_R[var]);
			}
		}

		// ===== Boundary faces ====================================================
		void boundary_face(const mesh::BoundaryFace<ND> &bf,
		                   const vect_t &weight,
		                   const BC<EQ> &bc) const {
			const idtype idx = bf.inner;

			const auto at_clock = [&](idtype j) -> prim_t {
				const scalar t_diff = sync ? field.t[j] - field.t[idx] : 0.0;
				return t_diff == 0.0 ? field.W[j] : field.W[j] - field.dWdt[j] * t_diff;
			};

			const prim_t &W_inner = field.W[idx];
			const prim_t W_ghost  = bc.is_wall() ? wall_ghost(eqn, mesh, bf, W_inner, at_clock, t, bc)
			                                     : bc.open(W_inner, bf.normal, mesh.face_center(bf), t);

			const prim_t diff = W_ghost - W_inner;

			for (int dim = 0; dim < ND; dim++)
				field.grad[idx][dim] += weight[dim] * diff;

			for (int var = 0; var < NE; ++var) {
				dummy.W_max[idx][var] = std::max(dummy.W_max[idx][var], W_ghost[var]);
				dummy.W_min[idx][var] = std::min(dummy.W_min[idx][var], W_ghost[var]);
			}
		}

		// ===== Compute limiter ===================================================
		void limit_gradient(idtype idx, const vect_t &offset) const {
			const scalar h     = mesh.cell_size(idx);    // local length scale
			const grad_t &grad = field.grad[idx];

			prim_t delta2{};
			for (int dim = 0; dim < ND; dim++)
				delta2 += grad[dim] * offset[dim];

			for (int var = 0; var < NE; var++) {
				if (std::abs(delta2[var]) < EPSILON) continue;

				scalar delta1 = (delta2[var] > 0) ? dummy.W_max[idx][var] - field.W[idx][var]
				                                  : dummy.W_min[idx][var] - field.W[idx][var];
				scalar psi    = limiter(delta1, delta2[var], h);

				field.lim[idx][var] = std::min(field.lim[idx][var], psi);
			}
		}

		// ===== gradients, extrema, then the limiter ==============================
		void run() const {
			assert(dummy.W_max.size() >= static_cast<size_t>(field.size()));
			assert(dummy.W_min.size() >= static_cast<size_t>(field.size()));
			assert(dummy.grad_dWdt.size() >= static_cast<size_t>(field.size()));
			assert(!sync || field.t.size() >= static_cast<size_t>(field.size()));

			// ----- reset the extrema, the limiter and the synced gradient --------
			for (const idtype i: cells) {
				dummy.W_max[i] = field.W[i];
				dummy.W_min[i] = field.W[i];
				field.lim[i].fill(1.0);
				if (sync_grad) dummy.grad_dWdt[i] = grad_t{};
			}

			// ----- gradients and extrema, face by face ---------------------------
			for (idtype i = 0; i < static_cast<idtype>(faces.inside.size()); i++)
				interior_face(i);

			for (idtype i = 0; i < static_cast<idtype>(faces.domain.size()); i++)
				boundary_face(faces.domain[i],
				              faces.weight.domain[i],
				              domain_bc[faces.domain[i].dir]);

			for (idtype i = 0; i < static_cast<idtype>(faces.object.size()); i++)
				boundary_face(faces.object[i],
				              faces.weight.object[i],
				              object_bc[faces.object[i].tag]);

			// ----- the limiter, once the extrema are complete --------------------
			for (const auto &fc: faces.inside) {
				auto [offset_L, offset_R] = mesh.face_offset(fc);
				limit_gradient(fc.L, offset_L);
				limit_gradient(fc.R, offset_R);
			}

			for (const auto &bf: faces.domain)
				limit_gradient(bf.inner, mesh.face_offset(bf));

			for (const auto &bf: faces.object)
				limit_gradient(bf.inner, mesh.face_offset(bf));
		}
	};

}    // namespace dacti::kernel
