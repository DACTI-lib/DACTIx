// solver/kernel/flux.hpp
#pragma once

#include "../../mesh.hpp"
#include "../../physics/capillary.hpp"
#include "../scheme/convective.hpp"
#include "../scheme/indicator.hpp"
#include "../scheme/source.hpp"
#include "../scheme/viscous.hpp"
#include "view.hpp"
#include "wall.hpp"

namespace dacti::kernel {

	template<typename EQ>
	struct FluxKernel {
		static constexpr int ND = EQ::ND;
		static constexpr int NE = EQ::NE;

		using vect_t = vect<ND>;
		using prim_t = prim_t<EQ>;
		using grad_t = grad_t<EQ>;
		using solu_t = solu_t<EQ>;

		const EQ &eqn;
		const Mesh<ND> &mesh;
		const face_view_t<EQ> &faces;

		cell_view_t cells;
		FieldView<EQ> field;
		DummyView<EQ> dummy;

		scheme::convect_t<EQ> convect;
		scheme::convect_t<EQ> convect_dissp;    // null: no shock fix
		vect<2> sensor_range;                   // shock sensor: where the blend starts, and where it is complete
		scheme::viscous_t<EQ> viscous;
		const scheme::sources_t<EQ> &sources;

		bc_view_t<EQ> domain_bc;
		bc_view_t<EQ> object_bc;


		scalar t, dt;
		scalar t_mid = t + 0.5 * dt;

		bool sync = !field.t.empty();    // per-cell clocks, ACTI only

		// ----- weight of one firing in the alpha gradient of the capillary force -
		// ACTI fires a face once per step of its finer cell: each firing is weighted by
		// its dt, and acti_step divides by the cell's dt (time average of grad(alpha)).
		scalar grad_alpha_weight() const noexcept { return sync ? dt : 1.0; }

		// ===== MUSCL-Hancock half-step (predictor), per cell =====================
		// dW/dt = -sum_dim A_dim(W) dW/dx_dim + S;  W_mid = W[U(W + dW_A) + dt_i S]
		// (without S the predictor misses O(dt S))
		// =========================================================================
		prim_t half_step(idtype i) const {
			prim_t dWdt{};
			for (int dim = 0; dim < ND; dim++) {
				const auto A = eqn.coefficient_matrix(field.W[i], dim);
				for (int k = 0; k < NE; k++)
					for (int j = 0; j < NE; j++)
						dWdt[k] -= A[k][j] * field.lim[i][j] * field.grad[i][dim][j];
			}
			const scalar dt_i = sync ? t_mid - field.t[i] : 0.5 * dt;
			prim_t dW         = dWdt * dt_i;

			// force form of surface tension enters as a source
			bool capillary = false;
			if constexpr (phy::HasCapillary<EQ>)
				capillary = eqn.surface_tension > 0.0 && eqn.capillary == phy::Capillary::force;
			if (!sources && !capillary) return dW;

			solu_t S = sources ? sources(field.W[i], mesh.cell_center(i), t) : solu_t{};

			// Also use limited grad for alpha to ensure p = sigma kappa alpha
			// cancel cell by cell
			if constexpr (phy::HasCapillary<EQ>)
				if (capillary) {
					vect_t grad_a{};
					for (int dim = 0; dim < ND; dim++)
						grad_a[dim] = field.lim[i].a() * field.grad[i].a(dim);
					S += eqn.capillary_rhs(field.W[i], dummy.kappa[i], grad_a, field.grad[i]);
				}

			return eqn.to_primitive(eqn.to_solution(field.W[i] + dW) + S * dt_i) - field.W[i];
		}

		// ===== face state from a cell: half-step, then the limited slope =========
		prim_t reconstruct(idtype idx, const vect_t &offset) const {
			prim_t Wf = field.W[idx];
			if (dt > 0) Wf += dummy.dW_mh[idx];
			for (int dim = 0; dim < ND; dim++)
				for (int var = 0; var < NE; var++)
					Wf[var] += field.lim[idx][var] * field.grad[idx][dim][var] * offset[dim];
			return Wf;
		}

		// ===== shock carbuncle fix ===============================================
		// Blends in a dissipative flux at a face perpendicular to a shock (it sees no
		// jump). sensor = max |dp/dx| / (rho c^2) over the two cells and the tangential
		// directions, compressing cells only; weight = (sensor - min) / (max - min) in
		// [0, 1], thresholds `sensor_range` (calibrated on example/shock_air).
		// =========================================================================
		scalar shock_sensor(const mesh::InteriorFace &fc) const {
			scalar sensor = 0.0;
			for (const idtype i: {fc.L, fc.R}) {
				// compression guard
				scalar div_u = 0.0;
				for (int dim = 0; dim < ND; dim++)
					div_u += field.grad[i].u(dim, dim);
				if (div_u >= 0.0) continue;

				const prim_t &W  = field.W[i];
				const scalar c   = eqn.sound_speed(W);
				const scalar rc2 = W.rho() * c * c;
				for (int dim = 0; dim < ND; dim++) {
					if (dim == fc.dim) continue;
					const scalar dp = scheme::indicator::_dp<EQ>(W, field.grad[i], dim, eqn);
					sensor          = std::max(sensor, mesh.cell_size(i) * std::abs(dp) / rc2);
				}
			}
			return std::clamp((sensor - sensor_range[0]) / (sensor_range[1] - sensor_range[0]), 0.0, 1.0);
		}

		// ===== Interior faces ====================================================
		void interior_flux(const mesh::InteriorFace &fc) const {
			const auto [offset_L, offset_R] = mesh.face_offset(fc);
			const scalar area               = mesh.face_area(fc.h);

			// ----- reconstruct face value, fallback to cell value if overshoot ---
			prim_t WfL = reconstruct(fc.L, offset_L);
			prim_t WfR = reconstruct(fc.R, offset_R);
			if (!eqn.admissible(WfL)) WfL = field.W[fc.L];
			if (!eqn.admissible(WfR)) WfR = field.W[fc.R];

			// ----- convective flux -----------------------------------------------
			auto face_val = convect(WfL, WfR, fc.dim, eqn);
			if (convect_dissp != nullptr) {
				const scalar w = shock_sensor(fc);
				if (w > 0.0) {
					const auto face_val_dissp = convect_dissp(WfL, WfR, fc.dim, eqn);

					face_val.F  = face_val.F * (1.0 - w) + face_val_dissp.F * w;
					face_val.Wf = face_val.Wf * (1.0 - w) + face_val_dissp.Wf * w;
				}
			}
			solu_t F = face_val.F;

			// ----- gradients, synchronised to this face's midpoint ---------------
			grad_t grad_L = field.grad[fc.L];
			grad_t grad_R = field.grad[fc.R];
			if (dt > 0 && sync && field.sync_grad) {
				const scalar sL = t_mid - field.t[fc.L];
				const scalar sR = t_mid - field.t[fc.R];
				for (int dim = 0; dim < ND; dim++) {
					grad_L[dim] += dummy.grad_dWdt[fc.L][dim] * sL;
					grad_R[dim] += dummy.grad_dWdt[fc.R][dim] * sR;
				}
			}

			// ----- viscous flux --------------------------------------------------
			if constexpr (phy::HasViscous<EQ>)
				if (viscous != nullptr && eqn.viscous_on)
					F -= viscous(field.W[fc.L],
					             field.W[fc.R],
					             grad_L,
					             grad_R,
					             offset_L,
					             offset_R,
					             fc.dim,
					             eqn);

			// ----- interface compression flux ------------------------------------
			if constexpr (phy::HasInterfaceCompression<EQ>)
				if (eqn.compression_on)
					F += eqn.compression_flux(face_val.Wf,
					                          grad_L,
					                          grad_R,
					                          fc.dim,
					                          std::min(mesh.cell_size(fc.L),
					                                   mesh.cell_size(fc.R)));

			// ----- surface tension, as a conservative stress ---------------------
			if constexpr (phy::HasCapillary<EQ>)
				F -= eqn.capillary_flux(face_val.Wf, grad_L, grad_R, fc.dim);

			// ----- non-conservative remainder of a transport equation ------------
			if constexpr (phy::HasNonconserve<EQ>) {
				const scalar un_area = face_val.Wf.u(fc.dim) * area;

				prim_t WL = field.W[fc.L];
				prim_t WR = field.W[fc.R];
				if (dt > 0) {
					WL += dummy.dW_mh[fc.L];
					WR += dummy.dW_mh[fc.R];
				}
				field.dUdt[fc.L] += eqn.transport_rhs(WL, un_area / mesh.cell_volume(fc.L));
				field.dUdt[fc.R] += eqn.transport_rhs(WR, -un_area / mesh.cell_volume(fc.R));
			}

			// ----- alpha gradient for the capillary force ------------------------
			if constexpr (phy::HasCapillary<EQ>) {
				const scalar a_area             = face_val.Wf.a() * area * grad_alpha_weight();
				dummy.grad_alpha[fc.L][fc.dim] += a_area / mesh.cell_volume(fc.L);
				dummy.grad_alpha[fc.R][fc.dim] -= a_area / mesh.cell_volume(fc.R);
			}

			// ----- accumulate dUdt -----------------------------------------------
			field.dUdt[fc.L] -= F * area / mesh.cell_volume(fc.L);
			field.dUdt[fc.R] += F * area / mesh.cell_volume(fc.R);
		}

		// ===== the state at a wall face's image point ============================
		prim_t image_state(const mesh::BoundaryFace<ND> &bf) const {
			const idtype j = bf.image;
			prim_t W       = field.W[j];
			if (dt > 0) W += half_step(j);
			const vect_t offset = bf.x_image - mesh.cell_center(j);
			for (int d = 0; d < ND; d++)
				for (int var = 0; var < NE; var++)
					W[var] += field.lim[j][var] * field.grad[j][d][var] * offset[d];
			return eqn.admissible(W) ? W : field.W[j];
		}

		// ===== Wall faces ========================================================
		void wall_flux(const mesh::BoundaryFace<ND> &bf, const BC<EQ> &bc) const {
			const idtype idx = bf.inner;
			const int sgn    = bf.sgn();
			const int dim    = bf.dim();

			const scalar face_offset = norm(mesh.face_offset(bf));
			const scalar inv_h       = mesh.face_area(bf.h) / mesh.cell_volume(idx);

			prim_t W_inner = field.W[idx];
			if (dt > 0) W_inner += dummy.dW_mh[idx];

			const auto on_half_step = [&](idtype j) -> prim_t {
				prim_t W = field.W[j];
				if (dt > 0) W += half_step(j);
				return W;
			};
			const WallStencil<EQ> ws(mesh, bf, W_inner, &field.grad[idx], on_half_step, t);
			const auto wf              = wall_face(eqn, ws, bc);
			const prim_t &W_face_state = wf.face;
			const prim_t &W_cell_ghost = wf.ghost;

			// ----- convective ----------------------------------------------------
			// Wall is a symmetry plane for the convective part (wave)
			// ---------------------------------------------------------------------
			const scalar un = ws.value_at_wall(inner(ws.W1.u(), bf.normal),
			                                   inner(ws.W2.u(), bf.normal)) -
			                  inner(W_face_state.u(), bf.normal);

			prim_t W_face        = W_face_state,
			       W_face_mirror = W_face_state;
			for (int d = 0; d < ND; d++) {
				W_face.u(d)        += un * bf.normal[d];
				W_face_mirror.u(d) -= un * bf.normal[d];
			}

			// ----- slip wall faces the object body cuts --------------------------
			// mirror tangential velocity from the image across the wall. Inside a
			// thin body the face-axis stream is shut over the solid share; never
			// on a face against a solid cell, which would drain it.
			// ---------------------------------------------------------------------
			if (wf.slip && bf.fluid_fraction < 1.0) {
				if (bf.image >= 0 && mesh.is_owned_or_inner(bf.image)) {
					const prim_t W_img  = image_state(bf);
					const scalar un_img = inner(W_img.u(), bf.normal);
					for (int d = 0; d < ND; d++)
						W_face_mirror.u(d) = W_img.u(d) - (un_img + un) * bf.normal[d];

					if constexpr (phy::HasSingleFluid<EQ>)
						W_face_mirror.rho() = std::min(W_face_mirror.rho(), W_img.rho());
				}
				const scalar solid = 1.0 - bf.fluid_fraction;
				if (bf.thin && solid > 0.0) {
					// u_g is tangential: the wall's own normal velocity is zero
					const scalar ut_dim   = solid * W_face_state.u(dim);
					W_face.u(dim)        -= ut_dim;
					W_face_mirror.u(dim) -= ut_dim;
				}
			}

			const auto face_val = convect(sgn > 0 ? W_face : W_face_mirror,
			                              sgn > 0 ? W_face_mirror : W_face,
			                              dim,
			                              eqn);
			solu_t F = face_val.F;

			// ----- viscous -------------------------------------------------------
			if constexpr (phy::HasViscous<EQ>) {
				if (viscous != nullptr && eqn.viscous_on) {
					// ghost cell is a mirror w.r.t the face: centers are 2 |offset| apart
					grad_t dW  = field.grad[idx];
					dW[dim]    = (W_cell_ghost - W_inner) * (sgn / face_offset / 2.0);
					F         -= eqn.viscous_flux(W_face_state, dW, dim);
				}
			}

			// ----- non-conservative remainder ------------------------------------
			if constexpr (phy::HasNonconserve<EQ>)
				field.dUdt[idx] += eqn.transport_rhs(W_inner, sgn * face_val.Wf.u(dim) * inv_h);

			// ----- capillary -----------------------------------------------------
			if constexpr (phy::HasCapillary<EQ>)
				dummy.grad_alpha[idx][dim] += sgn * face_val.Wf.a() * inv_h * grad_alpha_weight();

			field.dUdt[idx] -= sgn * F * inv_h;
		}

		// ===== Open boundary faces ===============================================
		// A Riemann solve against the ghost of the reconstructed face state
		// =========================================================================
		void open_flux(const mesh::BoundaryFace<ND> &bf, const BC<EQ> &bc) const {
			const idtype idx          = bf.inner;
			const int sgn             = bf.sgn();
			const vect_t offset_inner = mesh.face_offset(bf);
			const vect_t face_center  = mesh.face_center(bf);
			const scalar inv_h        = mesh.face_area(bf.h) / mesh.cell_volume(idx);

			// ----- reconstruction ------------------------------------------------
			prim_t W_face = reconstruct(idx, offset_inner);
			if (!eqn.admissible(W_face)) W_face = field.W[idx];

			// ----- convective ----------------------------------------------------
			const prim_t W_face_ghost = bc.open(W_face, bf.normal, face_center, t);
			const prim_t &WfL         = sgn > 0 ? W_face : W_face_ghost;    // ghost on R side if sgn > 0
			const prim_t &WfR         = sgn > 0 ? W_face_ghost : W_face;

			const auto face_val = convect(WfL, WfR, bf.dim(), eqn);
			solu_t F            = face_val.F;

			// ----- viscous -------------------------------------------------------
			// From the cell-centered state and its ghost, as an interior face does; the face
			// states above sit half a cell out and would misplace the boundary value.
			if constexpr (phy::HasViscous<EQ>) {
				if (viscous != nullptr && eqn.viscous_on) {
					const prim_t &W_cell      = field.W[idx];
					const prim_t W_cell_ghost = bc.open(W_cell, bf.normal, face_center, t);
					const prim_t &WvL         = sgn > 0 ? W_cell : W_cell_ghost;    // ghost on R side if sgn > 0
					const prim_t &WvR         = sgn > 0 ? W_cell_ghost : W_cell;
					// ghost cell is a mirror w.r.t the face
					const vect_t offset_ghost = vect_t{} - offset_inner;
					const vect_t &offset_L    = sgn > 0 ? offset_inner : offset_ghost;
					const vect_t &offset_R    = sgn > 0 ? offset_ghost : offset_inner;
					// ghost gradients are set directly to inner gradients
					F -= viscous(WvL,
					             WvR,
					             field.grad[idx],
					             field.grad[idx],
					             offset_L,
					             offset_R,
					             bf.dim(),
					             eqn);
				}
			}

			// ----- non-conservative remainder ------------------------------------
			if constexpr (phy::HasNonconserve<EQ>) {
				prim_t W_inner = field.W[idx];
				if (dt > 0) W_inner += dummy.dW_mh[idx];
				field.dUdt[idx] += eqn.transport_rhs(W_inner, sgn * face_val.Wf.u(bf.dim()) * inv_h);
			}

			// ----- capillary -----------------------------------------------------
			if constexpr (phy::HasCapillary<EQ>)
				dummy.grad_alpha[idx][bf.dim()] += sgn * face_val.Wf.a() * inv_h * grad_alpha_weight();

			field.dUdt[idx] -= sgn * F * inv_h;
		}

		// ===== Boundary faces, wall or open ======================================
		void boundary_flux(const mesh::BoundaryFace<ND> &bf, const BC<EQ> &bc) const {
			if (!mesh.is_owned(bf.inner)) return;
			if (bc.is_wall())
				wall_flux(bf, bc);
			else
				open_flux(bf, bc);
		}

		// ===== predictor, then every face ========================================
		void run() const {
			assert(dt <= 0 || dummy.dW_mh.size() >= static_cast<size_t>(field.size()));
			assert(field.t.empty() || field.t.size() >= static_cast<size_t>(field.size()));

			if (dt > 0)
				for (const idtype i: cells)
					dummy.dW_mh[i] = half_step(i);

			for (const auto &fc: faces.inside)
				if (mesh.is_owned(fc.L) || mesh.is_owned(fc.R))
					interior_flux(fc);

			for (const auto &bf: faces.domain)
				boundary_flux(bf, domain_bc[bf.dir]);
			for (const auto &bf: faces.object)
				boundary_flux(bf, object_bc[bf.tag]);
		}
	};

}    // namespace dacti::kernel
