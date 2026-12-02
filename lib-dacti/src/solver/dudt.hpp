#pragma once
// mesh.slice-> needs the full type; the pragma stops an include cleaner dropping it
#include "../parallel/slice.hpp"    // IWYU pragma: keep
#include "../solver.hpp"
#include "kernel/curvature.hpp"
#include "kernel/flux.hpp"
#include "kernel/gradient.hpp"

// ===== Solver: compute time derivative dU/dt for updates =========================
// Two phases:
//		1. prepare: compute gradients and curvature (only when needed)
//		2. collect: compute fluxes, capillary force, and any local source terms
// =================================================================================
namespace dacti {
	// ===== local source terms ====================================================
	template<typename EQ>
	void Solver<EQ>::apply_sources(scalar t, std::span<const idtype> cells, scalar dt) {
		if (sources == nullptr)
			return;

		// For MUSCL-Hancock, sources are taken at the predicted state at t + dt/2
		const bool half = dt > 0.0;
		const scalar ts = half ? t + 0.5 * dt : t;

		for (const idtype i: cells) {
			if (!mesh.is_active(i)) continue;
			vect_t x = mesh.cell_center(i);

			dUdt_arr[i] += half ? sources(W_arr[i] + _dW_mh_arr[i], x, ts)
			                    : sources(W_arr[i], x, ts);
		}
	}

	// ===== prepare: gradients and curvature ======================================
	template<typename EQ>
	void Solver<EQ>::prepare_dUdt(scalar t, const face_view_t<EQ> &faces, cell_view_t cells) {
		// ghosts carry their owner's current state into this evaluation
		if (mesh.slice) mesh.slice->exchange(mpi, W_arr);

		clear_grad(cells);

		if constexpr (phy::HasCapillary<EQ>)
			for (const idtype i: cells) _grad_alpha_arr[i] = vect_t{};

		compute_grad(t, faces, cells);

		compute_kappa(t, faces, cells);
	}

	// ===== collect: fluxes, capillary force, sources and closure =================
	template<typename EQ>
	void Solver<EQ>::collect_dUdt(scalar t, scalar dt,
	                              const face_view_t<EQ> &faces,
	                              cell_view_t flux_cells,
	                              cell_view_t local_cells) {
		clear_dUdt(flux_cells);

		// ----- fluxes ---------------------------------------------
		compute_flux(t, dt, faces, flux_cells);

		// ----- the capillary force --------------------------------
		if constexpr (phy::HasCapillary<EQ>) {
			static_assert(phy::SupportCapillary<EQ>, "surface tension not supported!");
			if (eqn.surface_tension > 0.0) {
				for (const idtype i: local_cells) {
					if (!mesh.is_active(i)) continue;
					dUdt_arr[i] += eqn.capillary_rhs(W_arr[i],
					                                 _kappa_arr[i],
					                                 _grad_alpha_arr[i],
					                                 grad_arr[i]);
				}
			}
		}

		apply_sources(t, local_cells, dt);

		// ----- model closure --------------------------------------
		for (const idtype i: local_cells)
			if (mesh.is_active(i) && i < static_cast<idtype>(residual_arr.size()))
				dUdt_arr[i] += residual_arr[i];
	}

	// ===== both phases, over the whole mesh ======================================
	// Only near cells (owned and inner ghosts) have faces (Faces::drop_outer): the
	// predictor, sources and closure run on them; outer ghosts lend their state only.
	template<typename EQ>
	void Solver<EQ>::compute_dUdt(scalar t, scalar dt) {
		prepare_dUdt(t, mesh.face_view(), cell_view_all());
		collect_dUdt(t, dt, mesh.face_view(), cell_view_near(), cell_view_near());
	}

	// ===== kernel: gradients =====================================================
	template<typename EQ>
	void Solver<EQ>::compute_grad(scalar t,
	                              const face_view_t<EQ> &faces,
	                              cell_view_t cells) {
		kernel::GradKernel<EQ>{.eqn       = eqn,
		                       .mesh      = mesh,
		                       .faces     = faces,
		                       .cells     = cells,
		                       .field     = field_view(),
		                       .dummy     = dummy_view(),
		                       .limiter   = limiter,
		                       .domain_bc = domain_bc,
		                       .object_bc = object_bc,
		                       .t         = t}
		    .run();
	}

	// ===== kernel: fluxes ========================================================
	template<typename EQ>
	void Solver<EQ>::compute_flux(scalar t, scalar dt,
	                              const face_view_t<EQ> &faces,
	                              cell_view_t cells) {
		kernel::FluxKernel<EQ>{.eqn           = eqn,
		                       .mesh          = mesh,
		                       .faces         = faces,
		                       .cells         = cells,
		                       .field         = field_view(),
		                       .dummy         = dummy_view(),
		                       .convect       = convect,
		                       .convect_dissp = convect_dissp,
		                       .sensor_range  = shock_sensor_range,
		                       .viscous       = viscous,
		                       .sources       = sources,
		                       .domain_bc     = domain_bc,
		                       .object_bc     = object_bc,
		                       .t             = t,
		                       .dt            = dt}
		    .run();
	}

	// ===== kernel: curvature, for the force form of surface tension ==============
	template<typename EQ>
	void Solver<EQ>::compute_kappa(scalar t,
	                               const face_view_t<EQ> &faces,
	                               cell_view_t cells) {
		if constexpr (phy::HasCapillary<EQ>)
			if (eqn.surface_tension > 0.0 &&
			    eqn.capillary == phy::Capillary::force)
				kernel::CurvatureKernel<EQ>{.eqn       = eqn,
				                            .mesh      = mesh,
				                            .faces     = faces,
				                            .cells     = cells,
				                            .field     = field_view(),
				                            .dummy     = dummy_view(),
				                            .domain_bc = domain_bc,
				                            .object_bc = object_bc,
				                            .t         = t}
				    .run();
	}
}    // namespace dacti
