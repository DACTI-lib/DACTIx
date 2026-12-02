#pragma once

#include "../../variable.hpp"
#include "mesh/face.hpp"
#include "physics/boundary.hpp"
#include <span>

namespace dacti {

	// ----- FieldView -------------------------------------------------------------
	// A plain, copyable bundle of spans over the solver's per-cell arrays.
	// For computational kernels (gradient, flux, update)
	// -----------------------------------------------------------------------------
	template<typename EQ>
	struct FieldView {
		std::span<solu_t<EQ>> U;       // conserved state
		std::span<prim_t<EQ>> W;       // primitive state
		std::span<prim_t<EQ>> lim;     // limiter coefficients
		std::span<grad_t<EQ>> grad;    // gradients
		std::span<solu_t<EQ>> dUdt;    // accumulated derivatives
		std::span<prim_t<EQ>> dWdt;    // cached for synchronizing
		std::span<const scalar> t;     // per-cell clock, only ACTI fills it
		bool sync_grad = true;         // gradients on a common clock (Solver::acti_sync_grad)

		idtype size() const noexcept { return static_cast<idtype>(U.size()); }
	};

	// ----- DummyView -------------------------------------------------------------
	// Per-cell temporaries needed by the computational kernels
	// -----------------------------------------------------------------------------
	template<typename EQ>
	struct DummyView {
		std::span<prim_t<EQ>> dW_mh;        // MUSCL-Hancock half-step increment (flux)
		std::span<prim_t<EQ>> W_max;        // max neighboring values
		std::span<prim_t<EQ>> W_min;        // min neighboring values
		std::span<grad_t<EQ>> grad_dWdt;    // d(grad W)/dt, to sync gradients at a face

		// ----- surface tension ---------------------------------------------------
		std::span<vect_t<EQ>> grad_alpha;
		std::span<scalar> alpha_s;       // alpha, optionally smoothed
		std::span<vect_t<EQ>> normal;    // grad(alpha_s) / |grad(alpha_s)|
		std::span<scalar> kappa;         // -div(normal)
	};

	// ----- type aliases for convenience ------------------------------------------
	using cell_view_t = std::span<const idtype>;

	template<typename EQ>
	using face_view_t = mesh::FaceView<EQ::ND>;

	template<typename EQ>
	using bc_view_t = std::span<const BC<EQ>>;
}    // namespace dacti
