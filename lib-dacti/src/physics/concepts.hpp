#pragma once

#include "../variable.hpp"

#include <concepts>

namespace dacti::phy {
	template<typename EQ>
	concept HasViscous = requires(const EQ &eq,
	                              const prim_t<EQ> &W,
	                              const grad_t<EQ> &dW,
	                              int dim) {
		{ eq.viscous_flux(W, dW, dim) } -> std::convertible_to<solu_t<EQ>>;
	};

	template<typename EQ>
	concept HasSingleFluid = requires(const EQ &eq, prim_t<EQ> &W, scalar s) {
		{ eq.fluid.temperature(s, s) } -> std::convertible_to<scalar>;
		{ eq.density(s, s) } -> std::convertible_to<scalar>;
		W.rho() = s;
		W.p()   = s;
	};

	template<typename EQ>
	concept HasClamp = requires(const EQ &eq, prim_t<EQ> &W) {
		{ eq.clamp(W) } -> std::convertible_to<bool>;
	};

	template<typename EQ>
	concept HasInterfaceCompression = requires(const EQ &eq,
	                                           const prim_t<EQ> &W,
	                                           const grad_t<EQ> &dW,
	                                           int dim) {
		{ eq.compression_flux(W, dW, dW, dim, scalar{}) } -> std::convertible_to<solu_t<EQ>>;
		{ eq.compression_active(W) } -> std::convertible_to<bool>;
	};

	template<typename EQ>
	concept HasCapillary = requires(const EQ &eq) {
		{ eq.surface_tension } -> std::convertible_to<scalar>;
	};

	template<typename EQ>
	concept SupportCapillary = requires(const EQ &eq,
	                                    const prim_t<EQ> &W,
	                                    const grad_t<EQ> &dW,
	                                    const vect_t<EQ> &grad_a,
	                                    scalar kappa,
	                                    int dim) {
		{ eq.capillary_rhs(W, kappa, grad_a, dW) } -> std::convertible_to<solu_t<EQ>>;
		{ eq.capillary_flux(W, dW, dW, dim) } -> std::convertible_to<solu_t<EQ>>;
	};

	template<typename EQ>
	concept HasNonconserve = requires(const EQ &eq,
	                                const prim_t<EQ> &W,
	                                scalar div_u) {
		{ eq.transport_rhs(W, div_u) } -> std::convertible_to<solu_t<EQ>>;
	};

	template<typename EQ>
	concept HasRelaxation = requires(const EQ &eq, solu_t<EQ> &U) {
		{ eq.relaxation(U) } -> std::convertible_to<bool>;
	};
}    // namespace dacti::phy