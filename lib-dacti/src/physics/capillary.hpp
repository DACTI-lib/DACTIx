#pragma once
// ---------------------------------------------------------------------------------
// Surface tension formulations, shared by the two-phase models
//
// force
// 		f = sigma * kappa * grad(alpha)
// 		Enter as a source term in the equations, needs curvature.hpp.
//
// tensor
// 		T = sigma (|grad a| I - grad a (x) grad a / |grad a|),
// 		f = div(T)
// 		Enter as a flux in the equation, no curvature needed.
// ---------------------------------------------------------------------------------

namespace dacti::phy {
	enum class Capillary {
		force,
		tensor
	};
}    // namespace dacti::phy
