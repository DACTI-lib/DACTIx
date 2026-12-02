// ----------------------------------------------------------------------------
// Solver: the explicit instantiations only. Member definitions are included here,
// not from solver.hpp, so `extern template` keeps other TUs from parsing them.
//   solver/          members of Solver
//   solver/kernel/   whole-mesh sweeps on a mesh and views, no Solver
//   solver/scheme/   pointwise policies chosen by name (Riemann solver, viscous
//                    flux, limiter, refinement indicator)
// Dependencies run one way: scheme <- kernel <- solver.
// ----------------------------------------------------------------------------

#include "../solver.hpp"

#include "adapt.hpp"           // IWYU pragma: keep
#include "alloc.hpp"           // IWYU pragma: keep
#include "check.hpp"           // IWYU pragma: keep
#include "dudt.hpp"            // IWYU pragma: keep
#include "interpolate.hpp"     // IWYU pragma: keep
#include "solution.hpp"        // IWYU pragma: keep

namespace dacti {
	template struct Solver<phy::Euler<1>>;
	template struct Solver<phy::Euler<2>>;
	template struct Solver<phy::Euler<3>>;
	template struct Solver<phy::NavierStokes<1>>;
	template struct Solver<phy::NavierStokes<2>>;
	template struct Solver<phy::NavierStokes<3>>;
	template struct Solver<phy::Multi5<1>>;
	template struct Solver<phy::Multi5<2>>;
	template struct Solver<phy::Multi5<3>>;
	template struct Solver<phy::Multi6<1>>;
	template struct Solver<phy::Multi6<2>>;
	template struct Solver<phy::Multi6<3>>;
}    // namespace dacti
