#pragma once

#include <functional>

#include "variable.hpp"

namespace dacti::scheme {

	// ----- initial condition callback: (x) -> W ----------------------------------
	template<typename EQ>
	using initial_t = std::function<prim_t<EQ>(const vect_t<EQ> &)>;
}    // namespace dacti::scheme
