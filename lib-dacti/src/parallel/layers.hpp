#pragma once
// ----------------------------------------------------------------------------
// Halo layers: the solver reads two every step; a mesh may carry more
// (Mesh::halo_layers) for a wider closure stencil, shipped only on request.
// ----------------------------------------------------------------------------

namespace dacti::parallel {

	constexpr int NUM_SOLVER_HALO = 2;    // the layers the solver reads every step

	enum class HaloType {
		solver,    // the solver's NUM_SOLVER_HALO layers
		sample     // the whole halo, Mesh::halo_layers deep, for a closure's stencil
	};

}    // namespace dacti::parallel
