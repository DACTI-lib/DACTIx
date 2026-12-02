#pragma once
#include "../solver.hpp"
#include <numeric>

// Solver: field allocation and the per-stage clears.

namespace dacti {
	template<typename EQ>
	void Solver<EQ>::alloc_fields() {
		const size_t n = static_cast<size_t>(mesh.tree.size());
		U_arr.resize(n);
		W_arr.resize(n);
		grad_arr.resize(n);
		lim_arr.resize(n);
		dUdt_arr.resize(n);
		dWdt_arr.resize(n);

		_all_cells.resize(n);
		std::iota(_all_cells.begin(), _all_cells.end(), idtype{0});

		// undecomposed mesh: owned and near are all, and the three spans alias
		// in content so nothing downstream can tell the difference
		_own_cells.clear();
		_near_cells.clear();
		if (mesh.ghost_layer.empty()) {
			_own_cells  = _all_cells;
			_near_cells = _all_cells;
		} else {
			_own_cells.reserve(n);
			_near_cells.reserve(n);
			for (idtype i = 0; i < static_cast<idtype>(n); i++) {
				if (mesh.is_owned(i)) _own_cells.push_back(i);
				if (mesh.is_owned_or_inner(i)) _near_cells.push_back(i);
			}
		}

		_dW_mh_arr.resize(n);
		_W_max_arr.resize(n);
		_W_min_arr.resize(n);
		_grad_dWdt_arr.resize(n);

		if constexpr (phy::HasCapillary<EQ>) {
			_grad_alpha_arr.resize(n);
			_alpha_s_arr.resize(n);
			_normal_arr.resize(n);
			_kappa_arr.resize(n);
		}
	}


	template<typename EQ>
	void Solver<EQ>::clear_grad(std::span<const idtype> cells) {
		for (const idtype i: cells) grad_arr[i] = grad_t{};
	}

	template<typename EQ>
	void Solver<EQ>::clear_dUdt(std::span<const idtype> cells) {
		for (const idtype i: cells) dUdt_arr[i] = solu_t{};
	}
}    // namespace dacti
