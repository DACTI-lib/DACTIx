#pragma once

#include "../solver.hpp"

namespace dacti {
	template<typename EQ>
	std::vector<prim_t<EQ>> Solver<EQ>::interpolate(const std::vector<vect_t> &x,
	                                                scalar t,
	                                                idtype inner_idx) const {
		const size_t N = x.size();
		std::vector<prim_t> results(N);
		_query(x, results, t, inner_idx);
		return results;
	}

	template<typename EQ>
	std::vector<grad_t<EQ>> Solver<EQ>::interpolate_grad(const std::vector<vect_t> &x) const {
		const size_t N = x.size();
		std::vector<grad_t> results(N);
		for (size_t i = 0; i < N; i++) {
			idtype idx = mesh.find_leaf_index(x[i]);

			if (idx >= 0 && mesh.is_active(idx))
				results[i] = grad_arr[idx];
			else
				results[i] = grad_t{};
		}
		return results;
	}


	template<typename EQ>
	void Solver<EQ>::_query(const std::vector<vect_t> &x,
	                        std::vector<prim_t> &results,
	                        scalar t,
	                        idtype inner_idx) const {
		for (size_t i = 0; i < x.size(); i++) {
			// ----- periodic wrap: bring back points that cross a -----------------
			// periodic boundary; non-periodic crossings stay outside.
			// ---------------------------------------------------------------------
			const vect_t xq = mesh.wrap_periodic(x[i]);

			// ----- locate the (wrapped) query point ------------------------------
			// out of fluid = still outside the domain or inside a solid
			// ---------------------------------------------------------------------
			bool out_of_fluid = mesh.is_outside_domain(xq);
			idtype idx        = -1;
			if (!out_of_fluid) {
				idx          = mesh.find_leaf_index(xq);
				out_of_fluid = (idx < 0 || !mesh.is_active(idx));
			}

			// ----- out of fluid: apply the reference boundary cell's BC ----------
			if (out_of_fluid) {
				assert(inner_idx >= 0 && "anchor inner cell index not provided!");

				const auto &bf = mesh.boundary_leaves.face_at(inner_idx);
				results[i]     = fetch_face_bc(bf).interpolation_state(eqn, W_arr[bf.inner], bf.normal, mesh.face_center(bf), t);

				/// HACK: temporary
				// const auto W_b = fetch_face_bc(bf).interpolation_state(eqn, W_arr[bf.inner], bf.normal, mesh.face_center(bf), t);

				// results[i].rho() = W_arr[inner_idx].rho();
				// for (int d = 0; d < ND; d++)
				// 	results[i].u(d) = W_b.u(d);
				// const scalar Tb = eqn.fluid.temperature(W_b.rho(), W_b.p());
				// results[i].p()  = eqn.fluid.pressure(results[i].rho(), Tb);

				continue;
			}

			// ----- interior: linear interpolation --------------------------------
			prim_t W_interp     = W_arr[idx];
			const grad_t &slope = grad_arr[idx];
			const vect_t center = mesh.cell_center(idx);

			for (int d = 0; d < ND; d++)
				W_interp += slope[d] * (xq[d] - center[d]);

			results[i] = W_interp;
		}
	}
}    // namespace dacti
