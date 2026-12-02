#pragma once

#include <string>
#include <vector>

#include "../solver.hpp"

namespace dacti::io {

	namespace _intern {
		// 1-D cell-centered data parsed from a CSV file.
		struct CsvData {
			struct BoundaryRow {
				scalar x;          // data-axis coordinate of the wall row
				vect<3> stress;    // wall stress
				scalar heat;       // wall heat flux
			};
			struct InteriorRow {
				scalar x;    // data-axis coordinate
				scalar rho, u, T, p;
			};

			std::vector<InteriorRow> interior;
			std::vector<BoundaryRow> boundary;

			// linear interpolation at coordinate q; throws if outside the range
			InteriorRow at(scalar q) const;

			// nearest wall row to coordinate q; nullptr if no wall rows present
			const BoundaryRow *nearest_wall(scalar q) const;
		};

		// Read a CSV with a header row into a CsvData.
		// Required columns:
		//      "x", "rho", "u", "T", "p".
		// Optional boundary columns:
		//      "wall_stress_x", "*_y", "*_z", "wall_heat"
		CsvData read_csv(const std::string &path);
	}    // namespace _intern


	// ----- load a 1-D CSV data to a 2-D solver -----------------------------------
	// 1-D counterpart of load_vts: a cell-centered data sampled along the axis is
	// broadcast over the mesh, uniform along `broadcast_axis` (default 1 = y).
	// -----------------------------------------------------------------------------
	template<typename EQ>
	void load_csv(const std::string &path_ref,
	              Solver<EQ> &solver,
	              int broadcast_axis = 1) {
		constexpr int ND = EQ::ND;
		using prim_t     = prim_t<EQ>;
		using vect_t     = vect<ND>;

		static_assert(ND == 2, "load_csv: 1-D profile broadcast is defined for a 2-D solver");
		if (broadcast_axis < 0 || broadcast_axis >= ND)
			throw std::invalid_argument("load_csv: broadcast_axis out of range");
		const int data_axis = (ND == 2) ? (1 - broadcast_axis) : broadcast_axis;

		// ----- read the 1-D profile ----------------------------------------------
		const _intern::CsvData csv_data = _intern::read_csv(path_ref);

		// build a primitive state from a profile sample (u -> broadcast axis)
		auto row_to_prim = [&](const _intern::CsvData::InteriorRow &s) {
			prim_t W{};
			W.rho() = s.rho;
			W.p()   = s.p;
			for (int d = 0; d < ND; ++d) W.u(d) = 0.0;
			W.u(broadcast_axis) = s.u;    // streamwise velocity
			return W;
		};

		// ----- broadcast profile to cell centers ---------------------------------
		const int N = static_cast<int>(solver.W_arr.size());
		for (int i = 0; i < N; ++i) {
			const vect_t center = solver.mesh.cell_center(i);
			const auto s        = csv_data.at(center[data_axis]);

			prim_t W        = row_to_prim(s);
			solver.W_arr[i] = W;
			solver.U_arr[i] = solver.eqn.to_solution(W);
		}
	}
}    // namespace dacti::io
