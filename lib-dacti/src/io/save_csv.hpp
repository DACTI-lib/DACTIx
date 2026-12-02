#pragma once

#include "driver/observe.hpp"
#include "io/utils.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace dacti::io {
	// ----- save the solution as a 1-D profile ------------------------------------
	// Inverse of load_csv: columns "x", "rho", "u", "T", "p", then extra_fields.
	//   1-D: every cell along the axis; `broadcast_axis` is ignored.
	//   2-D: the center line along the data axis at the midpoint of
	//        `broadcast_axis`; "u" is the broadcast-axis velocity.
	// State: a Solver, or an io::Snapshot of one gathered onto a rank.
	// -----------------------------------------------------------------------------
	template<typename State>
	void save_csv(const std::string &path,
	              const State &solver,
	              int broadcast_axis,
	              const std::vector<driver::field_observer_t<typename State::eq_t>> &extra_fields = {}) {
		using EQ         = typename State::eq_t;
		constexpr int ND = EQ::ND;
		const size_t n   = solver.mesh.tree.size();

		// ----- select the cells forming the profile, ordered along the data axis -
		int data_axis = 0;    // axis written as "x"
		int vel_axis  = 0;    // velocity component written as "u" (streamwise)
		std::vector<size_t> line;

		if constexpr (ND == 1) {
			// true 1-D data: every cell, no broadcast axis / center line needed
			line.resize(n);
			for (size_t i = 0; i < n; ++i) line[i] = i;
		} else {
			if (broadcast_axis < 0 || broadcast_axis >= ND)
				throw std::invalid_argument("save_csv: broadcast_axis out of range");
			data_axis = 1 - broadcast_axis;
			vel_axis  = broadcast_axis;

			// pick the line: broadcast-axis coordinate nearest the midpoint
			scalar bmin = MAX_VAL, bmax = -MAX_VAL;
			for (size_t i = 0; i < n; ++i) {
				const scalar b = solver.mesh.cell_center(i)[broadcast_axis];
				bmin           = std::min(bmin, b);
				bmax           = std::max(bmax, b);
			}
			const scalar bmid = 0.5 * (bmin + bmax);

			scalar b_line = bmid, best = MAX_VAL;
			for (size_t i = 0; i < n; ++i) {
				const scalar b = solver.mesh.cell_center(i)[broadcast_axis];
				const scalar d = std::abs(b - bmid);
				if (d < best) {
					best   = d;
					b_line = b;
				}
			}
			for (size_t i = 0; i < n; ++i)
				if (solver.mesh.cell_center(i)[broadcast_axis] == b_line)
					line.push_back(i);
		}

		std::sort(line.begin(), line.end(), [&](size_t a, size_t b) {
			return solver.mesh.cell_center(a)[data_axis] < solver.mesh.cell_center(b)[data_axis];
		});

		// ----- write ------------------------------------------------------------
		check_path(path);
		std::ofstream file(path);

		file << "x,rho,u,T,p";
		for (const auto &[name, _]: extra_fields)
			file << "," << name;
		file << "\n";

		for (size_t i: line) {
			const auto &W = solver.W_arr[i];
			file << solver.mesh.cell_center(i)[data_axis]
			     << "," << W.rho()
			     << "," << W.u(vel_axis)
			     << "," << solver.eqn.temperature(W)
			     << "," << W.p();
			for (const auto &[_, obs_fn]: extra_fields)
				file << "," << obs_fn(i, W, solver.eqn);
			file << "\n";
		}
		file.close();
	}
}    // namespace dacti::io