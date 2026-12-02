#pragma once

#include "driver.hpp"

// =================================================================================
// What the shock-bubble run is measured on: the positions Haas & Sturtevant
// report, tracked in time along the axis and the tube wall, from which
// fit_velocities.py reads the velocities.
// =================================================================================
namespace shock_bubble_gas {
	using namespace dacti;

	// ===== tracking along the axis and the wall ==================================
	//   x_shock  incident shock, along the tube wall (away from the bubble)
	//   x_front  leading pressure front along the axis: the incident shock, then
	//            the refracted shock inside the bubble, then the transmitted one
	//   x_up     upstream interface on the axis (alpha = 1/2); the air jet head
	//            once one forms
	//   x_down   downstream interface on the axis
	//   x_trans  first pressure jump downstream of x_down on the axis: the
	//            transmitted shock once it has left the bubble. Behind the bubble
	//            the incident shock, diffracted around it, also meets on the axis
	//            and runs ahead, so x_front stops being the transmitted shock there
	// In the tube's frame, X in [0, lx] and Y in [0, ly] with the axis at Y = 0;
	// sampled cell by cell along a line half a finest cell inside the boundary.
	// =============================================================================
	struct Track {
		scalar x_shock = 0, x_front = 0, x_up = 0, x_down = 0, x_trans = NAN;
	};

	template<typename EQ>
	Track track(const Solver<EQ> &solver, scalar lx, scalar ly, scalar p_pre, scalar p_post, int n_samples) {
		const auto &mesh   = solver.mesh;
		const scalar h     = ly / (1 << mesh.tree.max_level);    // the roots are ly on a side
		const scalar p_mid = 0.5 * (p_pre + p_post);
		const auto at      = [lx, ly](scalar X, scalar Y) { return vect<2>{X - 0.5 * lx, Y - 0.5 * ly}; };    // the mesh is centred

		Track tr;
		tr.x_up   = lx;
		tr.x_down = 0.0;
		std::vector<scalar> p_axis(static_cast<size_t>(n_samples), p_pre);
		for (int k = 0; k < n_samples; k++) {
			const scalar X = lx * (k + 0.5) / n_samples;

			const idtype cw = mesh.find_leaf_index(at(X, ly - 0.5 * h));
			if (cw >= 0 && mesh.is_active(cw) && solver.W_arr[cw].p() > p_mid) tr.x_shock = X;

			const idtype ca = mesh.find_leaf_index(at(X, 0.5 * h));
			if (ca < 0 || !mesh.is_active(ca)) continue;
			const auto &W                  = solver.W_arr[ca];
			p_axis[static_cast<size_t>(k)] = W.p();
			if (W.p() > p_mid) tr.x_front = std::max(tr.x_front, X);
			if (W.a() > 0.5) {
				tr.x_up   = std::min(tr.x_up, X);
				tr.x_down = std::max(tr.x_down, X);
			}
		}

		// ----- the first shock facing downstream, behind the bubble --------------
		// A drop of a tenth of the incident jump over two finest cells, which a
		// captured shock spans and the interface (no pressure jump) does not
		if (tr.x_down >= tr.x_up) {
			const scalar dX   = lx / n_samples;
			const int span    = std::max(1, static_cast<int>(std::lround(2.0 * h / dX)));
			const scalar jump = 0.1 * (p_post - p_pre);
			const int k0      = static_cast<int>(tr.x_down / dX);
			for (int k = k0; k + span < n_samples; k++)
				if (p_axis[static_cast<size_t>(k)] - p_axis[static_cast<size_t>(k + span)] > jump) {
					tr.x_trans = (k + 0.5 + 0.5 * span) * dX;
					break;
				}
		}
		return tr;
	}

	// ----- one row of the tracks csv: t after impact [us], positions [mm] --------
	inline void write_track(std::ostream &csv, scalar t_us, const Track &tr) {
		const bool found = tr.x_down >= tr.x_up;
		csv << t_us << ',' << 1e3 * tr.x_shock << ',' << 1e3 * tr.x_front << ','
		    << (found ? 1e3 * tr.x_up : NAN) << ',' << (found ? 1e3 * tr.x_down : NAN) << ','
		    << 1e3 * tr.x_trans << '\n';
	}
	inline constexpr const char *TRACK_HEADER = "t_us,x_shock_mm,x_front_mm,x_up_mm,x_down_mm,x_trans_mm\n";
}    // namespace shock_bubble_gas
