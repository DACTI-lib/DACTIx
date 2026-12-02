#pragma once

#include <fstream>
#include <tuple>

#include "driver.hpp"

// =================================================================================
// What the wing run is measured and watched on: the surface pressure at the
// span stations of the experiment, and a monitor of the extreme states while it
// runs.
// =================================================================================
namespace onera_m6 {
	using namespace dacti;

	// ===== the wing's planform, in the frame of onera_m6.stl =====================
	// x downstream, y along the span, z up, the root leading edge at the origin;
	// offset places that frame in the mesh's
	// =============================================================================
	struct Wing {
		scalar span, c_root, c_tip, tan_le;
		vect<3> offset;

		scalar chord(scalar y) const { return c_root - (c_root - c_tip) * y / span; }
	};

	// the span stations of the experiment, as fractions of the span
	inline constexpr auto STATIONS = std::to_array<scalar>({0.20, 0.44, 0.65, 0.80, 0.90, 0.95, 0.99});

	// ===== surface pressure at the span stations =================================
	// Every cell with a face on the wing whose span slab holds a station, at its
	// centre: x/c from the local leading edge, upper or lower by z (the section is
	// symmetric and untwisted, so the chord line is z = 0). The cell pressure, as
	// the force observers integrate it. Gathered onto rank 0, which writes it.
	// =============================================================================
	struct CpPoint {
		scalar eta, x_c, z, cp;
	};

	template<typename EQ>
	void write_cp(const Solver<EQ> &s, const Wing &wing, scalar p_inf, scalar q_inf, const std::string &path) {
		const auto &mesh = s.mesh;

		std::vector<CpPoint> mine;
		std::unordered_set<idtype> seen;
		for (const auto &bf: mesh.faces.object) {
			const idtype i = bf.inner;
			if (!mesh.is_owned(i) || !seen.insert(i).second) continue;

			const vect<3> x = mesh.cell_center(i) - wing.offset;
			const scalar h  = mesh.cell_size(i);
			for (const scalar eta: STATIONS)
				if (std::abs(x[1] - eta * wing.span) <= 0.5 * h)
					mine.push_back({eta, (x[0] - x[1] * wing.tan_le) / wing.chord(x[1]), x[2], (s.W_arr[i].p() - p_inf) / q_inf});
		}

		std::vector<CpPoint> all = parallel::allgather_v(s.mpi, mine);
		if (!s.mpi.is_rank0()) return;

		std::sort(all.begin(), all.end(), [](const CpPoint &a, const CpPoint &b) {
			return std::tuple(a.eta, a.z < 0, a.x_c) < std::tuple(b.eta, b.z < 0, b.x_c);
		});
		std::ofstream f(path);
		f << "eta,x_c,side,cp\n";
		for (const CpPoint &p: all)
			f << spdlog::fmt_lib::format("{:.2f},{:.6f},{},{:.6f}\n", p.eta, p.x_c, p.z >= 0 ? "upper" : "lower", p.cp);
		spdlog::info("Wrote the surface pressure at {} stations to {}", STATIONS.size(), path);
	}

	// ===== the extreme states, and where they are ================================
	// A line each for the highest and lowest density, the lowest pressure, the
	// cell that sets the time step, and the wall cell densest against its image
	// point across the wall: a staircase cell that fills up (the level 13 failure
	// of 2026-11-19) shows in the last long before it is the densest cell of the
	// field. Collective; the rank that holds a cell prints it, as a warning since
	// only rank 0 logs at info, and reports its faces the first times the ratio
	// passes FILLING.
	// =============================================================================
	template<typename EQ>
	void monitor(const Solver<EQ> &s, scalar t, int it) {
		constexpr scalar FILLING  = 2.0;
		constexpr int MAX_REPORTS = 3;
		static int reports        = 0;

		// rate: the wave speed over the cell size, whose highest sets the time step
		scalar rho_max = 0.0, rho_min = MAX_VAL, p_min = MAX_VAL, ratio_max = 0.0, rate_max = 0.0;
		idtype i_rho = -1, i_low = -1, i_p = -1, i_ratio = -1, i_rate = -1;
		for (const idtype i: s.cell_view_own()) {
			if (!s.mesh.is_active(i)) continue;
			const auto &W = s.W_arr[i];
			if (W.rho() > rho_max) rho_max = W.rho(), i_rho = i;
			if (W.rho() < rho_min) rho_min = W.rho(), i_low = i;
			if (W.p() < p_min) p_min = W.p(), i_p = i;
			const scalar rate = (norm(W.u()) + s.eqn.sound_speed(W)) / s.mesh.cell_size(i);
			if (rate > rate_max) rate_max = rate, i_rate = i;
		}
		for (const auto &bf: s.mesh.faces.object) {
			if (bf.image < 0 || !s.mesh.is_owned(bf.inner)) continue;
			const scalar ratio = s.W_arr[bf.inner].rho() / s.W_arr[bf.image].rho();
			if (ratio > ratio_max) ratio_max = ratio, i_ratio = bf.inner;
		}
		const scalar g_rho = s.mpi.max(rho_max), g_p = s.mpi.min(p_min), g_ratio = s.mpi.max(ratio_max);
		const scalar g_low = s.mpi.min(rho_min), g_rate = s.mpi.max(rate_max);

		const auto say = [&](const char *what, idtype i, scalar value) {
			const auto x  = s.mesh.cell_center(i);
			const auto &W = s.W_arr[i];
			spdlog::warn("monitor | step {} t {:.5f} | {} {:.4e} at ({:.6f} {:.6f} {:.6f}) | rho {:.4e} u {:.4f} {:.4f} {:.4f} p {:.4e}",
			             it,
			             t,
			             what,
			             value,
			             x[0],
			             x[1],
			             x[2],
			             W.rho(),
			             W.u(0),
			             W.u(1),
			             W.u(2),
			             W.p());
		};
		if (i_rho >= 0 && rho_max == g_rho) say("rho_max", i_rho, rho_max);
		if (i_low >= 0 && rho_min == g_low) say("rho_min", i_low, rho_min);
		if (i_p >= 0 && p_min == g_p) say("p_min", i_p, p_min);
		if (i_rate >= 0 && rate_max == g_rate) say("step_limit", i_rate, rate_max);
		if (i_ratio >= 0 && ratio_max == g_ratio) {
			say("wall_ratio", i_ratio, ratio_max);
			if (ratio_max > FILLING && reports++ < MAX_REPORTS) s.report_cell(i_ratio, "monitor: wall cell filling");
		}
	}
}    // namespace onera_m6
