#pragma once

#include "driver/verify.hpp"
#include "mms.hpp"

// =================================================================================
// What a manufactured-solution run is measured on: the error of the four fields
// against the exact one, by mesh level and at the level interfaces, and the drift
// of the conserved totals against the net source; and the tables they print in.
// =================================================================================
namespace mms {
	namespace verify = driver::verify;

	// ===== error norms against the exact field ===================================
	// Per primitive variable, normalised by that variable's amplitude: the four
	// fields have four different scales, and the pressure and density errors are
	// what the heat flux touches.
	// =============================================================================
	struct Error {
		std::array<scalar, 4> l2{}, linf{};
		std::array<int, 4> level_at{};    // mesh level of the cell with the L-infinity error
		static constexpr const char *name[4] = {"rho", "u", "v", "p"};
	};

	// against ref(i), the reference state of cell i: verify::norms_each of the four
	// primitive errors, each over its amplitude
	template<typename Ref>
	Error measure_against(const std::vector<prim_t> &W_arr, const Mesh<ND> &mesh, const Case &cs, Ref ref) {
		const auto n = verify::norms_each<4>(mesh, [&](idtype c) {
			const prim_t &W = W_arr[static_cast<size_t>(c)];
			const prim_t ex = ref(c);
			std::array<scalar, 4> d;
			for (int k = 0; k < 4; k++) d[k] = (W[k] - ex[k]) / cs.scale[k];
			return d;
		});
		Error e;
		for (int k = 0; k < 4; k++) {
			e.l2[k]       = n[k].l2;
			e.linf[k]     = n[k].linf;
			e.level_at[k] = n[k].linf_cell >= 0 ? mesh.tree[n[k].linf_cell].level : 0;
		}
		return e;
	}

	inline Error measure(const Solver<eq_t> &solver, const Mesh<ND> &mesh, const Case &cs, scalar t) {
		return measure_against(solver.W_arr, mesh, cs, [&](idtype c) { return cs.exact(mesh.cell_center(c), t); });
	}

	// ===== conservation ==========================================================
	// The net source over the box, and the drift of the conserved totals since the
	// start, both per unit volume and relative to the conserved amplitude of each
	// equation: the density amplitude, rho0 times the velocity ones, the pressure
	// one over gamma - 1. The net is multiplied by a convective time, so the two
	// numbers compare: the drift is the net integrated.
	// =============================================================================
	using Totals = verify::conv_total_t<eq_t>;    // verify::totals, Kahan-summed

	inline Totals conserved_scale(const Case &cs) {
		return {
		    cs.scale[0],
		    cs.P.rho0 * cs.scale[1],
		    cs.P.rho0 * cs.scale[2],
		    cs.scale[3] / (GAMMA - 1.0)};
	}

	inline Totals net_source(const Solver<eq_t> &solver, const Mesh<ND> &mesh, const Case &cs, scalar t) {
		Totals net{};
		for (size_t i = 0; i < solver.W_arr.size(); i++) {
			const idtype c = static_cast<idtype>(i);
			if (!mesh.is_active(c)) continue;
			const solu_t S = solver.sources(solver.W_arr[i], mesh.cell_center(c), t);
			for (int k = 0; k < 4; k++)
				net[k] += S[k] * mesh.cell_volume(c);
		}
		const Totals sc = conserved_scale(cs);
		for (int k = 0; k < 4; k++)
			net[k] *= cs.t_conv / (BOX_L * BOX_L * sc[k]);
		return net;
	}

	inline Totals drift(const Totals &now, const Totals &start, const Case &cs) {
		const Totals sc = conserved_scale(cs);
		Totals d;
		for (int k = 0; k < 4; k++) d[k] = (now[k] - start[k]) / (BOX_L * BOX_L * sc[k]);
		return d;
	}

	inline void print_conservation(const Totals &net, const Totals &d, scalar t_over_conv) {
		spdlog::info("  net source x L/u0:   {:+.2e} {:+.2e} {:+.2e} {:+.2e}    drift over {:.1f} L/u0: {:+.2e} {:+.2e} {:+.2e} {:+.2e}   (mass, x-mom, y-mom, energy)",
		             net[0],
		             net[1],
		             net[2],
		             net[3],
		             t_over_conv,
		             d[0],
		             d[1],
		             d[2],
		             d[3]);
	}

	// ===== the error by mesh level, and at the interfaces ========================
	// A cell is at an interface when one of its faces has a cell of another level
	// on the far side. Per mesh level, the L2 (volume-weighted) and L-infinity
	// errors of the interface cells and of the interior ones separately: whether
	// the flux across a 2:1 face costs anything beyond what the coarse cells cost.
	// =============================================================================
	inline std::vector<char> interface_cells(const Mesh<ND> &mesh) {
		std::vector<char> at(mesh.tree.size(), 0);
		for (const auto &fc: mesh.faces.inside)
			if (mesh.tree[fc.L].level != mesh.tree[fc.R].level) at[fc.L] = at[fc.R] = 1;
		return at;
	}

	inline void print_breakdown(const Solver<eq_t> &solver, const Mesh<ND> &mesh, const Case &cs, scalar t, int level_lo, int level_hi) {
		const auto at = interface_cells(mesh);
		spdlog::info("  {:<6} {:<10} {:<7} {:<11} {:<11} {:<11} {:<11}   {:<6} {:<11} {:<11} {:<11} {:<11}",
		             "level",
		             "cells",
		             "where",
		             Error::name[0],
		             Error::name[1],
		             Error::name[2],
		             Error::name[3],
		             "|",
		             Error::name[0],
		             Error::name[1],
		             Error::name[2],
		             Error::name[3]);
		for (int l = level_lo; l <= level_hi; l++)
			for (const bool iface: {false, true}) {
				Error e;
				scalar vol = 0.0;
				long n     = 0;
				for (size_t i = 0; i < solver.W_arr.size(); i++) {
					const idtype c = static_cast<idtype>(i);
					if (!mesh.is_active(c) || mesh.tree[c].level != l || static_cast<bool>(at[c]) != iface) continue;
					const prim_t ex  = cs.exact(mesh.cell_center(c), t);
					const scalar V   = mesh.cell_volume(c);
					vol             += V;
					n++;
					for (int k = 0; k < 4; k++) {
						const scalar d  = std::abs(solver.W_arr[i][k] - ex[k]) / cs.scale[k];
						e.l2[k]        += d * d * V;
						e.linf[k]       = std::max(e.linf[k], d);
					}
				}
				if (n == 0) continue;
				std::string line = spdlog::fmt_lib::format("  {:<6} {:<10} {:<7}", l, n, iface ? "iface" : "inside");
				for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:.4e} ", std::sqrt(e.l2[k] / vol));
				line += spdlog::fmt_lib::format("   {:<6}", "|");
				for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:.4e} ", e.linf[k]);
				spdlog::info("{}", line);
			}
	}

	// ===== the tables ============================================================
	inline void print_error(const char *lead, scalar t_over_conv, const Error &e) {
		std::string line = spdlog::fmt_lib::format("{} t = {:.2f} L/u0:", lead, t_over_conv);
		for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format("  {} {:.3e} / {:.3e}", Error::name[k], e.l2[k], e.linf[k]);
		spdlog::info("{}", line);
	}

	inline void print_table_head() {
		spdlog::info("  {:<6} {:<11} {:<11} {:<11} {:<11}   {:<6} Linf {:<11} {:<11} {:<11} {:<11}",
		             "level",
		             Error::name[0],
		             Error::name[1],
		             Error::name[2],
		             Error::name[3],
		             "|",
		             Error::name[0],
		             Error::name[1],
		             Error::name[2],
		             Error::name[3]);
	}

	inline void print_table_row(const std::string &label, const Error &e, bool with_level = false) {
		std::string line = spdlog::fmt_lib::format("  {:<6}", label);
		for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:.4e} ", e.l2[k]);
		line += spdlog::fmt_lib::format("   {:<6}     ", "|");
		for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:.4e} ", e.linf[k]);
		if (with_level) line += spdlog::fmt_lib::format("  at L{}/{}/{}/{}", e.level_at[0], e.level_at[1], e.level_at[2], e.level_at[3]);
		spdlog::info("{}", line);
	}

	inline void print_table_order(const Error &coarse, const Error &fine) {
		std::string line = spdlog::fmt_lib::format("  {:<6}", "order");
		for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:<11.2f}", std::log2(coarse.l2[k] / fine.l2[k]));
		line += spdlog::fmt_lib::format("   {:<6}     ", "|");
		for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:<11.2f}", std::log2(coarse.linf[k] / fine.linf[k]));
		spdlog::info("{}", line);
	}
}    // namespace mms
