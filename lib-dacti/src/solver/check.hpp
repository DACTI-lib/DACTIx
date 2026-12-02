#pragma once
#include "../solver.hpp"
#include <spdlog/spdlog.h>

// Solver: check configuration and simulation status

namespace dacti {
	// ----- validation ---------------------------------------------------------
	// Reports every problem rather than stopping at the first. `indicator` is not
	// checked: adapt() throws on its own if it is missing.
	// --------------------------------------------------------------------------
	template<typename EQ>
	bool Solver<EQ>::check() const {
		bool ok = true;

		// ----- schemes --------------------------------------------------------
		if (initial == nullptr) {
			spdlog::error("Initial condition not set");
			ok = false;
		}
		if (limiter == nullptr) {
			spdlog::error("Slope limiter not set");
			ok = false;
		}
		if (convect == nullptr) {
			spdlog::error("Convective flux scheme not set");
			ok = false;
		}
		if constexpr (phy::HasViscous<EQ>) {
			// eqn.viscous_on = false is a legitimate reason to have no scheme: the
			// model can carry viscosity and the run can decline to use it.
			if (viscous == nullptr && eqn.viscous_on) {
				spdlog::error("Viscous flux scheme not set for a viscous model "
				              "(set one, or eqn.viscous_on = false)");
				ok = false;
			}
		} else {
			if (viscous != nullptr) {
				spdlog::error("Cannot set viscous flux scheme for an inviscid model");
				ok = false;
			}
		}

		// ----- boundary conditions -----------------------------------------------
		// An open boundary or a wall, not both.
		auto check_bc = [&](const bc_t &bc, const std::string &name) {
			if (!bc.is_set()) {
				spdlog::error("{} not set", name);
				ok = false;
			} else if (bc.open && bc.wall) {
				spdlog::error("{} is both an open boundary (open) and a wall (wall)", name);
				ok = false;
			}
		};
		for (int dim = 0; dim < ND; dim++) {
			if (mesh.periodic[dim]) {
				if (domain_bc[2 * dim].is_set() || domain_bc[2 * dim + 1].is_set()) {
					spdlog::error("Periodic in dimension {}, cannot set domain_bc[{}] or domain_bc[{}]",
					              dim,
					              2 * dim,
					              2 * dim + 1);
					ok = false;
				}
			} else {
				for (int dir = 0; dir < 2; dir++)
					check_bc(domain_bc[2 * dim + dir], fmt::format("domain_bc[{}]", 2 * dim + dir));
			}
		}
		for (int i = 0; i < static_cast<int>(object_bc.size()); ++i)
			check_bc(object_bc[i], fmt::format("object_bc[{}]", i));

		// ----- fields against the mesh -------------------------------------------
		const size_t n = static_cast<size_t>(mesh.tree.size());
		if (U_arr.size() != n ||
		    W_arr.size() != n ||
		    lim_arr.size() != n ||
		    grad_arr.size() != n ||
		    dUdt_arr.size() != n ||
		    dWdt_arr.size() != n) {
			spdlog::error("Field arrays out of sync with the mesh ({} cells); "
			              "was the mesh rebuilt without alloc_fields()?",
			              n);
			ok = false;
		}

		return ok;
	}

	// ----- one cell, for the record of a failed run ---------------------------
	// Where it is, what it holds, how the body cuts it and what its neighbours
	// hold: a cell that breaks is usually a wall cell, and the one beside it has
	// often run away first. Logged as an error, which every rank prints.
	// -------------------------------------------------------------------------
	template<typename EQ>
	void Solver<EQ>::report_cell(idtype i, const char *why) const {
		const auto state = [](const auto &q) {
			std::string text;
			for (int var = 0; var < NE; var++)
				text += fmt::format("{}{:.6e}", var ? " " : "", q[var]);
			return text;
		};
		const auto x = mesh.cell_center(i);
		std::string at;
		for (int d = 0; d < ND; d++) at += fmt::format("{}{:.6f}", d ? " " : "", x[d]);

		spdlog::error("{}: cell at ({}), size {:.6f}, tree level {}, rank {}",
		              why,
		              at,
		              mesh.cell_size(i),
		              static_cast<int>(mesh.tree[i].level),
		              mpi.rank);
		spdlog::error("    U = {}", state(U_arr[i]));
		spdlog::error("    W = {}", state(W_arr[i]));

		const auto wall = [&](const mesh::BoundaryFace<ND> &bf, const char *kind) {
			if (bf.inner != i) return;
			std::string n;
			for (int d = 0; d < ND; d++) n += fmt::format("{}{:.4f}", d ? " " : "", bf.normal[d]);
			spdlog::error("    {} face {}{}: fluid fraction {:.3f}, thin {}, image {}, second cell {}, normal ({})",
			              kind,
			              bf.sgn() > 0 ? '+' : '-',
			              "xyz"[bf.dim()],
			              bf.fluid_fraction,
			              bf.thin ? "yes" : "no",
			              bf.image >= 0 ? "yes" : "no",
			              bf.inner2[0] >= 0 ? "yes" : "no",
			              n);
		};
		for (const auto &bf: mesh.faces.domain) wall(bf, "domain");
		for (const auto &bf: mesh.faces.object) wall(bf, "object");

		for (const auto &fc: mesh.faces.inside) {
			if (fc.L != i && fc.R != i) continue;
			const idtype j = fc.L == i ? fc.R : fc.L;
			spdlog::error("    neighbour {}{} (size {:.6f}): W = {}",
			              fc.L == i ? '+' : '-',
			              "xyz"[fc.dim],
			              mesh.cell_size(j),
			              state(W_arr[j]));
		}
	}

	// ----- the state is broken: report and end the run -----------------------
	// Collective, on a global verdict: each rank reports its cells with no time step
	// (`bad`) and the cell with the smallest finite step (`tightest`, else -1).
	// -------------------------------------------------------------------------
	template<typename EQ>
	void Solver<EQ>::stop_broken(const std::vector<idtype> &bad, idtype tightest, const char *where) const {
		constexpr size_t MAX_REPORTED = 4;    // a rank's first few; the rest are the same story
		for (size_t k = 0; k < std::min(bad.size(), MAX_REPORTED); k++)
			report_cell(bad[k], "no time step");
		if (bad.size() > MAX_REPORTED)
			spdlog::error("... and {} more on rank {}", bad.size() - MAX_REPORTED, mpi.rank);
		if (tightest >= 0) report_cell(tightest, "smallest time step left");
		spdlog::default_logger()->flush();

		// every rank has printed before the first one aborts the others
		const long n_bad = mpi.sum(static_cast<long>(bad.size()));
		if (mpi.is_rank0())
			spdlog::critical("{}: {} cell(s) have a non-positive or non-finite time step -- the state is "
			                 "broken (vacuum or NaN). The run ends here.",
			                 where,
			                 n_bad);
		throw std::runtime_error(std::string(where) + ": the state is broken");
	}
}    // namespace dacti
