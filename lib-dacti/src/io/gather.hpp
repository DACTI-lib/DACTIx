#pragma once
// ----------------------------------------------------------------------------
// One file from a distributed run: owned cells of every rank gathered onto rank 0
// and written by the serial writer (htg, csv profile). Only leaves and values
// travel; rank 0 builds a leaves-only mesh (no faces, no objects).
// ----------------------------------------------------------------------------
#include <algorithm>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "driver/observe.hpp"
#include "mesh.hpp"
#include "parallel/mpi.hpp"
#include "solver.hpp"

namespace dacti::io {

	// ===== what a writer reads of a solver, over gathered values =================
	template<typename EQ>
	struct Snapshot {
		using eq_t   = EQ;
		using prim_t = dacti::prim_t<EQ>;

		Mesh<EQ::ND> mesh;
		std::vector<prim_t> W_arr;
		const EQ &eqn;
		parallel::MPIComm mpi{};    // one rank: the writers take their serial path

		Snapshot(const Mesh<EQ::ND> &like, const EQ &eqn) :
		    mesh(like.tree.max_level, like.length), eqn(eqn) {
			mesh.periodic = like.periodic;
		}

		std::span<const idtype> cell_view_own() const noexcept { return _all; }
		std::vector<idtype> _all;
	};

	// ===== a serial writer, run on the gathered field by rank 0 ==================
	// save(path, state, fields) writes a Solver or a Snapshot. In serial the
	// solver is handed to it as it is.
	// =============================================================================
	template<typename EQ, typename Save>
	auto gathered(Save save) {
		return [save](const std::string &path,
		              const Solver<EQ> &solver,
		              const std::vector<driver::field_observer_t<EQ>> &fields) {
			if (!solver.mesh.is_distributed()) {
				save(path, solver, fields);
				return;
			}

			using node_t = tree::Node<EQ::ND>;
			using prim_t = dacti::prim_t<EQ>;
			struct Cell {
				node_t node;
				uint8_t active;
				prim_t W;
			};

			const auto &mesh = solver.mesh;
			const auto &mpi  = solver.mpi;
			const size_t nf  = fields.size();

			// ----- this rank's owned cells, the observers evaluated here ---------
			std::vector<Cell> mine;
			std::vector<scalar> obs_mine;
			mine.reserve(solver.cell_view_own().size());
			obs_mine.reserve(solver.cell_view_own().size() * nf);
			for (const idtype i: solver.cell_view_own()) {
				mine.push_back({mesh.tree[i], mesh.active[static_cast<size_t>(i)], solver.W_arr[i]});
				for (const auto &[_, fn]: fields) obs_mine.push_back(fn(i, solver.W_arr[i], solver.eqn));
			}

			const std::vector<Cell> cells = parallel::gather_v(mpi, mine);
			const std::vector<scalar> obs = parallel::gather_v(mpi, obs_mine);
			if (!mpi.is_rank0()) return;

			// ----- rank 0: a mesh of leaves in Morton order ----------------------
			// The ranks hold consecutive stretches of the curve, so the concatenation
			// is sorted already; sorting is cheap insurance.
			const size_t n = cells.size();
			std::vector<size_t> order(n);
			std::iota(order.begin(), order.end(), size_t{0});
			std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
				return cells[a].node.morton() < cells[b].node.morton();
			});

			Snapshot<EQ> snap(mesh, solver.eqn);
			std::vector<node_t> leaves(n);
			std::vector<scalar> values(n * nf);
			snap.W_arr.resize(n);
			snap.mesh.active.resize(n);
			for (size_t k = 0; k < n; k++) {
				const Cell &c       = cells[order[k]];
				leaves[k]           = c.node;
				snap.mesh.active[k] = c.active;
				snap.W_arr[k]       = c.W;
				for (size_t f = 0; f < nf; f++) values[k * nf + f] = obs[order[k] * nf + f];
			}
			snap.mesh.tree.set_leaves(std::move(leaves));
			snap._all.resize(n);
			std::iota(snap._all.begin(), snap._all.end(), idtype{0});

			// the observers, as lookups of the values they produced where the cells live
			std::vector<driver::field_observer_t<EQ>> gathered_fields;
			gathered_fields.reserve(nf);
			for (size_t f = 0; f < nf; f++)
				gathered_fields.push_back({fields[f].first,
				                           [&values, f, nf](size_t i, const prim_t &, const EQ &) -> scalar {
					                           return values[i * nf + f];
				                           }});

			save(path, snap, gathered_fields);
		};
	}

}    // namespace dacti::io
