#pragma once
// ---------------------------------------------------------------------------------
// The ghost halo around a rank's Morton range: find it, find its owners, and
// exchange values (sections 1-6 below, assembled in Halo).
//
// Two layers exchanging only the primitive state W: the outer layer's state
// closes the inner layer's gradient; nothing reads the outer layer's gradient
// or flux (Mesh::is_near, Faces::drop_outer).
// ---------------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <mpi.h>
#include <unordered_set>

#include "../algebra.hpp"
#include "../tree/node.hpp"
#include "layers.hpp"
#include "mpi.hpp"
#include "partition.hpp"

namespace dacti::parallel {
	using tree::coor_t;

	// =============================================================================
	// 1. probe points
	// =============================================================================

	// ----- operation on the neighbor points of a leaf ----------------------------
	// No neighbor lookup (unlike Faces<ND>::_for_each_neighbor). Half-cell probe
	// spacing finds all neighbors since the tree is 2:1 balanced.
	// -----------------------------------------------------------------------------
	template<int ND, typename Visit>
	void for_each_neighbor_point(const tree::Node<ND> &leaf,
	                             int max_level,
	                             const std::array<coor_t, ND> &extent,
	                             const std::array<bool, ND> &periodic,
	                             Visit &&visit) {
		const coor_t hi = leaf.edge_length(max_level);

		// half a cell, or one unit once the leaf is already finest -- at which
		// point no neighbour can be finer and a single probe per face suffices
		const coor_t hf = (hi > 1) ? hi / 2 : hi;
		const int n_tan = (hi > 1) ? (1 << (ND - 1)) : 1;

		for (int d = 0; d < ND; d++) {
			for (const int sgn: {-1, +1}) {
				coor_t along = 0;

				if (sgn > 0) {
					const coor_t p = leaf.coord[d] + hi;
					if (p >= extent[d]) {
						if (!periodic[d]) continue;
						along = 0;    // wrap to the low face
					} else {
						along = p;
					}
				} else {
					if (leaf.coord[d] == 0) {
						if (!periodic[d]) continue;
						along = extent[d] - 1;    // wrap to the high face
					} else {
						// one unit past the face lands inside the adjacent cell
						// whatever its size, which is why this is -1 and not -hj
						along = leaf.coord[d] - 1;
					}
				}

				for (int t = 0; t < n_tan; t++) {
					std::array<coor_t, ND> pt = leaf.coord;
					pt[d]                     = along;

					// decode t as one bit per tangential dim: probe both halves
					// of the face in each of them
					int rem = t;
					for_each_codim<ND>(d, [&](int dd) {
						pt[dd]  += static_cast<coor_t>(rem & 1) * hf;
						rem    >>= 1;
					});
					visit(pt);
				}
			}
		}
	}

	// ----- does every probe of this leaf land on this rank? ----------------------
	// Morton is monotone per coordinate, so the probe box [coord - 1, coord + h]
	// is owned if both its corners are. Leaves on a periodic edge are always probed.
	// -----------------------------------------------------------------------------
	template<int ND>
	bool all_neighbors_owned(const tree::Node<ND> &leaf,
	                         int max_level,
	                         const std::array<coor_t, ND> &extent,
	                         const std::array<bool, ND> &periodic,
	                         const Partition &partition) noexcept {
		const coor_t h = leaf.edge_length(max_level);
		std::array<coor_t, ND> lo, hi;
		for (int d = 0; d < ND; d++) {
			const bool at_lo = leaf.coord[d] == 0;
			const bool at_hi = leaf.coord[d] + h >= extent[d];
			if (periodic[d] && (at_lo || at_hi)) return false;
			lo[d] = at_lo ? 0 : leaf.coord[d] - 1;
			hi[d] = at_hi ? extent[d] - 1 : leaf.coord[d] + h;
		}
		return partition.is_mine(tree::Morton<ND>::encode(lo)) &&
		       partition.is_mine(tree::Morton<ND>::encode(hi));
	}

	// ============================================================================
	// 2. Discover the ghost halo and build the rank-local leaf array
	// ============================================================================

	// ----- the ghost halo nodes a rank must fetch -------------------------------
	template<int ND>
	struct Ghosts {
		std::vector<tree::Node<ND>> leaves;
		std::vector<int> owners;          // per-node ower rank, parallel to nodes
		std::vector<size_t> layer_end;    // layer k holds node indices [layer_end[k-1] .. layer_end[k])

		size_t size() const noexcept { return leaves.size(); }
	};

	// ----- find the ghost halo nodes --------------------------------------------
	// Walks outward n_layers from the owned set; each sweep probes the frontier's
	// face neighbors and asks their owners for the containing leaves.
	// extra: points probed in the first layer too (wall image points,
	// Mesh::image_wanted), so their leaves join the inner layer.
	// -----------------------------------------------------------------------------
	template<int ND, typename MPIAlltoAll>
	Ghosts<ND> find_ghosts(const std::vector<tree::Node<ND>> &owned,
	                       int max_level,
	                       const std::array<coor_t, ND> &extent,
	                       const std::array<bool, ND> &periodic,
	                       const Partition &partition,
	                       MPIAlltoAll &&mpi_all_to_all,
	                       int n_layers                                 = 2,
	                       const std::vector<std::array<coor_t, ND>> &extra = {}) {
		using point_t = std::array<coor_t, ND>;
		using node_t  = tree::Node<ND>;

		Ghosts<ND> ghosts;

		// serial: nothing is off-rank
		if (partition.n_ranks == 1) {
			ghosts.layer_end.assign(static_cast<size_t>(n_layers), 0);
			return ghosts;
		}

		// ----- ghosts found so far, by corner Morton code ------------------------
		// Not seeded with the owned set: a cut never splits a leaf, so a reply is
		// never owned (asserted in the collect loop).
		// -------------------------------------------------------------------------
		std::unordered_set<code_t> held;
		held.reserve(owned.size() / 4 + 16);

		// ----- The boundary cells where ghost probing takes place ----------------
		// Start with the owned set, interior cells simply return without probing.
		// -------------------------------------------------------------------------
		std::vector<node_t> frontier = owned;
		std::vector<node_t> frontier_new;    // updated frontier after each halo layer

		for (int layer = 0; layer < n_layers; layer++) {
			frontier_new.clear();

			// probing points grouped by their owners
			std::vector<std::vector<point_t>> requests(partition.n_ranks);

			// probe keys already requested in this layer
			std::unordered_set<code_t> asked;

			const auto probe = [&](const point_t &pt) {
				const code_t key = tree::Morton<ND>::encode(pt);
				if (partition.is_mine(key)) return;       // drop owned leaves
				if (!asked.insert(key).second) return;    // drop duplicated probe

				requests[partition.owner(key)].push_back(pt);
			};

			for (const auto &cell: frontier) {
				if (all_neighbors_owned<ND>(cell, max_level, extent, periodic, partition))
					continue;
				for_each_neighbor_point<ND>(cell, max_level, extent, periodic, probe);
			}
			if (layer == 0)
				for (const auto &pt: extra) probe(pt);

			// ----- get the actual leaves from the owners -------------------------
			std::vector<std::vector<node_t>> replies;
			mpi_all_to_all(requests, replies);

			for (int r = 0; r < partition.n_ranks; r++) {
				for (const auto &leaf: replies[r]) {
					if (leaf.level < 0) continue;    // no leaf there
					assert(!partition.is_mine(leaf.morton()) &&
					       "resolver returned a leaf this rank owns -- a cut split a leaf");
					if (!held.insert(leaf.morton()).second) continue;

					ghosts.leaves.push_back(leaf);
					ghosts.owners.push_back(r);
					frontier_new.push_back(leaf);
				}
			}

			ghosts.layer_end.push_back(ghosts.leaves.size());
			frontier = frontier_new;
		}

		return ghosts;
	}

	// =============================================================================
	// 3. Build local tree: all leaves in a rank, owned + ghost
	// =============================================================================

	template<int ND>
	struct LocalTree {
		std::vector<tree::Node<ND>> leaves;    // Morton-sorted, owned + ghost
		std::vector<uint8_t> is_owned;         // per leaf flag, 1 if owned, 0 if ghost
		std::vector<uint8_t> layer;            // per leaf: 0 owned, k for the k-th ghost layer (Mesh::ghost_layer)
		std::vector<idtype> ids_owned;         // indices of owned cells

		size_t n_owned() const noexcept { return ids_owned.size(); }

		// local index of a leaf by its Morton key, or -1 if this rank does not hold it.
		idtype index_of(code_t key) const {
			const auto it = std::lower_bound(leaves.begin(),
			                                 leaves.end(),
			                                 key,
			                                 [](const tree::Node<ND> &a, code_t k) { return a.morton() < k; });
			if (it == leaves.end() || it->morton() != key) return -1;
			return static_cast<idtype>(it - leaves.begin());
		}

		static LocalTree build(const std::vector<tree::Node<ND>> &owned,
		                       const Ghosts<ND> &ghosts) {
			LocalTree tree;
			tree.leaves.reserve(owned.size() + ghosts.leaves.size());

			std::vector<tree::Node<ND>> all = owned;
			all.insert(all.end(), ghosts.leaves.begin(), ghosts.leaves.end());

			std::vector<uint8_t> flag(owned.size(), 1);
			flag.resize(all.size(), 0);

			// ghost g is in layer k when layer_end[k-1] <= g < layer_end[k]
			std::vector<uint8_t> lay(owned.size(), 0);
			lay.reserve(all.size());
			for (size_t k = 0, g = 0; k < ghosts.layer_end.size(); k++)
				for (; g < ghosts.layer_end[k]; g++) lay.push_back(static_cast<uint8_t>(k + 1));
			assert(lay.size() == all.size() && "ghost layers do not add up to the ghost count");

			// sort the two arrays together by Morton code
			std::vector<size_t> order(all.size());
			for (size_t i = 0; i < order.size(); i++) order[i] = i;
			std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
				return all[a].morton() < all[b].morton();
			});

			tree.is_owned.reserve(all.size());
			tree.layer.reserve(all.size());
			for (const size_t k: order) {
				tree.leaves.push_back(all[k]);
				tree.is_owned.push_back(flag[k]);
				tree.layer.push_back(lay[k]);
			}
			for (idtype i = 0; i < static_cast<idtype>(tree.leaves.size()); i++)
				if (tree.is_owned[i]) tree.ids_owned.push_back(i);

			return tree;
		}
	};

	// ============================================================================
	// 4. the exchange plan
	// ============================================================================

	// ----- who exchanges what, as local slot indices --------------------------
	struct ExchangePlan {
		std::vector<int> peer;                    // peer ranks this rank exchanges with, indexed by k
		std::vector<std::vector<idtype>> send;    // send[k] holds leaf indices to send to peer[k]
		std::vector<std::vector<idtype>> recv;    // recv[k] holds leaf indices to receive from peer[k]
		// how many leading entries of send[k] / recv[k] are the solver's layers
		// (requested_keys lists those first); the rest ship only on HaloType::sample
		std::vector<size_t> send_inner, recv_inner;

		size_t n_peers() const noexcept { return peer.size(); }

		size_t n_send() const noexcept {
			size_t n = 0;
			for (const auto &s: send) n += s.size();
			return n;
		}

		size_t n_recv() const noexcept {
			size_t n = 0;
			for (const auto &r: recv) n += r.size();
			return n;
		}

		// req[r]    keys I want from rank r
		// wanted[r] keys rank r wants from me
		// n_inner_req[r], n_inner_wanted[r]: how many leading keys of each are the
		// solver's layers; left out, all of them are
		template<int ND>
		static ExchangePlan build(const LocalTree<ND> &tree,
		                          const std::vector<std::vector<code_t>> &req,
		                          const std::vector<std::vector<code_t>> &wanted,
		                          const Partition &part,
		                          const std::vector<int> &n_inner_req    = {},
		                          const std::vector<int> &n_inner_wanted = {}) {
			ExchangePlan plan;

			for (int r = 0; r < part.n_ranks; r++) {
				if (r == part.rank) continue;
				const auto &want_from_me = wanted[r];
				const auto &want_from_r  = req[r];
				if (want_from_me.empty() && want_from_r.empty()) continue;

				plan.peer.push_back(r);
				plan.send.emplace_back();
				plan.recv.emplace_back();
				plan.send_inner.push_back(n_inner_wanted.empty() ? want_from_me.size() : static_cast<size_t>(n_inner_wanted[r]));
				plan.recv_inner.push_back(n_inner_req.empty() ? want_from_r.size() : static_cast<size_t>(n_inner_req[r]));

				auto &send = plan.send.back();
				auto &recv = plan.recv.back();
				send.reserve(want_from_me.size());
				recv.reserve(want_from_r.size());

				for (const code_t k: want_from_me) {
					const idtype i = tree.index_of(k);
					assert(i >= 0 && tree.is_owned[i] &&
					       "asked for a cell this rank does not own");
					send.push_back(i);
				}
				for (const code_t k: want_from_r) {
					const idtype i = tree.index_of(k);
					assert(i >= 0 && !tree.is_owned[i] &&
					       "a ghost slot that is not a ghost");
					recv.push_back(i);
				}
			}
			return plan;
		}
	};

	// ----- find out what I want, grouped by owners ----------------------------
	template<int ND>
	std::vector<std::vector<code_t>> requested_keys(const Ghosts<ND> &ghosts,
	                                                const Partition &part) {
		// per owner the solver's layers first, then the deeper ones, each run
		// sorted: a plan built on these lists then has the solver's cells as a
		// prefix of every peer's list, on both ends
		std::vector<std::vector<code_t>> inner(part.n_ranks), deep(part.n_ranks);
		size_t layer = 1;    // ghost i is in layer k when layer_end[k-2] <= i < layer_end[k-1]
		for (size_t i = 0; i < ghosts.leaves.size(); i++) {
			while (layer <= ghosts.layer_end.size() && i >= ghosts.layer_end[layer - 1]) layer++;
			auto &dst = layer <= static_cast<size_t>(NUM_SOLVER_HALO) ? inner : deep;
			dst[ghosts.owners[i]].push_back(ghosts.leaves[i].morton());
		}

		std::vector<std::vector<code_t>> req(part.n_ranks);
		for (int r = 0; r < part.n_ranks; r++) {
			std::sort(inner[r].begin(), inner[r].end());
			std::sort(deep[r].begin(), deep[r].end());
			req[r] = std::move(inner[r]);
			req[r].insert(req[r].end(), deep[r].begin(), deep[r].end());
		}
		return req;
	}

	// ----- how many of the keys wanted from each owner are the solver's layers --
	template<int ND>
	std::vector<int> inner_counts(const Ghosts<ND> &ghosts, const Partition &part) {
		std::vector<int> n(part.n_ranks, 0);
		const size_t end = static_cast<size_t>(NUM_SOLVER_HALO) <= ghosts.layer_end.size()
		                       ? ghosts.layer_end[NUM_SOLVER_HALO - 1]
		                       : ghosts.leaves.size();
		for (size_t i = 0; i < end; i++) n[ghosts.owners[i]]++;
		return n;
	}

	// ----- find out what others wanted from me --------------------------------
	inline std::vector<std::vector<code_t>>
	transpose_keys(const MPIComm &mpi, const std::vector<std::vector<code_t>> &req) {
		std::vector<std::vector<code_t>> wanted;
		alltoall_v(mpi, req, wanted);
		return wanted;
	}

	// ----- the same for one count per rank ------------------------------------
	inline std::vector<int> transpose_counts(const MPIComm &mpi, const std::vector<int> &mine) {
		if (mpi.size <= 1) return mine;
		const CollectiveTimer _t;
		std::vector<int> theirs(mine.size(), 0);
		MPI_Alltoall(mine.data(), 1, MPI_INT, theirs.data(), 1, MPI_INT, mpi.comm_world);
		return theirs;
	}

	// ============================================================================
	// 5. the actual field exchange
	// ============================================================================
	// the first n entries of peer k's list
	template<typename T>
	void pack(const ExchangePlan &plan, size_t k, size_t n,
	          const std::vector<T> &field,
	          std::vector<T> &out) {
		out.resize(n);
		for (size_t i = 0; i < n; i++)
			out[i] = field[plan.send[k][i]];
	}

	template<typename T>
	void unpack(const ExchangePlan &plan, size_t k,
	            const std::vector<T> &in,
	            std::vector<T> &field) {
		assert(in.size() <= plan.recv[k].size() && "reply length disagrees with the plan");
		for (size_t i = 0; i < in.size(); i++)
			field[plan.recv[k][i]] = in[i];
	}

	// ----- one field, one exchange -----------------------------------------------
	// move(peers, out, in) fills every in[k] from the matching peer.
	// All peers go in one call rather than a loop of send/recv pairs.
	// layers: the solver's two, or the whole halo
	// -----------------------------------------------------------------------------
	template<typename T, typename MPIPointToPoint>
	void exchange_field(const ExchangePlan &plan,
	                    std::vector<T> &field,
	                    MPIPointToPoint &&mpi_point_to_point,
	                    HaloType layers = HaloType::sample) {
		const size_t np = plan.n_peers();
		if (np == 0) return;    // serial, or a rank with no neighbours

		const double t0 = mpi_clock();

		std::vector<std::vector<T>> send(np), recv(np);

		for (size_t k = 0; k < np; k++) {
			const bool all = layers == HaloType::sample;
			pack(plan, k, all ? plan.send[k].size() : plan.send_inner[k], field, send[k]);
			recv[k].resize(all ? plan.recv[k].size() : plan.recv_inner[k]);
		}

		mpi_point_to_point(plan.peer, send, recv);

		for (size_t k = 0; k < np; k++)
			unpack(plan, k, recv[k], field);

		// profile the whole exchange, including pack/unpack
		mpi_stats.exchange += mpi_clock() - t0;
	}

	// ============================================================================
	// 5b. the exchange plan, ordered by ACTI time level
	// ============================================================================
	// Each peer's list sorted by time level (stable), so a substep ships the
	// suffix of level >= l_min. Both ends agree on the order without exchange:
	// the lists pair up and a ghost's level is its owner's (ACTI::build).
	// ----------------------------------------------------------------------------
	struct LeveledPlan {
		std::vector<int> peer;
		std::vector<std::vector<idtype>> send, recv;              // [k], by level ascending
		std::vector<std::vector<size_t>> send_from, recv_from;    // [k][l]: where level >= l starts

		static LeveledPlan build(const ExchangePlan &plan, const std::vector<int> &levels, int max_level) {
			LeveledPlan lp;
			lp.peer = plan.peer;

			const auto order = [&](const std::vector<idtype> &ids,
			                       std::vector<idtype> &out,
			                       std::vector<size_t> &from) {
				// counting sort; an inactive cell (level -1) is never shipped
				from.assign(static_cast<size_t>(max_level) + 2, 0);
				for (const idtype i: ids)
					if (levels[i] >= 0) from[static_cast<size_t>(levels[i]) + 1]++;
				for (size_t l = 1; l < from.size(); l++) from[l] += from[l - 1];

				out.resize(from.back());
				std::vector<size_t> cursor = from;
				for (const idtype i: ids)
					if (levels[i] >= 0) out[cursor[static_cast<size_t>(levels[i])]++] = i;
			};

			const size_t np = plan.n_peers();
			lp.send.resize(np);
			lp.recv.resize(np);
			lp.send_from.resize(np);
			lp.recv_from.resize(np);
			for (size_t k = 0; k < np; k++) {
				order(plan.send[k], lp.send[k], lp.send_from[k]);
				order(plan.recv[k], lp.recv[k], lp.recv_from[k]);
			}
			return lp;
		}
	};

	// ----- ship the cells of level >= l, and hand each arrival to on_recv --------
	// on_recv(i, value) rather than a plain store: the ACTI ghost update needs the
	// value it is about to overwrite.
	// -----------------------------------------------------------------------------
	template<typename T, typename MPIPointToPoint, typename OnRecv>
	void exchange_from_level(const LeveledPlan &plan,
	                         int l,
	                         const std::vector<T> &field,
	                         MPIPointToPoint &&mpi_point_to_point,
	                         OnRecv &&on_recv) {
		const size_t np = plan.peer.size();
		if (np == 0) return;

		const double t0 = mpi_clock();

		// kept across calls: this runs every substep, and the buffers are small
		static thread_local std::vector<std::vector<T>> send, recv;
		send.resize(np);
		recv.resize(np);

		for (size_t k = 0; k < np; k++) {
			const size_t s0 = plan.send_from[k][l], r0 = plan.recv_from[k][l];
			send[k].resize(plan.send[k].size() - s0);
			recv[k].resize(plan.recv[k].size() - r0);
			for (size_t j = 0; j < send[k].size(); j++)
				send[k][j] = field[plan.send[k][s0 + j]];
		}

		mpi_point_to_point(plan.peer, send, recv);

		for (size_t k = 0; k < np; k++) {
			const size_t r0 = plan.recv_from[k][l];
			for (size_t j = 0; j < recv[k].size(); j++)
				on_recv(plan.recv[k][r0 + j], recv[k][j]);
		}

		mpi_stats.exchange += mpi_clock() - t0;
	}

	// ============================================================================
	// 6. the assembled halo
	// ============================================================================
	template<int ND>
	struct Halo {
		Ghosts<ND> ghosts;
		LocalTree<ND> local;
		ExchangePlan plan;

		// empty until built; a rank rebuilds its halo from scratch after every
		// repartition rather than patching the old one
		Halo() = default;

		// Lookup is a constructor parameter rather than a class one: the halo
		// keeps no reference to it once discovery is done.
		template<typename PointToLeaf>
		Halo(const MPIComm &mpi,
		     const std::vector<tree::Node<ND>> &owned,
		     int max_level,
		     const std::array<coor_t, ND> &extent,
		     const std::array<bool, ND> &periodic,
		     const Partition &part,
		     PointToLeaf &&point_to_leaf,
		     int n_layers                                 = 2,
		     const std::vector<std::array<coor_t, ND>> &extra = {}) {

			ghosts = find_ghosts<ND>(owned,
			                         max_level,
			                         extent,
			                         periodic,
			                         part,
			                         mpi_all_to_all<ND>(mpi, point_to_leaf),
			                         n_layers,
			                         extra);

			local = LocalTree<ND>::build(owned, ghosts);

			const auto requested      = requested_keys<ND>(ghosts, part);
			const auto wanted         = transpose_keys(mpi, requested);
			const auto n_inner_req    = inner_counts<ND>(ghosts, part);
			const auto n_inner_wanted = transpose_counts(mpi, n_inner_req);

			plan = ExchangePlan::build(local, requested, wanted, part, n_inner_req, n_inner_wanted);
		}
	};

}    // namespace dacti::parallel
