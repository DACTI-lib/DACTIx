#pragma once
#include <algorithm>
#include <cassert>
#include <cstring>
#include <vector>

#include "../tree/morton.hpp"
#include "../tree/node.hpp"
#include "../tree/tree.hpp"
#include "mpi.hpp"

namespace dacti::parallel {
	using tree::code_t;

	// =============================================================================
	// 1. the decomposition: which rank owns which part of the global array
	// =============================================================================

	// ----- Where rank r's share starts in global indices with uniform layout -----
	inline long first_idx_uniform(long n_total, int n_ranks, int r) noexcept {
		return (n_total * static_cast<long>(r)) / static_cast<long>(n_ranks);
	}

	// ----- Partition -------------------------------------------------------------
	// Which rank owns which stretch of the space-filling curve (SFC).
	// first_key / first_idx: n_ranks + 1 entries; rank r owns keys
	// [first_key[r], first_key[r+1]) (first_key[0] = 0) and global cells
	// [first_idx[r], first_idx[r+1]).
	// -----------------------------------------------------------------------------
	struct Partition {
		int rank    = 0;
		int n_ranks = 1;

		std::vector<code_t> first_key;    // key space
		std::vector<long> first_idx;      // index space

		// ----- initialized with serial default -----------------------------------
		// One rank owns the entire SFC; the trailing ~0 keeps upper_bound in range.
		// -------------------------------------------------------------------------
		Partition() :
		    first_key{0, ~code_t{0}}, first_idx{0, 0} {}

		// ----- key space: owner rank ---------------------------------------------
		int owner(code_t key) const noexcept {
			const auto it = std::upper_bound(first_key.begin(), first_key.end(), key);
			const int r   = static_cast<int>(it - first_key.begin()) - 1;
			assert(r >= 0 && r < n_ranks && "key outside every rank's range");
			return r;
		}

		bool is_mine(code_t key) const noexcept {
			return key >= first_key[rank] && key < first_key[rank + 1];
		}

		// ----- index space: number and ordering in the global array --------------
		long n_total() const noexcept { return first_idx.back(); }
		long n_local(int r) const noexcept { return first_idx[r + 1] - first_idx[r]; }
		long idx_beg(int r) const noexcept { return first_idx[r]; }
		long idx_end(int r) const noexcept { return first_idx[r + 1]; }

		// ----- measure imbalance of loads, >= 1.0 (perfectly balanced) -----------
		double imbalance_factor() const noexcept {
			if (n_ranks <= 1 || n_total() == 0) return 1.0;

			long worst = 0;
			for (int r = 0; r < n_ranks; r++)
				worst = std::max(worst, n_local(r));

			return static_cast<double>(worst) * n_ranks / static_cast<double>(n_total());
		}

		// ----- Uniform partition of a uniform tree at max_level ------------------
		// Splits by cell count (no time levels yet; see Migration::build_weighted).
		template<int ND>
		static Partition uniform(const tree::Tree<ND> &tree, int n_ranks, int rank) {
			assert(n_ranks > 0 && rank >= 0 && rank < n_ranks);

			Partition p;
			p.rank    = rank;
			p.n_ranks = n_ranks;
			p.first_key.assign(n_ranks + 1, ~code_t{0});
			p.first_idx.assign(n_ranks + 1, 0);

			const long n   = static_cast<long>(tree.uniform_leaf_count());
			p.first_key[0] = 0;
			for (int r = 1; r < n_ranks; r++)
				p.first_key[r] = tree.uniform_leaf_at(first_idx_uniform(n, n_ranks, r)).morton();
			p.first_key[n_ranks] = ~code_t{0};

			for (int r = 0; r <= n_ranks; r++)
				p.first_idx[r] = first_idx_uniform(n, n_ranks, r);
			return p;
		}

		// ----- update first_idx after mesh adaptation ----------------------------
		void update_first_idx(const MPIComm &mpi, long n_local) {
			assert(n_ranks == mpi.size && rank == mpi.rank &&
			       "updating a partition that was not built for this communicator");

			std::vector<long> counts(mpi.size, n_local);
			if (mpi.size > 1) {
				const CollectiveTimer _t;
				MPI_Allgather(&n_local,
				              1,
				              MPI_LONG,
				              counts.data(),
				              1,
				              MPI_LONG,
				              mpi.comm_world);
			}

			first_idx.assign(mpi.size + 1, 0);
			for (int r = 0; r < mpi.size; r++)
				first_idx[r + 1] = first_idx[r] + counts[r];
		}

		// ----- update the entire partition after mesh adaptation -----------------
		template<int ND>
		void update(const MPIComm &mpi, const std::vector<tree::Node<ND>> &owned_leaves) {
			// every rank publishes the first keys and local leaf counts
			struct MyPart {
				code_t first_key;
				long n_local;
			};

			rank    = mpi.rank;
			n_ranks = mpi.size;
			first_key.assign(n_ranks + 1, ~code_t{0});
			first_idx.assign(n_ranks + 1, 0);

			const MyPart mine{owned_leaves.empty() ? ~code_t{0} : owned_leaves.front().morton(),
			                  static_cast<long>(owned_leaves.size())};

			std::vector<MyPart> my_parts(n_ranks, mine);
			if (n_ranks > 1) {
				const CollectiveTimer _t;
				MPI_Allgather(&mine,
				              sizeof(MyPart),
				              MPI_BYTE,
				              my_parts.data(),
				              sizeof(MyPart),
				              MPI_BYTE,
				              mpi.comm_world);
			}

			for (int r = 0; r < n_ranks; r++) {
				first_key[r]     = my_parts[r].first_key;
				first_idx[r + 1] = first_idx[r] + my_parts[r].n_local;
			}

			// rank 0 starts at the bottom of the curve so no key falls off the front
			first_key[0]       = 0;
			first_key[n_ranks] = ~code_t{0};

			// An empty rank published the sentinel
			for (int r = n_ranks - 1; r >= 1; r--)
				first_key[r] = std::min(first_key[r], first_key[r + 1]);
		}
	};

	// =============================================================================
	// 2. Migrating cells/leaves to new owners for repartitioning
	// =============================================================================

	// ----- Rebalance partition after adapt ---------------------------------------
	// Each rank intersects its current global index range with every rank's
	// target range: send_begin (local index) and send_count per destination.
	// -----------------------------------------------------------------------------
	struct Migration {

		std::vector<long> send_begin;    // per destination rank, into local array
		std::vector<long> send_count;
		std::vector<long> recv_count;    // per source rank, derived locally

		// ----- only true if this rank has no cells at all ------------------------
		bool is_noop(int rank) const noexcept {
			long moved = 0;
			for (size_t r = 0; r < send_count.size(); r++)
				if (static_cast<int>(r) != rank) moved += send_count[r];
			return moved == 0;
		}

		// ----- the plan that moves nothing: every rank keeps its n cells ---------
		static Migration keep(const MPIComm &mpi, long n) {
			Migration m;
			m.send_begin.assign(mpi.size, 0);
			m.send_count.assign(mpi.size, 0);
			m.recv_count.assign(mpi.size, 0);
			m.send_count[mpi.rank] = n;
			m.recv_count[mpi.rank] = n;
			return m;
		}

		// ----- build migration plan locally --------------------------------------
		static Migration build(const MPIComm &mpi, const Partition &p) {
			Migration m;
			m.send_begin.assign(mpi.size, 0);
			m.send_count.assign(mpi.size, 0);
			m.recv_count.assign(mpi.size, 0);

			const long my_lo = p.idx_beg(mpi.rank);
			const long my_hi = p.idx_end(mpi.rank);
			const long total = p.n_total();

			// what I send rank s: my current range against s's target range
			for (int s = 0; s < mpi.size; s++) {
				const long t_lo = first_idx_uniform(total, mpi.size, s);
				const long t_hi = first_idx_uniform(total, mpi.size, s + 1);

				// the overlap, in global indices, then shifted to local ones
				const long lo = std::max(my_lo, t_lo);
				const long hi = std::min(my_hi, t_hi);
				if (hi <= lo) continue;

				m.send_begin[s] = lo - my_lo;
				m.send_count[s] = hi - lo;
			}

			// what rank s sends me: the same intersection with the roles swapped
			const long t_lo = first_idx_uniform(total, mpi.size, mpi.rank);
			const long t_hi = first_idx_uniform(total, mpi.size, mpi.rank + 1);
			for (int s = 0; s < mpi.size; s++) {
				const long lo = std::max(p.idx_beg(s), t_lo);
				const long hi = std::min(p.idx_end(s), t_hi);
				if (hi > lo) m.recv_count[s] = hi - lo;
			}
			return m;
		}

		// ----- build migration plan by work rather than by count -----------------
		// Cuts the curve at equal running weight (e.g. 2^time level per cell).
		// Integer weights, so every rank cuts at the same place; arrival counts
		// are exchanged. keep_within: move nothing while the fullest rank is within
		// this factor of the mean (a recut shifts every later cut); 1: always recut.
		// -------------------------------------------------------------------------
		static Migration build_weighted(const MPIComm &mpi, const std::vector<long> &weight, double keep_within = 1.0) {
			Migration m;
			m.send_begin.assign(mpi.size, 0);
			m.send_count.assign(mpi.size, 0);
			m.recv_count.assign(mpi.size, 0);

			long w_local = 0;
			for (const long w: weight) w_local += w;

			std::vector<long> w_rank(mpi.size, w_local);
			if (mpi.size > 1) {
				const CollectiveTimer _t;
				MPI_Allgather(&w_local, 1, MPI_LONG, w_rank.data(), 1, MPI_LONG, mpi.comm_world);
			}

			long before = 0, total = 0, fullest = 0;
			for (int r = 0; r < mpi.size; r++) {
				if (r < mpi.rank) before += w_rank[r];
				total   += w_rank[r];
				fullest  = std::max(fullest, w_rank[r]);
			}
			// the same numbers on every rank, so the same decision
			if (keep_within > 1.0 && static_cast<double>(fullest) * mpi.size <= keep_within * static_cast<double>(total))
				return keep(mpi, static_cast<long>(weight.size()));

			// the running weight is monotone, so each destination is one run
			long running = before;
			for (size_t j = 0; j < weight.size(); j++) {
				const int dest = total > 0 ? static_cast<int>(std::min<long>(mpi.size - 1, running * mpi.size / total))
				                           : mpi.rank;
				if (m.send_count[dest] == 0) m.send_begin[dest] = static_cast<long>(j);
				m.send_count[dest]++;
				running += weight[j];
			}

			if (mpi.size > 1) {
				const CollectiveTimer _t;
				MPI_Alltoall(m.send_count.data(), 1, MPI_LONG, m.recv_count.data(), 1, MPI_LONG, mpi.comm_world);
			} else {
				m.recv_count = m.send_count;
			}
			return m;
		}

		// ----- cells this rank holds after the migration -------------------------
		size_t n_arrive() const noexcept {
			long n = 0;
			for (const long c: recv_count) n += c;
			return static_cast<size_t>(n);
		}

		// ----- apply the migration plan ------------------------------------------
		// before/after: cell data before/after the migration
		// -------------------------------------------------------------------------
		template<typename T>
		void apply(const MPIComm &mpi, const std::vector<T> &before, std::vector<T> &after) const {
			static_assert(std::is_trivially_copyable_v<T>, "migrated cells ship as bytes");
			assert(static_cast<const void *>(&before) != static_cast<const void *>(&after) &&
			       "apply() reads `before` after resizing `after`, so they cannot alias");
			after.resize(n_arrive());
			apply_bytes(mpi, before.data(), after.data(), sizeof(T));
		}

		// ----- the same over raw cells of `width` bytes --------------------------
		// `after` must have room for n_arrive() cells.
		// -------------------------------------------------------------------------
		void apply_bytes(const MPIComm &mpi, const void *before, void *after, size_t width) const {
			const size_t n_ranks = mpi.size;
			const size_t me      = mpi.rank;
			const char *src      = static_cast<const char *>(before);
			char *dst            = static_cast<char *>(after);

			// where each rank's run lands in `after` -- a prefix sum over recv_count,
			// so the arrivals concatenate back in Morton order with no sort
			const auto data_r = MPIData::of(recv_count, width);

			Messages msg;
			for (size_t r = 0; r < n_ranks; r++)
				if (r != me)
					msg.recv(mpi,
					         dst + data_r.offsets[r],
					         static_cast<size_t>(recv_count[r]) * width,
					         static_cast<int>(r));

			for (size_t r = 0; r < n_ranks; r++)
				if (r != me)
					msg.send(mpi,
					         src + static_cast<size_t>(send_begin[r]) * width,
					         static_cast<size_t>(send_count[r]) * width,
					         static_cast<int>(r));

			// what I keep: one copy, no wire, under the transfers
			if (send_count[me] > 0)
				std::memcpy(dst + data_r.offsets[me],
				            src + static_cast<size_t>(send_begin[me]) * width,
				            static_cast<size_t>(send_count[me]) * width);

			msg.wait();
		}
	};


}    // namespace dacti::parallel
