#pragma once
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mpi.h>
#include <spdlog/spdlog.h>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

#include "../algebra.hpp"
#include "../tree/morton.hpp"
#include "../tree/node.hpp"

namespace dacti::parallel {
	using tree::code_t;
	using tree::coor_t;

	// ----- For communication profiling -------------------------------------------
	struct MpiStats {
		double wait       = 0.0;    // seconds blocked in Waitall
		double exchange   = 0.0;    // seconds in exchange_field, pack/unpack included
		double collective = 0.0;    // seconds in blocking collectives: reductions, gathers, count exchanges
		long messages     = 0;      // Isend + Irecv actually posted
		long bytes        = 0;      // payload sent, this rank
		long migrations   = 0;      // repartitions in which this rank sent cells away
		long cells_moved  = 0;      // cells this rank sent away, over all of them
		long recuts       = 0;      // repartitions that cut the curve afresh (the same on every rank)
		double drift      = 0.0;    // worst pre-repartition imbalance seen

		void reset() noexcept { *this = MpiStats{}; }
	};

	inline MpiStats mpi_stats;

	inline double mpi_clock() noexcept {
		return std::chrono::duration<double>(
		           std::chrono::steady_clock::now().time_since_epoch())
		    .count();
	}

	// ----- time a blocking collective into mpi_stats.collective ------------------
	// Mostly measures the wait for the slowest rank; Waitall is counted in `wait`.
	// -----------------------------------------------------------------------------
	struct CollectiveTimer {
		double t0 = mpi_clock();
		~CollectiveTimer() { mpi_stats.collective += mpi_clock() - t0; }
	};

	inline MPI_Datatype mpi_scalar() noexcept {
		return sizeof(scalar) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT;
	}

	enum class ReduceOP {
		sum,
		min,
		max,
		none
	};

	// ----- communicator ----------------------------------------------------------
	struct MPIComm {
		MPI_Comm comm_world = MPI_COMM_WORLD;

		int rank = 0;
		int size = 1;

		static MPIComm world() {
			MPIComm mpi;
			MPI_Comm_rank(mpi.comm_world, &mpi.rank);
			MPI_Comm_size(mpi.comm_world, &mpi.size);
			return mpi;
		}

		bool is_rank0() const noexcept { return rank == 0; }

		// ----- Reduce operations -------------------------------------------------
		scalar min(scalar x) const {
			if (size <= 1) return x;
			const CollectiveTimer _t;
			scalar r = x;
			MPI_Allreduce(MPI_IN_PLACE, &r, 1, mpi_scalar(), MPI_MIN, comm_world);
			return r;
		}
		scalar max(scalar x) const {
			if (size <= 1) return x;
			const CollectiveTimer _t;
			scalar r = x;
			MPI_Allreduce(MPI_IN_PLACE, &r, 1, mpi_scalar(), MPI_MAX, comm_world);
			return r;
		}
		scalar sum(scalar x) const {
			if (size <= 1) return x;
			const CollectiveTimer _t;
			scalar r = x;
			MPI_Allreduce(MPI_IN_PLACE, &r, 1, mpi_scalar(), MPI_SUM, comm_world);
			return r;
		}
		long sum(long x) const {
			if (size <= 1) return x;
			const CollectiveTimer _t;
			long r = x;
			MPI_Allreduce(MPI_IN_PLACE, &r, 1, MPI_LONG, MPI_SUM, comm_world);
			return r;
		}

		scalar reduce(scalar x, ReduceOP op) const {
			switch (op) {
				case ReduceOP::sum:
					return sum(x);
				case ReduceOP::min:
					return min(x);
				case ReduceOP::max:
					return max(x);
				case ReduceOP::none:
					return x;
			}
			return x;
		}

		// ----- Verdict for all ranks to reach ------------------------------------
		// Anything that can abort a run must go through this, else a deadlock.
		// -------------------------------------------------------------------------
		bool any(bool local) const {
			if (size <= 1) return local;
			const CollectiveTimer _t;
			int r = local ? 1 : 0;
			MPI_Allreduce(MPI_IN_PLACE, &r, 1, MPI_INT, MPI_LOR, comm_world);
			return r != 0;
		}
	};

	// ----- MPI init/finalize, and what every run wants with them -----------------
	// Only rank 0 logs below warn; an uncaught exception aborts every rank.
	// IGL_NUM_THREADS (libigl in mesh/object.cpp) defaults to this rank's share
	// of its cores, else every rank spawns one thread per core of the node.
	// -----------------------------------------------------------------------------
	struct MPISession {
		MPIComm comm;

		MPISession(int &argc, char **&argv) {
			MPI_Init(&argc, &argv);
			comm = MPIComm::world();
			if (!comm.is_rank0()) spdlog::set_level(spdlog::level::warn);
			std::set_terminate(_abort_all);
			_share_threads(comm.size);
		}
		~MPISession() { MPI_Finalize(); }
		MPISession(const MPISession &)            = delete;
		MPISession &operator=(const MPISession &) = delete;

	private:
		static void _share_threads(int ranks) {
			unsigned cores = std::thread::hardware_concurrency();
#ifdef __linux__
			// the cores this process is bound to, where the launcher binds it
			cpu_set_t set;
			if (sched_getaffinity(0, sizeof(set), &set) == 0) cores = static_cast<unsigned>(CPU_COUNT(&set));
#endif
			const unsigned threads = std::max(1u, cores / static_cast<unsigned>(std::max(1, ranks)));
			setenv("IGL_NUM_THREADS", std::to_string(threads).c_str(), /*overwrite=*/0);
		}

		[[noreturn]] static void _abort_all() noexcept {
			if (const std::exception_ptr e = std::current_exception()) {
				try {
					std::rethrow_exception(e);
				} catch (const std::exception &x) {
					spdlog::error("uncaught exception: {}", x.what());
				} catch (...) {
					spdlog::error("uncaught exception");
				}
			}
			MPI_Abort(MPI_COMM_WORLD, 1);
			std::abort();
		}
	};

	// ----- The flat contiguous data MPI requires ---------------------------------
	// Per-rank byte counts and their prefix-sum offsets into one flat buffer.
	// -----------------------------------------------------------------------------
	struct MPIData {
		std::vector<int> bytes;      // per rank
		std::vector<int> offsets;    // prefix sum of bytes: where rank r's run starts

		template<typename Count>
		static MPIData of(const std::vector<Count> &n,    // per rank, # of T
		                  size_t width) {                 // sizeof(T)
			const size_t P = n.size();
			MPIData _data;
			_data.bytes.resize(P);
			_data.offsets.assign(P, 0);

			for (size_t r = 0; r < P; r++)
				_data.bytes[r] = static_cast<int>(n[r] * width);
			for (size_t r = 1; r < P; r++)
				_data.offsets[r] = _data.offsets[r - 1] + _data.bytes[r - 1];
			return _data;
		}

		// total size of the flat buffer
		size_t size() const noexcept {
			return bytes.empty() ? 0 : offsets.back() + bytes.back();
		}
	};

	// ----- posted messages, waited on once ---------------------------------------
	// Point to point, O(peers). Post every recv() before any send(), so data
	// lands in place instead of as an unexpected message.
	// -----------------------------------------------------------------------------
	struct Messages {
		std::vector<MPI_Request> posted;

		void recv(const MPIComm &mpi, void *buf, size_t bytes, int from) {
			if (bytes == 0) return;
			posted.emplace_back();
			MPI_Irecv(buf, static_cast<int>(bytes), MPI_BYTE, from, 0, mpi.comm_world, &posted.back());
		}

		void send(const MPIComm &mpi, const void *buf, size_t bytes, int to) {
			if (bytes == 0) return;
			mpi_stats.bytes += static_cast<long>(bytes);
			posted.emplace_back();
			MPI_Isend(const_cast<void *>(buf), static_cast<int>(bytes), MPI_BYTE, to, 0, mpi.comm_world, &posted.back());
		}

		void wait() {
			if (posted.empty()) return;
			mpi_stats.messages += static_cast<long>(posted.size());

			const double t0 = mpi_clock();
			MPI_Waitall(static_cast<int>(posted.size()), posted.data(), MPI_STATUSES_IGNORE);
			mpi_stats.wait += mpi_clock() - t0;
			posted.clear();
		}
	};

	// ----- all-to-all communications ---------------------------------------------
	// Distributed transpose: send[r] goes to rank r, recv[r] comes from rank r.
	// Built on Messages instead of MPI_Alltoallv.
	// -----------------------------------------------------------------------------
	template<typename T>
	void alltoall_v(const MPIComm &mpi,
	                const std::vector<std::vector<T>> &send,
	                std::vector<std::vector<T>> &recv,
	                const std::vector<int> &n_recv) {
		static_assert(std::is_trivially_copyable_v<T>, "alltoall_v ships raw bytes");
		const size_t n_ranks = mpi.size;
		assert(send.size() == n_ranks && n_recv.size() == n_ranks && "one entry per rank");

		recv.assign(n_ranks, {});

		Messages msg;
		for (size_t r = 0; r < n_ranks; r++) {
			recv[r].resize(static_cast<size_t>(n_recv[r]));
			msg.recv(mpi, recv[r].data(), recv[r].size() * sizeof(T), static_cast<int>(r));
		}
		for (size_t r = 0; r < n_ranks; r++)
			msg.send(mpi, send[r].data(), send[r].size() * sizeof(T), static_cast<int>(r));
		msg.wait();
	}

	// ----- Usage form ------------------------------------------------------------
	// Exchanges counts first, to size the receive buffers.
	// -----------------------------------------------------------------------------
	template<typename T>
	void alltoall_v(const MPIComm &mpi,
	                const std::vector<std::vector<T>> &send,
	                std::vector<std::vector<T>> &recv) {
		const size_t n_ranks = mpi.size;

		std::vector<int> n_send(n_ranks, 0), n_recv(n_ranks, 0);
		for (size_t r = 0; r < n_ranks; r++) n_send[r] = static_cast<int>(send[r].size());

		{
			const CollectiveTimer _t;
			MPI_Alltoall(n_send.data(), 1, MPI_INT, n_recv.data(), 1, MPI_INT, mpi.comm_world);
		}
		alltoall_v(mpi, send, recv, n_recv);
	}

	// ----- the probe resolver over MPI -------------------------------------------
	// resolve(requests, replies)
	// 		requests[r]	the points this rank asks rank r about
	// 		replies[r]	the leaf at each of them, in the order asked
	// -----------------------------------------------------------------------------
	template<int ND, typename PointToLeaf>
	auto mpi_all_to_all(const MPIComm &mpi, PointToLeaf &&point_to_leaf) {
		using point_t = std::array<coor_t, ND>;
		using node_t  = tree::Node<ND>;

		return [&mpi, point_to_leaf](const std::vector<std::vector<point_t>> &requests,
		                             std::vector<std::vector<node_t>> &replies) {
			// what each rank wanted from me, needed count exchange
			std::vector<std::vector<point_t>> wanted;
			alltoall_v(mpi, requests, wanted);

			// answers to other ranks in the order they are asked
			std::vector<std::vector<node_t>> answer(wanted.size());
			for (size_t r = 0; r < wanted.size(); r++) {
				answer[r].reserve(wanted[r].size());
				for (const auto &pt: wanted[r])
					answer[r].push_back(point_to_leaf(pt));
			}

			// replies to my requests, no need for count exchange
			std::vector<int> n_reply(requests.size(), 0);
			for (size_t r = 0; r < requests.size(); r++)
				n_reply[r] = static_cast<int>(requests[r].size());

			alltoall_v(mpi, answer, replies, n_reply);
		};
	}

	// ----- everyone's vector, concatenated in rank order, on the root alone ------
	// Counts, then payload; other ranks get an empty vector (io::gathered).
	// -----------------------------------------------------------------------------
	template<typename T>
	std::vector<T> gather_v(const MPIComm &mpi, const std::vector<T> &mine, int root = 0) {
		static_assert(std::is_trivially_copyable_v<T>, "gather_v ships raw bytes");
		if (mpi.size <= 1) return mine;

		const CollectiveTimer _t;
		std::vector<int> n(static_cast<size_t>(mpi.size), 0);
		const int n_mine = static_cast<int>(mine.size());
		MPI_Gather(&n_mine, 1, MPI_INT, n.data(), 1, MPI_INT, root, mpi.comm_world);

		const bool is_root   = mpi.rank == root;
		const MPIData layout = MPIData::of(n, sizeof(T));
		std::vector<T> all(is_root ? layout.size() / sizeof(T) : 0);
		MPI_Gatherv(mine.data(),
		            static_cast<int>(mine.size() * sizeof(T)),
		            MPI_BYTE,
		            all.data(),
		            layout.bytes.data(),
		            layout.offsets.data(),
		            MPI_BYTE,
		            root,
		            mpi.comm_world);
		return all;
	}

	// ----- everyone's vector, concatenated in rank order, on every rank ----------
	// Counts, then payload.
	// -----------------------------------------------------------------------------
	template<typename T>
	std::vector<T> allgather_v(const MPIComm &mpi, const std::vector<T> &mine) {
		static_assert(std::is_trivially_copyable_v<T>, "allgather_v ships raw bytes");
		if (mpi.size <= 1) return mine;

		const CollectiveTimer _t;
		std::vector<int> n(static_cast<size_t>(mpi.size), 0);
		const int n_mine = static_cast<int>(mine.size());
		MPI_Allgather(&n_mine, 1, MPI_INT, n.data(), 1, MPI_INT, mpi.comm_world);

		const MPIData layout = MPIData::of(n, sizeof(T));
		std::vector<T> all(layout.size() / sizeof(T));
		MPI_Allgatherv(mine.data(),
		               static_cast<int>(mine.size() * sizeof(T)),
		               MPI_BYTE,
		               all.data(),
		               layout.bytes.data(),
		               layout.offsets.data(),
		               MPI_BYTE,
		               mpi.comm_world);
		return all;
	}

	// ----- Point to point communication ------------------------------------------
	// Called by exchange_fields
	//		peers: the ranks to talk to
	//		send:  what to send to each peer, in the order they are listed
	//		recv:  what each peer sent back, in the order they are listed
	// -----------------------------------------------------------------------------
	template<typename T>
	auto mpi_point_to_point(const MPIComm &mpi) {
		return [&mpi](const std::vector<int> &peers,
		              const std::vector<std::vector<T>> &send,
		              std::vector<std::vector<T>> &recv) {
			static_assert(std::is_trivially_copyable_v<T>, "halo values ship as bytes");
			const size_t n_peers = peers.size();
			std::vector<MPI_Request> mpi_reqs;
			mpi_reqs.reserve(n_peers * 2);

			for (size_t k = 0; k < n_peers; k++) {
				if (recv[k].empty()) continue;
				mpi_reqs.emplace_back();
				MPI_Irecv(recv[k].data(),
				          static_cast<int>(recv[k].size() * sizeof(T)),
				          MPI_BYTE,
				          peers[k],
				          0,
				          mpi.comm_world,
				          &mpi_reqs.back());
			}

			for (size_t k = 0; k < n_peers; k++) {
				if (send[k].empty()) continue;
				mpi_stats.bytes += static_cast<long>(send[k].size() * sizeof(T));
				mpi_reqs.emplace_back();
				MPI_Isend(const_cast<T *>(send[k].data()),
				          static_cast<int>(send[k].size() * sizeof(T)),
				          MPI_BYTE,
				          peers[k],
				          0,
				          mpi.comm_world,
				          &mpi_reqs.back());
			}

			// the one blocking point, so the one timed
			if (!mpi_reqs.empty()) {
				mpi_stats.messages += static_cast<long>(mpi_reqs.size());

				const double t0 = mpi_clock();
				MPI_Waitall(static_cast<int>(mpi_reqs.size()), mpi_reqs.data(), MPI_STATUSES_IGNORE);
				mpi_stats.wait += mpi_clock() - t0;
			}
		};
	}

}    // namespace dacti::parallel
