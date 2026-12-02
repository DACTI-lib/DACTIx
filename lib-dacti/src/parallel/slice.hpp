#pragma once
// ----------------------------------------------------------------------------
// Slice: where a distributed mesh is cut between ranks, and this rank's share.
//
// Owned by the mesh (Mesh::slice), null in serial. Holds the Morton-curve
// partition and the halo (Mesh::halo_layers deep); the leaves live in the mesh.
// Exchanges ghost values and, after an adapt, migrates the owned leaves onto a
// new cut (migrate) and lays the mesh out again; Solver::repartition moves the
// fields along the same plan (tree::FieldMap).
// ----------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../mesh.hpp"
#include "halo.hpp"
#include "mpi.hpp"
#include "partition.hpp"

namespace dacti::parallel {

	template<int ND>
	struct Slice {
		using node_t = tree::Node<ND>;

		// cut the curve by work (2^time level per cell) instead of by cell count
		// whenever ACTI has assigned time levels
		bool balance_by_work = true;

		// keep the cut after an adapt while the fullest rank is within this factor
		// of the mean work, recut beyond (Migration::build_weighted); 1: always recut
		double recut_beyond = 1.05;

		Partition part;
		Halo<ND> halo;

		// ----- uniform start ---------------------------------------------------
		// Closed-form: each rank derives the cuts alone and builds only its slice.
		// -----------------------------------------------------------------------
		void start_uniform(Mesh<ND> &mesh) {
			const MPIComm &mpi = mesh.comm;

			part              = Partition::uniform<ND>(mesh.tree, mpi.size, mpi.rank);
			const long n_glob = static_cast<long>(mesh.tree.uniform_leaf_count());
			const long b      = first_idx_uniform(n_glob, mpi.size, mpi.rank);
			const long e      = first_idx_uniform(n_glob, mpi.size, mpi.rank + 1);

			mesh.tree.refine_uniform(b, e);
			_set_local_mesh(mesh, mesh.tree.get_leaves());
			_cut_by_work(mesh);
		}

		// ----- refined start: objects and refinement regions ----------------------
		// Refine a level at a time, rebalancing after each, then 2:1 balance.
		// -------------------------------------------------------------------------
		void start_refined(Mesh<ND> &mesh) {
			const MPIComm &mpi = mesh.comm;

			const auto &roots  = mesh.tree.get_leaves();
			const long n_roots = static_cast<long>(roots.size());
			const long b       = first_idx_uniform(n_roots, mpi.size, mpi.rank);
			const long e       = first_idx_uniform(n_roots, mpi.size, mpi.rank + 1);

			std::vector<node_t> own(roots.begin() + b, roots.begin() + e);
			part.update<ND>(mpi, own);

			for (int l = 0; l < mesh.tree.max_level; l++) {
				mesh.tree.set_leaves(own);
				const bool split = mesh.refine_start();
				own              = mesh.tree.get_leaves();

				_move_leaves(mpi, own);
				if (!mpi.any(split)) break;

				spdlog::info("Level {}: {} leaves", l + 1, part.n_total());
			}
			_set_local_mesh(mesh, std::move(own));

			// 2:1 balance across rank seams too (the halo holds neighbor levels)
			std::vector<int8_t> split;
			while (mesh.mark_unbalanced(split)) {
				own.clear();
				for (idtype i = 0; i < mesh.tree.size(); i++) {
					if (!mesh.is_owned(i)) continue;
					if (split[i])
						for (const auto &c: mesh.tree[i].children(mesh.tree.max_level)) own.push_back(c);
					else
						own.push_back(mesh.tree[i]);
				}
				_move_leaves(mpi, own);
				_set_local_mesh(mesh, std::move(own));
				spdlog::info("2:1 balance: {} leaves", part.n_total());
			}
			_cut_by_work(mesh);
		}

		// ----- move the owned leaves onto a new split of the curve ---------------
		// Moves the owned leaves (index order) and lays the mesh out again.
		// Returns the plan so per-cell state follows in the same order
		// (tree::FieldMap::unpack). `weight`: one entry per owned leaf, else equal.
		// -------------------------------------------------------------------------
		Migration migrate(Mesh<ND> &mesh, const std::vector<long> &weight = {}) {
			std::vector<node_t> own;
			for (idtype i = 0; i < mesh.tree.size(); i++)
				if (mesh.is_owned(i)) own.push_back(mesh.tree[i]);

			const double t0            = mpi_clock();
			const Migration migration  = _move_leaves(mesh.comm, own, weight, recut_beyond);
			layout_cost.move          += mpi_clock() - t0;
			_set_local_mesh(mesh, std::move(own));
			return migration;
		}

		// accumulated layout cost of this rank (Mesh::rebuild_cost splits rebuild)
		struct LayoutCost {
			double move = 0.0, halo = 0.0, rebuild = 0.0;    // seconds
			long layouts = 0, kept = 0;                      // kept: second layouts that left this rank's mesh as it was
		} layout_cost;

		// ----- ghost values from their owners ------------------------------------
		// The solver's inner layers, or the whole halo (Mesh::halo_layers).
		// -------------------------------------------------------------------------
		template<typename T>
		void exchange(const MPIComm &mpi, std::vector<T> &field, HaloType layers = HaloType::solver) const {
			exchange_field(halo.plan, field, mpi_point_to_point<T>(mpi), layers);
		}

	private:
		// ----- cut the starting curve by work ------------------------------------
		// Recut by Mesh::leaf_work (solid leaves are nearly free); no-op without
		// a solid leaf. Ghost work (Mesh::GHOST_WORK) is known only after a cut, so
		// a load factor along the curve (CurveLoad) is iterated: scale each rank's
		// stretch by (measured / charged)^CUT_RELAX and recut. Stops within
		// CUT_TOLERANCE or after CUT_STALLED passes; the best cut is kept.
		// -------------------------------------------------------------------------
		static constexpr int CUT_PASSES         = 12;
		static constexpr int CUT_STALLED        = 3;
		static constexpr double CUT_TOLERANCE   = 1.02;
		static constexpr double CUT_RELAX       = 0.5;
		static constexpr long WEIGHT_RESOLUTION = 1024;    // a weight is a long: the load factor in 1024ths

		// the load factor along the curve: value[k] from leaf edge[k] of the whole curve on
		struct CurveLoad {
			std::vector<long> edge{0};
			std::vector<double> value{1.0};

			double at(long g) const noexcept {
				return value[static_cast<size_t>(std::upper_bound(edge.begin(), edge.end(), g) - edge.begin()) - 1];
			}

			// times scale[r] over rank r's stretch
			void scale_ranks(const Partition &part, const std::vector<double> &scale) {
				std::vector<long> cut = edge;
				for (int r = 0; r < part.n_ranks; r++) cut.push_back(part.idx_beg(r));
				std::sort(cut.begin(), cut.end());
				cut.erase(std::unique(cut.begin(), cut.end()), cut.end());

				std::vector<double> scaled;
				int r = 0;
				for (const long g: cut) {
					while (r + 1 < part.n_ranks && part.idx_beg(r + 1) <= g) r++;
					scaled.push_back(at(g) * scale[static_cast<size_t>(r)]);
				}
				edge  = std::move(cut);
				value = std::move(scaled);
			}
		};

		// the charge of this rank's leaves, in curve order
		std::vector<long> _charge(const Mesh<ND> &mesh, const CurveLoad &load) const {
			std::vector<long> weight;
			long g = part.idx_beg(mesh.comm.rank);
			for (idtype i = 0; i < mesh.tree.size(); i++)
				if (mesh.is_owned(i))
					weight.push_back(std::max(1L, std::lround(static_cast<double>(mesh.leaf_work(i) * WEIGHT_RESOLUTION) * load.at(g++))));
			return weight;
		}

		void _cut_by_work(Mesh<ND> &mesh) {
			std::vector<long> weight;
			bool solid = false;
			for (idtype i = 0; i < mesh.tree.size(); i++) {
				if (!mesh.is_owned(i)) continue;
				weight.push_back(mesh.leaf_work(i));
				solid = solid || !mesh.is_active(i);
			}
			if (!mesh.comm.any(solid)) return;
			migrate(mesh, weight);

			CurveLoad load, best_load;
			double fullest = _fullest_rank(mesh), best = fullest;
			int passes = 0;
			for (int stalled = 0; passes < CUT_PASSES && best > CUT_TOLERANCE && stalled < CUT_STALLED; passes++) {
				// measured against charged, every rank's, known to all
				const auto [own, ghost] = _work(mesh);
				double charged          = 0.0;
				for (const long w: _charge(mesh, load)) charged += static_cast<double>(w);
				const auto all = allgather_v(mesh.comm, std::vector<double>{static_cast<double>(own + ghost), charged});

				double measured_sum = 0.0, charged_sum = 0.0;
				for (size_t r = 0; r < all.size() / 2; r++) measured_sum += all[2 * r], charged_sum += all[2 * r + 1];
				std::vector<double> scale;
				for (size_t r = 0; r < all.size() / 2; r++)
					scale.push_back(std::pow(all[2 * r] / all[2 * r + 1] * charged_sum / measured_sum, CUT_RELAX));

				load.scale_ranks(part, scale);
				migrate(mesh, _charge(mesh, load));

				fullest = _fullest_rank(mesh);
				if (fullest < best)
					best = fullest, best_load = load, stalled = 0;
				else
					stalled++;
			}
			if (fullest > best) {    // the last cut was not the best: back to that one
				migrate(mesh, _charge(mesh, best_load));
				fullest = _fullest_rank(mesh);
			}
			spdlog::info("Curve cut by work in {} passes: the fullest rank holds {:.2f} x the mean leaves, {:.3f} x the mean work",
			             passes,
			             part.imbalance_factor(),
			             fullest);
		}

		// this rank's work: its own leaves, and the ghosts it computes
		std::pair<long, long> _work(const Mesh<ND> &mesh) const {
			long own = 0, ghost = 0;
			for (idtype i = 0; i < mesh.tree.size(); i++) {
				if (mesh.is_owned(i))
					own += mesh.leaf_work(i);
				else if (mesh.is_owned_or_inner(i) && mesh.is_active(i))
					ghost += Mesh<ND>::GHOST_WORK;
			}
			return {own, ghost};
		}

		// the fullest rank's work over the mean
		double _fullest_rank(const Mesh<ND> &mesh) const {
			const auto [own, ghost] = _work(mesh);
			const scalar mine       = static_cast<scalar>(own + ghost);
			return static_cast<double>(mesh.comm.max(mine) * mesh.comm.size / mesh.comm.sum(mine));
		}

		// ----- local mesh: owned + halo ------------------------------------------
		// Rebuilds the halo and lays the mesh out; the caller resizes fields.
		// Cut wall faces read an image point up to two cells away; if any is
		// missing from the halo (Mesh::image_wanted), a second layout probes those
		// points so their cells become inner ghosts.
		// -------------------------------------------------------------------------
		void _set_local_mesh(Mesh<ND> &mesh, std::vector<node_t> own) {
			// reuse earlier image probes of cells still owned (mesh::BODY_ZONE), so
			// a second layout is needed only for new points
			{
				const std::unordered_set<node_t, typename node_t::Hash> mine(own.begin(), own.end());
				std::erase_if(image_probes, [&](const auto &probe) { return !mine.contains(probe.second); });
			}
			const auto probes = [&] {
				std::vector<std::array<coor_t, ND>> extra;
				extra.reserve(image_probes.size());
				for (const auto &probe: image_probes) extra.push_back(probe.first);
				return extra;
			};

			_lay_out(mesh, own, probes());
			if (!mesh.comm.any(!mesh.image_wanted.empty())) return;
			spdlog::info("halo widened for {} image points", mesh.comm.sum(static_cast<long>(mesh.image_wanted.size())));

			for (size_t n = 0; n < mesh.image_wanted.size(); n++)
				image_probes.emplace(mesh.to_int_coord(mesh.image_wanted[n]), mesh.image_wanted_by[n]);

			own.clear();
			for (idtype i = 0; i < mesh.tree.size(); i++)
				if (mesh.is_owned(i)) own.push_back(mesh.tree[i]);
			_lay_out(mesh, std::move(own), probes(), true);
		}

		// image point -> the owned cell whose wall face reads it (_set_local_mesh)
		std::map<std::array<coor_t, ND>, node_t> image_probes;

		// again: second layout of _set_local_mesh; an unchanged local mesh is kept
		// and only the exchange plan is new
		void _lay_out(Mesh<ND> &mesh, std::vector<node_t> own, const std::vector<std::array<coor_t, ND>> &extra,
		              bool again = false) {
			std::vector<node_t> leaves_before;
			std::vector<uint8_t> layer_before, active_before;
			if (again) {
				leaves_before = mesh.tree.get_leaves();
				layer_before  = mesh.ghost_layer;
				active_before = mesh.active;
			}

			mesh.tree.set_leaves(std::move(own));
			mesh.active.assign(static_cast<size_t>(mesh.tree.size()), 1);
			mesh.ghost_layer.assign(static_cast<size_t>(mesh.tree.size()), 0);

			const auto PointToLeaf = [&mesh](const std::array<coor_t, ND> &pt) {
				const idtype j = mesh.tree.find_leaf_index(pt);
				node_t n;
				if (j < 0)
					n.reset(pt, -1);
				else
					n = mesh.tree[j];
				return n;
			};

			const double t0 = mpi_clock();
			halo            = Halo<ND>(mesh.comm,
                      mesh.tree.get_leaves(),
                      mesh.tree.max_level,
                      mesh.tree.extent,
                      mesh.periodic,
                      part,
                      PointToLeaf,
                      mesh.halo_layers,
                      extra);

			// the mesh holds the local tree from here on; the plan keeps its indices
			const bool same = again && halo.local.leaves == leaves_before && halo.local.layer == layer_before;
			mesh.tree.set_leaves(std::move(halo.local.leaves));
			mesh.ghost_layer = std::move(halo.local.layer);
			halo.local       = {};
			const double t1  = mpi_clock();
			if (same) {
				mesh.active = std::move(active_before);
				mesh.image_wanted.clear();
				mesh.image_wanted_by.clear();
				layout_cost.kept++;
			} else {
				mesh.active.assign(static_cast<size_t>(mesh.tree.size()), 1);
				mesh.rebuild();
			}
			layout_cost.halo    += t1 - t0;
			layout_cost.rebuild += mpi_clock() - t1;
			layout_cost.layouts++;
		}

		// ----- the leaves along the plan, and the partition after ----------------
		Migration _move_leaves(const MPIComm &mpi, std::vector<node_t> &own,
		                       const std::vector<long> &weight = {}, double keep_within = 1.0) {
			part.update_first_idx(mpi, static_cast<long>(own.size()));
			mpi_stats.drift = std::max(mpi_stats.drift, part.imbalance_factor());

			const bool keep      = weight.empty() && keep_within > 1.0 && part.imbalance_factor() <= keep_within;
			const auto migration = keep             ? Migration::keep(mpi, static_cast<long>(own.size()))
			                       : weight.empty() ? Migration::build(mpi, part)
			                                        : Migration::build_weighted(mpi, weight, keep_within);

			long sent = 0;
			for (int r = 0; r < mpi.size; r++)
				if (r != mpi.rank) sent += migration.send_count[r];
			if (sent > 0) mpi_stats.migrations++;
			mpi_stats.cells_moved += sent;
			if (mpi.any(sent > 0)) mpi_stats.recuts++;

			std::vector<node_t> after;
			migration.apply(mpi, own, after);
			own = std::move(after);

			part.update<ND>(mpi, own);
			return migration;
		}
	};

}    // namespace dacti::parallel
