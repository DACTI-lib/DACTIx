#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <spdlog/spdlog.h>

#include "../../parallel/halo.hpp"
#include "../../parallel/slice.hpp"    // IWYU pragma: keep
#include "../../solver.hpp"

// ----- ACTI schedule -------------------------------------------------------------
// Assigning cells and faces to time levels. Definitions:
//
// 	1. 	Level l contains cells in [off[l], off[l+1]) -> continuous span
// 		The suffix "all cells with level >=l" is [off[l], end).
//
// 	2.	level(face) = max(level(cell_L), level(cell_R)).
// 		faces_from(l) contains every face owned by every cell in cells_from(l)
//
// 	3.	A level-l cell is in the ring if it touches a finer (l+1) face.
// 		A level-l face is in the ring if it touches a level-l ring cell.
//
// 			... | level l | level l ring | level l+1 | ...
// 						  ^ cells_from_ring(l)
// 						  ^ faces_from_ring(l)
//
// 		levels > l + level l ring is what a substep needed for update.
// ---------------------------------------------------------------------------------
namespace dacti::driver::evolve {

	// ----- hard bound on the acti level, enforces a min dt_glob ------------------
	static constexpr int MAX_ACTI_LEVEL = 15;
	static_assert(MAX_ACTI_LEVEL < 31, "1 << MAX_ACTI_LEVEL must fit in int");

	// ----- travel budget, the automatic bound on dt_glob -------------------------
	// 		max_wave_speed * dt_glob / h_min < cell_travel
	// The schedule is frozen for a dt_glob; raise via ActiLimits::cell_travel.
	// -----------------------------------------------------------------------------
	static constexpr scalar MAX_CELL_TRAVEL = 3.0;

	// ----- the driver's say over the schedule --------------------------------------
	// Run policy rather than solver state, so it comes in with every step
	// (driver::evolve_t) and does not live on the Solver.
	// -----------------------------------------------------------------------------
	struct ActiLimits {
		int max_level      = MAX_ACTI_LEVEL;     // highest time level: dt_glob <= dt_least * 2^max_level
		scalar cell_travel = MAX_CELL_TRAVEL;    // finest cells the fastest wave may cross per dt_glob
	};

	namespace _intern {

		inline void warn_wave_travel(scalar dt_wanted, scalar dt_clamped, scalar cell_travel, int levels_left) {
			static bool warned = false;
			if (warned) return;
			warned = true;
			spdlog::warn("acti: dt_glob would let the fastest wave cross {:.1f} of the finest "
			             "cells while the schedule is frozen (budget {:g}); clamped {:.3e} -> "
			             "{:.3e} ({} time levels left).",
			             cell_travel * dt_wanted / dt_clamped,
			             cell_travel,
			             dt_wanted,
			             dt_clamped,
			             levels_left + 1);
		}

		inline void warn_level_cap(int level_wanted, int cap, scalar dt_uncapped, scalar dt_capped) {
			static bool warned = false;
			if (warned) return;
			warned = true;
			spdlog::warn("acti: local dt spread wants {} time levels but the cap allows {} "
			             "({} substeps); dt_glob reduced {:.3e} -> {:.3e} ({:.1f}x smaller). "
			             "The coarse levels will step more often than they need to.",
			             level_wanted + 1,
			             cap + 1,
			             1 << cap,
			             dt_uncapped,
			             dt_capped,
			             dt_uncapped / dt_capped);
		}

		template<typename LevelOf, typename Place>
		std::vector<size_t> bucket_by_level(size_t n, int n_levels, LevelOf level_of, Place place) {
			std::vector<size_t> off(static_cast<size_t>(n_levels) + 2, 0);
			for (size_t i = 0; i < n; i++) {
				const int c = level_of(i);
				if (c >= 0) off[static_cast<size_t>(c) + 1]++;
			}
			for (size_t l = 1; l < off.size(); l++) off[l] += off[l - 1];

			std::vector<size_t> cursor = off;
			for (size_t i = 0; i < n; i++) {
				const int c = level_of(i);
				if (c >= 0) place(i, cursor[static_cast<size_t>(c)]++);
			}
			return off;
		}

	}    // namespace _intern


	// ----- ACTI schedule: host cells and faces bucketed by level -----------------
	template<int ND>
	struct ACTI {
		int max_level   = 0;
		scalar dt_glob  = 0.0;    // one call advances the coarsest level by this
		scalar dt_least = 0.0;    // the smallest CFL step: what a global-dt step would be

		// ----- cells bucketed by level in ascending order ------------------------
		std::vector<int> cell_levels;      // per cell; -1 for inactive
		std::vector<uint8_t> cell_ring;    // per cell; touches a finer face
		std::vector<idtype> cell_ids;
		std::vector<size_t> cell_off;         // size = max_level + 2
		std::vector<size_t> cell_ring_off;    // where level l's ring starts; size = max_level + 1

		// ----- faces bucketed by level in ascending order ------------------------
		std::vector<mesh::InteriorFace> inside;
		std::vector<mesh::BoundaryFace<ND>> domain, object;
		mesh::Weight<ND> weight;
		std::vector<size_t> inside_off, domain_off, object_off;
		std::vector<size_t> inside_ring_off, domain_ring_off, object_ring_off;

		// ----- the halo, ordered by level like everything else here --------------
		// Empty in serial. Per-peer lists sorted by level, so the cells a substep
		// changes (level >= l_min) are a suffix. Valid for this schedule only.
		// -------------------------------------------------------------------------
		parallel::LeveledPlan halo;

		// ----- suffix: everything of level >= l ----------------------------------
		cell_view_t cells_from(int l) const noexcept {
			return {cell_ids.data() + cell_off[l], cell_ids.size() - cell_off[l]};
		}

		mesh::FaceView<ND> faces_from(int l) const noexcept {
			return {
			    .inside = {inside.data() + inside_off[l], inside.size() - inside_off[l]},
			    .domain = {domain.data() + domain_off[l], domain.size() - domain_off[l]},
			    .object = {object.data() + object_off[l], object.size() - object_off[l]},
			    .weight = {
			        .inside = {weight.inside.data() + inside_off[l], weight.inside.size() - inside_off[l]},
			        .domain = {weight.domain.data() + domain_off[l], weight.domain.size() - domain_off[l]},
			        .object = {weight.object.data() + object_off[l], weight.object.size() - object_off[l]}}};
		}

		// ----- ring suffix: everything of level > l, and the ring of level l ----
		cell_view_t cells_from_ring(int l) const noexcept {
			return {cell_ids.data() + cell_ring_off[l], cell_ids.size() - cell_ring_off[l]};
		}

		mesh::FaceView<ND> faces_from_ring(int l) const noexcept {
			const size_t i = inside_ring_off[l], d = domain_ring_off[l], o = object_ring_off[l];
			return {
			    .inside = {inside.data() + i, inside.size() - i},
			    .domain = {domain.data() + d, domain.size() - d},
			    .object = {object.data() + o, object.size() - o},
			    .weight = {
			        .inside = {weight.inside.data() + i, weight.inside.size() - i},
			        .domain = {weight.domain.data() + d, weight.domain.size() - d},
			        .object = {weight.object.data() + o, weight.object.size() - o}}};
		}

		// ----- every cell a level-l face can touch: level l, and the ring below -
		cell_view_t cells_flux(int l) const noexcept {
			const size_t lo = l > 0 ? cell_ring_off[l - 1] : cell_off[0];
			return {cell_ids.data() + lo, cell_off[l + 1] - lo};
		}

		// ----- the cells whose gradient a substep with this l_min reads ---------
		bool grad_is_read(idtype c, int l_min) const noexcept {
			return cell_levels[c] >= l_min || (cell_levels[c] == l_min - 1 && cell_ring[c]);
		}

		// ----- exact-level buckets ----------------------------------------------
		cell_view_t cells_at(int l) const noexcept {
			return {cell_ids.data() + cell_off[l], cell_off[l + 1] - cell_off[l]};
		}

		mesh::FaceView<ND> faces_at(int l) const noexcept {
			return {
			    .inside = {inside.data() + inside_off[l], inside_off[l + 1] - inside_off[l]},
			    .domain = {domain.data() + domain_off[l], domain_off[l + 1] - domain_off[l]},
			    .object = {object.data() + object_off[l], object_off[l + 1] - object_off[l]},
			    .weight = {
			        .inside = {weight.inside.data() + inside_off[l], inside_off[l + 1] - inside_off[l]},
			        .domain = {weight.domain.data() + domain_off[l], domain_off[l + 1] - domain_off[l]},
			        .object = {weight.object.data() + object_off[l], object_off[l + 1] - object_off[l]}}};
		}

		// ----- gradient closure check (debug only) -------------------------------
		bool grad_closure_holds(int l_min) const {
			if (l_min == 0) return true;    // the pass is over everything
			const int l = l_min - 1;

			const auto read = [&](idtype c) { return grad_is_read(c, l_min); };

			// complete: a face below the span may not touch a read cell
			for (size_t i = 0; i < inside_ring_off[l]; i++)
				if (read(inside[i].L) || read(inside[i].R)) return false;
			for (size_t i = 0; i < domain_ring_off[l]; i++)
				if (read(domain[i].inner)) return false;
			for (size_t i = 0; i < object_ring_off[l]; i++)
				if (read(object[i].inner)) return false;

			// cleared: the cell span is the read set, no more and no less
			for (size_t i = 0; i < cell_ids.size(); i++)
				if (read(cell_ids[i]) != (i >= cell_ring_off[l])) return false;

			return true;
		}

		// ----- flux closure check (debug only) -----------------------------------
		bool flux_closure_holds(int l) const {
			const auto in_w = [&](idtype c) {
				return cell_levels[c] == l || (cell_levels[c] == l - 1 && cell_ring[c]);
			};

			for (size_t i = inside_off[l]; i < inside_off[l + 1]; i++)
				if (!in_w(inside[i].L) || !in_w(inside[i].R)) return false;
			for (size_t i = domain_off[l]; i < domain_off[l + 1]; i++)
				if (!in_w(domain[i].inner)) return false;
			for (size_t i = object_off[l]; i < object_off[l + 1]; i++)
				if (!in_w(object[i].inner)) return false;

			return true;
		}

		// ----- build the schedule ------------------------------------------------
		template<typename EQ>
		  requires(EQ::ND == ND)
		static ACTI build(Solver<EQ> &solver,
		                  scalar cfl,
		                  scalar dt_want     = 0.0,
		                  int level_limit    = MAX_ACTI_LEVEL,
		                  scalar cell_travel = MAX_CELL_TRAVEL);
	};

	template<int ND>
	template<typename EQ>
	  requires(EQ::ND == ND)
	ACTI<ND> ACTI<ND>::build(Solver<EQ> &solver,
	                         scalar cfl,
	                         scalar dt_want,
	                         int level_limit,
	                         scalar cell_travel) {
		auto &mesh           = solver.mesh;
		const size_t n_cells = solver.U_arr.size();

		ACTI acti;

		const int cap = std::clamp(level_limit, 0, MAX_ACTI_LEVEL);

		// ----- 1a. per-cell level from the local CFL-limited dt ------------------
		// MPI: dt range reduced over owned cells; everything below depends only on
		// global numbers, so every rank assigns the serial levels.
		// -------------------------------------------------------------------------
		const auto &mpi = solver.mpi;

		vector dt_own(n_cells, 0.0);
		scalar dt_max   = 0.0;
		scalar dt_least = MAX_VAL;
		idtype tightest = -1;
		std::vector<idtype> bad;
		for (size_t i = 0; i < n_cells; i++) {
			if (!mesh.is_active(static_cast<idtype>(i))) continue;

			const scalar h = mesh.cell_size(static_cast<idtype>(i));
			dt_own[i]      = solver.eqn.time_step_size(solver.W_arr[i], h) * cfl;

			if (!mesh.is_owned(static_cast<idtype>(i))) continue;    // its owner counts it

			if (!(dt_own[i] > 0.0) || !std::isfinite(dt_own[i])) {
				bad.push_back(static_cast<idtype>(i));
				continue;
			}

			dt_max = std::max(dt_max, dt_own[i]);
			if (dt_own[i] < dt_least) dt_least = dt_own[i], tightest = static_cast<idtype>(i);
		}
		const scalar dt_mine = dt_least;
		dt_max               = mpi.max(dt_max);
		dt_least             = mpi.min(dt_least);

		acti.dt_least = dt_least;

		// a verdict on global numbers, so every rank stops or none does
		if (mpi.any(!bad.empty()))
			solver.stop_broken(bad, dt_mine == dt_least ? tightest : -1, "acti");

		// ----- 1b. cap the global step size --------------------------------------
		// use a specific dt instead of largest CFL-admissible one
		if (dt_want > 0.0)
			dt_max = std::min(dt_max, dt_want);

		// dt_glob is capped so no cell exceeds the level cap
		acti.dt_glob = std::min(dt_max, dt_least * static_cast<scalar>(1u << cap));
		if (acti.dt_glob < dt_max) {
			const int level_wanted = static_cast<int>(std::ceil(std::log2(dt_max / dt_least)));
			if (mpi.is_rank0()) _intern::warn_level_cap(level_wanted, cap, dt_max, acti.dt_glob);
		}

		// automatic dt_glob bound for stability: the travel budget
		const scalar dt_travel = std::max(dt_least, cell_travel * dt_least / cfl);
		if (dt_travel < acti.dt_glob) {
			const int levels_left = static_cast<int>(std::floor(std::log2(dt_travel / dt_least)));
			if (mpi.is_rank0()) _intern::warn_wave_travel(acti.dt_glob, dt_travel, cell_travel, levels_left);
			acti.dt_glob = dt_travel;
		}

		// ----- 1b'. anchor dt_glob on the finest clock when that is cheaper ------
		// dt_glob = dt_least * 2^k if that costs fewer cell updates.
		// Skipped when dt_want set the step.
		// -------------------------------------------------------------------------
		if (!(dt_want > 0.0 && acti.dt_glob == dt_want)) {
			const scalar dt_anchor = dt_least * std::exp2(std::floor(std::log2(acti.dt_glob / dt_least)));

			// over the owned cells of every rank; collective, so the test that guards
			// it is on global numbers only
			const auto update_rate = [&](scalar dt_g) {
				scalar fires = 0.0;
				for (size_t i = 0; i < n_cells; i++) {
					if (!mesh.is_owned(static_cast<idtype>(i))) continue;
					if (!(dt_own[i] > 0.0) || !std::isfinite(dt_own[i])) continue;
					const scalar ratio  = dt_g / dt_own[i];
					fires              += ratio <= 1.0 ? 1.0 : std::exp2(std::ceil(std::log2(ratio)));
				}
				return mpi.sum(fires) / dt_g;
			};
			if (dt_anchor < acti.dt_glob) {
				const scalar rate_anchor = update_rate(dt_anchor);
				const scalar rate_glob   = update_rate(acti.dt_glob);
				if (rate_anchor < rate_glob) acti.dt_glob = dt_anchor;
			}
		}

		// ----- 1c. assign acti levels to each cell -------------------------------
		acti.cell_levels.assign(n_cells, -1);
		for (size_t i = 0; i < n_cells; i++) {
			if (!mesh.is_active(static_cast<idtype>(i)))
				continue;
			if (!(dt_own[i] > 0.0) || !std::isfinite(dt_own[i])) {
				acti.cell_levels[i] = cap;
				continue;
			}
			const scalar ratio = acti.dt_glob / dt_own[i];
			const int level    = (ratio <= 1.0) ? 0 : static_cast<int>(std::ceil(std::log2(ratio)));

			assert(level <= cap && "dt_glob cap failed to bound the level spread");
			acti.cell_levels[i] = std::clamp(level, 0, cap);
		}

		// ----- 2. relax the levels, to the same fixpoint on every rank -----------
		// Relaxations only raise levels and have a unique least fixpoint, so
		// alternating local sweeps with ghost syncs until no ghost changes on any
		// rank reaches the serial answer.
		// -------------------------------------------------------------------------
		// ghosts take their owner's level; true if that changed any of them
		const auto sync_ghost_levels = [&] {
			const auto &plan = solver.mesh.slice->halo.plan;

			std::vector<int> before;
			for (const auto &ids: plan.recv)
				for (const idtype i: ids) before.push_back(acti.cell_levels[i]);

			parallel::exchange_field(plan, acti.cell_levels, parallel::mpi_point_to_point<int>(mpi));

			size_t j     = 0;
			bool changed = false;
			for (const auto &ids: plan.recv)
				for (const idtype i: ids) changed = (acti.cell_levels[i] != before[j++]) || changed;
			return changed;
		};

		const auto relax = [&](auto &&sweep) {
			for (;;) {
				while (sweep()) {}

				if (!solver.mesh.slice) break;    // serial: the fixpoint is local
				if (!mpi.any(sync_ghost_levels())) break;
			}
		};

		// ----- 2a. hold the interface-compression band on one time level ---------
		if constexpr (phy::HasInterfaceCompression<EQ>) {
			const auto in_band = [&](idtype c) {
				return acti.cell_levels[c] >= 0 &&
				       solver.eqn.compression_active(solver.W_arr[c]);
			};
			relax([&] {
				bool changed = false;
				for (const auto &f: mesh.faces.inside) {
					if (!in_band(f.L) || !in_band(f.R)) continue;
					int &cL = acti.cell_levels[f.L];
					int &cR = acti.cell_levels[f.R];

					const int fine = std::max(cL, cR);
					if (cL != fine || cR != fine) {
						cL = cR = fine;
						changed = true;
					}
				}
				return changed;
			});
		}

		// ----- 2b. 2:1 balance in time -------------------------------------------
		// a face never carries two neighbors differing more than one level
		// this is IMPORTANT for the gradients/fluxs loop
		// -------------------------------------------------------------------------
		relax([&] {
			bool changed = false;
			for (const auto &f: mesh.faces.inside) {
				int &cL = acti.cell_levels[f.L];
				int &cR = acti.cell_levels[f.R];
				if (cL < 0 || cR < 0) continue;    // face onto an inactive cell
				if (cL - cR > 1) {
					cR      = cL - 1;
					changed = true;
				} else if (cR - cL > 1) {
					cL      = cR - 1;
					changed = true;
				}
			}
			return changed;
		});

		// n_sub follows from this, so it has to be the same number everywhere
		acti.max_level = 0;
		for (size_t i = 0; i < n_cells; i++)
			acti.max_level = std::max(acti.max_level, acti.cell_levels[i]);
		acti.max_level = static_cast<int>(mpi.max(static_cast<scalar>(acti.max_level)));

		// ----- 3. mark the ring ---------------------------------------------------
		// the coarser cell of any face that joins two levels
		acti.cell_ring.assign(n_cells, 0);
		for (const auto &f: mesh.faces.inside) {
			const int cL = acti.cell_levels[f.L], cR = acti.cell_levels[f.R];
			if (cL < 0 || cR < 0 || cL == cR) continue;
			acti.cell_ring[cL < cR ? f.L : f.R] = 1;
		}

		// ----- 4. bucket cells ----------------------------------------------------
		// One counting sort on the key 2 * level + ring puts the ring at the end of
		// its level; the even offsets are the levels and the odd ones the rings.
		// -------------------------------------------------------------------------
		const int max_level = acti.max_level;
		const int n_keys    = 2 * max_level + 1;

		const auto split_offsets = [&](const std::vector<size_t> &off2,
		                               std::vector<size_t> &off,
		                               std::vector<size_t> &ring_off) {
			off.resize(static_cast<size_t>(max_level) + 2);
			ring_off.resize(static_cast<size_t>(max_level) + 1);
			for (int l = 0; l <= max_level; l++) {
				off[l]      = off2[2 * l];
				ring_off[l] = off2[2 * l + 1];
			}
			off[max_level + 1] = off2.back();
		};

		acti.cell_ids.resize(static_cast<size_t>(std::count_if(
		    acti.cell_levels.begin(),
		    acti.cell_levels.end(),
		    [](int c) { return c >= 0; })));

		split_offsets(_intern::bucket_by_level(
		                  n_cells,
		                  n_keys,
		                  [&](size_t i) {
			                  const int c = acti.cell_levels[i];
			                  return c < 0 ? -1 : 2 * c + acti.cell_ring[i];
		                  },
		                  [&](size_t i, size_t s) { acti.cell_ids[s] = static_cast<idtype>(i); }),
		              acti.cell_off,
		              acti.cell_ring_off);

		// ----- 5. bucket faces ---------------------------------------------------
		// level of an interior face is the higher of its two neighbouring cells
		// level of  a boundary face is its single inner cell
		// A face is in the ring when a ring cell of its own level is on it.
		// The weight arrays move with the faces
		// -------------------------------------------------------------------------
		const auto &face_view = mesh.face_view();

		const auto ring_at = [&](idtype c, int level) {
			return acti.cell_levels[c] == level && acti.cell_ring[c];
		};

		// the sort reads each key twice, so they are worked out once
		std::vector<int> inside_key(face_view.inside.size());
		for (size_t i = 0; i < inside_key.size(); i++) {
			const auto &f = face_view.inside[i];
			const int cL = acti.cell_levels[f.L], cR = acti.cell_levels[f.R];
			const int level = std::max(cL, cR);
			inside_key[i]   = (cL < 0 || cR < 0)
			                      ? -1
			                      : 2 * level + ((ring_at(f.L, level) || ring_at(f.R, level)) ? 1 : 0);
		}
		acti.inside.resize(face_view.inside.size());
		acti.weight.inside.resize(face_view.inside.size());
		const auto inside_off2 = _intern::bucket_by_level(
		    face_view.inside.size(),
		    n_keys,
		    [&](size_t i) { return inside_key[i]; },
		    [&](size_t i, size_t s) {
			    acti.inside[s]        = face_view.inside[i];
			    acti.weight.inside[s] = face_view.weight.inside[i];
		    });
		acti.inside.resize(inside_off2.back());
		acti.weight.inside.resize(inside_off2.back());
		split_offsets(inside_off2, acti.inside_off, acti.inside_ring_off);

		auto bucket_boundary = [&](auto f_span,
		                           auto w_span,
		                           auto &out_f,
		                           auto &out_w,
		                           std::vector<size_t> &off,
		                           std::vector<size_t> &ring_off) {
			auto face_key = [&](size_t i) {
				const idtype c = f_span[i].inner;
				return acti.cell_levels[c] < 0 ? -1 : 2 * acti.cell_levels[c] + acti.cell_ring[c];
			};
			out_f.resize(f_span.size());
			out_w.resize(f_span.size());
			const auto off2 = _intern::bucket_by_level(
			    f_span.size(),
			    n_keys,
			    face_key,
			    [&](size_t i, size_t s) {
				    out_f[s] = f_span[i];
				    out_w[s] = w_span[i];
			    });
			out_f.resize(off2.back());
			out_w.resize(off2.back());
			split_offsets(off2, off, ring_off);
		};
		bucket_boundary(face_view.domain, face_view.weight.domain, acti.domain, acti.weight.domain, acti.domain_off, acti.domain_ring_off);
		bucket_boundary(face_view.object, face_view.weight.object, acti.object, acti.weight.object, acti.object_off, acti.object_ring_off);

		// ----- 6. order the halo by level ----------------------------------------
		// Both ends of a message sort the same list by the same key -- a ghost's
		// level is its owner's by now -- so the orders agree with nothing exchanged.
		if (solver.mesh.slice)
			acti.halo = parallel::LeveledPlan::build(solver.mesh.slice->halo.plan, acti.cell_levels, acti.max_level);

		return acti;
	}

}    // namespace dacti::driver::evolve
