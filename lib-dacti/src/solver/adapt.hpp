#pragma once

#include <algorithm>
#include <cassert>
#include <spdlog/spdlog.h>
#include <stdexcept>

#include "../parallel/slice.hpp"    // IWYU pragma: keep
#include "../solver.hpp"

namespace dacti {
	// ===== field registration for AMR remapping ==================================
	// Every array registered here is carried through refine and coarsen by
	// adapt(); everything else is scratch, resized by alloc_fields() and
	// recomputed.
	// =============================================================================
	template<typename EQ>
	void Solver<EQ>::register_field_maps() {
		// conservative variables: linear, second order at the refinement front
		field_map.add(
		    U_arr,
		    field_map_t::template prolong_linear<solu_t>(_slope_arr),
		    field_map_t::template restrict_mean<solu_t>);

		// inactive mesh cells
		field_map.add(
		    mesh.active,
		    field_map_t::template prolong_copy<uint8_t>,
		    field_map_t::template restrict_first<uint8_t>);

		// object faces of each cell: what the cut after the adapt charges for them
		// (Mesh::leaf_work), read before the mesh is rebuilt around the new tree
		field_map.add(
		    mesh.object_faces,
		    field_map_t::template prolong_copy<uint8_t>,
		    field_map_t::template restrict_max<uint8_t>);

		// ghost layer of each cell for MPI runs
		field_map.add(
		    mesh.ghost_layer,
		    field_map_t::template prolong_copy<uint8_t>,
		    field_map_t::template restrict_first<uint8_t>);

		// time derivatives for ACTI gradient synchronization
		field_map.add(
		    dWdt_arr,
		    field_map_t::template prolong_copy<prim_t>,
		    field_map_t::template restrict_mean<prim_t>);

		// acti level
		field_map.add(
		    acti_level_arr,
		    field_map_t::template prolong_copy<int>,
		    field_map_t::template restrict_max<int>);
	}

	// ===== conserved increments for prolong_linear ===============================
	template<typename EQ>
	grad_t<EQ> Solver<EQ>::_prolong_increment(idtype i) const {
		// A child center sits at h/4 from its parent along every dimension
		const scalar child_center = 0.25 * mesh.cell_size(i);

		grad_t dU{};
		for (int dim = 0; dim < ND; ++dim) {
			prim_t dW;
			for (int var = 0; var < NE; ++var)
				dW[var] = lim_arr[i][var] * grad_arr[i][dim][var] * child_center;
			dU[dim] = (eqn.to_solution(W_arr[i] + dW) - eqn.to_solution(W_arr[i] - dW)) * 0.5;
		}

		for (int c = 0; c < (1 << ND); ++c) {
			solu_t U = U_arr[i];
			for (int dim = 0; dim < ND; ++dim) {
				if (c & (1 << dim))
					U += dU[dim];
				else
					U -= dU[dim];
			}
			const prim_t W = eqn.to_primitive(U);
			if (W.has_nan() || !eqn.admissible(W)) return {};
		}
		return dU;
	}

	// ===== mesh adaptation (AMR) =================================================
	// One adapt step: mark frozen cells, decide split/merge/keep (with a buffer around
	// refinement), make it legal and 2:1 balanced, apply in one tree pass and field
	// remap, rebuild the mesh and sync fields. Returns whether any cell changed (the
	// same answer on every rank).
	// =============================================================================
	template<typename EQ>
	bool Solver<EQ>::adapt(scalar /*t*/,
	                       scalar refine_tol,
	                       scalar coarse_tol,
	                       int refine_buffer) {
		constexpr int NC = 1 << ND;

		auto &tree                 = mesh.tree;
		const int max_tree_level   = tree.max_level;
		const idtype old_tree_size = tree.size();

		// a ghost takes its owner's decision; nothing to do on a serial mesh
		const auto sync_ghosts = [&](std::vector<int8_t> &decision) {
			if (mesh.slice) mesh.slice->exchange(mpi, decision);
		};

		// ----- 0. mark frozen cells (object-adjacent or inactive) ----------------
		//	a) 	object adjacent
		//	b)	inactive (fully object immersed)
		// 	c)	siblings that straddle a rank boundary
		// -------------------------------------------------------------------------
		std::vector<char> frozen(static_cast<size_t>(old_tree_size), 0);
		for (idtype i = 0; i < old_tree_size; ++i)
			if (!mesh.is_active(i) || !mesh.is_owned(i)) frozen[i] = 1;
		for (const auto &bf: mesh.faces.object)
			frozen[bf.inner] = 1;

		// ----- 1. per-cell op. decision ------------------------------------------
		if (indicator == nullptr)
			throw std::runtime_error("adapt(): refinement indicator not set");

		const auto cap_of = [&](idtype i) {
			return level_cap ? std::min(max_tree_level, level_cap(mesh.cell_center(i)))
			                 : max_tree_level;
		};

		// near a body the mesh only ever refines (mesh::BODY_ZONE): what the surface
		// was asked about there stays, and so does what the wall faces read
		const auto near_body = [&](idtype i) {
			return !mesh.near_body.empty() && mesh.near_body[static_cast<size_t>(i)] != 0;
		};

		// +1: refine, 0: keep, -1: coarsen.
		std::vector<int8_t> level_change(static_cast<size_t>(old_tree_size), 0);
		// cells above tol + buffer: 1, else 0
		std::vector<int8_t> is_to_refine(static_cast<size_t>(old_tree_size), 0);

		for (idtype i = 0; i < old_tree_size; ++i) {
			if (frozen[i]) continue;

			const int cap = cap_of(i);
			if (tree[i].level > cap) {
				level_change[i] = -1;    // above its cap, whatever the indicator says
				continue;
			}
			if (tree[i].level < std::min(level_floor, cap)) {
				level_change[i] = +1;    // below the floor, likewise; the cap wins where they cross
				continue;
			}

			const scalar ind = indicator(W_arr[i], grad_arr[i], mesh.cell_size(i), eqn);
			if (ind > refine_tol) {
				is_to_refine[i] = 1;
				if (tree[i].level < cap) level_change[i] = +1;
			} else if (ind < coarse_tol && tree[i].level > level_floor && !near_body(i)) {
				level_change[i] = -1;    // a candidate; only whole groups may actually merge
			}
		}

		// ----- 1b. buffer of neighbours around the cells that want refinement ----
		// This is for quickly moving features, which can move by the next adapt.
		// A layer is one cell of whatever size is ther, so the buffer is at least
		// `buffer` finest cells wide.
		// -------------------------------------------------------------------------
		for (int layer = 0; layer < refine_buffer; ++layer) {
			sync_ghosts(is_to_refine);

			std::vector<int8_t> next = is_to_refine;
			for (const auto &f: mesh.faces.inside) {
				if (is_to_refine[f.L]) next[f.R] = 1;
				if (is_to_refine[f.R]) next[f.L] = 1;
			}
			is_to_refine.swap(next);
		}
		if (refine_buffer > 0)
			for (idtype i = 0; i < old_tree_size; ++i) {
				if (!is_to_refine[i] || frozen[i]) continue;

				const int cap = cap_of(i);
				if (tree[i].level > cap) continue;    // still on its way down to the cap
				level_change[i] = tree[i].level < cap ? +1 : 0;
			}

		// ----- 2a. only complete sibling groups may merge ------------------------
		const auto validate_groups = [&]() {
			bool changed = false;
			for (idtype r = 0; r < old_tree_size;) {
				if (level_change[r] >= 0) {
					r += 1;
					continue;
				}
				bool merges = tree.can_coarsen(r);
				for (int c = 1; merges && c < NC; ++c)
					if (level_change[r + c] >= 0) merges = false;

				if (merges) {
					r += NC;
				} else {
					level_change[r]  = 0;
					changed          = true;
					r               += 1;
				}
			}
			return changed;
		};
		validate_groups();

		// ----- 2b. 2:1 balance, as a relaxation over the existing faces ----------
		const auto raise_to_meet = [&](idtype lo, idtype other, bool &changed) {
			if (frozen[lo]) return;

			const int level_lo    = tree[lo].level + level_change[lo];
			const int level_other = tree[other].level + level_change[other];
			if (level_lo >= level_other - 1) return;

			if (level_change[lo] < 0) {
				level_change[lo] = 0;    // cancelling a merge needs no refinement
				changed          = true;
			} else if (level_change[lo] == 0 && tree[lo].level < max_tree_level) {
				level_change[lo] = +1;
				changed          = true;
			}
		};

		// ----- 2c. communication with other ranks --------------------------------
		// The ghosts' decisions first: the first sweep below reads them, and if it
		// finds nothing to change on any rank the loop ends without a second look.
		sync_ghosts(level_change);

		for (bool changed = true;;) {
			changed = false;
			for (const auto &f: mesh.faces.inside) {
				raise_to_meet(f.L, f.R, changed);
				raise_to_meet(f.R, f.L, changed);
			}
			if (changed) validate_groups();

			sync_ghosts(level_change);
			if (!mpi.any(changed)) break;
		}

		if (mesh.slice) {
			for (idtype i = 0; i < old_tree_size; ++i)
				if (!mesh.is_owned(i)) level_change[i] = 0;
			validate_groups();
		}

		// ----- skip remap and rebuild if nothing to refine or coarsen ------------
		const bool any_change = std::any_of(level_change.begin(),
		                                    level_change.end(),
		                                    [](int8_t c) { return c != 0; });
		if (!mpi.any(any_change)) {
			// distributed, the work may have moved even where no cell did: under
			// ACTI the curve is cut by time level
			if (mesh.slice)
				repartition();
			else
				for (idtype i = 0; i < old_tree_size; ++i)
					W_arr[i] = eqn.to_primitive(U_arr[i]);
			if (!residual_arr.empty())
				residual_arr.assign(static_cast<size_t>(tree.size()), solu_t{});
			fill_linear_source();    // the cells may have moved between ranks
			return false;
		}

		// ----- 3. one tree pass mutation, one field remap ------------------------
		// The prolongation's increments first, while the tree still indexes the
		// old cells: mutate() renumbers it, and apply() then runs on old indices
		// against the new tree, where cell i is some other cell.
		_slope_arr.assign(static_cast<size_t>(old_tree_size), {});
		for (idtype i = 0; i < old_tree_size; ++i)
			if (level_change[i] > 0) _slope_arr[i] = _prolong_increment(i);

		field_map.begin(old_tree_size);
		tree.mutate(
		    level_change,
		    [&](idtype r) { field_map.on_coarse(r); },
		    [&](idtype i) { field_map.on_refine(i); },
		    [&](idtype i) { field_map.on_freeze(i); });
		field_map.apply();
		_slope_arr.clear();

		// ----- 4. rebuild the mesh and resync the fields -------------------------
		// Distributed, the cells move to their new ranks first, and the mesh is
		// rebuilt around wherever they land.
		if (mesh.slice) {
			repartition();
		} else {
			mesh.rebuild();
			alloc_fields();
			for (idtype i = 0; i < tree.size(); ++i)
				W_arr[i] = eqn.to_primitive(U_arr[i]);
		}

		if (!residual_arr.empty())
			residual_arr.assign(static_cast<size_t>(tree.size()), solu_t{});
		fill_linear_source();    // on the new cells
		return true;
	}

	// ===== move the cells onto a new split of the curve ===========================
	// U, the ACTI dW/dt and the time level travel with each cell through the adapt
	// map; the curve is cut by work (Slice::balance_by_work).
	// =============================================================================
	template<typename EQ>
	void Solver<EQ>::repartition() {
		if (!mesh.slice) return;
		const double t0 = parallel::mpi_clock();

		auto &slice = *mesh.slice;

		const bool acti_on = acti_level_arr.size() == static_cast<size_t>(mesh.tree.size());

		// owned cells in index order (Slice::migrate's order), scanned because
		// cell_view_own() is stale here. Work = Mesh::leaf_work times 2^level (ACTI);
		// by count with neither.
		std::vector<idtype> own;
		std::vector<long> weight;
		bool solid = false;
		for (idtype i = 0; i < mesh.tree.size(); i++)
			if (mesh.is_owned(i)) {
				own.push_back(i);
				weight.push_back(mesh.leaf_work(i) << (acti_on ? std::max(0, acti_level_arr[i]) : 0));
				solid = solid || !mesh.is_active(i);
			}
		if (!slice.balance_by_work || !(acti_on || mpi.any(solid))) weight.clear();

		field_map.pack(own, mesh.tree.size());
		const auto migration = slice.migrate(mesh, weight);

		alloc_fields();
		if (acti_on) acti_level_arr.assign(static_cast<size_t>(mesh.tree.size()), 0);
		field_map.unpack(cell_view_own(),
		                 migration.n_arrive(),
		                 [&](const void *before, void *after, size_t width) {
			                 migration.apply_bytes(mpi, before, after, width);
		                 });

		// the whole halo: a fresh one holds nothing yet
		for (const idtype i: cell_view_own()) W_arr[i] = eqn.to_primitive(U_arr[i]);

		slice.exchange(mpi, W_arr, parallel::HaloType::sample);
		if (acti_on) slice.exchange(mpi, dWdt_arr, parallel::HaloType::sample);

		repartition_time += parallel::mpi_clock() - t0;
	}

	// ===== adapt the starting mesh to the initial condition =======================
	// Each pass re-samples the exact initial condition. Collective: same passes on
	// every rank, stopped on adapt()'s global answer.
	// =============================================================================
	template<typename EQ>
	void Solver<EQ>::adapt_to_initial(scalar refine_tol, scalar coarsen_tol, int max_passes) {
		if (max_passes < 0) max_passes = mesh.tree.max_level + 1;

		for (int pass = 1; pass <= max_passes; pass++) {
			const long before = mesh.num_leaves_global();
			apply_initial();
			compute_dUdt(0.0);    // the indicator reads the gradients
			const bool changed = adapt(0.0, refine_tol, coarsen_tol);
			spdlog::info("adapt to initial, pass {}: {} -> {} cells", pass, before, mesh.num_leaves_global());
			if (!changed) break;
		}
		apply_initial();
	}

}    // namespace dacti
