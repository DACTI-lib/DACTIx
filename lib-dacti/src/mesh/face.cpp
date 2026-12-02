#include "face.hpp"
#include <spdlog/spdlog.h>
#include <unordered_set>

namespace dacti::mesh {
	template<int ND>
	void Faces<ND>::build(const tree_t &tree,
	                      const std::vector<uint8_t> &active,
	                      const std::vector<Object> &objs,
	                      const std::vector<int> &nearest_objs,
	                      const std::vector<scalar> &unsigned_dists,
	                      const std::array<bool, ND> &periodic,
	                      const vect_t &shift,
	                      scalar dh,
	                      bool second_cells) {
		object.clear();

		// ----- object boundary faces ---------------------------------------------
		_detect_oneside_boundary(tree, active, nearest_objs, unsigned_dists, dh);
		_detect_twoside_boundary(tree, active, objs, unsigned_dists, shift, dh);

		// ----- domain boundary and interior faces --------------------------------
		_build_domain_interior_faces(tree, active, periodic);
		if (second_cells) _detect_second_boundary_cells(tree, active);

		spdlog::info("Built {} interior faces, {} domain boundary faces, {} object boundary faces",
		             inside.size(),
		             domain.size(),
		             object.size());
	}

	template<int ND>
	void Faces<ND>::build_domain_interior(const tree_t &tree,
	                                      const std::vector<uint8_t> &active,
	                                      const std::array<bool, ND> &periodic,
	                                      bool second_cells) {
		_build_domain_interior_faces(tree, active, periodic);
		if (second_cells) _detect_second_boundary_cells(tree, active);
	}

	template<int ND>
	void Faces<ND>::drop_outer_halo(const std::vector<uint8_t> &ghost_layer) {
		if (ghost_layer.empty()) return;
		const auto outer = [&](idtype c) { return ghost_layer[static_cast<size_t>(c)] > 1; };

		std::erase_if(inside, [&](const InteriorFace &f) { return outer(f.L) && outer(f.R); });
		std::erase_if(domain, [&](const BoundaryFace<ND> &bf) { return outer(bf.inner); });
		std::erase_if(object, [&](const BoundaryFace<ND> &bf) { return outer(bf.inner); });
	}

	// ----- the second cells of the boundary faces --------------------------------
	// For the quadratic wall stencil (Mesh::quadratic_wall, solver/kernel/wall.hpp):
	// the inner cell's neighbor(s) across its opposite face. None if that side is
	// solid, another object face, the domain edge, or finer cells not all present.
	// -----------------------------------------------------------------------------
	template<int ND>
	void Faces<ND>::_detect_second_boundary_cells(const tree_t &tree, const std::vector<uint8_t> &active) {
		constexpr size_t N = BoundaryFace<ND>::N_INNER2;

		const auto key = [](idtype c, Dir dir) { return (static_cast<uint64_t>(c) << 8) | dir; };
		std::unordered_set<uint64_t> cut;
		cut.reserve(object.size() * 2);
		for (const auto &bf: object) cut.insert(key(bf.inner, bf.dir));

		auto link = [&](BoundaryFace<ND> &bf) {
			bf.inner2 = array_fill<N>(idtype{-1});

			const int back = -bf.sgn();
			if (cut.count(key(bf.inner, dir_of(bf.dim(), back))) != 0) return;    // a wall behind it too

			const coor_t hi = tree[bf.inner].edge_length(tree.max_level);
			auto cells      = array_fill<N>(idtype{-1});
			size_t n        = 0;
			bool usable = true, finer = false;
			_for_each_neighbor(tree, bf.inner, bf.dim(), back, [&](idtype j, coor_t h) {
				finer = h < hi;
				if (!active[j] || n == N) usable = false;
				if (usable) cells[n++] = j;
			});
			if (usable && n > 0 && (!finer || n == N)) bf.inner2 = cells;
		};

		for (auto &bf: domain) link(bf);
		for (auto &bf: object) link(bf);
	}


	template<int ND>
	void Faces<ND>::_build_domain_interior_faces(const tree_t &tree,
	                                             const std::vector<uint8_t> &active,
	                                             const std::array<bool, ND> &periodic) {
		domain.clear();
		inside.clear();
		inside.reserve(tree.size() * ND);

		// ----- find faces that carry an object boundary --------------------------
		const auto key = [](idtype c, Dir dir) { return (static_cast<uint64_t>(c) << 8) | dir; };
		std::unordered_set<uint64_t> cut;
		cut.reserve(object.size() * 2);
		for (const auto &bf: object) cut.insert(key(bf.inner, bf.dir));

		for (idtype i = 0; i < tree.size(); i++) {
			const node_t &leaf = tree[i];
			if (!active[i]) continue;

			const coor_t hi = leaf.edge_length(tree.max_level);

			for (int d = 0; d < ND; d++) {
				// ----- negative domain boundary ----------------------------------
				if (leaf.coord[d] == 0 && !periodic[d]) {
					vect<ND> n{};
					n[d] = +1.0;    // inward normal: points into the fluid domain
					domain.push_back({.inner  = i,
					                  .tag    = -1,    // -1 marks a domain boundary
					                  .h      = hi,
					                  .dir    = dir_of(d, -1),
					                  .normal = n});
				}

				// ----- block faces that are actually walls -----------------------
				const bool blocked = cut.count(key(i, dir_of(d, +1))) != 0;

				// ----- positive domain boundary ----------------------------------
				const coor_t probe = leaf.coord[d] + hi;

				if (probe >= tree.extent[d]) {
					if (!periodic[d]) {
						vect<ND> n{};
						n[d] = -1.0;    // inward normal: points into the fluid domain
						domain.push_back({.inner  = i,
						                  .tag    = -1,    // -1 marks a domain boundary
						                  .h      = hi,
						                  .dir    = dir_of(d, +1),
						                  .normal = n});
					} else {
						arrayI neighbor = leaf.coord;
						neighbor[d]     = 0;

						idtype j = tree.find_leaf_index(neighbor);
						if (j < 0 || !active[j] || blocked)
							continue;

						const coor_t hj = tree[j].edge_length(tree.max_level);

						if (hj >= hi) {
							inside.push_back({.L = i, .R = j, .h = hi, .dim = static_cast<Dim>(d)});
						} else {
							// coarse-fine faces, enumerate all fine faces
							const coor_t ratio = hi / hj;
							const int n_faces  = _num_faces(ratio);
							for (int f = 0; f < n_faces; f++) {
								arrayI pt     = neighbor;
								int remainder = f;
								for_each_codim<ND>(d, [&](int dd) {
									pt[dd]    += static_cast<coor_t>(remainder % ratio) * hj;
									remainder /= static_cast<int>(ratio);
								});

								idtype jj = tree.find_leaf_index(pt);
								if (jj >= 0 && active[jj])
									inside.push_back({.L = i, .R = jj, .h = hj, .dim = static_cast<Dim>(d)});
							}
						}
					}
					continue;
				}

				if (blocked) continue;

				_for_each_neighbor(tree, i, d, +1, [&](idtype j, coor_t h) {
					if (active[j])
						inside.push_back({.L = i, .R = j, .h = h, .dim = static_cast<Dim>(d)});
				});
			}
		}
	}

	// ----- is this cell too far from the surface to touch it? --------------------
	static bool _far_from_surface(const std::vector<scalar> &unsigned_dists,
	                              idtype i, scalar cell_size) {
		return !unsigned_dists.empty() && unsigned_dists[i] > SURFACE_BAND * cell_size;
	}

	template<int ND>
	void Faces<ND>::_detect_oneside_boundary(const tree_t &tree, const std::vector<uint8_t> &active,
	                                         const std::vector<int> &nearest_obj,
	                                         const std::vector<scalar> &unsigned_dists,
	                                         const scalar dh) {
		if (nearest_obj.empty()) return;

		for (idtype i = 0; i < tree.size(); i++) {
			if (!active[i]) continue;
			if (_far_from_surface(unsigned_dists,
			                      i,
			                      static_cast<scalar>(tree[i].edge_length(tree.max_level)) * dh))
				continue;

			for (int dim = 0; dim < ND; dim++) {
				for (int sgn: {+1, -1}) {
					_for_each_neighbor(tree, i, dim, sgn, [&](idtype j, coor_t h) {
						if (active[j]) return;

						idtype obj_id = 0;
						if (j >= 0 && j < static_cast<idtype>(nearest_obj.size()))
							obj_id = nearest_obj[j];

						object.push_back({.inner  = i,
						                  .tag    = obj_id,
						                  .h      = h,
						                  .dir    = dir_of(dim, sgn),
						                  .normal = vect<ND>{}});    // normals are computed in mesh
					});
				}
			}
		}
	}

	template<int ND>
	void Faces<ND>::_detect_twoside_boundary(const tree_t &tree,
	                                         const std::vector<uint8_t> &active,
	                                         const std::vector<Object> &objs,
	                                         const std::vector<scalar> &unsigned_dists,
	                                         const vect_t &shift,
	                                         const scalar dh) {
		if (objs.empty()) return;

		// avoid duplicate (leaf_idx, dir) pairs
		auto key = [](idtype i, Dir dir) { return (static_cast<uint64_t>(i) << 8) | dir; };
		std::unordered_set<uint64_t> seen;
		seen.reserve(static_cast<size_t>(tree.size()) * ND);

		for (idtype i = 0; i < tree.size(); i++) {
			if (!active[i]) continue;
			if (_far_from_surface(unsigned_dists,
			                      i,
			                      static_cast<scalar>(tree[i].edge_length(tree.max_level)) * dh))
				continue;

			for (int dim = 0; dim < ND; dim++) {
				// only walk + dim side
				_for_each_neighbor(tree, i, dim, 1, [&](idtype j, coor_t h) {
					if (!active[j]) return;

					vect_t A = tree[i].center(tree.max_level) * dh + shift;
					vect_t B = tree[j].center(tree.max_level) * dh + shift;

					if (!unsigned_dists.empty()) {
						const scalar len = norm(B - A);
						if (unsigned_dists[i] > len || unsigned_dists[j] > len) return;
					}

					// loop over objects
					for (size_t k = 0; k < objs.size(); k++) {
						if (!objs[k].has_bc()) continue;
						// a hit at either cell center is not a body between them
						constexpr scalar AT_CENTRE = 1e-3;
						scalar t;
						bool hit = mesh::segment_intersect<ND>(objs[k], A, B, t);
						if (!hit || t < AT_CENTRE || t > 1.0 - AT_CENTRE) continue;

						const Dir dir_a = dir_of(dim, +1);    // +face on a
						const Dir dir_b = dir_of(dim, -1);    // -face on b
						if (seen.insert(key(i, dir_a)).second) {
							object.push_back({.inner  = i,
							                  .tag    = static_cast<idtype>(k),
							                  .h      = h,
							                  .dir    = dir_a,
							                  .normal = vect<ND>{},
							                  .thin   = true});
						}
						if (seen.insert(key(j, dir_b)).second) {
							object.push_back({.inner  = j,
							                  .tag    = static_cast<idtype>(k),
							                  .h      = h,
							                  .dir    = dir_b,
							                  .normal = vect<ND>{},
							                  .thin   = true});
						}
						break;    // // one object is enough to mark this face
					}
				});
			}
		}
	}

	// ---------------------------------------------------------------------------
	// visit(j, h) once per face shared with a neighbor in direction (dim, sgn):
	// one call (h = hi) for a same-level or coarser neighbor, one per finer one;
	// none at the domain boundary (no periodic wrap here).
	// ----------------------------------------------------------------------------
	template<int ND>
	template<typename Visit>
	void Faces<ND>::_for_each_neighbor(const tree_t &tree,
	                                   idtype leaf_idx, int dim, int sgn,
	                                   Visit &&visit) const {
		const node_t &leaf = tree[leaf_idx];
		const coor_t hi    = leaf.edge_length(tree.max_level);
		const coor_t L     = tree.extent[dim];

		// Bounds first, then probe.
		if (sgn > 0 && leaf.coord[dim] + hi >= L) return;
		if (sgn < 0 && leaf.coord[dim] == 0) return;

		// leaf occupies [coord[dim], coord[dim] + hi) along dim;
		// probe one step past the face to land inside the neighbor cell
		const coor_t probe = (sgn > 0) ? leaf.coord[dim] + hi
		                               : leaf.coord[dim] - 1;

		// a positive probe guarantees the target Morton code exceeds current leaf,
		// so that target containment leaf cannot lie before leaf_idx, speed-up search
		arrayI pt = leaf.coord;
		pt[dim]   = probe;
		idtype j  = (sgn > 0) ? tree.find_leaf_index(pt, leaf_idx)
		                      : tree.find_leaf_index(pt);

		// nothing at the corner: on a partial (halo-edge) tree the finer neighbors
		// may still be partly held; 2:1 balance means one probe each
		if (j < 0) {
			if (hi == 1) return;
			const coor_t half = hi / 2;
			pt[dim]           = leaf.coord[dim] + (sgn > 0 ? hi : -half);
			for (int f = 1; f < _num_faces(2); f++) {    // f = 0 is the corner just probed
				arrayI _pt    = pt;
				int remainder = f;
				for_each_codim<ND>(dim, [&](int d) {
					_pt[d]    += static_cast<coor_t>(remainder % 2) * half;
					remainder /= 2;
				});
				const idtype jj = (sgn > 0) ? tree.find_leaf_index(_pt, leaf_idx)
				                            : tree.find_leaf_index(_pt);
				if (jj >= 0 && tree[jj].edge_length(tree.max_level) == half) visit(jj, half);
			}
			return;
		}

		const coor_t hj = tree[j].edge_length(tree.max_level);

		if (hj >= hi) {
			// same-level or coarser neighbor — the whole face is one interface
			visit(j, hi);
		} else {
			// finer neighbor — walk all (hi/hj)^(ND-1) fine cells that tile the face
			const coor_t ratio = hi / hj;
			const int n_faces  = _num_faces(ratio);

			// anchor point: corner of the interface on the neighbor side
			pt[dim] = leaf.coord[dim] + (sgn > 0 ? hi : -hj);
			for (int f = 0; f < n_faces; f++) {
				// decode f as a mixed-radix index over the (ND-1) tangential dims
				arrayI _pt    = pt;
				int remainder = f;
				for_each_codim<ND>(dim, [&](int d) {
					_pt[d]    += static_cast<coor_t>(remainder % ratio) * hj;
					remainder /= static_cast<int>(ratio);
				});
				// the fine cells tiling the face all sit at or past the anchor,
				// so the same forward hint applies on the + side
				idtype jj = (sgn > 0) ? tree.find_leaf_index(_pt, leaf_idx)
				                      : tree.find_leaf_index(_pt);
				if (jj >= 0) visit(jj, hj);
			}
		}
	}

	template<int ND>
	int Faces<ND>::_num_faces(coor_t ratio) const noexcept {
		if constexpr (ND == 1) return 1;
		if constexpr (ND == 2) return static_cast<int>(ratio);
		return static_cast<int>(ratio * ratio);
	}

	template struct Faces<1>;
	template struct Faces<2>;
	template struct Faces<3>;
}    // namespace dacti::mesh