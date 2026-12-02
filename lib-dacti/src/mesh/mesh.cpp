#include <algorithm>
#include <chrono>
#include <spdlog/spdlog.h>

#include "mesh.hpp"
#include "parallel/slice.hpp"

namespace dacti {
	template<int ND>
	void Mesh<ND>::_build(bool is_uniform) {
		spdlog::info("Creating initial tree ...");

		// ----- several ranks: this rank's slice and its halo only ----------------
		if (comm.size > 1) {
			slice = std::make_shared<parallel::Slice<ND>>();
			if (is_uniform || !_has_refinement())
				slice->start_uniform(*this);
			else
				slice->start_refined(*this);
			spdlog::info("Final tree: {} leaves over {} ranks", num_leaves_global(), comm.size);
			return;
		}

		vecInt nearest_objs;
		vector signed_dists, unsigned_dists;

		if (is_uniform || !_has_refinement()) {
			// uniform mesh
			tree.refine_uniform();
		} else {
			// refine around the objects and inside the regions
			for (int l = 0; l < tree.max_level; l++) {
				if (!refine_start()) break;
				spdlog::info("Level {}: {} leaves", l + 1, tree.size());
			}
			balance();
		}

		compute_signed_distance(nearest_objs, signed_dists, unsigned_dists);
		compute_inactive_leaves(nearest_objs, signed_dists);
		faces.build(tree, active, objs, nearest_objs, unsigned_dists, periodic, corner, h_min, quadratic_wall);
		compute_boundary_normal(nearest_objs);
		compute_boundary_leaves();
		compute_gradient_weight();

		spdlog::info("Final tree: {} leaves, {} active", tree.size(), num_active_leaves());
	}

	// ----- everything the tree determines, recomputed for the current tree -------
	// Called after an adapt or a repartition.
	// -----------------------------------------------------------------------------
	template<int ND>
	void Mesh<ND>::rebuild() {
		if (objs.empty()) {
			faces.build_domain_interior(tree, active, periodic, quadratic_wall);
			compute_boundary_leaves();
			faces.drop_outer_halo(ghost_layer);
			compute_gradient_weight();
			return;
		}

		vecInt nearest_objs;
		vector signed_dists, unsigned_dists;

		using clock = std::chrono::steady_clock;

		auto lap = [last = clock::now()](double &into) mutable {
			const auto now  = clock::now();
			into           += std::chrono::duration<double>(now - last).count();
			last            = now;
		};

		compute_signed_distance(nearest_objs, signed_dists, unsigned_dists);
		compute_inactive_leaves(nearest_objs, signed_dists);
		lap(rebuild_cost.distance);
		faces.build(tree, active, objs, nearest_objs, unsigned_dists, periodic, corner, h_min, quadratic_wall);
		lap(rebuild_cost.faces);
		compute_boundary_normal(nearest_objs);
		lap(rebuild_cost.normal);
		compute_boundary_leaves();
		faces.drop_outer_halo(ghost_layer);
		compute_gradient_weight();
		object_faces.assign(static_cast<size_t>(tree.size()), 0);
		for (const auto &bf: faces.object)
			if (object_faces[bf.inner] < 255) object_faces[bf.inner]++;
		lap(rebuild_cost.rest);
		rebuild_cost.rebuilds++;
	}

	// ----- one level of the starting refinement ---------------------------------
	// Splits leaves within one cell width of a surface or reaching into a finer
	// region; returns whether anything split. Per-cell tests, so distributed
	// slices build the serial tree.
	// -----------------------------------------------------------------------------
	template<int ND>
	bool Mesh<ND>::refine_start() {
		if (!_has_refinement()) return false;

		vecInt nearest_objs;
		vector signed_dists, unsigned_dists;
		compute_signed_distance(nearest_objs, signed_dists, unsigned_dists);

		const auto near_object = [&](idtype i) {
			return !objs.empty() && std::abs(signed_dists[i]) < cell_size(i);
		};

		std::vector<int8_t> level_change(static_cast<size_t>(tree.size()), 0);
		bool split = false;

		for (idtype i = 0; i < tree.size(); i++) {
			if (tree[i].level >= tree.max_level) continue;
			if (!near_object(i) && !_in_finer_region(i)) continue;
			level_change[i] = +1;
			split           = true;
		}

		const auto ignore = [](idtype) {};
		tree.mutate(level_change, ignore, ignore, ignore);
		return split;
	}

	// ----- whether a leaf reaches into a region finer than it ---------------------
	// Probed at descendant centers at the region's level, at most
	// region_sample_depth levels down.
	// -----------------------------------------------------------------------------
	template<int ND>
	bool Mesh<ND>::_in_finer_region(idtype i) const {
		const node_t &leaf = tree[i];
		const scalar h     = cell_size(leaf);
		const vect_t c     = cell_center(leaf);

		for (const auto &region: regions) {
			if (leaf.level >= region.level) continue;

			const int n      = 1 << std::min(region.level - leaf.level, region_sample_depth);
			const scalar sub = h / static_cast<scalar>(n);

			long count = 1;
			for (int d = 0; d < ND; d++) count *= n;

			for (long k = 0; k < count; k++) {
				vect_t x = c;
				long rem = k;
				for (int d = 0; d < ND; d++) {
					x[d] += (static_cast<scalar>(rem % n) + 0.5) * sub - 0.5 * h;
					rem  /= n;
				}
				if (region.inside(x)) return true;
			}
		}
		return false;
	}

	// ----- 2:1 balance across faces ----------------------------------------------
	template<int ND>
	bool Mesh<ND>::mark_unbalanced(std::vector<int8_t> &split) const {
		split.assign(static_cast<size_t>(tree.size()), 0);

		bool any = false;
		for (;;) {
			bool changed = false;
			for (idtype i = 0; i < tree.size(); i++) {
				if (split[i] || !is_owned(i)) continue;
				if (tree[i].level >= tree.max_level - 1) continue;    // nothing can be two levels finer
				if (_has_finer_neighbor(i, split)) {
					split[i] = 1;
					changed  = true;
				}
			}
			if (slice) slice->exchange(comm, split);
			if (!comm.any(changed)) break;
			any = true;
		}
		return any;
	}

	template<int ND>
	void Mesh<ND>::balance() {
		assert(!slice && "balance() splits in place; a distributed mesh balances in Slice::start_refined");
		const auto ignore = [](idtype) {};

		std::vector<int8_t> split;
		while (mark_unbalanced(split)) {
			tree.mutate(split, ignore, ignore, ignore);
			spdlog::info("2:1 balance: {} leaves", tree.size());
		}
	}

	// ----- distance from every cell center to the nearest surface ----------------
	template<int ND>
	void Mesh<ND>::compute_signed_distance(vecInt &nearest_objs, vector &signed_dists,
	                                       vector &unsigned_dists) {
		if (objs.empty()) return;

		nearest_objs.assign(tree.size(), 0);
		signed_dists.assign(tree.size(), MAX_VAL);
		unsigned_dists.assign(tree.size(), MAX_VAL);

		// the cells worth a query, per object: those asked about before have
		// their answer (SurfaceCache), the others are packed for one batched call
		auto &known = surface_cache.distance;
		known.resize(objs.size());
		const uint32_t now = ++surface_cache.rebuild;

		std::vector<std::vector<idtype>> in_band_id(objs.size());
		std::vector<std::vector<scalar>> in_band_sd(objs.size());
		std::vector<std::vector<vect_t>> asked(objs.size());
		std::vector<std::vector<size_t>> asked_at(objs.size());    // position in in_band_sd

		// One pass over the mesh, all objects at once.
		for (idtype i = 0; i < tree.size(); i++) {
			const vect_t c    = cell_center(tree[i]);
			const scalar band = mesh::SURFACE_BAND * cell_size(i);

			for (size_t k = 0; k < objs.size(); k++) {
				if (objs[k].bounds.template distance2<ND>(c) > band * band)
					continue;

				const auto it = known[k].find(tree[i]);
				in_band_id[k].push_back(i);
				if (it != known[k].end()) {
					it->second.seen = now;
					in_band_sd[k].push_back(it->second.sd);
				} else if (scalar bound; _far_by_kin(known[k], i, bound)) {
					in_band_sd[k].push_back(bound);
					rebuild_cost.cells_inferred++;
				} else {
					in_band_sd[k].push_back(0.0);
					asked[k].push_back(c);
					asked_at[k].push_back(in_band_sd[k].size() - 1);
				}
			}
		}

		// one batched call per object, over what is new in its band
		vector sd_asked;
		for (size_t k = 0; k < objs.size(); k++) {
			if (!asked[k].empty()) mesh::signed_distance<ND>(objs[k], asked[k], sd_asked);
			rebuild_cost.cells_asked += static_cast<long>(asked[k].size());
			for (size_t n = 0; n < asked[k].size(); n++) in_band_sd[k][asked_at[k][n]] = sd_asked[n];

			for (size_t n = 0; n < in_band_id[k].size(); n++) {
				const idtype i  = in_band_id[k][n];
				const scalar sd = in_band_sd[k][n];
				known[k].try_emplace(tree[i], typename SurfaceCache::Distance{sd, now});    // the cells new to this rank

				if (sd < signed_dists[i]) {
					signed_dists[i] = sd;
					nearest_objs[i] = static_cast<int>(k);
				}
				if (objs[k].has_bc())
					unsigned_dists[i] = std::min(unsigned_dists[i], std::abs(sd));
			}

			// periodically forget cells not seen since the last sweep, except
			// inside the body or its frozen zone (mesh::BODY_ZONE)
			constexpr uint32_t SWEEP_EVERY = 64;
			if (now % SWEEP_EVERY == 0)
				std::erase_if(known[k], [&](const auto &entry) {
					return now - entry.second.seen >= SWEEP_EVERY && entry.second.sd >= mesh::BODY_ZONE * h_min;
				});
		}

		// the zone the bodies freeze; a bound (_far_by_kin) is always outside it
		near_body.assign(static_cast<size_t>(tree.size()), 0);
		for (idtype i = 0; i < tree.size(); i++)
			near_body[i] = unsigned_dists[i] < mesh::BODY_ZONE * h_min;
	}

	// ----- far from the surface, by what its parent or children were ------------
	// A known parent's or child's distance minus the center offset bounds a new
	// cell's distance from below. Past FAR_CELLS widths and BODY_ZONE, the bound
	// stands in for the distance: every test using it answers the same.
	// -----------------------------------------------------------------------------
	template<int ND>
	bool Mesh<ND>::_far_by_kin(const typename SurfaceCache::distance_map &known, idtype i, scalar &bound) const {
		constexpr scalar FAR_CELLS = 3.0;
		constexpr scalar SLACK     = 1.0 + 1e-9;    // rounding in the offset

		const node_t &leaf = tree[i];
		const scalar h     = cell_size(i);
		const scalar diag  = std::sqrt(static_cast<scalar>(ND)) * SLACK;

		scalar best = 0.0, sign = 1.0;
		const auto take = [&](const node_t &kin, scalar offset) {
			const auto it = known.find(kin);
			if (it == known.end()) return;
			const scalar d = std::abs(it->second.sd) - offset;
			if (d > best) best = d, sign = it->second.sd < 0.0 ? -1.0 : 1.0;
		};

		if (leaf.level > 0) take(leaf.parent(tree.max_level), 0.5 * diag * h);
		if (leaf.level < tree.max_level)
			for (const node_t &child: leaf.children(tree.max_level)) take(child, 0.25 * diag * h);

		if (best <= std::max(FAR_CELLS * h, mesh::BODY_ZONE * h_min)) return false;
		bound = sign * best;
		return true;
	}

	template<int ND>
	void Mesh<ND>::compute_inactive_leaves(vecInt &nearest_objs, vector &signed_dists) {
		active.assign(static_cast<size_t>(tree.size()), 1);

		if (objs.empty()) return;

		// everything defaults to active above, so only the solid cells are written
		for (idtype i = 0; i < tree.size(); i++) {
			if (signed_dists[i] < 0.0) {
				const auto &obj = objs[nearest_objs[i]];
				// cell inside a non-BC object stay active
				active[i] = obj.has_bc() ? 0 : 1;
			}
		}
	}

	template<int ND>
	void Mesh<ND>::compute_boundary_normal(vecInt &nearest_objs) {
		image_wanted.clear();
		image_wanted_by.clear();
		if (objs.empty()) return;

		// ----- what is known of each face already (SurfaceCache) ---------------
		// keyed by cell, direction and size; only new keys are asked below
		// ---------------------------------------------------------------------
		using FaceKey    = typename SurfaceCache::FaceKey;
		using FaceAnswer = typename SurfaceCache::FaceAnswer;
		auto &known      = surface_cache.face;

		std::vector<FaceAnswer *> answer(static_cast<size_t>(faces.object.size()), nullptr);
		std::vector<uint8_t> is_new(static_cast<size_t>(faces.object.size()), 0);    // the face that asks for a new answer
		for (idtype i = 0; i < static_cast<idtype>(faces.object.size()); i++) {
			const auto &bf    = faces.object[i];
			const FaceKey key = {tree[bf.inner], static_cast<int>(bf.dir), bf.h};

			const auto [slot, inserted] = known.try_emplace(key);
			if (inserted) is_new[i] = 1, rebuild_cost.faces_asked++;
			answer[i] = &slot->second;    // stable: the map does not move its elements
		}

		// ----- the fluid part of every new object face -----------------------
		// 3 samples per tangential direction; one batched query per object
		// ---------------------------------------------------------------------
		constexpr int NS = ND == 1 ? 1 : (ND == 2 ? 3 : 9);
		std::vector<std::vector<vect_t>> samples(objs.size());
		std::vector<std::vector<idtype>> sample_face(objs.size());

		for (idtype i = 0; i < static_cast<idtype>(faces.object.size()); i++) {
			if (!is_new[i]) continue;
			const auto &bf      = faces.object[i];
			const size_t k      = static_cast<size_t>(nearest_objs[bf.inner]);
			const vect_t x_face = face_center(bf);
			const scalar third  = static_cast<scalar>(bf.h) * h_min / 3.0;
			for (int s = 0; s < NS; s++) {
				vect_t x = x_face;
				int rem  = s;
				for_each_codim<ND>(bf.dim(), [&](int d) {
					x[d] += static_cast<scalar>(rem % 3 - 1) * third;
					rem  /= 3;
				});
				samples[k].push_back(x);
				sample_face[k].push_back(i);
			}
		}

		vector sd;
		for (size_t k = 0; k < objs.size(); k++) {
			if (samples[k].empty()) continue;
			mesh::signed_distance<ND>(objs[k], samples[k], sd);
			for (size_t s = 0; s < sample_face[k].size(); s++)
				if (sd[s] > 0.0) answer[sample_face[k][s]]->fluid_fraction += 1.0 / NS;
		}

		for (idtype i = 0; i < static_cast<idtype>(faces.object.size()); i++) {
			auto &bf        = faces.object[i];
			const auto &obj = objs[nearest_objs[bf.inner]];
			FaceAnswer &ans = *answer[i];

			if (is_new[i]) {
				vect_t closest, normal;
				mesh::closest_point<ND>(obj, face_center(bf), closest, normal);

				// ----- the wall this face stands for -----------------------------
				// by a sharp edge the closest point may be on the wrong side; use
				// the surface crossed between the two cells instead
				// -----------------------------------------------------------------
				{
					const vect_t x_inner  = cell_center(bf.inner);
					vect_t x_across       = x_inner, n_across;
					x_across[bf.dim()]   += bf.sgn() * static_cast<scalar>(bf.h) * h_min;
					scalar s;
					if (mesh::segment_intersect<ND>(obj, x_inner, x_across, s, &n_across) &&
					    std::abs(inner(normal, n_across)) < 0.5 * norm(normal) * norm(n_across)) {
						normal  = n_across;
						closest = x_inner + s * (x_across - x_inner);
					}
				}

				normal = normal / norm(normal);

				// orient the normal to point into the fluid (toward the inner cell),
				// independent of the surface-mesh winding
				const vect_t to_fluid = cell_center(bf.inner) - closest;
				if (inner(normal, to_fluid) < 0)
					normal = -1.0 * normal;

				ans.normal  = normal;
				ans.closest = closest;
			}

			bf.fluid_fraction     = ans.fluid_fraction;
			bf.normal             = ans.normal;
			const vect_t &closest = ans.closest;

			// ----- find image of the solid-side point ----------------------------
			bf.image = -1;
			if (bf.fluid_fraction >= 1.0) continue;

			vect_t x_solid     = face_center(bf);
			x_solid[bf.dim()] += bf.sgn() * 0.5 * static_cast<scalar>(bf.h) * h_min;

			const scalar d = inner(x_solid - closest, bf.normal);    // < 0: behind the wall
			if (d >= 0.0) continue;

			const scalar h_face  = static_cast<scalar>(bf.h) * h_min;
			const vect_t x_inner = cell_center(bf.inner);
			const auto candidate = [&](int k) { return vect_t(x_solid - (2.0 * d - 0.5 * k * h_face) * bf.normal); };
			const auto want_from = [&](int k) {
				if (!is_owned(bf.inner)) return;
				for (; k <= 4; k++)
					if (!is_outside_domain(candidate(k))) {
						image_wanted.push_back(candidate(k));
						image_wanted_by.push_back(tree[bf.inner]);
					}
			};

			// what the surface says of candidate k: asked once, when first reached
			const auto verdict = [&](int k, const vect_t &x_image) {
				if (ans.image[k] == 0) {
					scalar s_hit;
					if (mesh::signed_distance<ND>(obj, x_image) < 0.25 * h_face)
						ans.image[k] = 1;
					else
						ans.image[k] = mesh::segment_intersect<ND>(obj, x_inner, x_image, s_hit) ? 2 : 3;
				}
				return ans.image[k];
			};

			static_assert(FaceAnswer::N_IMAGE == 5, "the candidates below are 0 to 4");

			for (int k = 0; k <= 4; k++) {
				const vect_t x_image = candidate(k);
				if (is_outside_domain(x_image)) break;
				const idtype host = find_leaf_index(x_image);
				if (host < 0) {
					if (is_distributed()) want_from(k);
					break;
				}
				if (!active[host]) continue;
				const int8_t v = verdict(k, x_image);
				if (v == 1) continue;
				if (v == 2) break;
				if (!is_owned_or_inner(host)) {
					want_from(k);
					break;
				}
				bf.image   = host;
				bf.x_image = x_image;
				break;
			}
		}
	}

	template<int ND>
	void Mesh<ND>::compute_boundary_leaves() {
		// one face per cell; a cell owning both kinds keeps its object face (the
		// last of each run, after a stable sort of domain then object faces)
		std::vector<mesh::BoundaryFace<ND>> all;
		all.reserve(faces.domain.size() + faces.object.size());
		all.insert(all.end(), faces.domain.begin(), faces.domain.end());
		all.insert(all.end(), faces.object.begin(), faces.object.end());

		std::stable_sort(all.begin(),
		                 all.end(),
		                 [](const auto &a, const auto &b) { return a.inner < b.inner; });

		auto &bl = boundary_leaves;
		bl.cell.clear();
		bl.face.clear();
		bl.center.clear();
		bl.cell.reserve(all.size());
		bl.face.reserve(all.size());
		bl.center.reserve(all.size());

		for (size_t k = 0; k < all.size();) {
			size_t last = k;
			while (last + 1 < all.size() && all[last + 1].inner == all[k].inner) last++;

			bl.cell.push_back(all[last].inner);
			bl.face.push_back(all[last]);
			bl.center.push_back(face_center(all[last]));
			k = last + 1;
		}
	}

	template<int ND>
	idtype Mesh<ND>::closest_boundary_index(const vect_t &x) const {
		const idtype leaf = find_leaf_index(x);
		if (leaf >= 0 && boundary_leaves.contains(leaf))
			return leaf;

		idtype nearest_cell = -1;
		scalar nearest_dist = MAX_VAL;
		for (idtype k = 0; k < boundary_leaves.size(); k++) {
			const scalar dist = norm2(x - boundary_leaves.center[k]);
			if (dist < nearest_dist) {
				nearest_dist = dist;
				nearest_cell = boundary_leaves.cell[k];
			}
		}
		return nearest_cell;
	}

	template<int ND>
	void Mesh<ND>::compute_gradient_weight() {
		const idtype NC = tree.size();

		faces.weight.inside.resize(faces.inside.size());
		faces.weight.domain.resize(faces.domain.size());
		faces.weight.object.resize(faces.object.size());

		// ----- Upper triangular matrix -------------------
		// stored in row major order
		//	ND=1: [r00]
		//	ND=2: [r00, r01, r11]
		//	ND=3: [r00, r01, r02, r11, r12, r22]
		// -------------------------------------------------
		struct UppTriMatrix {
			std::array<scalar, ND *(ND + 1) / 2> r{};
			scalar &operator()(int i, int j) {
				int offset = 0;
				for (int k = 0; k < i; k++) offset += (ND - k);
				return r[offset + (j - i)];
			}
		};
		std::vector<UppTriMatrix> R(static_cast<size_t>(NC));

		// ----- Compute the upper triangular matrix R -----
		auto scatter_add = [&](const vect_t &delta, idtype ic) {
			for (int i = 0; i < ND; i++)
				for (int j = i; j < ND; j++)
					R[ic](i, j) += delta[i] * delta[j] / norm2(delta);
		};
		for (const auto &f: faces.inside) {
			vect_t delta = cell_offset(f);
			scatter_add(delta, f.L);
			scatter_add(delta, f.R);
		}
		for (const auto &bf: faces.domain)
			scatter_add(cell_offset(bf), bf.inner);
		for (const auto &bf: faces.object)
			scatter_add(cell_offset(bf), bf.inner);

		// outer ghosts are rank-deficient after drop_outer and never read: zero
		// weights, not NaN
		for (idtype ic = 0; ic < NC; ic++) {
			if (!active[ic] || !is_owned_or_inner(ic)) continue;
			UppTriMatrix &r = R[ic];

			r(0, 0) = std::sqrt(r(0, 0));
			if constexpr (ND >= 2) {
				r(0, 1) = r(0, 1) / r(0, 0);
				r(1, 1) = std::sqrt(r(1, 1) - r(0, 1) * r(0, 1));
			}
			if constexpr (ND == 3) {
				r(0, 2) = r(0, 2) / r(0, 0);
				r(1, 2) = (r(1, 2) - r(0, 1) * r(0, 2)) / r(1, 1);
				r(2, 2) = std::sqrt(r(2, 2) - (r(0, 2) * r(0, 2) + r(1, 2) * r(1, 2)));
			}
		}

		// ----- compute vector of weights w_ij ------------
		auto compute_weight = [&](const vect_t &delta, idtype ic) {
			vect_t weight{};
			vect_t alpha{};
			if (!is_owned_or_inner(ic)) return weight;

			UppTriMatrix &r = R[ic];

			alpha[0]   = delta[0] / (r(0, 0) * r(0, 0));
			weight[0] += alpha[0];
			if constexpr (ND >= 2) {
				alpha[1]   = (delta[1] - r(0, 1) / r(0, 0) * delta[0]) / (r(1, 1) * r(1, 1));
				weight[0] += -r(0, 1) / r(0, 0) * alpha[1];
				weight[1] += alpha[1];
			}
			if constexpr (ND == 3) {
				scalar beta = (r(0, 1) * r(1, 2) - r(0, 2) * r(1, 1)) / (r(0, 0) * r(1, 1));

				alpha[2]   = (delta[2] - r(1, 2) / r(1, 1) * delta[1] + beta * delta[0]) / (r(2, 2) * r(2, 2));
				weight[0] += beta * alpha[2];
				weight[1] += -r(1, 2) / r(1, 1) * alpha[2];
				weight[2] += alpha[2];
			}
			return weight / norm2(delta);
		};

		for (idtype i = 0; i < static_cast<idtype>(faces.inside.size()); i++) {
			auto &f                  = faces.inside[i];
			vect_t delta             = cell_offset(f);
			faces.weight.inside[i].L = compute_weight(delta, f.L);
			faces.weight.inside[i].R = compute_weight(vect_t{} - delta, f.R);
		}
		for (idtype i = 0; i < static_cast<idtype>(faces.domain.size()); i++) {
			auto &bf               = faces.domain[i];
			vect_t delta           = cell_offset(bf);
			faces.weight.domain[i] = compute_weight(delta, bf.inner);
		}
		for (idtype i = 0; i < static_cast<idtype>(faces.object.size()); i++) {
			auto &bf               = faces.object[i];
			vect_t delta           = cell_offset(bf);
			faces.weight.object[i] = compute_weight(delta, bf.inner);
		}
	}

	// a finer cell than half of i touching one of its faces owns one of the
	// 2^(ND-1) corners of that face's quarters, so those corners are probed
	template<int ND>
	bool Mesh<ND>::_has_finer_neighbor(idtype i, const std::vector<int8_t> &split) const {
		const node_t &leaf = tree[i];
		const coor_t h     = leaf.edge_length(tree.max_level);
		const coor_t half  = h / 2;

		for (int dim = 0; dim < ND; dim++) {
			for (const int sgn: {-1, +1}) {
				arrayI pt = leaf.coord;
				if (sgn > 0) {
					if (leaf.coord[dim] + h >= tree.extent[dim]) {
						if (!periodic[dim]) continue;
						pt[dim] = 0;
					} else {
						pt[dim] = leaf.coord[dim] + h;
					}
				} else {
					if (leaf.coord[dim] == 0) {
						if (!periodic[dim]) continue;
						pt[dim] = tree.extent[dim] - 1;
					} else {
						pt[dim] = leaf.coord[dim] - 1;
					}
				}

				for (int f = 0; f < (1 << (ND - 1)); f++) {
					arrayI q = pt;
					int bit  = 0;
					for_each_codim<ND>(dim, [&](int d) {
						if (f & (1 << bit)) q[d] += half;
						bit++;
					});
					const idtype j = tree.find_leaf_index(q);
					if (j < 0) continue;
					if (tree[j].level + split[j] >= leaf.level + 2) return true;
				}
			}
		}
		return false;
	}

	template<int ND>
	mesh::FaceView<ND> Mesh<ND>::face_view() const noexcept {
		return mesh::FaceView<ND>{
		    .inside = faces.inside,
		    .domain = faces.domain,
		    .object = faces.object,
		    .weight = {.inside = faces.weight.inside,
		               .domain = faces.weight.domain,
		               .object = faces.weight.object}};
	}

	template<int ND>
	idtype Mesh<ND>::num_active_leaves() const {
		idtype n_active_leaves = 0;
		for (idtype i = 0; i < tree.size(); i++) {
			if (active[i])
				n_active_leaves++;
		}
		return n_active_leaves;
	}

	template<int ND>
	long Mesh<ND>::num_leaves_global() const {
		long n = 0;
		for (idtype i = 0; i < tree.size(); i++)
			if (is_owned(i)) n++;
		return comm.sum(n);
	}

	template<int ND>
	idtype Mesh<ND>::find_leaf_index(const vect_t &x) const noexcept {
		arrayI coord = to_int_coord(x);
		idtype idx   = tree.find_leaf_index(coord);
		return idx;
	}

	template<int ND>
	std::array<tree::coor_t, ND> Mesh<ND>::to_int_coord(const vect_t &x) const noexcept {
		arrayI coord;
		for (int d = 0; d < ND; ++d)
			coord[d] = static_cast<coor_t>((x[d] - corner[d]) / h_min);
		return coord;
	}

	template<int ND>
	bool Mesh<ND>::is_outside_domain(const vect_t &x) const {
		for (int d = 0; d < ND; ++d)
			if (x[d] < extent[d][0] || x[d] > extent[d][1])
				return true;
		return false;
	}

	template struct Mesh<1>;
	template struct Mesh<2>;
	template struct Mesh<3>;
}    // namespace dacti