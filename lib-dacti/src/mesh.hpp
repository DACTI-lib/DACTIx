#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "mesh/face.hpp"
#include "mesh/object.hpp"
#include "parallel/layers.hpp"
#include "parallel/mpi.hpp"

namespace dacti::parallel {
	template<int ND>
	struct Slice;    // parallel/slice.hpp
}

namespace dacti {

	// ----- BoundaryLeaves --------------------------------------------------------
	// The cells owning at least one domain or object face, keyed by cell id.
	// -----------------------------------------------------------------------------
	template<int ND>
	struct BoundaryLeaves {
		std::vector<idtype> cell;                    // ascending; the search key
		std::vector<mesh::BoundaryFace<ND>> face;    // parallel to cell
		std::vector<vect<ND>> center;                // parallel; cached face_center(face[i])

		idtype size() const noexcept { return static_cast<idtype>(cell.size()); }
		bool empty() const noexcept { return cell.empty(); }

		// position of cell c in the arrays, or -1 if c owns no boundary face
		idtype find(idtype c) const noexcept {
			const auto it = std::lower_bound(cell.begin(), cell.end(), c);
			if (it == cell.end() || *it != c) return -1;
			return static_cast<idtype>(it - cell.begin());
		}

		bool contains(idtype c) const noexcept { return find(c) >= 0; }

		const mesh::BoundaryFace<ND> &face_at(idtype c) const {
			const idtype k = find(c);
			assert(k >= 0 && "no boundary face for this cell");
			return face[static_cast<size_t>(k)];
		}
	};

	// ===== RefineRegion ==========================================================
	// A region of the starting mesh held at `level` or finer (0: a root cube,
	// max_level: the finest cell)
	// =============================================================================
	template<int ND>
	struct RefineRegion {
		std::function<bool(const vect<ND> &)> inside;
		int level;
	};

	// ----- mesh ------------------------------------------------------------------
	// Support rectangular domain with side lengths in powers-of-two ratios
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Mesh {
		using coor_t = tree::coor_t;
		using node_t = tree::Node<ND>;
		using hash_t = node_t::Hash;
		using vecInt = std::vector<int>;
		using vect_t = vect<ND>;
		using arrayI = std::array<coor_t, ND>;

		// ----- key members -------------------------------------------------------
		tree::Tree<ND> tree;
		mesh::Faces<ND> faces;
		std::vector<mesh::Object> objs;
		std::vector<RefineRegion<ND>> regions;    // regions the starting mesh is refined in

		// how many levels below itself a cell is probed for a region: a region
		// wider than 2^-depth of the coarsest cell holding it is always found
		int region_sample_depth = 4;
		std::vector<uint8_t> active;         // per-cell active flag
		std::vector<uint8_t> ghost_layer;    // per-cell, 0: owned; 1: inner ghost; 2: outer ghost

		// per-cell: within BODY_ZONE finest cells of a body's surface, where an
		// adapt only ever splits (mesh/object.hpp); empty without a body
		std::vector<uint8_t> near_body;

		// per-cell: how many object faces the cell has (leaf_work); empty without a body
		std::vector<uint8_t> object_faces;

		// image points of owned cut object faces that this rank cannot read: off
		// its local tree or in the outer ghost layer
		std::vector<vect_t> image_wanted;
		std::vector<node_t> image_wanted_by;    // the cell of the face that wants each

		BoundaryLeaves<ND> boundary_leaves;

		// ----- what the surfaces answered, kept from one rebuild to the next ------
		// Per-cell distances and per-face surface answers (fluid fraction, normal,
		// image point), keyed by cell, so a rebuild asks only about new cells
		// (and not those _far_by_kin). Bit-identical to asking afresh.
		// Cleared by add_object; clear it by hand after changing `objs` in place.
		// -------------------------------------------------------------------------
		struct SurfaceCache {
			struct FaceKey {
				node_t leaf;
				int dir;
				coor_t h;
				bool operator==(const FaceKey &o) const noexcept { return leaf == o.leaf && dir == o.dir && h == o.h; }
			};
			struct FaceKeyHash {
				size_t operator()(const FaceKey &k) const noexcept {
					return k.leaf.hash() ^ (static_cast<size_t>(k.dir) * 0x85ebca6bu) ^ (static_cast<size_t>(k.h) * 0xc2b2ae35u);
				}
			};
			struct FaceAnswer {
				static constexpr int N_IMAGE = 5;    // image candidates tried along the normal

				scalar fluid_fraction = 0.0;
				vect_t normal{}, closest{};
				// per candidate: 0 not asked, 1 too close to the surface, 2 behind it, 3 clear
				std::array<int8_t, N_IMAGE> image{};
			};

			// a cell's signed distance, exact or a bound from below (_far_by_kin),
			// and the rebuild that last met the cell
			struct Distance {
				scalar sd     = 0.0;
				uint32_t seen = 0;
			};
			using distance_map = std::unordered_map<node_t, Distance, typename node_t::Hash>;

			std::vector<distance_map> distance;    // per object
			std::unordered_map<FaceKey, FaceAnswer, FaceKeyHash> face;
			uint32_t rebuild = 0;    // counts the rebuilds, for Distance::seen

			void clear() {
				distance.clear();
				face.clear();
			}
		} surface_cache;

		// ----- metadata ----------------------------------------------------------
		const scalar h_min;                              // side length of the finest cell
		const vect_t corner;                             // bottom left corner
		const vect_t length;                             // domain side length
		const vect_t origin;                             // domain origin
		std::array<std::array<scalar, 2>, ND> extent;    // domain extent
		std::array<bool, ND> periodic;

		bool quadratic_wall = true;    // link second wall cells if true

		// ----- the ranks the mesh is split across --------------------------------
		// comm: every rank holding a part of this mesh; slice: partition and halo,
		// made by build() on more than one rank, null otherwise
		// -------------------------------------------------------------------------
		parallel::MPIComm comm;
		std::shared_ptr<parallel::Slice<ND>> slice;

		int halo_layers = parallel::NUM_SOLVER_HALO;

		// ----- constructor and setter --------------------------------------------
		// Pass the session's comm to distribute the mesh; without it, serial.
		// -------------------------------------------------------------------------
		Mesh(int max_level, const vect_t &lengths, const parallel::MPIComm &comm = {}) :
		    tree(max_level, _root_bits(lengths)),
		    h_min(_shortest(lengths) / static_cast<scalar>(1u << max_level)),
		    corner(_scaled(lengths, -0.5)),
		    length(lengths),
		    origin{},
		    comm(comm) {
			for (int dim = 0; dim < ND; dim++) {
				extent[dim]   = {-0.5 * lengths[dim], 0.5 * lengths[dim]};
				periodic[dim] = false;
			}
		}

		// square domain
		Mesh(int max_level, scalar L, const parallel::MPIComm &comm = {}) :
		    Mesh(max_level, array_fill<ND>(L), comm) {}

		// ----- geometry helpers, for the constructor's init list -----------------
		static scalar _shortest(const vect_t &lengths) {
			scalar s = lengths[0];
			for (int d = 1; d < ND; d++) s = std::min(s, lengths[d]);
			if (!(s > 0.0)) throw std::invalid_argument("domain side lengths must be positive");
			return s;
		}

		static vect_t _scaled(const vect_t &lengths, scalar f) {
			vect_t out{};
			for (int d = 0; d < ND; d++) out[d] = f * lengths[d];
			return out;
		}

		static std::array<int, ND> _root_bits(const vect_t &lengths) {
			const scalar s = _shortest(lengths);

			std::array<int, ND> bits{};
			for (int d = 0; d < ND; d++) {
				const scalar ratio = lengths[d] / s;
				const scalar exact = std::log2(ratio);
				bits[d]            = static_cast<int>(std::lround(exact));

				if (std::abs(exact - static_cast<scalar>(bits[d])) > 1e-9)
					throw std::invalid_argument(
					    "domain side lengths must be in power-of-two ratios, got a ratio of " +
					    std::to_string(ratio));
			}
			return bits;
		}

		// returns the object's id, the index Solver::set_object_bc takes
		int add_object(mesh::Object obj) {
			objs.push_back(std::move(obj));
			surface_cache.clear();
			return static_cast<int>(objs.size()) - 1;
		}

		// ----- a region the starting mesh is refined in --------------------------
		void add_refine_region(std::function<bool(const vect_t &)> inside, int level = -1) {
			if (level < 0) level = tree.max_level;
			if (level > tree.max_level)
				throw std::invalid_argument("refinement region level exceeds the mesh max_level");
			if (!inside) throw std::invalid_argument("refinement region needs a function");
			regions.push_back({.inside = std::move(inside), .level = level});
		}
		void set_periodic(Dim dim, bool is_periodic) { periodic[dim] = is_periodic; }
		void set_quadratic_wall(bool on) { quadratic_wall = on; }

		// ----- mesh builders -----------------------------------------------------
		// build: refined toward objects and regions (uniform without either);
		// build_uniform: every cell at the finest level. Distributed: only this
		// rank's slice and halo.
		// -------------------------------------------------------------------------
		void build() { _build(false); }
		void build_uniform() { _build(true); }
		void _build(bool is_uniform);
		void rebuild();

		// accumulated rebuild cost of this rank, and surface queries made
		struct RebuildCost {
			double distance = 0.0, faces = 0.0, normal = 0.0, rest = 0.0;    // seconds
			long rebuilds = 0, cells_asked = 0, cells_inferred = 0, faces_asked = 0;
		} rebuild_cost;
		bool refine_start();
		bool mark_unbalanced(std::vector<int8_t> &split) const;    // collective when distributed
		void balance();                                            // serial

		void compute_signed_distance(vecInt &nearest_objs, vector &signed_dists,
		                             vector &unsigned_dists);
		void compute_inactive_leaves(vecInt &nearest_objs, vector &signed_dists);
		bool _far_by_kin(const typename SurfaceCache::distance_map &known, idtype i, scalar &bound) const;
		void compute_boundary_normal(vecInt &nearest_objs);
		void compute_boundary_leaves();
		void compute_gradient_weight();

		// ----- face viewer -------------------------------------------------------
		mesh::FaceView<ND> face_view() const noexcept;

		// ----- utility -----------------------------------------------------------
		bool is_outside_domain(const vect_t &x) const;
		bool is_active(idtype i) const noexcept { return active[i] != 0; }

		idtype num_active_leaves() const;
		idtype find_leaf_index(const vect_t &x) const noexcept;
		idtype closest_boundary_index(const vect_t &x) const;
		arrayI to_int_coord(const vect_t &x) const noexcept;
		scalar cell_size(const idtype i) const noexcept;
		scalar cell_size(const node_t &leaf) const noexcept;
		scalar cell_volume(const idtype i) const noexcept;
		vect_t cell_center(const idtype i) const noexcept;
		vect_t cell_center(const node_t &leaf) const noexcept;
		vect_t cell_offset(const mesh::InteriorFace &face) const noexcept;
		vect_t cell_offset(const mesh::BoundaryFace<ND> &face) const noexcept;
		vect_t face_center(const mesh::BoundaryFace<ND> &face) const noexcept;
		vect_t face_offset(const mesh::BoundaryFace<ND> &face) const noexcept;
		std::pair<vect_t, vect_t> face_offset(const mesh::InteriorFace &face) const noexcept;
		scalar face_area(const coor_t face_h) const noexcept;

		vect_t wrap_periodic(vect_t x) const noexcept {
			for (int d = 0; d < ND; d++) {
				if (!periodic[d]) continue;
				if (x[d] < extent[d][0])
					x[d] += length[d];
				else if (x[d] > extent[d][1])
					x[d] -= length[d];
			}
			return x;
		}

		// ----- utilities for parallel runs ---------------------------------------
		// empirical per-leaf work weights (fitted on onera_m6); a wall face costs
		// about one fluid cell (image-point interpolation)
		static constexpr long FLUID_WORK = 16,
		                      SOLID_WORK = 2,
		                      GHOST_WORK = 8,
		                      WALL_WORK  = 16;    // per object face of a fluid cell

		long leaf_work(idtype i) const noexcept {
			if (!is_active(i)) return SOLID_WORK;
			const size_t k = static_cast<size_t>(i);
			return FLUID_WORK + (k < object_faces.size() ? WALL_WORK * object_faces[k] : 0);
		}
		long num_leaves_global() const;    // owned leaves summed over the ranks; collective
		bool is_owned(idtype i) const noexcept {
			return ghost_layer.empty() || ghost_layer[static_cast<size_t>(i)] == 0;
		}
		// owned or inner ghost: the cells whose gradient and predictor a flux reads
		bool is_owned_or_inner(idtype i) const noexcept {
			return ghost_layer.empty() || ghost_layer[static_cast<size_t>(i)] <= 1;
		}
		bool is_distributed() const noexcept { return slice != nullptr; }

	private:
		bool _has_refinement() const noexcept { return !objs.empty() || !regions.empty(); }
		bool _in_finer_region(idtype i) const;
		bool _has_finer_neighbor(idtype i, const std::vector<int8_t> &split) const;
	};

	// ----- Mesh geometry helpers: inlined for performance ------------------------
	template<int ND>
	inline scalar Mesh<ND>::cell_size(const idtype i) const noexcept {
		return static_cast<scalar>(tree[i].edge_length(tree.max_level)) * h_min;
	}

	template<int ND>
	inline scalar Mesh<ND>::cell_size(const node_t &leaf) const noexcept {
		return static_cast<scalar>(leaf.edge_length(tree.max_level)) * h_min;
	}

	template<int ND>
	inline scalar Mesh<ND>::cell_volume(const idtype i) const noexcept {
		scalar vol  = 1;
		scalar size = cell_size(i);
		for (int d = 0; d < ND; ++d) vol *= size;
		return vol;
	}

	template<int ND>
	inline vect<ND> Mesh<ND>::cell_center(const idtype i) const noexcept {
		vect_t center = tree[i].center(tree.max_level) * h_min;
		return center + corner;
	}

	template<int ND>
	inline vect<ND> Mesh<ND>::cell_center(const node_t &leaf) const noexcept {
		vect_t center = leaf.center(tree.max_level) * h_min;
		return center + corner;
	}

	template<int ND>
	inline vect<ND> Mesh<ND>::cell_offset(const mesh::BoundaryFace<ND> &bf) const noexcept {
		vect_t offset{};
		offset[bf.dim()] = bf.sgn() * cell_size(bf.inner);
		return offset;
	}

	template<int ND>
	inline vect<ND> Mesh<ND>::cell_offset(const mesh::InteriorFace &face) const noexcept {
		vect_t offset = cell_center(face.R) - cell_center(face.L);
		// Periodic wrap: R is on -dim side of L in coord space => R's image is at +L past L
		if (tree[face.R].coord[face.dim] < tree[face.L].coord[face.dim])
			offset[face.dim] += length[face.dim];
		return offset;
	}

	template<int ND>
	inline vect<ND> Mesh<ND>::face_center(const mesh::BoundaryFace<ND> &bf) const noexcept {
		vect_t center     = cell_center(bf.inner);
		center[bf.dim()] += bf.sgn() * cell_size(bf.inner) * 0.5;
		return center;
	}

	// compute the vector from cell center to the corresponding face center
	// offset = x_face - x_cell
	template<int ND>
	inline std::pair<vect<ND>, vect<ND>> Mesh<ND>::face_offset(const mesh::InteriorFace &face) const noexcept {
		const scalar h_L = cell_size(face.L);
		const scalar h_R = cell_size(face.R);
		vect_t center_L  = cell_center(face.L);
		vect_t center_R  = cell_center(face.R);

		// Periodic wrap: R is on -dim side of L in coord space => R's image is at +L past L
		if (tree[face.R].coord[face.dim] < tree[face.L].coord[face.dim])
			center_R[face.dim] += length[face.dim];

		vect_t offset_L{}, offset_R{};
		offset_L[face.dim] = 0.5 * h_L;
		offset_R[face.dim] = center_L[face.dim] + 0.5 * h_L - center_R[face.dim];

		if (h_R < h_L) {
			for (int dim = 0; dim < ND; dim++)
				if (dim != face.dim) offset_L[dim] = center_R[dim] - center_L[dim];
		} else {
			for (int dim = 0; dim < ND; dim++)
				if (dim != face.dim) offset_R[dim] = center_L[dim] - center_R[dim];
		}
		return {offset_L, offset_R};
	}

	template<int ND>
	inline vect<ND> Mesh<ND>::face_offset(const mesh::BoundaryFace<ND> &face) const noexcept {
		vect_t offset{};
		offset[face.dim()] = face.sgn() * cell_size(face.inner) * 0.5;
		return offset;
	}

	template<int ND>
	inline scalar Mesh<ND>::face_area(const coor_t face_h) const noexcept {
		scalar area = 1;
		for (int d = 0; d < ND - 1; ++d) area *= static_cast<scalar>(face_h) * h_min;
		return area;
	}

	extern template struct Mesh<1>;
	extern template struct Mesh<2>;
	extern template struct Mesh<3>;
}    // namespace dacti