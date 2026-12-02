#pragma once

#include "mesh/object.hpp"
#include "tree/tree.hpp"
#include <cassert>
#include <span>

namespace dacti::mesh {
	using tree::coor_t;

	// ----- Interior face: cell-to-cell --------------------------------------
	struct InteriorFace {
		idtype L;    // left cell index
		idtype R;    // right cell index
		coor_t h;    // integer face edge length
		Dim dim;     // which dimension the face is normal to
	};

	// ----- Boundary face: cell-to-boundary
	template<int ND>
	struct BoundaryFace {
		static constexpr size_t N_INNER2 = size_t{1} << (ND - 1);    // finer cells across a face

		idtype inner;       // inner cell index
		idtype tag;         // object index, also indexes object_bc; -1 for domain boundary
		coor_t h;           // face edge length, in integer tree coordinates
		Dir dir;            // which face of inner; also indexes domain_bc
		vect<ND> normal;    // true wall normal

		// the second cell(s) of a quadratic wall stencil (Mesh::quadratic_wall)
		std::array<idtype, N_INNER2> inner2 = array_fill<N_INNER2>(idtype{-1});

		// the image of the solid-side point across the true wall, hold by active cell
		idtype image = -1;
		vect<ND> x_image{};

		// the part of the face on the fluid side of the surface, 0 to 1.
		scalar fluid_fraction = 1.0;

		// fluid cells on both sides: the body is thinner than a cell here
		bool thin = false;

		// +1 ghost on the positive side, -1 ghost on the negative side
		int sgn() const noexcept { return sgn_of(dir); }
		Dim dim() const noexcept { return dim_of(dir); }
	};

	// ----- weights for LSQ gradient computation ----------------------------------
	template<int ND>
	struct InnerWeight {
		vect<ND> L, R;
	};

	template<int ND>
	struct Weight {
		std::vector<InnerWeight<ND>> inside;
		std::vector<vect<ND>> domain;
		std::vector<vect<ND>> object;
	};

	// ----- face struct that owns all interior/boundary faces + weights -----------
	template<int ND>
	struct Faces {
		using node_t = tree::Node<ND>;
		using tree_t = tree::Tree<ND>;
		using arrayI = std::array<coor_t, ND>;
		using vect_t = vect<ND>;

		std::vector<BoundaryFace<ND>> domain;    // domain boundary faces
		std::vector<BoundaryFace<ND>> object;    // object boundary faces
		std::vector<InteriorFace> inside;        // interior faces

		Weight<ND> weight;

		// Full build at initialization
		void build(const tree_t &tree,
		           const std::vector<uint8_t> &active,
		           const std::vector<Object> &objs,
		           const std::vector<int> &nearest_objs,
		           const std::vector<scalar> &unsigned_dists,
		           const std::array<bool, ND> &periodic,
		           const vect_t &shift,
		           scalar dh,
		           bool second_cells);

		// rebuild domain and interior faces after AMR (object-free)
		void build_domain_interior(const tree_t &tree,
		                           const std::vector<uint8_t> &active,
		                           const std::array<bool, ND> &periodic,
		                           bool second_cells);

		// Drop the faces nothing reads on a distributed rank: those between two
		// outer ghosts, and the boundary faces of an outer ghost.
		void drop_outer_halo(const std::vector<uint8_t> &ghost_layer);

	private:
		// Single pass over the tree that fills both domain_boundary and interior.
		void _build_domain_interior_faces(const tree_t &tree,
		                                  const std::vector<uint8_t> &active,
		                                  const std::array<bool, ND> &periodic);

		// for object boundary
		void _detect_oneside_boundary(const tree_t &,
		                              const std::vector<uint8_t> &active,
		                              const std::vector<int> &nearest_obj,
		                              const std::vector<scalar> &unsigned_dists,
		                              const scalar dh);

		void _detect_twoside_boundary(const tree_t &,
		                              const std::vector<uint8_t> &active,
		                              const std::vector<Object> &objs,
		                              const std::vector<scalar> &unsigned_dists,
		                              const vect_t &shift,
		                              const scalar dh);

		// the second cells of every boundary face (BoundaryFace::inner2)
		void _detect_second_boundary_cells(const tree_t &tree, const std::vector<uint8_t> &active);

		// Helper functions
		int _num_faces(coor_t ratio) const noexcept;    // a count, not an index

		template<typename Visit>
		void _for_each_neighbor(const tree_t &tree, idtype leaf_idx, int dim, int sgn, Visit &&visit) const;
	};

	// ----- Read-only Viewers -----------------------------------------------------
	template<int ND>
	struct WeightView {
		std::span<const InnerWeight<ND>> inside;
		std::span<const vect<ND>> domain;
		std::span<const vect<ND>> object;
	};

	template<int ND>
	struct FaceView {
		std::span<const InteriorFace> inside;
		std::span<const BoundaryFace<ND>> domain;
		std::span<const BoundaryFace<ND>> object;

		WeightView<ND> weight;
	};

	extern template struct Faces<1>;
	extern template struct Faces<2>;
	extern template struct Faces<3>;
}    // namespace dacti::mesh
