#pragma once

#include "algebra.hpp"
#include "morton.hpp"
#include <cassert>

namespace dacti::tree {
	// ----- Node on the tree ------------------------------------------------------
	// pure tree topology, no mesh and fields info.
	//  coord: integer coordinates of the node in [0, 2^max_level - 1]^ND
	//  level: tree level of the node, in [0, max_level]
	//  _code: Morton code of the node, cached for performance
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Node {
		static constexpr int NC = 1 << ND;    // number of children

		std::array<coor_t, ND> coord = {};
		int level;

		code_t morton() const noexcept {
			assert(_code == Morton<ND>::encode(coord) && "cached Morton code is stale");
			return _code;
		}

		// functor form for use as an unordered_set/unordered_map hasher
		struct Hash {
			size_t operator()(const Node &n) const noexcept { return n.hash(); }
		};

		// hash on node identity (morton, level), consistent with operator==;
		// level is mixed in because a node and its first child share a morton code
		size_t hash() const noexcept {
			return std::hash<code_t>{}(morton()) ^ size_t(level) * 0x9e3779b9;
		}

		// the only sanctioned way to set a node's identity
		void reset(const std::array<coor_t, ND> &c, int l) noexcept {
			coord = c;
			level = l;
			_code = Morton<ND>::encode(coord);
		}

		// leaf at max_level has unit length
		coor_t edge_length(int max_level) const noexcept {
			return 1u << (max_level - level);
		}

		// coordinates of node center, need to be scaled to get the actual physical coordinates
		vect<ND> center(int max_level) const noexcept {
			scalar h = static_cast<scalar>(edge_length(max_level));

			vect<ND> center;
			for (int d = 0; d < ND; d++)
				center[d] = coord[d] + h * 0.5;
			return center;
		}


		// which child does this leaf belong to its parent, id in [0, n_children - 1]
		// start counting by sitting on current level≠
		int child_id(int max_level) const noexcept {
			coor_t h = edge_length(max_level);
			int id   = 0;
			for (int d = 0; d < ND; d++)
				if (coord[d] & h) id |= (1 << d);
			return id;
		}

		bool is_first_child(int max_level) const noexcept {
			return child_id(max_level) == 0;
		}

		// parent coordates: clear the bit this level introduced
		Node parent(int max_level) const {
			Node p;
			std::array<coor_t, ND> c;
			coor_t h = edge_length(max_level);
			for (int d = 0; d < ND; d++)
				c[d] = coord[d] & ~h;
			p.reset(c, level - 1);
			return p;
		}

		std::array<Node, NC> children(int max_level) const {
			coor_t half = edge_length(max_level) >> 1;
			std::array<Node, NC> children;

			for (int i = 0; i < NC; i++) {
				children[i] = *this;

				std::array<coor_t, ND> c = coord;
				for (int d = 0; d < ND; d++)
					if (i & (1 << d)) c[d] |= half;
				children[i].reset(c, level + 1);
			}

			return children;
		}

		bool operator==(const Node &other) const noexcept {
			return other.coord == coord && other.level == level;
		}

		bool operator!=(const Node &other) const noexcept {
			return !(*this == other);
		}

	private:
		code_t _code = 0;    // Morton::encode of the all-zero coord
	};

	extern template struct Node<1>;
	extern template struct Node<2>;
	extern template struct Node<3>;
}    // namespace dacti::tree
