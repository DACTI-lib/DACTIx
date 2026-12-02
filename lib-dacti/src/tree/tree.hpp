
#pragma once

#include "morton.hpp"
#include "node.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace dacti::tree {
	// ----- Tree: brick of roots --------------------------------------------------
	// A grid of 2^root_bits[dim] root cubes, each an octree of depth max_level.
	// Morton code: root index on a Z-curve << ND * max_level | local Morton.
	// Domain aspect ratios must be powers of 2.
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Tree {
		using node_t = Node<ND>;

		static constexpr int NC       = 1 << ND;                // number of children
		static constexpr int MAX_BITS = (ND == 3) ? 21 : 31;    // hard limit due to machine precision

		const int max_level;                    // levels below a root cube
		const std::array<int, ND> root_bits;    // root count per dim: 2^root_bits[dim]
		const std::array<coor_t, ND> extent;    // coordinate size per dim

		// ----- constructor -------------------------------------------------------
		explicit Tree(int max_level, std::array<int, ND> root_bits = {}) :
		    max_level(max_level),
		    root_bits(root_bits),
		    extent(_extent_of(max_level, root_bits)) {

			if (max_level < 1 || max_level > 21)
				throw std::invalid_argument("max tree level must be in [1, 21]");

			for (int d = 0; d < ND; d++) {
				if (root_bits[d] < 0)
					throw std::invalid_argument("root_bits must be non-negative");
				if (max_level + root_bits[d] > MAX_BITS)
					throw std::invalid_argument("max_level + root_bits exceeds the Morton coordinate width");
			}

			// seed every root cube, which are the coarsest cells ever exist
			_leaves.clear();
			_leaves.reserve(static_cast<size_t>(_root_count()));
			_for_each_root([&](const std::array<coor_t, ND> &c) {
				node_t root;
				root.reset(c, 0);
				_leaves.push_back(root);
			});
			std::sort(_leaves.begin(),
			          _leaves.end(),
			          [](const node_t &a, const node_t &b) { return a.morton() < b.morton(); });
		}

		// ----- Accessors ---------------------------------------------------------
		idtype size() const { return static_cast<idtype>(_leaves.size()); }
		node_t &operator[](idtype i) noexcept { return _leaves[i]; }
		const node_t &operator[](idtype i) const noexcept { return _leaves[i]; }

		// for restart
		const std::vector<node_t> &get_leaves() const { return _leaves; }
		void set_leaves(std::vector<node_t> leaves) {
			_leaves = std::move(leaves);
			assert(_is_sorted() && "restored leaf array is not in Morton order");
		}

		// ----- Look-up -----------------------------------------------------------
		// By node (exact leaf), by point, or by point with a forward index hint;
		// returns the leaf index, else -1.
		// -------------------------------------------------------------------------
		idtype find_leaf_index(const node_t &node) const {
			auto it = _find(node.coord);
			if (it == _leaves.end() || it->level != node.level)
				return -1;
			return static_cast<idtype>(it - _leaves.begin());
		}

		idtype find_leaf_index(const std::array<coor_t, ND> &point) const {
			auto it = _find(point);
			if (it == _leaves.end())
				return -1;
			return static_cast<idtype>(it - _leaves.begin());
		}

		idtype find_leaf_index(const std::array<coor_t, ND> &point, idtype lo) const {
			auto it = _find_from(point, lo);
			if (it == _leaves.end())
				return -1;
			return static_cast<idtype>(it - _leaves.begin());
		}

		// ----- refine (uniform) ---------------------------------------------------
		// Complete tree to max_level in a single closed-form O(N) fill.
		// -------------------------------------------------------------------------
		void refine_uniform() { refine_uniform(0, uniform_leaf_count()); }

		// how many leaves a complete tree to max_level would hold
		size_t uniform_leaf_count() const noexcept {
			return (size_t(1) << (ND * max_level)) * static_cast<size_t>(_root_count());
		}

		// ----- the k-th leaf of a complete tree, without building one ------------
		// Closed-form, so ranks agree on partition cuts without the whole array.
		// -------------------------------------------------------------------------
		node_t uniform_leaf_at(size_t k) const {
			const size_t per_root = size_t(1) << (ND * max_level);
			assert(k < uniform_leaf_count() && "index past the end of a complete tree");

			const auto roots = _sorted_roots();
			auto c           = Morton<ND>::decode(k % per_root);
			const auto &r    = roots[k / per_root];
			for (int d = 0; d < ND; d++) c[d] += r[d];

			node_t n;
			n.reset(c, max_level);
			return n;
		}

		// ----- refine (uniform), over a slice of the global ordering -------------
		// [begin, end) indexes the complete tree; only that slice is built.
		// Lookups outside it fail containment (-1), never return a wrong leaf.
		// -------------------------------------------------------------------------
		void refine_uniform(size_t begin, size_t end) {
			const size_t per_root = size_t(1) << (ND * max_level);
			const size_t total    = uniform_leaf_count();
			begin                 = std::min(begin, total);
			end                   = std::min(end, total);
			assert(begin <= end && "empty or inverted leaf range");

			const auto roots = _sorted_roots();

			_leaves.assign(end - begin, node_t{});
			for (size_t k = begin; k < end; ++k) {
				auto c        = Morton<ND>::decode(k % per_root);
				const auto &r = roots[k / per_root];
				for (int d = 0; d < ND; d++) c[d] += r[d];
				_leaves[k - begin].reset(c, max_level);
			}

			assert(_is_sorted() && "refine_uniform broke Morton order");
		}

		// ----- refine ------------------------------------------------------------
		// Single pass over the current leaves; leaves matching is_refine are
		// replaced by their NC children, everything else carries over unchanged.
		//	on_refine: callback when a leaf is split,   args: (old_idx)
		//	on_freeze: callback when a leaf is kept,    args: (old_idx)
		// -------------------------------------------------------------------------
		template<typename IsRefine, typename OnRefine, typename OnFreeze>
		void refine(IsRefine &&is_refine,    // refine criterion
		            OnRefine &&on_refine,
		            OnFreeze &&on_freeze) {
			std::vector<node_t> leaves_new;
			leaves_new.reserve(_leaves.size());

			for (idtype i = 0; i < size(); ++i) {
				const node_t &leaf = _leaves[i];
				if (leaf.level < max_level && is_refine(leaf)) {
					for (auto &c: leaf.children(max_level))
						leaves_new.push_back(c);
					on_refine(i);
				} else {
					leaves_new.push_back(leaf);
					on_freeze(i);
				}
			}
			_leaves = std::move(leaves_new);
			assert(_is_sorted() && "refine broke Morton order");
		}

		// criterion-only convenience overload: mutate the tree without tracking
		// per-cell state (e.g. mesh init, where nothing needs to be remapped)
		template<typename IsRefine>
		void refine(IsRefine &&is_refine) {
			refine(is_refine, [](size_t) {}, [](size_t) {});
		}

		// a sibling group may merge only if it is complete and has a parent
		// (level 0 is a root cube, so it has none)
		bool can_coarsen(idtype r) const {
			return r + NC <= size() &&
			       _leaves[r].level > 0 &&
			       _leaves[r].is_first_child(max_level) &&
			       _has_all_siblings(r);
		}

		// ----- Mutate: coarsen and refine in one pass ----------------------------
		// level_change < 0: merge the sibling group starting there (requires
		// can_coarsen); > 0: split (requires level < max_level); 0: keep.
		// -------------------------------------------------------------------------
		template<typename OnCoarse, typename OnRefine, typename OnFreeze>
		void mutate(const std::vector<int8_t> &level_change,
		            OnCoarse &&on_coarse,
		            OnRefine &&on_refine,
		            OnFreeze &&on_freeze) {
			assert(level_change.size() == _leaves.size() && "level_change must be one per leaf");

			std::vector<node_t> leaves_new;
			leaves_new.reserve(_leaves.size());

			const idtype N = size();
			for (idtype r = 0; r < N;) {
				if (level_change[r] < 0) {
					assert(can_coarsen(r) && "marked a group that cannot merge");
					leaves_new.push_back(_leaves[r].parent(max_level));
					on_coarse(r);
					r += NC;
				} else if (level_change[r] > 0) {
					assert(_leaves[r].level < max_level && "marked a split at max_level");
					for (auto &c: _leaves[r].children(max_level))
						leaves_new.push_back(c);
					on_refine(r);
					r += 1;
				} else {
					leaves_new.push_back(_leaves[r]);
					on_freeze(r);
					r += 1;
				}
			}
			_leaves = std::move(leaves_new);
			assert(_is_sorted() && "adapt broke Morton order");
		}

	private:
		std::vector<node_t> _leaves;    // INVARIANT: _leaves is always sorted by Morton code

		// ----- root grid ---------------------------------------------------------
		static std::array<coor_t, ND> _extent_of(int max_level,
		                                         const std::array<int, ND> &root_bits) noexcept {
			std::array<coor_t, ND> e{};
			for (int d = 0; d < ND; d++)
				e[d] = static_cast<coor_t>(1u) << (max_level + root_bits[d]);
			return e;
		}

		// roots in Morton order; the global leaf ordering is their concatenation
		std::vector<std::array<coor_t, ND>> _sorted_roots() const {
			std::vector<std::array<coor_t, ND>> roots;
			roots.reserve(static_cast<size_t>(_root_count()));
			_for_each_root([&](const std::array<coor_t, ND> &c) { roots.push_back(c); });
			std::sort(roots.begin(),
			          roots.end(),
			          [](const auto &a, const auto &b) {
				          return Morton<ND>::encode(a) < Morton<ND>::encode(b);
			          });
			return roots;
		}

		idtype _root_count() const noexcept {
			idtype n = 1;
			for (int d = 0; d < ND; d++) n <<= root_bits[d];
			return n;
		}

		// visit the lower corner of every root cube, in row-major order
		template<typename Visit>
		void _for_each_root(Visit &&visit) const {
			const coor_t step = static_cast<coor_t>(1u) << max_level;
			std::array<coor_t, ND> c{};

			for (idtype k = 0; k < _root_count(); ++k) {
				idtype rem = k;
				for (int d = 0; d < ND; d++) {
					const idtype n  = idtype{1} << root_bits[d];
					c[d]            = static_cast<coor_t>(rem % n) * step;
					rem            /= n;
				}
				visit(c);
			}
		}

		bool _is_sorted() const {
			return std::is_sorted(
			    _leaves.begin(),
			    _leaves.end(),
			    [](const node_t &a, const node_t &b) { return a.morton() < b.morton(); });
		}

		// check if
		// 1. all have the same parent
		// 2. ids are exactly in order 0, 1, ..., N_CHILDREN
		bool _has_all_siblings(idtype id) const {
			const node_t parent = _leaves[id].parent(max_level);
			for (int i = 0; i < NC; i++) {
				if (_leaves[id + i].parent(max_level) != parent)
					return false;
				if (_leaves[id + i].child_id(max_level) != i)
					return false;
			}
			return true;
		}

		// containment check
		std::vector<node_t>::const_iterator
		_contains(std::vector<node_t>::const_iterator it,
		          const std::array<coor_t, ND> &point) const {
			for (int d = 0; d < ND; d++) {
				if (point[d] < it->coord[d] ||
				    point[d] >= it->coord[d] + it->edge_length(max_level))
					return _leaves.end();
			}
			return it;
		}

		// find the leaf that contains the point, searching forward from lo
		// a near neighbour costs a couple of comparions instead of log2(N) search
		std::vector<node_t>::const_iterator
		_find_from(std::array<coor_t, ND> point,
		           idtype lo) const {
			for (int d = 0; d < ND; d++)
				point[d] &= extent[d] - 1;

			node_t needle;
			needle.reset(point, max_level);
			const code_t key = needle.morton();

			const idtype n = size();
			assert(lo >= 0 && lo < n && "hint out of range");
			assert(_leaves[lo].morton() <= key && "hinted lookup would search backwards");

			idtype i    = lo;
			idtype step = 1;
			while (i + step < n && _leaves[i + step].morton() <= key) {
				i    += step;
				step *= 2;
			}

			// the answer is the last code <= key, bracketed in [i, i + step)
			const auto hi = _leaves.begin() + std::min(i + step, n);

			auto it = std::upper_bound(
			    _leaves.begin() + i,
			    hi,
			    needle,
			    [](const node_t &k, const node_t &e) { return k.morton() < e.morton(); });
			if (it != _leaves.begin()) it--;

			return _contains(it, point);
		}

		// find the leaf that contains the point
		std::vector<node_t>::const_iterator _find(std::array<coor_t, ND> point) const {
			// clip in case point is outside domain (extent is a power of two per dim)
			for (int d = 0; d < ND; d++)
				point[d] &= extent[d] - 1;

			node_t needle;
			needle.reset(point, max_level);

			// binary search
			auto it = std::upper_bound(
			    _leaves.begin(),
			    _leaves.end(),
			    needle,
			    [](const node_t &key, const node_t &elem) {
				    return key.morton() < elem.morton();
			    });

			if (it != _leaves.begin()) it--;

			// containment check for safety
			for (int d = 0; d < ND; d++) {
				if (point[d] < it->coord[d] ||
				    point[d] >= it->coord[d] + it->edge_length(max_level))
					return _leaves.end();
			}

			return it;
		}
	};

	extern template struct Tree<1>;
	extern template struct Tree<2>;
	extern template struct Tree<3>;
}    // namespace dacti::tree