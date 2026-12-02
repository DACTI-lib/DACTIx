#include "tree.hpp"

namespace dacti::tree {
	template struct Node<1>;
	template struct Node<2>;
	template struct Node<3>;

	template struct Tree<1>;
	template struct Tree<2>;
	template struct Tree<3>;
}    // namespace dacti::tree