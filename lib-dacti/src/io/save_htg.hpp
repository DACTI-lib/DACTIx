#pragma once
// ----------------------------------------------------------------------------
// HyperTreeGrid output -- SERIAL ONLY; the mesh's native form (a brick of roots).
// VTK 9.4's .phtg reader segfaults, so distributed runs gather onto rank 0
// (io::gathered, the "htg" writer of io::make_writer) or write .vtu. Called
// directly on more than one rank, this refuses.
// ----------------------------------------------------------------------------

#include "driver/observe.hpp"
#include "io/utils.hpp"
#include <cmath>
#include <limits>
#include <spdlog/spdlog.h>
#include <string>
#include <vtkBitArray.h>
#include <vtkCellData.h>
#include <vtkDoubleArray.h>
#include <vtkHyperTreeGrid.h>
#include <vtkHyperTreeGridNonOrientedCursor.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkSmartPointer.h>
#include <vtkXMLHyperTreeGridWriter.h>

namespace dacti::io {
	using namespace dacti::tree;

	namespace _intern {
		// The root grid maps onto the HTG grid one-to-one: 2^root_bits[d] cells, hence
		// 2^root_bits[d] + 1 coordinates, along d.
		template<int D>
		vtkSmartPointer<vtkHyperTreeGrid> _init_htg(const Tree<D> &tree,
		                                            const vect<D> &domain_length,
		                                            const vect<D> &domain_origin) {
			static_assert(D >= 1 && D <= 3, "Dimensions must be 1, 2, or 3");

			vtkNew<vtkHyperTreeGrid> htg;
			htg->SetBranchFactor(2);

			std::array<int, 3> n{1, 1, 1};
			for (int d = 0; d < D; d++) n[d] = 1 << tree.root_bits[d];
			htg->SetDimensions(n[0] + 1,
			                   (D >= 2) ? n[1] + 1 : 1,
			                   (D >= 3) ? n[2] + 1 : 1);

			// root cubes are cubes, so the spacing is the same on every axis; the
			// unused axes of a 1-D or 2-D grid collapse to a single coordinate
			std::array<vtkNew<vtkDoubleArray>, 3> coords;
			for (int d = 0; d < 3; d++) {
				if (d >= D) {
					coords[d]->SetNumberOfValues(1);
					coords[d]->SetValue(0, 0.0);
					continue;
				}
				const scalar lo = domain_origin[d] - 0.5 * domain_length[d];
				const scalar dx = domain_length[d] / static_cast<scalar>(n[d]);

				coords[d]->SetNumberOfValues(n[d] + 1);
				for (int i = 0; i <= n[d]; i++)
					coords[d]->SetValue(i, lo + static_cast<scalar>(i) * dx);
			}
			htg->SetXCoordinates(coords[0]);
			htg->SetYCoordinates(coords[1]);
			htg->SetZCoordinates(coords[2]);

			return htg;
		}

		// Does any leaf of this tree lie under `node`? One binary search over the node's
		// contiguous Morton range; keeps the descent from subdividing empty regions.
		template<int D>
		bool _subtree_has_leaf(const Tree<D> &tree, const Node<D> &node) {
			const auto &leaves = tree.get_leaves();
			const code_t lo    = node.morton();
			const int depth    = tree.max_level - node.level;
			const code_t span  = code_t(1) << (D * depth);

			const auto it = std::lower_bound(leaves.begin(), leaves.end(), lo, [](const Node<D> &a, code_t k) { return a.morton() < k; });
			return it != leaves.end() && (it->morton() - lo) < span;
		}

		// returns the number of HTG nodes written, which is what the next tree's
		// global index has to start from
		template<int D>
		vtkIdType _build_hypertree(const Tree<D> &tree,
		                           const std::vector<uint8_t> &active,
		                           const Node<D> &node,
		                           vtkHyperTreeGridNonOrientedCursor *cursor,
		                           vtkDoubleArray *level,
		                           vtkBitArray *mask,
		                           auto &&wrt_leaves,
		                           auto &&wrt_intern) {
			const vtkIdType i  = cursor->GetGlobalNodeIndex();
			const idtype index = tree.find_leaf_index(node);

			if (index >= 0) {
				level->InsertValue(i, tree[index].level);
				mask->InsertValue(i, !active[index]);    // hide inactive leaves
				wrt_leaves(i, index);
				return 1;
			}

			// no leaves anywhere under here -- stop, hidden
			if (!_subtree_has_leaf<D>(tree, node)) {
				level->InsertValue(i, node.level);
				mask->InsertValue(i, true);
				wrt_intern(i);
				return 1;
			}

			mask->InsertValue(i, false);    // internal nodes stay visible (leaves carry the mask)
			wrt_intern(i);                  // fill internal nodes with nan

			cursor->SubdivideLeaf();

			vtkIdType count = 1;
			auto children   = node.children(tree.max_level);
			for (int c = 0; c < Tree<D>::NC; c++) {
				cursor->ToChild(c);
				count += _build_hypertree(tree, active, children[c], cursor, level, mask, wrt_leaves, wrt_intern);
				cursor->ToParent();
			}
			return count;
		}

		template<int D>
		void _save_htg(vtkHyperTreeGrid *htg,
		               const std::string &path,
		               const Tree<D> &tree,
		               const std::vector<uint8_t> &active,
		               auto &&wrt_leaves) {
			vtkNew<vtkDoubleArray> level;
			level->SetName("tree_level");
			level->SetNumberOfValues(0);
			htg->GetCellData()->AddArray(level);

			// mask to hide inactive cells from the output (1 = hidden)
			vtkNew<vtkBitArray> mask;
			mask->SetNumberOfValues(0);

			vtkNew<vtkIntArray> leaf_index;
			leaf_index->SetName("index");
			leaf_index->SetNumberOfValues(0);
			htg->GetCellData()->AddArray(leaf_index);

			// NaN-fill all double arrays for internal nodes; mark their leaf index -1
			auto wrt_intern = [&](vtkIdType i) {
				auto *cd = htg->GetCellData();
				for (int a = 0; a < cd->GetNumberOfArrays(); ++a) {
					auto *arr = vtkDoubleArray::SafeDownCast(cd->GetAbstractArray(a));
					if (arr)
						arr->InsertValue(i, std::numeric_limits<double>::quiet_NaN());
				}
				leaf_index->InsertValue(i, -1);
			};

			// record the leaf index, then delegate to the caller's writer
			auto wrt_leaves_indexed = [&](vtkIdType i, int idx) {
				leaf_index->InsertValue(i, idx);
				wrt_leaves(i, idx);
			};

			// One hypertree per root, placed from the level-zero origin VTK reports rather
			// than an assumed index order.
			vect<3> lo{0.0, 0.0, 0.0};
			lo[0] = htg->GetXCoordinates()->GetTuple1(0);
			if constexpr (D >= 2) lo[1] = htg->GetYCoordinates()->GetTuple1(0);
			if constexpr (D >= 3) lo[2] = htg->GetZCoordinates()->GetTuple1(0);

			vtkNew<vtkHyperTreeGridNonOrientedCursor> cursor;
			vtkIdType offset = 0;    // implicit global index: node = offset + local index

			for (vtkIdType t = 0; t < htg->GetMaxNumberOfTrees(); t++) {
				double org[3], siz[3];
				htg->GetLevelZeroOriginAndSizeFromIndex(t, org, siz);

				std::array<coor_t, D> coord{};
				for (int d = 0; d < D; d++)
					coord[d] = static_cast<coor_t>(std::llround((org[d] - lo[d]) / siz[d]))
					           << tree.max_level;

				Node<D> root;
				root.reset(coord, 0);

				htg->InitializeNonOrientedCursor(cursor, t, true);
				cursor->SetGlobalIndexStart(offset);
				offset += _build_hypertree(tree, active, root, cursor, level, mask, wrt_leaves_indexed, wrt_intern);
			}

			htg->SetMask(mask);    // hide inactive cells

			check_path(path);

			vtkNew<vtkXMLHyperTreeGridWriter> writer;
			writer->SetFileName(path.c_str());
			writer->SetInputData(htg);
			writer->SetDataModeToBinary();
			writer->Write();
		}
	}    // namespace _intern

	// ----- save mesh only -----------------------------------------------------------
	template<int D>
	void save_htg(const std::string &path, const Mesh<D> &mesh) {
		auto htg = _intern::_init_htg<D>(mesh.tree, mesh.length, mesh.origin);
		_intern::_save_htg<D>(htg, path, mesh.tree, mesh.active, [](vtkIdType, int) {});
	}

	// ----- save solver state (mesh + fields) ----------------------------------------
	// State: a Solver, or an io::Snapshot of one gathered onto a rank
	template<typename State>
	void save_htg(const std::string &path,
	              const State &solver,
	              const std::vector<driver::field_observer_t<typename State::eq_t>> &extra_fields = {}) {
		using EQ         = typename State::eq_t;
		constexpr int ND = EQ::ND;

		// no reader can assemble per-rank .htg pieces (see the note at the top),
		// and every rank writing the same path would race on one file
		if (solver.mpi.size > 1) {
			spdlog::error("save_htg: htg has no parallel reader; write through "
			              "io::make_writer (gathered onto rank 0) or use \"vtu\". "
			              "Nothing written to {}",
			              path);
			return;
		}

		auto htg = _intern::_init_htg<ND>(solver.mesh.tree, solver.mesh.length, solver.mesh.origin);

		vtkNew<vtkDoubleArray> density;
		density->SetName("density");
		density->SetNumberOfValues(0);
		htg->GetCellData()->AddArray(density);

		std::array<vtkNew<vtkDoubleArray>, ND> velocity;
		const char *vel_names[3] = {"velocity_x", "velocity_y", "velocity_z"};
		for (int d = 0; d < ND; ++d) {
			velocity[d]->SetName(vel_names[d]);
			velocity[d]->SetNumberOfValues(0);
			htg->GetCellData()->AddArray(velocity[d]);
		}

		vtkNew<vtkDoubleArray> pressure;
		pressure->SetName("pressure");
		pressure->SetNumberOfValues(0);
		htg->GetCellData()->AddArray(pressure);

		vtkNew<vtkDoubleArray> temperature;
		temperature->SetName("temperature");
		temperature->SetNumberOfValues(0);
		htg->GetCellData()->AddArray(temperature);

		std::vector<vtkSmartPointer<vtkDoubleArray>> obs_arrays;
		obs_arrays.reserve(extra_fields.size());
		for (const auto &[name, _]: extra_fields) {
			auto arr = vtkSmartPointer<vtkDoubleArray>::New();
			arr->SetName(name.c_str());
			arr->SetNumberOfValues(0);
			htg->GetCellData()->AddArray(arr);
			obs_arrays.push_back(arr);
		}

		auto wrt_leaves = [&](vtkIdType i, int idx) {
			const auto &W = solver.W_arr[idx];
			density->InsertValue(i, W.rho());
			for (int d = 0; d < ND; d++)
				velocity[d]->InsertValue(i, W.u(d));
			pressure->InsertValue(i, W.p());
			temperature->InsertValue(i, solver.eqn.temperature(W));

			for (std::size_t k = 0; k < extra_fields.size(); ++k)
				obs_arrays[k]->InsertValue(i, extra_fields[k].second(idx, W, solver.eqn));
		};

		_intern::_save_htg<ND>(htg, path, solver.mesh.tree, solver.mesh.active, wrt_leaves);
	}

}    // namespace dacti::io
