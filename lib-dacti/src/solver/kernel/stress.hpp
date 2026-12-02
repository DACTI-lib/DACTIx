// solver/kernel/stress.hpp
#pragma once

#include "../../mesh.hpp"
#include "view.hpp"

#include <cmath>

namespace dacti::kernel {

	// ===== Capillary Stress Kernel ===============================================
	// Capillary stress T / sigma = |g| I - g (x) g / |g|, g = grad(alpha), built so its
	// discrete divergence vanishes on a planar interface at any angle to the mesh.
	// Differences are averaged over transverse neighbors (1/6, 4/6, 1/6) to make the
	// leading error isotropic (else an unbalanced sin(4 theta) tangential force):
	//   1. gradient   g_x averaged along y, g_y along x
	//   2. stress     the row that crosses x-faces averaged along y, and so on
	// The flux kernel takes the plain average of the two cells' rows.
	// =============================================================================
	template<typename EQ>
	struct StressKernel {
		static constexpr int ND = EQ::ND;
		using vect_t            = vect<ND>;

		const Mesh<ND> &mesh;
		const face_view_t<EQ> &faces;
		cell_view_t cells;
		FieldView<EQ> field;
		DummyView<EQ> dummy;

		// ===== one row of the stress, from a gradient ============================
		static vect_t stress_row(const vect_t &g, int row) noexcept {
			scalar g2 = 0.0;
			for (int d = 0; d < ND; ++d) g2 += g[d] * g[d];

			vect_t T{};
			if (g2 <= 0.0) return T;

			const scalar gn = std::sqrt(g2);
			for (int d = 0; d < ND; ++d)
				T[d] = (d == row ? gn : 0.0) - g[row] * g[d] / gn;
			return T;
		}

		// ===== the gradient, then the stress =====================================
		void run() const {
			constexpr scalar W_SIDE = 1.0 / 6.0;
			const auto g_iso        = dummy.normal;    // not normalised here

			// ----- 1. the gradient -----------------------------------------------
			for (const idtype i: cells)
				for (int d = 0; d < ND; ++d) g_iso[i][d] = field.grad[i].a(d);

			for (const auto &fc: faces.inside) {
				for (int d = 0; d < ND; ++d) {
					if (d == fc.dim) continue;
					const scalar diff  = W_SIDE * (field.grad[fc.R].a(d) - field.grad[fc.L].a(d));
					g_iso[fc.L][d]    += diff;
					g_iso[fc.R][d]    -= diff;
				}
			}

			// ----- 2. the stress -------------------------------------------------
			for (const idtype i: cells)
				for (int row = 0; row < ND; ++row)
					dummy.stress[i][row] = stress_row(g_iso[i], row);

			for (const auto &fc: faces.inside) {
				for (int row = 0; row < ND; ++row) {
					if (row == fc.dim) continue;
					const vect_t TL = stress_row(g_iso[fc.L], row);
					const vect_t TR = stress_row(g_iso[fc.R], row);
					for (int d = 0; d < ND; ++d) {
						const scalar diff           = W_SIDE * (TR[d] - TL[d]);
						dummy.stress[fc.L][row][d] += diff;
						dummy.stress[fc.R][row][d] -= diff;
					}
				}
			}
		}
	};

}    // namespace dacti::kernel
