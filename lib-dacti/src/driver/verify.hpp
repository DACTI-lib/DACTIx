#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "../io/utils.hpp"
#include "../solver.hpp"

// =================================================================================
// What a verification run measures; the case calls these from its own hooks.
// Readings in Driver::on_step (before adapt) and Driver::on_adapt bracket an adapt.
//
//   totals, drift           the conserved totals, and their change from a start
//   Conservation            ... tracked over a run, every step
//   cell_updates            the work of one step, ACTI's or a global one
//   time_levels             how many ACTI time levels a schedule uses
//   norms, norms_each       L1, L2, L-inf of per-cell errors, on a solver or a mesh
//
// On a solver: reduced over the ranks. On a mesh: serial.
// =================================================================================
namespace dacti::driver::verify {

	template<typename EQ>
	using conv_total_t = std::array<scalar, EQ::NE>;

	// ===== the conserved totals ==================================================
	// Each conserved variable times cell volume, Kahan-summed over active cells.
	// =============================================================================
	template<typename EQ>
	conv_total_t<EQ> totals(const Solver<EQ> &solver) {
		const auto &mesh = solver.mesh;
		conv_total_t<EQ> sum{}, carry{};
		for (const idtype c: solver.cell_view_own()) {
			if (!mesh.is_active(c)) continue;
			const scalar V = mesh.cell_volume(c);
			for (int k = 0; k < EQ::NE; k++) {
				const scalar y = solver.U_arr[c][k] * V - carry[k];
				const scalar t = sum[k] + y;
				carry[k]       = (t - sum[k]) - y;
				sum[k]         = t;
			}
		}
		if (solver.mpi.size > 1)
			for (int k = 0; k < EQ::NE; k++) sum[k] = solver.mpi.sum(sum[k]);
		return sum;
	}

	// ===== the conservation drift ================================================
	// Relative to the total itself, or to a scale the case passes (a total near zero).
	// =============================================================================
	template<typename EQ>
	struct conv_drift_t {
		conv_total_t<EQ> rel{};

		scalar max() const { return *std::max_element(rel.begin(), rel.end()); }

		// the larger of each component, so a run can keep its worst step
		void keep_max(const conv_drift_t &d) {
			for (int k = 0; k < EQ::NE; k++) rel[k] = std::max(rel[k], d.rel[k]);
		}
	};

	template<typename EQ>
	conv_drift_t<EQ> drift(const conv_total_t<EQ> &now,
	                       const conv_total_t<EQ> &start,
	                       const conv_total_t<EQ> &scale) {
		conv_drift_t<EQ> d;
		for (int k = 0; k < EQ::NE; k++)
			d.rel[k] = std::abs(now[k] - start[k]) / scale[k];
		return d;
	}

	template<typename EQ>
	conv_drift_t<EQ> drift(const conv_total_t<EQ> &now,
	                       const conv_total_t<EQ> &start) {
		conv_total_t<EQ> scale;
		for (int k = 0; k < EQ::NE; k++)
			scale[k] = std::abs(start[k]);
		return drift<EQ>(now, start, scale);
	}

	// ===== conservation over a run ===============================================
	template<typename EQ>
	struct Conservation {
		// start: after any initial adaptation, which re-samples the initial state
		explicit Conservation(const Solver<EQ> &solver) :
		    _start(totals(solver)), _now(_start) {}

		// after a step, before its adapt: an adapt's own change shows in the
		// next step's reading
		const conv_drift_t<EQ> &record(const Solver<EQ> &solver, scalar t) {
			_now  = totals(solver);
			_last = drift<EQ>(_now, _start);
			_worst.keep_max(_last);
			_history.emplace_back(t, _last);
			return _last;
		}

		// after an adapt: its change since the last record()
		void after_adapt(const Solver<EQ> &solver) {
			const auto after = totals(solver);
			for (int k = 0; k < EQ::NE; k++) _moved[k] += after[k] - _now[k];
			_now = after;
		}

		const conv_drift_t<EQ> &worst() const { return _worst; }
		const conv_drift_t<EQ> &last() const { return _last; }
		conv_drift_t<EQ> by_adapts() const {
			conv_drift_t<EQ> d;
			for (int k = 0; k < EQ::NE; k++) d.rel[k] = std::abs(_moved[k]) / std::abs(_start[k]);
			return d;
		}

		// step, t and one drift_<name> column per total, from t = 0
		void write_history(const std::string &path, const std::array<std::string, EQ::NE> &names) const {
			io::check_path(path);
			std::FILE *f = std::fopen(path.c_str(), "w");
			if (f == nullptr) return;
			std::fprintf(f, "step,t");
			for (const auto &n: names) std::fprintf(f, ",drift_%s", n.c_str());
			std::fprintf(f, "\n%d,%.8e", 0, 0.0);
			for (int k = 0; k < EQ::NE; k++) std::fprintf(f, ",%.3e", 0.0);
			std::fprintf(f, "\n");
			for (size_t i = 0; i < _history.size(); i++) {
				std::fprintf(f, "%zu,%.8e", i + 1, _history[i].first);
				for (int k = 0; k < EQ::NE; k++) std::fprintf(f, ",%.3e", _history[i].second.rel[k]);
				std::fprintf(f, "\n");
			}
			std::fclose(f);
		}

	private:
		conv_total_t<EQ> _start;
		conv_total_t<EQ> _now;        // the latest reading
		conv_total_t<EQ> _moved{};    // summed over the adapts
		conv_drift_t<EQ> _worst;
		conv_drift_t<EQ> _last;
		std::vector<std::pair<scalar, conv_drift_t<EQ>>> _history;    // (t, drift) after every step
	};

	// ===== work ==================================================================
	// Cell updates of one step: a cell on ACTI time level l is integrated 2^l
	// times per global step, and every active cell once under a global dt.
	// =============================================================================
	template<typename EQ>
	scalar cell_updates(const Solver<EQ> &solver, bool acti) {
		scalar n = 0.0;
		if (acti) {
			for (const idtype c: solver.cell_view_own())
				if (solver.mesh.is_active(c) && solver.acti_level_arr[c] >= 0)
					n += static_cast<scalar>(1 << solver.acti_level_arr[c]);
		} else {
			for (const idtype c: solver.cell_view_own())
				if (solver.mesh.is_active(c)) n += 1.0;
		}
		return solver.mpi.size > 1 ? solver.mpi.sum(n) : n;
	}

	// the number of time levels a schedule uses: its highest level plus one
	inline int time_levels(const std::vector<int> &levels) {
		int hi = -1;
		for (const int l: levels) hi = std::max(hi, l);
		return hi + 1;
	}

	// ===== error norms ===========================================================
	// Volume-weighted L1, L2 and L-inf (with its cell) of a signed per-cell error;
	// norms_each takes N errors at once (error(c) returns std::array<scalar, N>).
	// =============================================================================
	struct Norms {
		scalar l1 = 0.0, l2 = 0.0, linf = 0.0;
		idtype linf_cell = -1;
	};

	namespace _intern {
		// over the active ones of cells; the sums and the volume left unscaled,
		// for a caller that still has to reduce them
		template<int N, int ND, typename Cells, typename F>
		std::array<Norms, N> accumulate(const Mesh<ND> &mesh, const Cells &cells, F &error, scalar &vol) {
			std::array<Norms, N> e{};
			vol = 0.0;
			for (const idtype c: cells) {
				if (!mesh.is_active(c)) continue;
				const std::array<scalar, N> d  = error(c);
				const scalar V                 = mesh.cell_volume(c);
				vol                           += V;
				for (int k = 0; k < N; k++) {
					const scalar a  = std::abs(d[k]);
					e[k].l1        += a * V;
					e[k].l2        += a * a * V;
					if (a > e[k].linf) {
						e[k].linf      = a;
						e[k].linf_cell = c;
					}
				}
			}
			return e;
		}

		template<int N>
		void finish(std::array<Norms, N> &e, scalar vol) {
			for (auto &n: e) {
				n.l1 /= vol;
				n.l2  = std::sqrt(n.l2 / vol);
			}
		}

		// every cell of a mesh, in index order
		struct AllCells {
			idtype n;
			struct It {
				idtype c;
				idtype operator*() const { return c; }
				It &operator++() {
					++c;
					return *this;
				}
				bool operator!=(const It &o) const { return c != o.c; }
			};
			It begin() const { return {0}; }
			It end() const { return {n}; }
		};
	}    // namespace _intern

	// several errors on a mesh and stored state, serial
	template<int N, int ND, typename F>
	std::array<Norms, N> norms_each(const Mesh<ND> &mesh, F &&error) {
		scalar vol = 0.0;
		auto e     = _intern::accumulate<N>(mesh, _intern::AllCells{static_cast<idtype>(mesh.tree.size())}, error, vol);
		_intern::finish<N>(e, vol);
		return e;
	}

	// one error on a mesh and stored state, serial
	template<int ND, typename F>
	Norms norms(const Mesh<ND> &mesh, F &&error) {
		auto one = [&error](idtype c) { return std::array<scalar, 1>{error(c)}; };
		return norms_each<1>(mesh, one)[0];
	}

	// one error on a solver's owned cells, reduced over the ranks
	template<typename EQ, typename F>
	Norms norms(const Solver<EQ> &solver, F &&error) {
		auto one   = [&error](idtype c) { return std::array<scalar, 1>{error(c)}; };
		scalar vol = 0.0;
		auto e     = _intern::accumulate<1>(solver.mesh, solver.cell_view_own(), one, vol);
		if (solver.mpi.size > 1) {
			vol       = solver.mpi.sum(vol);
			e[0].l1   = solver.mpi.sum(e[0].l1);
			e[0].l2   = solver.mpi.sum(e[0].l2);
			e[0].linf = solver.mpi.max(e[0].linf);
		}
		_intern::finish<1>(e, vol);
		return e[0];
	}
}    // namespace dacti::driver::verify
