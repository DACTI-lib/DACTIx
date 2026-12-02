#pragma once

#include <fstream>

#include "driver.hpp"

// =================================================================================
// What the oscillating droplet is scored on, and against what: the closed-form
// answers of a mode-2 droplet, the time history sampled during the run,
// the period and decay read off it, and the reports.
// =================================================================================
namespace droplet_osc {
	using namespace dacti;

	// ===== the droplet and its exact answers =====================================
	// r(theta) = R (1 + eps cos 2 theta), rho_l inside and rho_g outside. The shape
	// encloses pi R^2 (1 + eps^2/2), so the answers use the equal-area radius.
	// =============================================================================
	struct Droplet {
		scalar R, rho_l, rho_g, sigma, eps;

		scalar eq_radius() const { return R * std::sqrt(1.0 + 0.5 * eps * eps); }
		scalar area() const { return PI * R * R * (1.0 + 0.5 * eps * eps); }

		// ----- omega_n^2 = n (n^2 - 1) sigma / ((rho_l + rho_g) R^3) -------------
		scalar omega(int n = 2) const {
			const scalar Re = eq_radius();
			return std::sqrt(static_cast<scalar>(n * (n * n - 1)) * sigma / ((rho_l + rho_g) * Re * Re * Re));
		}
		scalar period() const { return 2.0 * PI / omega(); }

		// ----- perimeter, by quadrature ------------------------------------------
		// not the 2 pi R (1 + eps^2) expansion: the excess is a difference of two
		// perimeters that agree to O(eps^2), and the expansion is 2 % off in it
		scalar perimeter(int n = 4096) const {
			scalar s        = 0.0;
			const scalar dt = 2.0 * PI / static_cast<scalar>(n);
			for (int k = 0; k < n; k++) {
				const scalar th  = (static_cast<scalar>(k) + 0.5) * dt;
				const scalar r   = R * (1.0 + eps * std::cos(2.0 * th));
				const scalar rp  = -2.0 * R * eps * std::sin(2.0 * th);
				s               += std::sqrt(r * r + rp * rp) * dt;
			}
			return s;
		}

		// ----- the area of a tanh profile of this width --------------------------
		// more than the sharp shape's by pi^3 w^2 / 12 (Gauss-Bonnet), whatever the
		// shape: 2.9 % at level 6, so the area is scored against this
		scalar diffuse_area(scalar width) const { return area() + PI * PI * PI * width * width / 12.0; }

		// ----- what the oscillation has to spend, and so the peak of E_k ---------
		scalar excess_energy() const { return sigma * (perimeter() - 2.0 * PI * eq_radius()); }

		// ----- d2 of the exact shape ---------------------------------------------
		// the leading-order 2 eps is 2 % off at eps = 0.1
		scalar initial_d2() const {
			const scalar e2 = eps * eps;
			return (4.0 * eps + 3.0 * eps * e2) / (2.0 + 6.0 * e2 + 0.75 * e2 * e2);
		}
	};

	// ===== the time history ======================================================
	// d2 = (<x^2> - <y^2>) / (<x^2> + <y^2>), alpha-weighted: the mode-2 amplitude
	// without reconstructing the interface. es = sigma * integral |grad alpha|, the
	// surface energy. a_lo and a_hi are alpha's range: outside [0, 1] the run is
	// unstable and every other number is measuring the aftermath.
	// =============================================================================
	struct Sample {
		scalar t, d2, ek, es, xc, yc, area;
		scalar a_lo, a_hi;
	};

	template<typename EQ>
	Sample sample(const Solver<EQ> &solver, scalar t, const Droplet &drop) {
		const auto &mesh = solver.mesh;
		scalar m = 0.0, mx = 0.0, my = 0.0, mxx = 0.0, myy = 0.0;
		scalar ek = 0.0, per = 0.0;
		scalar a_lo = 1.0, a_hi = 0.0;

		for (idtype i = 0; i < static_cast<idtype>(mesh.tree.size()); i++) {
			if (!mesh.is_active(i) || !mesh.is_owned(i)) continue;

			const auto &W    = solver.W_arr[i];
			const scalar a   = W.a();
			const scalar vol = mesh.cell_volume(i);
			const auto x     = mesh.cell_center(i);

			a_lo = std::min(a_lo, a);
			a_hi = std::max(a_hi, a);

			m   += a * vol;
			mx  += a * vol * x[0];
			my  += a * vol * x[1];
			mxx += a * vol * x[0] * x[0];
			myy += a * vol * x[1] * x[1];

			ek += 0.5 * W.rho() * (W.u(0) * W.u(0) + W.u(1) * W.u(1)) * vol;

			scalar g2 = 0.0;
			for (int d = 0; d < 2; d++) g2 += solver.grad_arr[i].a(d) * solver.grad_arr[i].a(d);
			per += std::sqrt(g2) * vol;
		}

		Sample s{};
		s.t    = t;
		s.a_lo = a_lo;
		s.a_hi = a_hi;
		s.ek   = ek;
		s.es   = drop.sigma * per;
		s.area = m;
		if (m > 0.0) {
			s.xc            = mx / m;
			s.yc            = my / m;
			const scalar vx = mxx / m - s.xc * s.xc;
			const scalar vy = myy / m - s.yc * s.yc;
			s.d2            = vx + vy > 0.0 ? (vx - vy) / (vx + vy) : 0.0;
		}
		return s;
	}

	inline void write_history(const std::string &path, const std::vector<Sample> &h) {
		std::ofstream f(path);
		f << "t,d2,ek,es,e_total,xc,yc,area,a_lo,a_hi\n";
		for (const auto &s: h)
			f << spdlog::fmt_lib::format("{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}\n",
			                             s.t,
			                             s.d2,
			                             s.ek,
			                             s.es,
			                             s.ek + s.es,
			                             s.xc,
			                             s.yc,
			                             s.area,
			                             s.a_lo,
			                             s.a_hi);
	}

	// ===== period and decay, read off the history ================================
	// Zero crossings of d2 are half a period apart, so a line through (k, t_k) has
	// slope T/2; fitting all of them keeps one badly resolved crossing from setting
	// the answer. The decay is a line through the log of the half-cycle peaks.
	// =============================================================================
	struct Fit {
		scalar period = 0.0;
		scalar decay  = 0.0;    // fraction of amplitude lost per period
		scalar amp    = 0.0;    // peak |d2| of the first half cycle
		int crossings = 0;
		int cycles    = 0;    // half cycles the decay fit used
	};

	inline Fit fit_history(const std::vector<Sample> &h) {
		Fit f;
		if (h.size() < 3) return f;

		// the mean is removed: the equilibrium shape is a circle only to O(eps^2)
		scalar mean = 0.0;
		for (const auto &s: h) mean += s.d2;
		mean /= static_cast<scalar>(h.size());

		std::vector<scalar> tc, amp;
		scalar peak = 0.0;

		for (size_t i = 1; i < h.size(); i++) {
			const scalar a = h[i - 1].d2 - mean;
			const scalar b = h[i].d2 - mean;

			peak = std::max(peak, std::abs(b));
			if (a == 0.0 || (a < 0.0) == (b < 0.0)) continue;

			tc.push_back(h[i - 1].t + (h[i].t - h[i - 1].t) * a / (a - b));
			amp.push_back(peak);
			peak = 0.0;
		}

		f.crossings = static_cast<int>(tc.size());
		f.amp       = amp.empty() ? 0.0 : amp[0];
		if (f.crossings < 2) return f;

		const scalar n = static_cast<scalar>(f.crossings);
		scalar sk = 0.0, st = 0.0, skk = 0.0, skt = 0.0;
		for (int k = 0; k < f.crossings; k++) {
			const scalar kk = static_cast<scalar>(k);

			sk  += kk;
			st  += tc[static_cast<size_t>(k)];
			skk += kk * kk;
			skt += kk * tc[static_cast<size_t>(k)];
		}
		f.period = 2.0 * (n * skt - sk * st) / (n * skk - sk * sk);

		// amp[0] is dropped: its interval starts at t = 0, not at a crossing, so
		// it is not a half cycle and its peak is not comparable with the rest
		scalar sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
		for (int k = 1; k < f.crossings; k++) {
			const size_t j = static_cast<size_t>(k);
			if (amp[j] <= 0.0) continue;
			const scalar tm = 0.5 * (tc[j - 1] + tc[j]);
			const scalar y  = std::log(amp[j]);

			sx  += tm;
			sy  += y;
			sxx += tm * tm;
			sxy += tm * y;
			f.cycles++;
		}
		if (f.cycles >= 2) {
			const scalar dn    = static_cast<scalar>(f.cycles);
			const scalar slope = (dn * sxy - sx * sy) / (dn * sxx - sx * sx);
			f.decay            = 1.0 - std::exp(slope * f.period);
		}
		return f;
	}

	// ===== the reports ===========================================================
	inline void report_exact(const Droplet &drop) {
		spdlog::info("oscillating droplet -- exact");
		spdlog::info("  mode-2 frequency    omega = sqrt(6 sigma/(rho_sum R^3)) = {:.6f}", drop.omega());
		spdlog::info("  period              T = 2 pi / omega = {:.6f}", drop.period());
		spdlog::info("  equal-area radius   R_eq = {:.6f}   (perimeter {:.6f})", drop.eq_radius(), drop.perimeter());
		spdlog::info("  droplet area        {:.6f}", drop.area());
		spdlog::info("  initial d2          {:.6f}", drop.initial_d2());
		spdlog::info("  peak kinetic energy sigma (P - 2 pi R_eq) = {:.6e}", drop.excess_energy());
		spdlog::info("  amplitude decay     0   (inviscid)");
		spdlog::info("  centroid            0   (no external force)");
	}

	// ----- measured against exact; width is the initial interface's ------------
	inline void report_measured(const std::vector<Sample> &h, const Fit &f, const Droplet &drop, scalar width) {
		if (h.empty()) return;

		const scalar T_ex  = drop.period();
		const scalar E_ex  = drop.excess_energy();
		const scalar A_ex  = drop.diffuse_area(width);
		const scalar d2_ex = drop.initial_d2();

		scalar ek_max = 0.0, e_lo = 1e30, e_hi = -1e30, xc_max = 0.0;
		for (const auto &s: h) {
			ek_max = std::max(ek_max, s.ek);
			e_lo   = std::min(e_lo, s.ek + s.es);
			e_hi   = std::max(e_hi, s.ek + s.es);
			xc_max = std::max(xc_max, std::sqrt(s.xc * s.xc + s.yc * s.yc));
		}
		const scalar e0 = h.front().ek + h.front().es;
		const scalar e1 = h.back().ek + h.back().es;

		const auto row = [](const char *what, scalar got, scalar ex) {
			spdlog::info("  {:<24} {:>14.6f} {:>14.6f} {:>9.2f}%", what, got, ex, ex != 0.0 ? 100.0 * (got - ex) / ex : 0.0);
		};

		spdlog::info("oscillating droplet -- measured over {:.4f} ({:.2f} periods)", h.back().t, h.back().t / T_ex);
		spdlog::info("  {:<24} {:>14} {:>14} {:>10}", "", "measured", "exact", "error");
		row("period", f.period, T_ex);
		spdlog::info("      from {} zero crossings of d2, {} half cycles in the decay fit", f.crossings, f.cycles);
		row("initial d2", h.front().d2, d2_ex);
		row("droplet area, start", h.front().area, A_ex);
		spdlog::info("  {:<24} {:>13.2f}% {:>14}    the area is what alpha conserves",
		             "droplet area, drift",
		             100.0 * (h.back().area - h.front().area) / h.front().area,
		             "0");

		// the excess is a difference of two perimeters, so at eps = 0 it is
		// quadrature roundoff: no mode, and nothing to divide by
		if (E_ex > 1e-6 * drop.sigma * drop.perimeter()) {
			spdlog::info("  {:<24} {:>14.6e} {:>14.6e} {:>9.2f}%", "peak kinetic energy", ek_max, E_ex, 100.0 * (ek_max - E_ex) / E_ex);

			// against the d2 the mesh actually carries: the energy goes as its
			// square, and sampling the shape on cell centres sets d2 a few percent
			// low before the force has done anything. The row to read
			const scalar rat  = d2_ex != 0.0 ? h.front().d2 / d2_ex : 1.0;
			const scalar E_ic = E_ex * rat * rat;
			spdlog::info("  {:<24} {:>14.6e} {:>14.6e} {:>9.2f}%    <- for the d2 on the mesh",
			             "  same, mesh amplitude",
			             ek_max,
			             E_ic,
			             100.0 * (ek_max - E_ic) / E_ic);
			spdlog::info("  {:<24} {:>13.2f}% {:>14}    per period, of the initial amplitude", "amplitude decay", 100.0 * f.decay, "0");
			spdlog::info("  {:<24} {:>13.2f}% {:>14}    of the excess {:.3e}", "energy drift, end", 100.0 * (e1 - e0) / E_ex, "0", E_ex);
			spdlog::info("  {:<24} {:>13.2f}% {:>14}    of the excess", "energy swing, peak", 100.0 * (e_hi - e_lo) / E_ex, "0");
		} else {
			spdlog::info("  {:<24} {:>14.6e} {:>14}    no mode, so no scale to divide by", "peak kinetic energy", ek_max, "0");
			spdlog::info("  {:<24} {:>14.6e} {:>14}", "energy drift, end", e1 - e0, "0");
		}

		// momentum, against the radius
		spdlog::info("  {:<24} {:>14.3e} {:>14}    {:.3f}% of R", "centroid |x| max", xc_max, "0", 100.0 * xc_max / drop.R);

		// admissibility: read this first. A few ULP either side is roundoff; a
		// compression instability is orders above
		scalar under = 0.0, over = 0.0;
		for (const auto &s: h) {
			under = std::max(under, -s.a_lo);
			over  = std::max(over, s.a_hi - 1.0);
		}
		constexpr scalar A_TOL = 1e-9;
		const scalar excursion = std::max(under, over);
		spdlog::info("  {:<24} {:>14.3e} {:>14}    {}",
		             "alpha excursion",
		             excursion,
		             "0",
		             excursion > A_TOL ? "UNSTABLE: alpha left [0,1]" : "within roundoff of [0,1]");
	}

	// ----- the adapted mesh: the cells per level --------------------------------
	// The interface band has to be at the finest level; a run with few cells
	// there has coarsened the one region that cannot be coarsened.
	inline void report_mesh(const Mesh<2> &mesh, int max_level) {
		std::vector<long> per(static_cast<size_t>(max_level) + 1, 0);
		long total = 0;

		for (idtype i = 0; i < static_cast<idtype>(mesh.tree.size()); i++) {
			if (!mesh.is_active(i) || !mesh.is_owned(i)) continue;
			const int l = mesh.tree[i].level;
			if (l >= 0 && l <= max_level) per[static_cast<size_t>(l)]++;
			total++;
		}

		const long uniform = 1L << (2 * max_level);
		spdlog::info("adapted mesh -- {} cells against {} uniform at level {} ({:.1f}x fewer)",
		             total,
		             uniform,
		             max_level,
		             total > 0 ? static_cast<double>(uniform) / static_cast<double>(total) : 0.0);
		for (int l = 0; l <= max_level; l++)
			if (per[static_cast<size_t>(l)] > 0)
				spdlog::info("    level {:<2} {:>8}  {:>5.1f}%",
				             l,
				             per[static_cast<size_t>(l)],
				             100.0 * static_cast<double>(per[static_cast<size_t>(l)]) / static_cast<double>(total));
	}
}    // namespace droplet_osc
