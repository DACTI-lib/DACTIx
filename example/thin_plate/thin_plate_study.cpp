// ----------------------------------------------------------------------------
// Supersonic flow over an infinitely thin flat plate: the studies of the case in
// thin_plate.hpp, serial.
//
//   --mode=<name>        converge (default): Cl and Cd over a range of finest
//                        levels, against shock-expansion theory
//                        acti: ACTI + AMR against global dt on the same adapting
//                        mesh and a uniform reference, per level
//   --levels=<lo>,<hi>   finest levels, default 6,10
//   --alpha=<deg>        angle of attack, default 30
//   --evolve=<name>      converge: muscl_hancock (default), acti, ssprk2
//   --travel=<c>         ACTI: finest cells a wave may cross per step, default
//                        the library's 3
//
// Results go to example/thin_plate/out: the convergence study to
// converge[_alpha<a>][_<evolve>][_travel<c>]/ (convergence.csv; history.csv, Cl
// and Cd over time; surface.csv, the pressure on the plate at the end), the ACTI
// study to acti[_alpha<a>]/acti.csv.
// ----------------------------------------------------------------------------

#include <chrono>
#include <fstream>

#include "options.hpp"
#include "thin_plate.hpp"
#include "thin_plate_analytical.hpp"

using namespace thin_plate;

namespace {
	constexpr int LEVEL_LO    = 6;
	constexpr int LEVEL_HI    = 10;
	constexpr int UNIFORM_MAX = 9;    // the finest level with a uniform reference: a uniform 10 is 2^20 cells over ~50,000 steps

	// ===== command line args =====================================================
	struct Args {
		std::string mode   = "converge";
		int level_lo       = LEVEL_LO;
		int level_hi       = LEVEL_HI;
		scalar alpha       = ALPHA;
		std::string evolve = EVOLVE;
		scalar travel      = TRAVEL;
		std::string out;    // example/thin_plate/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("mode", a.mode, {"converge", "acti"});
		opt.get("levels", a.level_lo, a.level_hi);
		opt.get("alpha", a.alpha);
		opt.get("evolve", a.evolve);
		opt.get("travel", a.travel);
		opt.done();
		a.out = opt.out;
		return a;
	}

	// ----- alpha, the scheme and the travel, off the defaults, for the folders --------
	std::string tag(const Args &a) {
		return example::tag("alpha", a.alpha, ALPHA) + example::tag("", a.evolve, std::string(EVOLVE)) + example::tag("travel", a.travel, TRAVEL);
	}

	// ===== one run of the case, stepped by hand ===================================
	struct Setup {
		Mesh<ND> mesh;
		eq_t eqn;
		Solver<eq_t> solver;

		Setup(int level, scalar alpha, bool uniform) :
		    mesh(level, L),
		    eqn(phy::make_fluid("air", "ideal")),
		    solver(eqn, with_plate(mesh, alpha, uniform)) {
			configure(solver);
		}
	};

	// Each level runs from the free stream to T_END and is sampled every SAMPLE_DT.
	// The steady value is the mean over the last WINDOW of the run, which also
	// averages out the staircase's small wobble; `settle` is how far that mean
	// moved from the window before it, so a run that has not reached steady state
	// says so rather than passing as a mesh error.
	constexpr scalar SAMPLE_DT  = 0.05;
	constexpr scalar WINDOW     = 0.2;    // share of T_END
	constexpr int N_TIME_LEVELS = 8;

	struct Sample {
		scalar t, cl, cd;
		long cells;
	};

	// ----- the pressure on every object face at the end of the run -----------------
	// placed on the chord: s from 0 at the leading edge to 1 at the trailing edge,
	// side +1 above the plate and -1 below. With dim, sgn and area it is the
	// integrand of pressure_force, so Cl and Cd can be taken apart along the chord.
	struct SurfaceFace {
		scalar s;
		int side;
		scalar x, y;
		int dim, sgn;
		scalar area, p;
	};

	std::vector<SurfaceFace> surface(const Setup &st, scalar alpha) {
		const scalar a   = alpha * DEG;
		const vect<2> t  = {std::cos(a), -std::sin(a)};    // along the plate, downstream
		const vect<2> n  = {std::sin(a), std::cos(a)};     // the upper surface's normal
		const vect<2> le = {-0.5 * CHORD * t[0], -0.5 * CHORD * t[1]};

		std::vector<SurfaceFace> out;
		for (const auto &bf: st.mesh.faces.object) {
			const auto x = st.mesh.face_center(bf);
			out.push_back({((x[0] - le[0]) * t[0] + (x[1] - le[1]) * t[1]) / CHORD,
			               bf.normal[0] * n[0] + bf.normal[1] * n[1] > 0 ? 1 : -1,
			               x[0],
			               x[1],
			               static_cast<int>(bf.dim()),
			               bf.sgn(),
			               st.mesh.face_area(bf.h),
			               st.solver.W_arr[bf.inner].p()});
		}
		return out;
	}

	// ----- when a run adapts: every `every` steps, at the flow times in `at`, or never
	struct AdaptPlan {
		int every                     = ADAPT_INTERVAL;
		const std::vector<scalar> *at = nullptr;
		bool uniform                  = false;
	};

	struct Row {
		int level;
		scalar h;
		bool ok   = true;    // false: the state broke (NaN), the run was stopped
		scalar cl = NAN, cd = NAN;
		scalar cl_settle = NAN, cd_settle = NAN;    // change of the mean over the last window
		scalar cl_spread = NAN, cd_spread = NAN;    // max - min over it
		long cells  = 0;                            // at the end
		int steps   = 0;
		scalar work = 0.0;    // cell updates
		double wall = 0.0;    // [s]
		std::vector<Sample> history;
		std::vector<SurfaceFace> surface;

		// ACTI study
		int adapts   = 0;
		scalar ideal = 1.0;                            // ACTI: global-dt updates over its own (observer::acti_gains)
		std::vector<scalar> adapt_t;                   // flow times it adapted at
		std::array<long, N_TIME_LEVELS> on_level{};    // ACTI: cells per time level at the end, coarsest first
	};

	struct Window {
		scalar mean = NAN, spread = NAN;
	};

	// over samples with t in (t0, t1]
	template<typename F>
	Window window(const std::vector<Sample> &h, scalar t0, scalar t1, F value) {
		scalar sum = 0.0, lo = MAX_VAL, hi = -MAX_VAL;
		int n = 0;
		for (const Sample &s: h) {
			if (s.t <= t0 + 1e-12 || s.t > t1 + 1e-12) continue;
			const scalar v  = value(s);
			sum            += v;
			lo              = std::min(lo, v);
			hi              = std::max(hi, v);
			n++;
		}
		return n ? Window{sum / n, hi - lo} : Window{};
	}

	Row advance(const Args &a, int level, const std::string &evolve, const AdaptPlan &plan = {}) {
		Setup s(level, a.alpha, plan.uniform);
		s.solver.apply_initial();

		const auto step    = driver::evolve::make<eq_t>(evolve);
		const auto cl_of   = driver::observer::lift_coefficient(s.eqn, Q_REF, CHORD).fn;
		const auto cd_of   = driver::observer::drag_coefficient(s.eqn, Q_REF, CHORD).fn;
		const bool is_acti = evolve == "acti";
		auto gains         = driver::observer::acti_gains<eq_t>();
		driver::evolve::ActiLimits limits;
		limits.cell_travel = a.travel;

		Row r;
		r.level       = level;
		r.h           = s.mesh.h_min;
		scalar t      = 0.0;
		int n_sample  = 1;
		const auto t0 = std::chrono::steady_clock::now();

		while (T_END - t > 1e-12 * T_END) {
			const scalar t_next  = std::min(T_END, n_sample * SAMPLE_DT);
			t                   += step(s.solver, CFL, t, t_next - t, limits);
			r.steps++;

			if (is_acti) {
				for (const int l: s.solver.acti_level_arr)
					if (l >= 0) r.work += static_cast<scalar>(1 << l);
			} else
				r.work += static_cast<scalar>(s.mesh.num_active_leaves());

			const bool due = plan.uniform ? false
			                 : plan.at    ? r.adapts < static_cast<int>(plan.at->size()) && t >= (*plan.at)[r.adapts] - 1e-12 * T_END
			                              : r.steps % plan.every == 0;
			if (due) {
				s.solver.adapt(t, REFINE_TOL, COARSEN_TOL);
				r.adapt_t.push_back(t);
				r.adapts++;
			}

			if (t >= t_next - 1e-12 * T_END) {
				r.history.push_back({t, cl_of(s.solver), cd_of(s.solver), s.mesh.num_active_leaves()});
				n_sample++;
				if (!std::isfinite(r.history.back().cl)) {
					r.ok = false;
					break;
				}
			}
		}

		r.wall  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		r.cells = s.mesh.num_active_leaves();
		if (!r.ok) return r;
		r.surface = surface(s, a.alpha);
		if (is_acti) {
			r.ideal = gains.fn(s.solver);
			for (const int l: s.solver.acti_level_arr)
				if (l >= 0) r.on_level[std::min(l, N_TIME_LEVELS - 1)]++;
		}

		const scalar w    = WINDOW * T_END;
		const auto cl     = [](const Sample &x) { return x.cl; };
		const auto cd     = [](const Sample &x) { return x.cd; };
		const Window cl_w = window(r.history, T_END - w, T_END, cl);
		const Window cd_w = window(r.history, T_END - w, T_END, cd);
		r.cl              = cl_w.mean;
		r.cd              = cd_w.mean;
		r.cl_spread       = cl_w.spread;
		r.cd_spread       = cd_w.spread;
		r.cl_settle       = r.cl - window(r.history, T_END - 2 * w, T_END - w, cl).mean;
		r.cd_settle       = r.cd - window(r.history, T_END - 2 * w, T_END - w, cd).mean;
		return r;
	}

	// ===== the convergence of Cl and Cd ==========================================
	void convergence_study(const Args &a) {
		const Exact ex = exact(a.alpha);
		spdlog::info("thin plate, Mach {:.1f} at {} deg, {}, to t = {}: Cl and Cd against shock-expansion theory (Cl = {:.5f}, Cd = {:.5f})",
		             MACH,
		             a.alpha,
		             a.evolve,
		             T_END,
		             ex.cl,
		             ex.cd);
		spdlog::info("  {:<6} {:<8} {:<8} {:<10} {:<10} {:<10} {:<10} {:<10} {:<10} {:<8}", "level", "c/h", "cells", "Cl", "Cl err", "Cd", "Cd err", "Cl settle", "Cl spread", "wall");

		std::vector<Row> rows;
		// ACTI adapts after every ACTI step: dt_glob is up to `travel` finest
		// cells, so every 4th step would let a front run 4 * travel cells past the
		// refined buffer of a few
		const AdaptPlan plan = a.evolve == "acti" ? AdaptPlan{.every = 1} : AdaptPlan{};
		for (int l = a.level_lo; l <= a.level_hi; l++) {
			rows.push_back(advance(a, l, a.evolve, plan));
			const Row &r = rows.back();
			if (!r.ok) {
				spdlog::info("  {:<6} {:<8.0f} broke by t = {:.3f} (NaN)", l, CHORD / r.h, r.history.empty() ? 0.0 : r.history.back().t);
				continue;
			}
			std::string order;
			if (rows.size() > 1 && rows[rows.size() - 2].ok) {
				const Row &p = rows[rows.size() - 2];
				order        = spdlog::fmt_lib::format("   order {:.2f} / {:.2f}", std::log2(std::abs(p.cl - ex.cl) / std::abs(r.cl - ex.cl)), std::log2(std::abs(p.cd - ex.cd) / std::abs(r.cd - ex.cd)));
			}
			spdlog::info("  {:<6} {:<8.0f} {:<8} {:<10.5f} {:<+10.2e} {:<10.5f} {:<+10.2e} {:<+10.1e} {:<10.1e} {:<8.1f}{}", l, CHORD / r.h, r.cells, r.cl, (r.cl - ex.cl) / ex.cl, r.cd, (r.cd - ex.cd) / ex.cd, r.cl_settle, r.cl_spread, r.wall, order);
		}

		const std::string dir = a.out + "/converge" + tag(a);
		const std::string csv = dir + "/convergence.csv";
		io::check_path(csv);
		{
			std::ofstream f(csv);
			f << "level,h,ok,cl,cd,cl_exact,cd_exact,cl_settle,cd_settle,cl_spread,cd_spread,cells,steps,updates,wall\n";
			for (const Row &r: rows)
				f << spdlog::fmt_lib::format("{},{:.8e},{},{:.8e},{:.8e},{:.8e},{:.8e},{:.3e},{:.3e},{:.3e},{:.3e},{},{},{:.6e},{:.2f}\n", r.level, r.h, r.ok ? 1 : 0, r.cl, r.cd, ex.cl, ex.cd, r.cl_settle, r.cd_settle, r.cl_spread, r.cd_spread, r.cells, r.steps, r.work, r.wall);
			spdlog::info("thin plate: wrote {}", csv);
		}
		{
			const std::string hist = dir + "/history.csv";
			std::ofstream f(hist);
			f << "level,t,cl,cd,cells\n";
			for (const Row &r: rows)
				for (const Sample &x: r.history) f << spdlog::fmt_lib::format("{},{:.6e},{:.8e},{:.8e},{}\n", r.level, x.t, x.cl, x.cd, x.cells);
			spdlog::info("thin plate: wrote {}", hist);
		}
		{
			const std::string surf = dir + "/surface.csv";
			std::ofstream f(surf);
			f << "level,s,side,x,y,dim,sgn,area,p\n";
			for (const Row &r: rows)
				for (const SurfaceFace &x: r.surface)
					f << spdlog::fmt_lib::format("{},{:.8e},{},{:.8e},{:.8e},{},{},{:.8e},{:.8e}\n", r.level, x.s, x.side, x.x, x.y, x.dim, x.sgn, x.area, x.p);
			spdlog::info("thin plate: wrote {}", surf);
		}
	}

	// ===== ACTI against global dt on the adapting mesh ============================
	// Per finest level, from the free stream to T_END:
	//
	//   uniform   global dt, uniform at the finest level     the reference
	//   acti      ACTI, AMR, adapts after every ACTI step
	//   amr       global dt, the same AMR, adapts at acti's flow times
	//   amr_own   global dt, the case's own cadence (every ADAPT_INTERVAL steps)
	//
	// amr against acti is what the time levels alone cost and save: the same
	// refinement and the same adapts. amr_own is what a global-dt run of the case
	// does by default; adapting 4x as often as it would at acti's times, it is not
	// the fair comparison, only the everyday one. Cost is counted in cell updates
	// (a cell on time level l is integrated 2^l times per ACTI step) as well as
	// wall time. Run the study alone: the wall times are only comparable within
	// one quiet session.
	// =============================================================================
	void acti_study(const Args &a) {
		const Exact ex = exact(a.alpha);
		struct PerfRow {
			int level;
			Row uni, acti, amr, own;
			bool has_uni;
		};
		std::vector<PerfRow> rows;

		spdlog::info("thin plate, Mach {:.1f} at {} deg, to t = {}: ACTI + AMR against global dt", MACH, a.alpha, T_END);
		for (int l = a.level_lo; l <= a.level_hi; l++) {
			PerfRow r{l, {}, {}, {}, {}, l <= UNIFORM_MAX};
			if (r.has_uni) r.uni = advance(a, l, "muscl_hancock", {.uniform = true});
			r.acti = advance(a, l, "acti", {.every = 1});
			r.amr  = advance(a, l, "muscl_hancock", {.at = &r.acti.adapt_t});
			r.own  = advance(a, l, "muscl_hancock");
			spdlog::info("  level {} done: uniform {:.1f} s, acti {:.1f} s, amr {:.1f} s, amr_own {:.1f} s; adapts {} / {} / {}", l, r.uni.wall, r.acti.wall, r.amr.wall, r.own.wall, r.acti.adapts, r.amr.adapts, r.own.adapts);
			rows.push_back(std::move(r));
		}

		const auto err = [](scalar v, scalar e) { return 100.0 * (v - e) / e; };
		spdlog::info("  Cl / Cd error [%]");
		spdlog::info("  {:<6} {:<8} {:<20} {:<20} {:<20} {:<20}", "level", "c/h", "uniform", "acti", "amr (acti's adapts)", "amr_own");
		for (const PerfRow &r: rows) {
			std::string line = spdlog::fmt_lib::format("  {:<6} {:<8.0f}", r.level, CHORD / r.acti.h);
			for (const Row *x: {&r.uni, &r.acti, &r.amr, &r.own}) {
				if (x == &r.uni && !r.has_uni)
					line += spdlog::fmt_lib::format(" {:<20}", "-");
				else if (!x->ok)
					line += spdlog::fmt_lib::format(" {:<20}", "broke");
				else
					line += spdlog::fmt_lib::format(" {:+8.3f} / {:+8.3f}  ", err(x->cl, ex.cl), err(x->cd, ex.cd));
			}
			spdlog::info("{}", line);
		}

		spdlog::info("  ACTI's own gain over amr: ideal (observer acti_gains), cell updates, wall; and over amr_own");
		spdlog::info("  {:<6} {:<8} {:<8} {:<8} {:<10} {:<10} {:<24}", "level", "ideal", "updates", "wall", "own: upd", "own: wall", "cells per time level");
		for (const PerfRow &r: rows) {
			std::string line = spdlog::fmt_lib::format("  {:<6} {:<8.3f} {:<8.3f} {:<8.3f} {:<10.3f} {:<10.3f} ", r.level, r.acti.ideal, r.amr.work / r.acti.work, r.amr.wall / r.acti.wall, r.own.work / r.acti.work, r.own.wall / r.acti.wall);
			for (const long n: r.acti.on_level)
				if (n) line += spdlog::fmt_lib::format("{} ", n);
			spdlog::info("{}", line);
		}

		spdlog::info("  cost relative to uniform: cells at the end / cell updates / wall");
		for (const PerfRow &r: rows) {
			if (!r.has_uni) continue;
			std::string line = spdlog::fmt_lib::format("  {:<6}", r.level);
			for (const Row *x: {&r.acti, &r.amr, &r.own})
				line += spdlog::fmt_lib::format("  {:.3f} / {:.3f} / {:.3f} ", static_cast<scalar>(x->cells) / static_cast<scalar>(r.uni.cells), x->work / r.uni.work, x->wall / r.uni.wall);
			spdlog::info("{}", line);
		}

		const std::string csv = a.out + "/acti" + example::tag("alpha", a.alpha, ALPHA) + "/acti.csv";
		io::check_path(csv);
		std::ofstream f(csv);
		f << "level,h,run,ok,cl,cd,cl_exact,cd_exact,cl_settle,cl_spread,cells,steps,adapts,updates,ideal_gain,wall";
		for (int k = 0; k < N_TIME_LEVELS; k++) f << ",on_level" << k;
		f << "\n";
		for (const PerfRow &r: rows)
			for (const auto &[name, x]: {std::pair{"uniform", &r.uni}, std::pair{"acti", &r.acti}, std::pair{"amr", &r.amr}, std::pair{"amr_own", &r.own}}) {
				if (x == &r.uni && !r.has_uni) continue;
				f << spdlog::fmt_lib::format("{},{:.8e},{},{},{:.8e},{:.8e},{:.8e},{:.8e},{:.3e},{:.3e},{},{},{},{:.6e},{:.4f},{:.2f}", r.level, x->h, name, x->ok ? 1 : 0, x->cl, x->cd, ex.cl, ex.cd, x->cl_settle, x->cl_spread, x->cells, x->steps, x->adapts, x->work, x->ideal, x->wall);
				for (const long n: x->on_level) f << "," << n;
				f << "\n";
			}
		spdlog::info("thin plate: wrote {}", csv);
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv);

	// ===== the study ===============================================================
	if (args.mode == "converge")
		convergence_study(args);
	else
		acti_study(args);
	return 0;
}
