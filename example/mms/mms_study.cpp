// ----------------------------------------------------------------------------
// Manufactured solution for the compressible Navier-Stokes equations -- the
// studies of the case in mms.hpp.
//
//   --mode=<name>      converge (default): error against the exact field over a
//                      range of uniform mesh levels, one row per level
//                      residual: dU/dt of the exact field at t = 0 (fluxes plus
//                      source) per level; the truncation error, which has to fall
//                      as h^2 if the source and the scheme agree
//                      graded: the same on a frozen graded mesh, global dt and
//                      ACTI, against the uniform mesh
//                      time: temporal order at a fixed graded mesh, global dt and
//                      ACTI, with the travelling field
//   --levels=<lo>,<hi> converge, residual, graded: mesh levels, default 5,7
//   --level=<n>        time: mesh level, default 6
//   --times=<x>        convective times L / u0 to run, default 3
//   --evolve=<name>    converge: muscl_hancock (default), acti, ssprk2, forward_euler
//   --mu=<x>           dynamic viscosity [Pa s], default 1
//   --cfl=<x>          default 0.4
//   --speed=<x>        c: the pattern travels at this speed [m/s], default 0
//                      (steady); time: default 50
//   --inviscid         Euler: viscous flux off, and the source without it
//   --point            the source at the cell centre rather than its 2 x 2
//                      Gauss average (Case::source_cell)
//   --depth=<k>        graded, time: coarsest level is finest - k, default 2
//   --skip-uniform     graded: without the uniform reference runs
//   --no-sync          ACTI with Solver::acti_sync_grad off, Eqs. 26 and 27
//                      together. graded: as a fourth run; converge: in place of
//                      --evolve=acti's; time: as a third run. It needs --speed: a
//                      steady field has dW/dt = 0 and nothing to synchronise
//
// Results go to example/mms/out: convergence[_mu<x>|_inviscid][_c<speed>]
// [_<evolve>][_nosync][_cfl<x>].csv, graded<k>[_mu<x>|_inviscid][_c<speed>]
// [_levels<lo>-<hi>].csv and time_graded<k>_level<n>[...].csv, with the final
// fields of the time study's runs at its largest step under time_<...>/.
// ----------------------------------------------------------------------------

#include <chrono>
#include <fstream>
#include <functional>

#include "mms.hpp"
#include "mms_report.hpp"
#include "options.hpp"

using namespace mms;

namespace {
	constexpr int LEVEL_LO = 5;
	constexpr int LEVEL_HI = 7;

	// ===== a run at its own CFL step, sampled on the way =========================
	// Starts from the exact field and runs for the given convective times; the
	// error is sampled so the settling shows, and the result is the value at the
	// end. The steps are capped onto the sample times, as the Driver does.
	// =============================================================================
	struct Run {
		int level    = 0;
		long cells   = 0;
		scalar fine  = 0.0;    // share of the cells on the finest level
		int steps    = 0;
		scalar dt    = 0.0;    // the last step
		int t_levels = 1;      // most time levels in any step
		scalar work  = 0.0;    // cell updates
		scalar ideal = 1.0;    // ACTI: global-dt updates over its own (observer::acti_gains)
		double wall  = 0.0;    // [s]
		Error e;
		Totals drift{};    // of the conserved totals, relative to their amplitudes
		std::vector<Error> samples;
	};

	Run advance(const Case &cs, int level, scalar times, scalar cfl, const std::string &evolve, const Graded &g, bool sync_grad = true) {
		Mesh<ND> mesh = make_mesh(level);
		auto eqn      = make_equation(cs);
		Solver<eq_t> solver(eqn, mesh);
		configure(solver, cs);
		freeze_graded(solver, mesh, level, g);
		solver.acti_sync_grad = sync_grad;

		const auto step        = driver::evolve::make<eq_t>(evolve);
		const bool is_acti     = evolve == "acti";
		const scalar dt_sample = cs.t_conv / SAMPLES;
		const scalar t_end     = times * cs.t_conv;

		Run r;
		r.level = level;
		r.cells = mesh.num_active_leaves();
		r.fine  = static_cast<scalar>(count_at_level(mesh, level)) / static_cast<scalar>(r.cells);

		const Totals start = verify::totals(solver);
		const Totals net   = net_source(solver, mesh, cs, 0.0);

		scalar t      = 0.0;
		int k         = 1;
		const auto t0 = std::chrono::steady_clock::now();
		while (t_end - t > 1e-12 * t_end) {
			const scalar t_next  = std::min(k * dt_sample, t_end);
			r.dt                 = step(solver, cfl, t, t_next - t, {});
			t                   += r.dt;
			r.steps++;
			r.work += verify::cell_updates(solver, is_acti);
			if (is_acti) r.t_levels = std::max(r.t_levels, verify::time_levels(solver.acti_level_arr));
			if (std::abs(t - t_next) <= 1e-9 * dt_sample) {
				r.samples.push_back(measure(solver, mesh, cs, t));
				print_error("  ", t / cs.t_conv, r.samples.back());
				k++;
			}
		}
		r.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		r.e    = measure(solver, mesh, cs, t);
		if (is_acti) r.ideal = driver::observer::acti_gains<eq_t>().fn(solver);
		r.drift = drift(verify::totals(solver), start, cs);
		print_conservation(net, r.drift, t / cs.t_conv);
		if (g.on()) print_breakdown(solver, mesh, cs, t, level - g.depth, level);
		return r;
	}

	// ===== convergence on the uniform mesh =======================================
	void convergence_study(const Case &cs,
	                       int level_lo,
	                       int level_hi,
	                       scalar times,
	                       scalar cfl,
	                       const std::string &evolve,
	                       bool sync_grad,
	                       const std::string &out) {
		spdlog::info("mms: {}, mu = {} Pa s, c = {} m/s, {:.1f} convective times, evolve {}{}, CFL {}; error against the exact field",
		             cs.name(),
		             cs.P.mu,
		             cs.P.c,
		             times,
		             evolve,
		             sync_grad ? "" : " without the gradient synchronisation",
		             cfl);

		std::vector<Run> rows;
		for (int l = level_lo; l <= level_hi; l++) {
			spdlog::info("level {} ({} cells per side)", l, 1 << l);
			rows.push_back(advance(cs, l, times, cfl, evolve, Graded{}, sync_grad));
			spdlog::info("  {} steps, last dt {:.3e}, {} time levels, {:.1f} s",
			             rows.back().steps,
			             rows.back().dt,
			             rows.back().t_levels,
			             rows.back().wall);
		}

		spdlog::info("  L2 error per field, order below each row pair");
		print_table_head();
		for (size_t i = 0; i < rows.size(); i++) {
			print_table_row(std::to_string(rows[i].level), rows[i].e);
			if (i > 0) print_table_order(rows[i - 1].e, rows[i].e);
		}

		const std::string csv = out + "/convergence" + cs.tag() + cs.travel_tag() + example::tag("", evolve, std::string(EVOLVE)) +
		                        (sync_grad ? "" : "_nosync") + example::tag("cfl", cfl, CFL) + ".csv";
		io::check_path(csv);
		std::ofstream f(csv);
		f << "level,h,steps,dt,time_levels,wall,l2_rho,l2_u,l2_v,l2_p,linf_rho,linf_u,linf_v,linf_p\n";
		for (const Run &r: rows) {
			f << spdlog::fmt_lib::format("{},{:.8e},{},{:.8e},{},{:.3f}", r.level, BOX_L / static_cast<scalar>(1 << r.level), r.steps, r.dt, r.t_levels, r.wall);
			for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", r.e.l2[k]);
			for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", r.e.linf[k]);
			f << "\n";
		}
		spdlog::info("mms: wrote {}", csv);
	}

	// ===== the truncation error ==================================================
	// With the exact field in the cells, dU/dt = -div(F - Fv)_h + S is the scheme's
	// truncation error, and S is what the flux divergence has to balance. Their
	// ratio is the check that the derivation and the code mean the same equations:
	// it has to be small and fall as h^2. An O(1) ratio is a sign, a definition or
	// an index that differs between the two.
	// =============================================================================
	void residual_study(const Case &cs, int level_lo, int level_hi) {
		spdlog::info("mms: {}, mu = {} Pa s; L2 of dU/dt at t = 0 over L2 of the source, per equation", cs.name(), cs.P.mu);
		spdlog::info("  {:<6} {:<11} {:<11} {:<11} {:<11}   {}", "level", "mass", "x-mom", "y-mom", "energy", "|S| L2");
		std::array<scalar, 4> prev{};
		for (int l = level_lo; l <= level_hi; l++) {
			Mesh<ND> mesh = make_mesh(l);
			auto eqn      = make_equation(cs);
			Solver<eq_t> solver(eqn, mesh);
			configure(solver, cs);
			solver.compute_dUdt(0.0);

			std::array<scalar, 4> res{}, src{};
			for (size_t i = 0; i < solver.dUdt_arr.size(); i++) {
				const idtype c = static_cast<idtype>(i);
				if (!mesh.is_active(c)) continue;
				const eq_t::solu_t S = cs.source(mesh.cell_center(c), 0.0);
				for (int k = 0; k < 4; k++) {
					res[k] += solver.dUdt_arr[i][k] * solver.dUdt_arr[i][k];
					src[k] += S[k] * S[k];
				}
			}
			std::string line = spdlog::fmt_lib::format("  {:<6}", l);
			for (int k = 0; k < 4; k++) {
				res[k]  = std::sqrt(res[k] / src[k]);
				line   += spdlog::fmt_lib::format(" {:.4e} ", res[k]);
			}
			line += "  ";
			for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:.3e}", std::sqrt(src[k] / static_cast<scalar>(mesh.num_active_leaves())));
			spdlog::info("{}", line);
			if (l > level_lo) {
				std::string order = spdlog::fmt_lib::format("  {:<6}", "order");
				for (int k = 0; k < 4; k++) order += spdlog::fmt_lib::format(" {:<11.2f}", std::log2(prev[k] / res[k]));
				spdlog::info("{}", order);
			}
			prev = res;
		}
	}

	// ===== the frozen graded mesh ================================================
	// Three runs per finest level L, each for the given convective times at its own
	// CFL step:
	//
	//   uniform  global dt, uniform at L                     the reference
	//   graded   global dt, L inside the disc, L - depth out  the coarse cells and the interfaces
	//   acti     ACTI, the same mesh                          ... plus the time levels
	//
	// graded against uniform is what the coarse cells and the level interfaces
	// cost; acti against graded is what the time levels cost. With the viscous step
	// limit binding, dt ~ h^2 and each mesh level below the finest can take four
	// times the step, so ACTI puts the three mesh levels on time levels 4, 2 and 0.
	// =============================================================================
	void graded_study(const Case &cs, int level_lo, int level_hi, scalar times, scalar cfl, const Graded &g, bool with_uniform, bool with_nosync,
	                  const std::string &out) {
		struct GradedRow {
			int level;
			Run uni, glob, acti, nosync;
		};
		spdlog::info("mms: {}, mu = {} Pa s, c = {} m/s, {:.1f} convective times, CFL {}; frozen graded mesh, level L inside r = {} L, L - {} outside, against "
		             "the uniform level L",
		             cs.name(),
		             cs.P.mu,
		             cs.P.c,
		             times,
		             cfl,
		             GRADED_RADIUS,
		             g.depth);

		std::vector<GradedRow> rows;
		for (int l = level_lo; l <= level_hi; l++) {
			Run uni;    // left empty with --skip-uniform: at level 8 it is most of the cost
			if (with_uniform) {
				spdlog::info("level {}, uniform", l);
				uni = advance(cs, l, times, cfl, "muscl_hancock", Graded{});
			}
			spdlog::info("level {}, graded, global dt", l);
			Run glob = advance(cs, l, times, cfl, "muscl_hancock", g);
			spdlog::info("level {}, graded, ACTI", l);
			Run acti = advance(cs, l, times, cfl, "acti", g);
			Run nosync;    // left empty without --no-sync
			if (with_nosync) {
				spdlog::info("level {}, graded, ACTI without the gradient synchronisation", l);
				nosync = advance(cs, l, times, cfl, "acti", g, false);
			}
			spdlog::info("  level {} done: {} / {} cells ({:.0f}% on the finest), {} / {} / {} steps, {:.1f} / {:.1f} / {:.1f} s",
			             l,
			             uni.cells,
			             glob.cells,
			             100.0 * glob.fine,
			             uni.steps,
			             glob.steps,
			             acti.steps,
			             uni.wall,
			             glob.wall,
			             acti.wall);
			rows.push_back({l, std::move(uni), std::move(glob), std::move(acti), std::move(nosync)});
		}

		spdlog::info("  L2 / Linf error per field and the mesh level of the Linf cell; order between the levels");
		print_table_head();
		for (size_t i = 0; i < rows.size(); i++) {
			const GradedRow &r = rows[i];
			spdlog::info("  level {}", r.level);
			if (with_uniform) print_table_row("  uni", r.uni.e);
			print_table_row("  grad", r.glob.e, true);
			print_table_row("  acti", r.acti.e, true);
			if (with_nosync) print_table_row("  nosyn", r.nosync.e, true);
			if (i > 0) {
				const GradedRow &p = rows[i - 1];
				spdlog::info("  order, {}graded global dt / graded ACTI{}", with_uniform ? "uniform / " : "", with_nosync ? " / ACTI without the gradient synchronisation" : "");
				if (with_uniform) print_table_order(p.uni.e, r.uni.e);
				print_table_order(p.glob.e, r.glob.e);
				print_table_order(p.acti.e, r.acti.e);
				if (with_nosync) print_table_order(p.nosync.e, r.nosync.e);
			}
		}

		spdlog::info("  cost: cell updates, ACTI's ideal gain over global dt on its mesh, wall time");
		spdlog::info("  {:<6} {:<10} {:<10} {:<8} {:<13} {:<13} {:<8} {:<8} {:<8}", "level", "cells", "cells", "t-lvls", "updates", "updates", "ideal", "wall", "wall");
		spdlog::info("  {:<6} {:<10} {:<10} {:<8} {:<13} {:<13} {:<8} {:<8} {:<8}", "", "uniform", "graded", "acti", "graded glob", "graded acti", "gain", "glob/uni", "acti/glob");
		for (const GradedRow &r: rows)
			spdlog::info("  {:<6} {:<10} {:<10} {:<8} {:<13.4e} {:<13.4e} {:<8.2f} {:<8.3f} {:<8.3f}",
			             r.level,
			             r.uni.cells,
			             r.glob.cells,
			             r.acti.t_levels,
			             r.glob.work,
			             r.acti.work,
			             r.acti.ideal,
			             with_uniform ? r.glob.wall / r.uni.wall : 0.0,
			             r.acti.wall / r.glob.wall);

		// a study without the uniform runs is an extra level of an earlier one: its own file
		const std::string csv = out + "/" + g.tag() + cs.tag() + cs.travel_tag() +
		                        (with_uniform ? "" : "_levels" + std::to_string(level_lo) + "-" + std::to_string(level_hi)) + ".csv";
		io::check_path(csv);
		std::ofstream f(csv);
		f << "level,run,cells,fine_fraction,steps,time_levels,updates,ideal_gain,wall,l2_rho,l2_u,l2_v,l2_p,linf_rho,linf_u,linf_v,linf_p,linf_level_rho,"
		     "linf_level_u,linf_level_v,linf_level_p,drift_mass,drift_momentum_x,drift_momentum_y,drift_energy\n";
		for (const GradedRow &r: rows)
			for (const auto &[name, x]: {std::pair{"uniform", &r.uni}, std::pair{"graded", &r.glob}, std::pair{"acti", &r.acti}, std::pair{"acti_nosync", &r.nosync}}) {
				if (x->cells == 0) continue;
				f << spdlog::fmt_lib::format("{},{},{},{:.4f},{},{},{:.8e},{:.4f},{:.3f}", r.level, name, x->cells, x->fine, x->steps, x->t_levels, x->work, x->ideal, x->wall);
				for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", x->e.l2[k]);
				for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", x->e.linf[k]);
				for (int k = 0; k < 4; k++) f << "," << x->e.level_at[k];
				for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.3e}", x->drift[k]);
				f << "\n";
			}
		spdlog::info("mms: wrote {}", csv);
	}

	// ===== temporal order on the frozen graded mesh ==============================
	// The mesh is held and dt alone is refined, with the travelling field so that
	// the source depends on time and the settled state does not exist: the error
	// at the end is spatial plus temporal. The error is taken against a run on the
	// SAME mesh with a much smaller step, so the spatial part cancels and the
	// temporal one is left; global dt and ACTI converge to the same semi-discrete
	// solution, so one global-dt reference serves both.
	//
	// Steps. Global dt takes 0.75 FINE_CFL of the finest cell's limit; ACTI takes
	// 4^depth times that as dt_glob with the same CFL (2^depth when the convective
	// limit binds), so its finest cells step with global dt and the ratios
	// dt_glob / dt_own sit at 12, 3 and 0.75 for depth 2: time levels 4, 2 and 0.
	// A finer run scales the CFL it passes with its step, which keeps the ratios
	// and the time levels the same across the sweep. The schedule also caps dt_glob
	// at MAX_CELL_TRAVEL = 3 times the finest cell's own limit whatever the CFL, so
	// the ratio 12 needs FINE_CFL < 0.25.
	// =============================================================================
	constexpr scalar FINE_CFL   = 0.2;
	constexpr scalar FINE_RATIO = 0.75;    // of the finest cell's own step at FINE_CFL
	constexpr int REF_SHIFT     = 3;       // reference step: 2^3 finer than the finest in the sweep
	constexpr scalar TIME_SPAN  = 0.5;     // convective times
	constexpr scalar TIME_SPEED = 50.0;    // [m/s], when --speed is not given
	constexpr int N_DT          = 4;       // step sizes in the sweep

	struct TimeRun {
		std::vector<eq_t::prim_t> end;
		int steps       = 0;
		int t_levels    = 0;
		scalar work     = 0.0;
		double wall     = 0.0;
		bool ok         = true;                   // every step taken at the step asked for
		scalar dt_asked = 0.0, dt_taken = 0.0;    // at the step that failed
	};

	// the variants of a time-study run: global dt, or ACTI with its gradient
	// synchronisations, Eq. 26 (neighbours to a common clock) and Eq. 27 (gradients
	// to the face time), on or off together
	struct Scheme {
		const char *name;     // in the CSV and the field file
		const char *label;    // in the tables
		bool acti      = false;
		bool sync_grad = true;    // Solver::acti_sync_grad: Eqs. 26 and 27
	};

	using on_end_t = std::function<void(const Solver<eq_t> &, const Mesh<ND> &)>;

	TimeRun advance_fixed(const Case &cs,
	                      int level,
	                      const Graded &g,
	                      const Scheme &sc,
	                      int n_steps,
	                      scalar cfl_run,
	                      const on_end_t &on_end = nullptr) {
		Mesh<ND> mesh = make_mesh(level);
		auto eqn      = make_equation(cs);
		Solver<eq_t> solver(eqn, mesh);
		configure(solver, cs);
		freeze_graded(solver, mesh, level, g);
		solver.acti_sync_grad = sc.sync_grad;
		const bool acti       = sc.acti;

		const scalar T  = TIME_SPAN * cs.t_conv;
		const scalar dt = T / static_cast<scalar>(n_steps);
		const auto t0   = std::chrono::steady_clock::now();

		TimeRun r;
		for (int n = 0; n < n_steps; n++) {
			const scalar t     = static_cast<scalar>(n) * dt;
			const scalar taken = acti ? driver::evolve::acti_step<eq_t>(solver, cfl_run, t, dt, {})
			                          : driver::evolve::muscl_hancock<eq_t>(solver, cfl_run, t, dt, {});
			if (std::abs(taken - dt) > 1e-12 * dt) {
				r.ok       = false;
				r.dt_asked = dt, r.dt_taken = taken;
				break;
			}
			r.steps++;
			r.work     += verify::cell_updates(solver, acti);
			r.t_levels  = acti ? std::max(r.t_levels, verify::time_levels(solver.acti_level_arr)) : 1;
		}
		r.end  = solver.W_arr;
		r.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		if (on_end) on_end(solver, mesh);
		return r;
	}

	// ----- the final state of a time-study run, for the field figures ------------------
	// The primitive state, its error against the exact field (spatial plus temporal)
	// and against the small-step reference (temporal alone), each over its
	// amplitude as the norms are, and the time level of every cell (0 for global
	// dt). The mesh level is the file's tree_level.
	void save_time_state(const std::string &path,
	                     const Solver<eq_t> &solver,
	                     const Mesh<ND> &mesh,
	                     const Case &cs,
	                     scalar T, const std::vector<eq_t::prim_t> *ref,
	                     bool acti) {
		std::vector<driver::field_observer_t<eq_t>> fields;
		for (int k = 0; k < 4; k++) {
			fields.push_back({std::string("error_") + Error::name[k], [&mesh, &cs, T, k](size_t i, const eq_t::prim_t &W, const eq_t &) {
				                  const eq_t::prim_t ex = cs.exact(mesh.cell_center(static_cast<idtype>(i)), T);
				                  return (W[k] - ex[k]) / cs.scale[k];
			                  }});
			if (ref != nullptr)
				fields.push_back({std::string("error_dt_") + Error::name[k],
				                  [ref, &cs, k](size_t i, const eq_t::prim_t &W, const eq_t &) { return (W[k] - (*ref)[i][k]) / cs.scale[k]; }});
		}
		fields.push_back(
		    {"acti_level", [&solver, acti](size_t i, const eq_t::prim_t &, const eq_t &) { return acti ? static_cast<scalar>(solver.acti_level_arr[i]) : 0.0; }});
		io::check_path(path);
		io::save_htg(path, solver, fields);
		spdlog::info("  wrote {}", path);
	}

	void time_study(const Case &cs,
	                int level,
	                const Graded &g,
	                bool with_nosync,
	                const std::string &out) {
		// the mesh once more, for its geometry and the base step
		Mesh<ND> mesh = make_mesh(level);
		auto eqn      = make_equation(cs);
		Solver<eq_t> solver(eqn, mesh);
		configure(solver, cs);
		freeze_graded(solver, mesh, level, g);
		const long n_cells = mesh.num_active_leaves();
		const scalar T     = TIME_SPAN * cs.t_conv;

		// ACTI's dt_glob is 2^depth or 4^depth times the finest cell's step: 2 per
		// mesh level when the convective limit binds (dt ~ h) and 4 when the viscous
		// one does (dt ~ h^2), read off the limiting cell's own step at h and at 2h.
		// The global step counts come in blocks of that so ACTI's count is whole.
		scalar dt_fine  = MAX_VAL;
		scalar per_cell = 2.0;    // the limiting cell's own step at 2h over at h: 2 convective, 4 viscous
		for (size_t i = 0; i < solver.W_arr.size(); i++) {
			const idtype c = static_cast<idtype>(i);
			if (!mesh.is_active(c) || mesh.tree[c].level != level) continue;
			const scalar dt_i = eqn.time_step_size(solver.W_arr[i], mesh.h_min);
			if (dt_i < dt_fine) {
				dt_fine  = dt_i;
				per_cell = eqn.time_step_size(solver.W_arr[i], 2.0 * mesh.h_min) / dt_i;
			}
		}
		const int per_level = per_cell > 3.0 ? 4 : 2;
		int block           = 1;
		for (int d = 0; d < g.depth; d++) block *= per_level;
		const scalar dt0 = FINE_RATIO * FINE_CFL * dt_fine;
		const int n_g0   = block * static_cast<int>(std::ceil(T / dt0 / block));
		const int n_a0   = n_g0 / block;

		spdlog::info("mms: {}, mu = {} Pa s, c = {} m/s; temporal order on the frozen graded mesh, levels {}..{}, {} cells ({:.0f}% on the finest), {:.2g} "
		             "convective times, fine-cell CFL {:.3g} halved {} times; the step limit scales as h^{:.2g}, so ACTI's dt_glob is {} x {:.2g} the finest step",
		             cs.name(),
		             cs.P.mu,
		             cs.P.c,
		             level - g.depth,
		             level,
		             n_cells,
		             100.0 * static_cast<scalar>(count_at_level(mesh, level)) / static_cast<scalar>(n_cells),
		             TIME_SPAN,
		             FINE_RATIO * FINE_CFL,
		             N_DT - 1,
		             std::log2(per_cell),
		             block,
		             FINE_RATIO);

		// the runs: the control, ACTI, and the ablations asked for
		std::vector<Scheme> schemes = {{"global", "global dt"}, {"acti", "ACTI", true}};
		if (with_nosync) schemes.push_back({"acti_nosync", "ACTI w/o Eq. 26-27", true, false});
		const size_t n_sc = schemes.size();

		const std::string tag  = "time_" + g.tag() + "_level" + std::to_string(level) + cs.tag() + (cs.P.c != TIME_SPEED ? cs.travel_tag() : "");
		const std::string fdir = out + "/" + tag;    // final fields at the largest step

		const int k_ref   = N_DT - 1 + REF_SHIFT;
		const TimeRun ref = advance_fixed(cs, level, g, schemes[0], n_g0 << k_ref, FINE_CFL / (1 << k_ref), [&](const Solver<eq_t> &s, const Mesh<ND> &m) { save_time_state(fdir + "/reference.htg", s, m, cs, T, nullptr, false); });
		if (!ref.ok) {
			spdlog::error("  reference run did not take the steps asked for");
			std::exit(1);
		}
		const auto exact_at_T = [&](idtype c) { return cs.exact(mesh.cell_center(c), T); };
		const Error ref_space = measure_against(ref.end, mesh, cs, exact_at_T);
		spdlog::info("  reference: global dt, {} steps ({:.1f} s); its error against the exact field at T, the spatial error of this mesh:", ref.steps, ref.wall);
		print_table_row("  ref", ref_space, true);

		struct Result {
			TimeRun run;
			Error end, exact;    // against the reference and the exact field
		};
		struct TimeRow {
			int k;
			std::vector<Result> by;    // one per scheme
		};
		std::vector<TimeRow> rows;
		for (int k = 0; k < N_DT; k++) {
			const scalar cfl_k = FINE_CFL / static_cast<scalar>(1 << k);
			TimeRow row{k, {}};
			for (const Scheme &sc: schemes) {
				// the fields of the largest step, where the schemes differ most
				const on_end_t save = k > 0 ? on_end_t{}
				                            : [&](const Solver<eq_t> &s, const Mesh<ND> &m) { save_time_state(fdir + "/" + sc.name + ".htg", s, m, cs, T, &ref.end, sc.acti); };
				Result res{advance_fixed(cs, level, g, sc, sc.acti ? n_a0 << k : n_g0 << k, cfl_k, save), {}, {}};
				if (!res.run.ok) {
					spdlog::error("  k = {}: {} did not take the step asked for at step {}: {:.4e} asked, {:.4e} taken",
					              k,
					              sc.label,
					              res.run.steps,
					              res.run.dt_asked,
					              res.run.dt_taken);
					std::exit(1);
				}
				res.end   = measure_against(res.run.end, mesh, cs, [&](idtype c) { return ref.end[static_cast<size_t>(c)]; });
				res.exact = measure_against(res.run.end, mesh, cs, exact_at_T);
				row.by.push_back(std::move(res));
			}
			rows.push_back(std::move(row));
			std::string line = spdlog::fmt_lib::format("  fine CFL {:.4f} done:", FINE_RATIO * cfl_k);
			for (size_t j = 0; j < n_sc; j++)
				line += spdlog::fmt_lib::format("  {} {} steps, {} time levels, {:.1f} s;",
				                                schemes[j].label,
				                                rows.back().by[j].run.steps,
				                                rows.back().by[j].run.t_levels,
				                                rows.back().by[j].run.wall);
			spdlog::info("{}", line);
		}

		for (size_t j = 0; j < n_sc; j++) {
			spdlog::info("  temporal error at T against the dt -> 0 reference, {}; order below each row pair", schemes[j].label);
			print_table_head();
			for (size_t i = 0; i < rows.size(); i++) {
				print_table_row(spdlog::fmt_lib::format("{:.4f}", FINE_RATIO * FINE_CFL / (1 << rows[i].k)), rows[i].by[j].end, true);
				if (i > 0) print_table_order(rows[i - 1].by[j].end, rows[i].by[j].end);
			}
		}

		spdlog::info("  error against the exact field at T (L2 rho, u, v, p) per scheme; the reference's is the spatial error");
		for (const TimeRow &r: rows) {
			std::string line = spdlog::fmt_lib::format("  {:<9.4f}", FINE_RATIO * FINE_CFL / (1 << r.k));
			for (size_t j = 0; j < n_sc; j++) {
				line += spdlog::fmt_lib::format(" | {}", schemes[j].name);
				for (int k = 0; k < 4; k++) line += spdlog::fmt_lib::format(" {:.3e}", r.by[j].exact.l2[k]);
			}
			spdlog::info("{}", line);
		}

		spdlog::info("  cost: cell updates and wall time against global dt");
		for (const TimeRow &r: rows) {
			std::string line = spdlog::fmt_lib::format("  {:<9.4f}", FINE_RATIO * FINE_CFL / (1 << r.k));
			for (size_t j = 1; j < n_sc; j++)
				line += spdlog::fmt_lib::format(" | {}: {} levels, updates {:.3f}, wall {:.3f}",
				                                schemes[j].name,
				                                r.by[j].run.t_levels,
				                                r.by[j].run.work / r.by[0].run.work,
				                                r.by[j].run.wall / r.by[0].run.wall);
			spdlog::info("{}", line);
		}

		const std::string csv = out + "/" + tag + ".csv";
		io::check_path(csv);
		std::ofstream f(csv);
		f << "fine_cfl,scheme,steps,time_levels,l2_rho,l2_u,l2_v,l2_p,linf_rho,linf_u,linf_v,linf_p,exact_l2_rho,exact_l2_u,exact_l2_v,exact_l2_p,updates,wall\n";
		for (const TimeRow &r: rows)
			for (size_t j = 0; j < n_sc; j++) {
				const Result &x = r.by[j];
				f << spdlog::fmt_lib::format("{:.6f},{},{},{}", FINE_RATIO * FINE_CFL / (1 << r.k), schemes[j].name, x.run.steps, x.run.t_levels);
				for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", x.end.l2[k]);
				for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", x.end.linf[k]);
				for (int k = 0; k < 4; k++) f << spdlog::fmt_lib::format(",{:.8e}", x.exact.l2[k]);
				f << spdlog::fmt_lib::format(",{:.8e},{:.4f}\n", x.run.work, x.run.wall);
			}
		spdlog::info("mms: wrote {}", csv);
	}

	// ===== command line args =====================================================
	struct Args {
		std::string mode   = "converge";
		int level          = LEVEL;
		int level_lo       = LEVEL_LO;
		int level_hi       = LEVEL_HI;
		scalar times       = TIMES;
		std::string evolve = EVOLVE;
		scalar mu          = MU;
		scalar cfl         = CFL;
		scalar speed       = 0.0;
		bool inviscid      = false;
		bool point         = false;
		bool skip_uniform  = false;
		bool no_sync       = false;
		int depth          = GRADED_DEPTH;
		std::string out;    // example/mms/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("mode", a.mode, {"converge", "residual", "graded", "time"});
		opt.get("level", a.level);
		opt.get("levels", a.level_lo, a.level_hi);
		opt.get("times", a.times);
		opt.get("evolve", a.evolve);
		opt.get("mu", a.mu);
		opt.get("cfl", a.cfl);
		opt.get("speed", a.speed);
		opt.get("inviscid", a.inviscid);
		opt.get("point", a.point);
		opt.get("skip-uniform", a.skip_uniform);
		opt.get("no-sync", a.no_sync);
		opt.get("depth", a.depth);
		opt.done();
		if (a.mode == "time" && a.speed == 0.0) a.speed = TIME_SPEED;
		a.out = opt.out;
		return a;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args a = parse(argc, argv);
	Case cs(a.mu, a.speed, a.inviscid);
	if (a.point) cs.quad = 1;
	const Graded g{a.depth};

	// ===== the study =============================================================
	if (a.mode == "converge")
		convergence_study(cs, a.level_lo, a.level_hi, a.times, a.cfl, a.evolve, !a.no_sync, a.out);
	else if (a.mode == "residual")
		residual_study(cs, a.level_lo, a.level_hi);
	else if (a.mode == "graded")
		graded_study(cs, a.level_lo, a.level_hi, a.times, a.cfl, g, !a.skip_uniform, a.no_sync, a.out);
	else
		time_study(cs, a.level, g, a.no_sync, a.out);
	return 0;
}
