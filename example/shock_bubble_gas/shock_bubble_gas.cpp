// ----------------------------------------------------------------------------
// A Mach 1.22 shock in air striking a gas cylinder -- Haas & Sturtevant (1987)
//
// Validation case: the R22 (heavy) or helium (light) cylinder of the shock-tube
// experiment, in the configuration of Quirk & Karni (1996). Half the tube, the
// axis of symmetry along the bottom; ACTI on a mesh adapted to the density
// gradient.
//
//   --gas=<name>             r22 (default) or helium (contaminated with 28 % air)
//   --model=<5|6>            Allaire's five-equation model (default) or the
//                            six-equation model with stiff pressure relaxation
//   --level=<n>              finest level, default 9 (h = 87 um); 10 gives 43 um
//   --compression=<on|off>   artificial interface compression, default on
//
// Writes htg frames <name>_NNNN.htg, with alpha and the ACTI time level, and the
// tracks <name>_tracks.csv to example/shock_bubble_gas/out, the name
// shock_bubble_gas[_helium][_m6][_L<level>][_nocomp], each part only off its
// default (e.g. shock_bubble_gas, shock_bubble_gas_helium_m6).
// ----------------------------------------------------------------------------

#include <fstream>

#include "driver.hpp"
#include "options.hpp"
#include "shock_bubble_gas_track.hpp"

using namespace dacti;

namespace {
	// ===== physics ===============================================================
	constexpr int ND = 2;

	// Air at rest and one atmosphere; the bubble gas in pressure equilibrium with
	// it, its density given as a ratio to the air's, as in Quirk & Karni (1996)
	constexpr scalar MACH    = 1.22;
	constexpr scalar GAMMA_A = 1.4;
	constexpr scalar R_AIR   = 287.0;
	constexpr scalar RHO_AIR = 1.204;
	constexpr scalar P_AIR   = 101325.0;

	struct Gas {
		std::string name;
		scalar gamma;
		scalar rho_ratio;    // rho_gas / rho_air at the same p and T
	};

	inline Gas make_gas(const std::string &name) {
		if (name == "helium") return {"helium", 1.648, 0.182};    // with 28 % air by mass
		return {"r22", 1.249, 3.169};
	}

	// ----- both fluids ideal, through the stiffened table with p_inf = 0 ----------
	// phase 1 is the bubble gas, so alpha marks the bubble
	inline phy::Fluid bubble_fluid(const Gas &gas) {
		phy::Fluid f = phy::make_fluid("air", "stiff");
		f.gamma      = gas.gamma;
		f.R          = R_AIR / gas.rho_ratio;    // same p and T: rho R is equal
		return f;
	}
	inline phy::Fluid air_fluid() {
		phy::Fluid f = phy::make_fluid("air", "stiff");
		f.gamma      = GAMMA_A;
		f.R          = R_AIR;
		return f;
	}

	// ----- the post-shock state, from Rankine-Hugoniot ----------------------------
	struct PostShock {
		scalar rho, u, p, speed;
	};

	inline PostShock post_shock() {
		const scalar g  = GAMMA_A;
		const scalar m2 = MACH * MACH;
		const scalar c  = std::sqrt(g * P_AIR / RHO_AIR);

		PostShock s;
		s.speed = MACH * c;
		s.p     = P_AIR * (1.0 + 2.0 * g / (g + 1.0) * (m2 - 1.0));
		s.rho   = RHO_AIR * (g + 1.0) * m2 / ((g - 1.0) * m2 + 2.0);
		s.u     = s.speed * (1.0 - RHO_AIR / s.rho);
		return s;
	}

	// ===== case setup ============================================================
	// Half of the 89 mm tube, X in [0, LX], Y in [0, LY], the mesh centred on the
	// origin. The shock starts 5 mm upstream of the bubble and the run ends T_AFTER
	// after it reaches it.
	// =============================================================================
	constexpr scalar LY       = 0.0445;      // half tube height
	constexpr scalar LX       = 8.0 * LY;    // 0.356 m
	constexpr scalar R_BUBBLE = 0.025;       // 50 mm cylinder
	constexpr scalar X_BUBBLE = 0.100;       // bubble centre, on the axis
	constexpr scalar X_SHOCK0 = 0.070;       // incident shock at t = 0
	constexpr scalar T_AFTER  = 1.0e-3;

	template<typename EQ>
	prim_t<EQ> W_state(scalar a, scalar rho_gas, scalar rho_air, scalar u, scalar p) {
		return prim_t<EQ>::make(a, rho_gas, rho_air, {u, 0.0}, p);
	}

	// ----- the one pressure, as either model carries it ---------------------------
	// multi6 is given it three times, its equilibrium state
	template<typename W_t>
	void set_pressure(W_t &W, scalar p) {
		if constexpr (requires { W.p_mix(); }) {
			W.p1()    = p;
			W.p2()    = p;
			W.p_mix() = p;
		} else {
			W.p() = p;
		}
	}

	// ----- the old inflow_r: post-shock, its pressure from inside if subsonic -----
	// On multi6 the ghost is a pure-air cell, so the pressure from inside goes into
	// all three of its pressures
	template<typename EQ>
	BC<EQ> inflow(const EQ &eqn, const prim_t<EQ> &W_post) {
		return {.open = [&eqn, W_post](const prim_t<EQ> &W_in, const vect<ND> &, const vect<ND> &, scalar) {
			prim_t<EQ> W = W_post;
			if (std::hypot(W_in.u(0), W_in.u(1)) < eqn.sound_speed(W_in)) set_pressure(W, W_in.p());
			return W;
		}};
	}

	// ===== numerical setup =======================================================
	constexpr int LEVEL          = 9;
	constexpr scalar CFL         = 0.4;
	constexpr scalar DT_WRITE    = 5.0e-5;
	constexpr scalar DT_SAMPLE   = 2.0e-6;    // between track samples
	constexpr int ADAPT_INTERVAL = 4;
	constexpr scalar REFINE_TOL  = 0.05;
	constexpr scalar COARSEN_TOL = 0.01;

	// ===== command line args =====================================================
	struct Args {
		std::string gas  = "r22";
		int model        = 5;
		int level        = LEVEL;
		bool compression = true;
		std::string name;    // shock_bubble_gas[_helium][_m6][_L<level>][_nocomp], off the defaults
		std::string out;     // example/shock_bubble_gas/out
	};

	Args parse(int argc, char **argv) {
		Args a;
		example::Options opt(argc, argv);
		opt.get("gas", a.gas, {"r22", "helium"});
		opt.get("model", a.model, {5, 6});
		opt.get("level", a.level);
		opt.get("compression", a.compression);
		opt.done();

		a.name = opt.name + example::tag("", a.gas, std::string("r22")) + example::tag("m", a.model, 5) +
		         example::tag("L", a.level, LEVEL) + (a.compression ? "" : "_nocomp");
		a.out = opt.out;
		return a;
	}

	// ===== the case, on either model =============================================
	template<typename EQ>
	int run(const Args &args) {
		const Gas gas      = make_gas(args.gas);
		const PostShock ps = post_shock();
		const scalar t_hit = (X_BUBBLE - R_BUBBLE - X_SHOCK0) / ps.speed;    // the shock meets the bubble

		// ===== EQUATION ==============================================================
		auto eqn           = EQ{bubble_fluid(gas), air_fluid()};
		eqn.viscous_on     = false;
		eqn.compression_on = args.compression;

		// ===== MESH ==================================================================
		Mesh<ND> mesh(args.level, {LX, LY});
		mesh.build_uniform();    // coarsened to the initial condition below

		// ===== SOLVER ================================================================
		const scalar rho_gas    = gas.rho_ratio * RHO_AIR;
		const prim_t<EQ> W_post = W_state<EQ>(0.0, rho_gas, ps.rho, ps.u, ps.p);

		Solver<EQ> solver(eqn, mesh);
		solver.set_initial([rho_gas, W_post](const vect<ND> &x) {
			const scalar X = x[0] + 0.5 * LX, Y = x[1] + 0.5 * LY;
			const scalar dx = X - X_BUBBLE;
			if (dx * dx + Y * Y < R_BUBBLE * R_BUBBLE) return W_state<EQ>(1.0, rho_gas, RHO_AIR, 0.0, P_AIR);
			if (X < X_SHOCK0) return W_post;
			return W_state<EQ>(0.0, rho_gas, RHO_AIR, 0.0, P_AIR);
		});
		solver.set_limiter("minmod");
		solver.set_convect("hllc");
		solver.set_indicator("density_gradient");

		// ----- boundary conditions --------------------------
		solver.set_domain_bc(X_NEG, inflow(eqn, W_post));
		solver.set_domain_bc(X_POS, "outflow");
		solver.set_domain_bc({Y_NEG, Y_POS}, "reflective");    // axis of symmetry below, tube wall above

		// ----- initial conditions ---------------------------
		solver.adapt_to_initial(REFINE_TOL, COARSEN_TOL);

		// ===== DRIVER ================================================================
		Driver driver(solver);
		driver.simulation_name = args.name;
		driver.results_out_dir = args.out;
		driver.cfl             = CFL;
		driver.end_time        = t_hit + T_AFTER;
		driver.max_time_steps  = 10000000;
		driver.print_interval  = 500;
		driver.dt_write        = DT_WRITE;

		driver.set_adapt(ADAPT_INTERVAL, REFINE_TOL, COARSEN_TOL);
		driver.set_writer("htg");
		driver.set_evolve("acti");

		// ----- observers ------------------------------------
		driver.add_field_observer({"alpha", [](size_t, const prim_t<EQ> &W, const EQ &) { return W.a(); }});
		driver.add_value_observer("leaves");
		driver.add_field_observer("acti_level");

		// the tracks, against time since the shock met the bubble
		const int n_samples        = 4 * (1 << args.level) * static_cast<int>(LX / LY);    // 4 per finest cell
		const std::string csv_path = args.out + "/" + args.name + "_tracks.csv";
		io::check_path(csv_path);
		std::ofstream csv(csv_path);
		csv << shock_bubble_gas::TRACK_HEADER;
		scalar t_next  = 0.0;
		driver.on_step = [&](scalar t, int) {
			if (t < t_next) return;
			t_next = t + DT_SAMPLE;
			shock_bubble_gas::write_track(csv, 1e6 * (t - t_hit), shock_bubble_gas::track(solver, LX, LY, P_AIR, ps.p, n_samples));
		};

		spdlog::info("shock-bubble ({}): Ms = {:.2f}, shock {:.1f} m/s, post-shock rho {:.4f}, u {:.2f}, p {:.0f}; meets the bubble at t = {:.2f} us",
		             gas.name,
		             MACH,
		             ps.speed,
		             ps.rho,
		             ps.u,
		             ps.p,
		             1e6 * t_hit);

		// ----------------------------------------------------
		driver.run();    // RUN THE SIMULATION
		// ----------------------------------------------------

		// ===== REPORT ================================================================
		csv.close();
		spdlog::info("shock-bubble ({}), {}-equation model, finest level {} (h = {:.1f} um), compression {}: tracks in {}/{}_tracks.csv",
		             gas.name,
		             args.model,
		             args.level,
		             1e6 * LY / (1 << args.level),
		             args.compression ? "on" : "off",
		             args.out,
		             args.name);
		return 0;
	}
}    // namespace

int main(int argc, char **argv) {
	// ===== ARGs ==================================================================
	const Args args = parse(argc, argv);
	return args.model == 6 ? run<phy::Multi6<ND>>(args) : run<phy::Multi5<ND>>(args);
}
