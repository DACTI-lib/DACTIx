#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "../solver.hpp"

namespace dacti::driver {
	// ----- field observer --------------------------------------------------------
	template<typename EQ>
	using field_observer_t = std::pair<
	    std::string,                                // observer name
	    std::function<scalar(size_t idx,            // cell index
	                         const prim_t<EQ> &,    // primitive W
	                         const EQ &eqn)>>;

	// ----- value observer signature: one value per output frame ------------------
	template<typename EQ>
	struct value_observer_t {
		std::string name;
		std::function<scalar(const Solver<EQ> &)> fn;
		parallel::ReduceOP reduce = parallel::ReduceOP::sum;
	};

}    // namespace dacti::driver

namespace dacti::driver::observer {
	// ----- Field: Mach number Ma = |u| / c ---------------------------------------
	template<typename EQ>
	field_observer_t<EQ> mach() {
		return {
		    "mach",
		    [](size_t, const prim_t<EQ> &W, const EQ &eqn) -> scalar {
			    scalar u2 = 0;
			    for (int d = 0; d < EQ::ND; d++)
				    u2 += W.u(d) * W.u(d);
			    return std::sqrt(u2) / eqn.sound_speed(W);
		    }};
	}

	// ----- Value: pressure force, lift and drag coefficients ---------------------
	// Lift coefficient defined as
	//
	//		Cl = (\int p * e[lift_dir] dA) / (q_ref * A_ref)
	//
	//  	q_ref   : reference dynamic pressure = 0.5 * rho_ref * u_ref^2
	//  	A_ref   : chord/length in 2D, projected area in 3D
	//  	lift_dir: dir perpendicular to freestream (default 1 = y)
	//		drag_dir: dir along freestream (default 0 = x)
	//
	// Integrated over the staircase with each face's Cartesian normal, not bf.normal
	// (deliberate: that gives the physical force).
	// -----------------------------------------------------------------------------
	template<typename EQ>
	value_observer_t<EQ> pressure_force(const char *name,
	                                    scalar q_ref, scalar A_ref, int dir) {
		return {
		    name,
		    [q_ref, A_ref, dir](const Solver<EQ> &solver) -> scalar {
			    scalar F = 0;
			    for (const auto &bf: solver.mesh.faces.object) {
				    // the same object face sits in the tree of every rank that
				    // borrowed the cell behind it; only its owner integrates it
				    if (!solver.mesh.is_owned(bf.inner)) continue;
				    // only consider faces that are perpendicular to the requested direction
				    if (dim_of(bf.dir) != dir) continue;

				    const scalar p     = solver.W_arr[bf.inner].p();
				    const scalar area  = solver.mesh.face_area(bf.h);
				    F                 += p * static_cast<scalar>(sgn_of(bf.dir)) * area;
			    }
			    return F / (q_ref * A_ref);
		    }};
	}

	template<typename EQ>
	value_observer_t<EQ> lift_coefficient(EQ &, scalar q_ref, scalar A_ref, int lift_dir = 1) {
		return pressure_force<EQ>("Cl", q_ref, A_ref, lift_dir);
	}

	template<typename EQ>
	value_observer_t<EQ> drag_coefficient(EQ &, scalar q_ref, scalar A_ref, int drag_dir = 0) {
		return pressure_force<EQ>("Cd", q_ref, A_ref, drag_dir);
	}

	// ----- Value: leaf count -- summary of what AMR is doing ---------------------
	template<typename EQ>
	value_observer_t<EQ> leaves() {
		return {"leaves",
		        [](const Solver<EQ> &s) -> scalar {
			        return static_cast<scalar>(s.cell_view_own().size());
		        },
		        parallel::ReduceOP::sum};
	}

	// ----- Field: acti time level ------------------------------------------------
	template<typename EQ>
	field_observer_t<EQ> acti_level(const std::vector<int> &levels) {
		return {
		    "acti_level",
		    [&levels](size_t idx, const prim_t<EQ> &, const EQ &) -> scalar {
			    return idx < levels.size() ? static_cast<scalar>(levels[idx]) : -1.0;
		    }};
	}

	// ----- Fields: closure residuals Px, Py[, Pz], Q -----------------------------
	// Momentum / energy components of solver.residual_arr (zero while empty).
	// -----------------------------------------------------------------------------
	template<typename EQ>
	std::vector<field_observer_t<EQ>> residual_fields(const Solver<EQ> &solver) {
		const auto &R = solver.residual_arr;

		std::vector<field_observer_t<EQ>> fields;
		for (int d = 0; d < EQ::ND; d++)
			fields.push_back({std::string("P") + "xyz"[d],
			                  [&R, d](size_t i, const prim_t<EQ> &, const EQ &) -> scalar {
				                  return R.empty() ? 0.0 : R[i].rho_u(d);
			                  }});
		fields.push_back({"Q",
		                  [&R](size_t i, const prim_t<EQ> &, const EQ &) -> scalar {
			                  return R.empty() ? 0.0 : R[i].rho_E();
		                  }});
		return fields;
	}

	// ----- Fields: the linear source Lx, Ly[, Lz], LQ ----------------------------
	// Momentum / energy components of Solver::linear_source on the present state
	// (zero while unset); at a nudged steady state, this is the closure.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	std::vector<field_observer_t<EQ>> linear_source_fields(const Solver<EQ> &solver) {
		std::vector<field_observer_t<EQ>> fields;

		for (int d = 0; d < EQ::ND; d++)
			fields.push_back({std::string("L") + "xyz"[d],
			                  [&solver, d](size_t i, const prim_t<EQ> &, const EQ &) -> scalar {
				                  return solver.linear_source(static_cast<idtype>(i)).rho_u(d);
			                  }});

		fields.push_back({"LQ",
		                  [&solver](size_t i, const prim_t<EQ> &, const EQ &) -> scalar {
			                  return solver.linear_source(static_cast<idtype>(i)).rho_E();
		                  }});
		return fields;
	}

	// ----- Value: ACTI's ideal speed-up over global dt ---------------------------
	// Ideal ACTI speed-up over global dt (cell updates only), since the last frame:
	//
	//		gain = sum_steps N dt_glob / dt_least / sum_steps sum_i 2^l_i
	//
	// N active cells, l_i cell i's time level. NaN if no ACTI step ran.
	// -----------------------------------------------------------------------------
	template<typename EQ>
	value_observer_t<EQ> acti_gains() {
		return {"acti_gains",
		        [acti_prev = 0.0, global_prev = 0.0](const Solver<EQ> &s) mutable -> scalar {
			        // the tallies are per rank; summed here, so this is already global
			        const scalar acti   = s.mpi.sum(s.acti_updates);
			        const scalar global = s.mpi.sum(s.acti_updates_global);
			        const scalar gain   = (global - global_prev) / (acti - acti_prev);
			        acti_prev           = acti;
			        global_prev         = global;
			        return gain;
		        },
		        parallel::ReduceOP::none};
	}

	// ----- runtime parsers -------------------------------------------------------
	template<typename EQ>
	value_observer_t<EQ> make_value_observer(const std::string &name) {
		if (name == "leaves") return leaves<EQ>();
		if (name == "acti_gains") return acti_gains<EQ>();
		throw std::invalid_argument("Unknown built-in value observer: " + name);
	}

	template<typename EQ>
	field_observer_t<EQ> make_field_observer(const std::string &name) {
		if (name == "mach") return mach<EQ>();
		throw std::invalid_argument("Unknown built-in field observer: " + name);
	}
}    // namespace dacti::driver::observer
