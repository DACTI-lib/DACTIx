#pragma once

#include "driver/evolve.hpp"
#include "driver/observe.hpp"
#include "io/io.hpp"

namespace dacti {

	template<typename EQ>
	struct Driver {
		using solver_t         = Solver<EQ>;
		using writer_t         = io::writer_t<EQ>;
		using evolve_t         = driver::evolve_t<EQ>;
		using field_observer_t = driver::field_observer_t<EQ>;
		using value_observer_t = driver::value_observer_t<EQ>;

		solver_t &solver;
		evolve_t evolve = nullptr;
		writer_t writer = nullptr;

		std::vector<field_observer_t> field_observers;
		std::vector<value_observer_t> value_observers;

		// ----- general -----------------------------------------------------------
		std::string format;    // output file extension (e.g. "htg", "csv")
		std::string simulation_name;
		std::string results_out_dir;

		scalar cfl         = 0.0;
		scalar time        = 0.0;    // current flow time
		scalar end_time    = 0.0;
		scalar dt_write    = 0.0;    // output cadence in flow time rather than steps
		int write_interval = 0;      // in steps; ignored when dt_write > 0
		int print_interval = 1;
		int max_time_steps = 0;

		// ----- extra operations after per step -----------------------------------
		std::function<void(scalar t, int it)> on_step = nullptr;

		scalar step_dt   = 0.0;    // the step just taken, whether it was cut short
		bool step_capped = false;

		// ----- AMR ACTI ----------------------------------------------------------
		int adapt_interval      = 0;                                  // adapt off unless > 0 or adapt_times is given
		int adapt_buffer        = -1;                                 // layers of refined margin, passed to Solver::adapt; < 0 sizes it to the travel between adapts, up to 3
		int acti_max_level      = driver::evolve::MAX_ACTI_LEVEL;     // highest ACTI time level
		scalar acti_cell_travel = driver::evolve::MAX_CELL_TRAVEL;    // finest cells the fastest wave may cross per ACTI step;
		scalar refine_tol       = 0.0;
		scalar coarsen_tol      = 0.0;

		std::vector<scalar> adapt_times;    // flow times to adapt at, instead of the interval
		std::vector<int> acti_levels;

		// Seconds this rank spent in Solver::adapt and, apart, Solver::repartition.
		double adapt_time       = 0.0;
		double repartition_time = 0.0;

		// Once per adapt, right after it (cells already on their new ranks).
		std::function<void()> on_adapt = nullptr;

		// ===== constructor =======================================================
		explicit Driver(solver_t &solver) :
		    solver(solver) {}
		// =========================================================================

		// ----- setting -----------------------------------------------------------
		void set_writer(const std::string &_format, int broadcast_axis = 1) {
			writer = io::make_writer<EQ>(_format, broadcast_axis);
			format = _format;
		}
		void set_evolve(const std::string name) { evolve = driver::evolve::make<EQ>(name); }
		void set_adapt(int interval, scalar refine, scalar coarsen) {
			adapt_interval = interval;
			refine_tol     = refine;
			coarsen_tol    = coarsen;
		}
		bool adapts() const { return adapt_interval > 0 || !adapt_times.empty(); }

		// Add a value observer with a custom user function
		void add_value_observer(value_observer_t fn) { value_observers.emplace_back(std::move(fn)); }
		// Add a built-in value observer by name
		void add_value_observer(const std::string &name) {
			value_observers.emplace_back(driver::observer::make_value_observer<EQ>(name));
		}
		// Add a field observer with a custom user function
		void add_field_observer(field_observer_t fn) { field_observers.emplace_back(std::move(fn)); }
		// Add a built-in field observer by name; acti_level reads acti_levels above
		void add_field_observer(const std::string &name) {
			if (name == "acti_level")
				field_observers.emplace_back(driver::observer::acti_level<EQ>(acti_levels));
			else
				field_observers.emplace_back(driver::observer::make_field_observer<EQ>(name));
		}

		bool check();

		// ----- simulation runs ---------------------------------------------------
		void run(int frame_start = 0, scalar time_start = 0.);
		void write(int frame, scalar time = 0);
		void observe();
	};

	extern template struct Driver<phy::Euler<1>>;
	extern template struct Driver<phy::Euler<2>>;
	extern template struct Driver<phy::Euler<3>>;
	extern template struct Driver<phy::NavierStokes<1>>;
	extern template struct Driver<phy::NavierStokes<2>>;
	extern template struct Driver<phy::NavierStokes<3>>;
	extern template struct Driver<phy::Multi5<1>>;
	extern template struct Driver<phy::Multi5<2>>;
	extern template struct Driver<phy::Multi5<3>>;
	extern template struct Driver<phy::Multi6<1>>;
	extern template struct Driver<phy::Multi6<2>>;
	extern template struct Driver<phy::Multi6<3>>;
}    // namespace dacti
