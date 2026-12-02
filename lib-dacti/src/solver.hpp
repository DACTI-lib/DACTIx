#pragma once

#include <initializer_list>

#include "mesh.hpp"
#include "parallel/mpi.hpp"
#include "physics/boundary.hpp"
#include "physics/euler.hpp"
#include "physics/multi5.hpp"
#include "physics/multi6.hpp"
#include "physics/navier_stokes.hpp"
#include "solver/kernel/view.hpp"
#include "solver/scheme/convective.hpp"
#include "solver/scheme/indicator.hpp"
#include "solver/scheme/initial.hpp"
#include "solver/scheme/limiter.hpp"
#include "solver/scheme/source.hpp"
#include "solver/scheme/viscous.hpp"
#include "tree/map.hpp"

namespace dacti {
	template<typename EQ>
	struct Solver {
		static constexpr int ND = EQ::ND;
		static constexpr int NE = EQ::NE;

		// ----- common type aliases -----------------------------------------------
		using vect_t = vect<ND>;
		using eq_t   = EQ;
		using solu_t = solu_t<EQ>;
		using prim_t = prim_t<EQ>;
		using grad_t = grad_t<EQ>;

		// ----- equation and mesh -------------------------------------------------
		const EQ &eqn;
		Mesh<ND> &mesh;

		// ----- user-defined methods/schemes --------------------------------------
		using limiter_t   = scheme::limiter_t;
		using convect_t   = scheme::convect_t<EQ>;
		using viscous_t   = scheme::viscous_t<EQ>;
		using initial_t   = scheme::initial_t<EQ>;
		using sources_t   = scheme::sources_t<EQ>;
		limiter_t limiter = nullptr;
		convect_t convect = nullptr;
		viscous_t viscous = nullptr;
		initial_t initial = nullptr;
		sources_t sources = nullptr;

		convect_t convect_dissp    = nullptr;       // convect's dissipative partner; the shock fix is on when set
		vect<2> shock_sensor_range = {0.3, 0.4};    // shock fix: sensor value where the blend starts, and where it is complete

		// ----- boundary conditions -----------------------------------------------
		using bc_t = BC<EQ>;
		std::vector<bc_t> domain_bc;
		std::vector<bc_t> object_bc;

		// ----- fields ------------------------------------------------------------
		std::vector<solu_t> U_arr;           // solutions - updated each stage
		std::vector<prim_t> W_arr;           // primitive - recomputed each stage
		std::vector<prim_t> lim_arr;         // limiters - recomputed each stage
		std::vector<grad_t> grad_arr;        // gradients - recomputed each stage
		std::vector<solu_t> dUdt_arr;        // derivatives - recomputed each stage
		std::vector<prim_t> dWdt_arr;        // realised dW/dt over a cell's own step
		std::vector<scalar> t_arr;           // per-cell clock; empty unless ACTI fills it
		std::vector<solu_t> residual_arr;    // additive dU/dt closure; empty unless a model fills it
		std::vector<int> acti_level_arr;     // per-cell time level; empty unless ACTI fills it

		// ----- mesh adaptation ---------------------------------------------------
		using indicator_t = scheme::indicator_t<EQ>;
		using field_map_t = tree::FieldMap<ND>;
		using level_cap_t = std::function<int(const vect_t &x)>;

		indicator_t indicator = nullptr;
		field_map_t field_map;
		level_cap_t level_cap = nullptr;    // per-cell maximum level
		int level_floor       = 0;          // global minimum level: no cell merges below it

		// ----- acti (local time stepping) ----------------------------------------
		scalar acti_updates        = 0.0;        // # cell updates by acti
		scalar acti_updates_global = 0.0;        // # cell updates by a global-dt run over the same flow time
		std::vector<scalar> acti_level_cells;    // cells on each time level, summed over the steps

		bool acti_sync_grad = true;

		// ----- mpi ---------------------------------------------------------------
		const parallel::MPIComm &mpi;
		double repartition_time = 0.0;    // seconds in repartition(), this rank, since the start

		// ----- state dependent source --------------------------------------------
		// dU/dt += a U + c U_0 + b per cell and equation (scheme/source.hpp); set by
		// set_linear_source or set_relaxation, refilled after every adapt; point-implicit
		// in update_solution unless linear_source_implicit is off
		// -------------------------------------------------------------------------
		using linear_source_t = scheme::linear_source_t<EQ>;
		using relax_target_t  = scheme::relax_target_t<EQ>;
		std::vector<LinearSource<EQ>> source_arr;    // per cell; empty while unset
		linear_source_t linear_source_fn = nullptr;
		bool linear_source_implicit      = true;


		// ===== constructor =======================================================
		Solver(EQ &eqn, Mesh<ND> &mesh) :
		    eqn(eqn),
		    mesh(mesh),
		    domain_bc(2 * ND),              // reserved 2 faces per dimension
		    object_bc(mesh.objs.size()),    // each object can have its own bc
		    mpi(mesh.comm) {
			alloc_fields();
			register_field_maps();
		}
		// =========================================================================

		// ----- Fields and accessors ----------------------------------------------
		void alloc_fields();
		void clear_grad(std::span<const idtype> cells);
		void clear_dUdt(std::span<const idtype> cells);

		FieldView<EQ> field_view() noexcept {
			return {.U         = U_arr,
			        .W         = W_arr,
			        .lim       = lim_arr,
			        .grad      = grad_arr,
			        .dUdt      = dUdt_arr,
			        .dWdt      = dWdt_arr,
			        .t         = t_arr,
			        .sync_grad = acti_sync_grad};
		}

		DummyView<EQ> dummy_view() noexcept {
			return {.dW_mh      = _dW_mh_arr,
			        .W_max      = _W_max_arr,
			        .W_min      = _W_min_arr,
			        .grad_dWdt  = _grad_dWdt_arr,
			        .grad_alpha = _grad_alpha_arr,
			        .alpha_s    = _alpha_s_arr,
			        .normal     = _normal_arr,
			        .kappa      = _kappa_arr};
		}

		std::span<const scalar> kappa_view() const noexcept { return _kappa_arr; }

		cell_view_t cell_view_all() const noexcept { return _all_cells; }
		cell_view_t cell_view_own() const noexcept { return _own_cells; }
		cell_view_t cell_view_near() const noexcept { return _near_cells; }    // owned + inner ghosts (Mesh::is_near)

		const bc_t &fetch_face_bc(const mesh::BoundaryFace<ND> &bf) const {
			return bf.tag < 0 ? domain_bc[bf.dir] : object_bc[bf.tag];
		}

		// ----- setting -----------------------------------------------------------
		void set_initial(initial_t fn) { initial = std::move(fn); }
		void set_limiter(const std::string &name) { limiter = scheme::limiter::make_limiter(name); }
		void set_convect(const std::string &name, bool shock_fix = true) {
			convect = scheme::convect::make_convect<EQ>(name);
			if (shock_fix) convect_dissp = scheme::convect::make_dissipative_partner<EQ>(name);
		}
		void set_viscous(const std::string &name) { viscous = scheme::viscous::make_viscous<EQ>(name); }
		void set_indicator(const std::string &name) { indicator = scheme::indicator::make_indicator<EQ>(name); }
		void set_indicator(indicator_t fn) { indicator = std::move(fn); }
		void set_level_cap(level_cap_t fn) { level_cap = std::move(fn); }
		void set_level_floor(int level) { level_floor = level; }
		void set_domain_bc(Dir d, const std::string &name) { domain_bc[d] = phy::bc::make_bc<EQ>(name); }
		void set_object_bc(int i, const std::string &name) { object_bc[i] = phy::bc::make_bc<EQ>(name); }
		void set_domain_bc(Dir d, bc_t bc) { domain_bc[d] = std::move(bc); }
		void set_object_bc(int i, bc_t bc) { object_bc[i] = std::move(bc); }
		void set_domain_bc(std::initializer_list<Dir> dir_list, const std::string &name) {
			for (const Dir d: dir_list) set_domain_bc(d, name);
		}
		void set_domain_bc(std::initializer_list<Dir> dir_list, const bc_t &bc) {
			for (const Dir d: dir_list) domain_bc[d] = bc;
		}

		void set_sources(sources_t fn) { sources = std::move(fn); }
		void set_linear_source(linear_source_t fn) {
			linear_source_fn = std::move(fn);
			fill_linear_source();
		}
		// relax towards target(i, x) at rate [1/s]; a cell without a target is left alone
		void set_relaxation(scalar rate, relax_target_t target, RelaxPerEq per_eq = {})
		  requires(NE == ND + 2)
		{
			set_linear_source([this, rate, target = std::move(target), per_eq](idtype i, const vect_t &x) {
				const auto W_ref = target(i, x);
				return W_ref ? relax_coefficients<EQ>(rate, eqn.to_solution(*W_ref), per_eq) : LinearSource<EQ>{};
			});
		}

		bool check() const;    // check settings

		// ----- numerics ----------------------------------------------------------
		void apply_initial();
		void apply_sources(scalar t, cell_view_t cells, scalar dt = 0.0);

		void prepare_dUdt(scalar t, const face_view_t<EQ> &faces, cell_view_t cells);
		void collect_dUdt(scalar t, scalar dt, const face_view_t<EQ> &faces,
		                  cell_view_t flux_cells, cell_view_t local_cells);
		void compute_dUdt(scalar t, scalar dt = 0);
		void compute_grad(scalar t, const face_view_t<EQ> &faces, cell_view_t cells);
		void compute_flux(scalar t, scalar dt, const face_view_t<EQ> &faces, cell_view_t cells);
		void compute_kappa(scalar t, const face_view_t<EQ> &faces, cell_view_t cells);
		void compute_primitive(idtype i);

		void update_primitive(cell_view_t cells);
		void update_solution(idtype i, const solu_t &dU, scalar dt);
		void update_cell(scalar dt);

		scalar min_time_step(scalar cfl) const;
		solu_t linear_source(idtype i) const;
		void fill_linear_source();    // from linear_source_fn, on the present mesh

		// ----- mesh adaptation (AMR) ---------------------------------------------
		void register_field_maps();
		bool adapt(scalar t, scalar refine_tol, scalar coarsen_tol, int buffer = 0);          // whether any cell changed; global
		void adapt_to_initial(scalar refine_tol, scalar coarsen_tol, int max_passes = -1);    // collective when distributed
		void repartition();                                                                   // distributed: move cells onto a new split of the curve; adapt() calls it

		// ----- utilities ---------------------------------------------------------
		std::vector<prim_t> interpolate(const std::vector<vect_t> &x, scalar t = 0, idtype inner_idx = -1) const;
		std::vector<grad_t> interpolate_grad(const std::vector<vect_t> &x) const;

		// a state with no time step left: say where, and end the run on every rank
		void report_cell(idtype i, const char *why) const;
		[[noreturn]] void stop_broken(const std::vector<idtype> &bad, idtype tightest, const char *where) const;

	private:
		std::vector<idtype> _all_cells;
		std::vector<idtype> _own_cells;
		std::vector<idtype> _near_cells;
		std::vector<prim_t> _dW_mh_arr, _W_max_arr, _W_min_arr;
		std::vector<grad_t> _grad_dWdt_arr;                  // only local time stepping fills it
		std::vector<vect_t> _grad_alpha_arr, _normal_arr;    // and these for one without surface tension
		std::vector<scalar> _alpha_s_arr, _kappa_arr;

		// ----- utilities: interpolation queries ----------------------------------
		void _query(const std::vector<vect_t> &x, std::vector<prim_t> &results, scalar t, idtype inner_idx) const;

		// ----- AMR: increments from a parent's center to its children's ----------
		std::vector<grad_t> _slope_arr;
		grad_t _prolong_increment(idtype i) const;
	};

	extern template struct Solver<phy::Euler<1>>;
	extern template struct Solver<phy::Euler<2>>;
	extern template struct Solver<phy::Euler<3>>;
	extern template struct Solver<phy::NavierStokes<1>>;
	extern template struct Solver<phy::NavierStokes<2>>;
	extern template struct Solver<phy::NavierStokes<3>>;
	extern template struct Solver<phy::Multi5<1>>;
	extern template struct Solver<phy::Multi5<2>>;
	extern template struct Solver<phy::Multi5<3>>;
	extern template struct Solver<phy::Multi6<1>>;
	extern template struct Solver<phy::Multi6<2>>;
	extern template struct Solver<phy::Multi6<3>>;
}    // namespace dacti