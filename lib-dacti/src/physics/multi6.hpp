#pragma once
// ---------------------------------------------------------------------------------
// The six-equation two-phase model with stiff pressure relaxation
//
// Two immiscible stiffened gases sharing one velocity, each with its own pressure:
// 		rho_1 * alpha		:	partial mass 1
// 		rho_2 * (1 - alpha)	:	partial mass 2
// 		rho   * u			:	mixture momentum
// 		rho   * E			:	mixture total energy   (conservative)
// 		alpha * rho_1 * e_1	:	phase 1 internal energy
// 		(1-a) * rho_2 * e_2	:	phase 2 internal energy
// 		alpha				:	volume fraction
//
// The mixture energy is the conservative one (correct shock pressure); the phasic
// energies are redundant but keep a trace phase's energy above round-off
// (Pelanti & Shyue 2014).
//
// 		d alpha / dt      + div(alpha u)      =  alpha   * div(u)
// 		d (a1 r1 e1) / dt + div(a1 r1 e1 u)   = -alpha_1 * p_1 * div(u)
// 		d (a2 r2 e2) / dt + div(a2 r2 e2 u)   = -alpha_2 * p_2 * div(u)
// 		relax: p_1 = p_2, at fixed mixture energy and fixed phasic masses
//
// Unlike multi5, a cell with any gas relaxes to a positive pressure.
// Interface compression carries each phase's internal energy at its own pressure.
// ---------------------------------------------------------------------------------

#include "capillary.hpp"
#include "fluid.hpp"
#include "variable.hpp"

namespace dacti::phy {

	// -----------------------------------------------------------------------------
	// Multi6 solution variables
	// 	U[0] 			: alpha * rho_1     		(partial density, fluid 1)
	// 	U[1] 			: (1-alpha) * rho_2 		(partial density, fluid 2)
	// 	U[2 ... ND+1]	: momentums/rho_u, rho_v, rho_w
	// 	U[ND+2]			: mixture total energy/rho_E
	// 	U[ND+3]			: alpha * rho_1 * e_1       (internal energy of fluid 1)
	// 	U[ND+4]			: (1-alpha) * rho_2 * e_2   (internal energy of fluid 2)
	// 	U[ND+5]			: alpha             		(volume fraction of fluid 1)
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Multi6Solution : Variable<ND + 6> {
		using Variable<ND + 6>::Variable;
		Multi6Solution(const Variable<ND + 6> &v) :
		    Variable<ND + 6>(v) {}

		scalar &rho1() noexcept { return (*this)[0]; }
		scalar rho1() const noexcept { return (*this)[0]; }
		scalar &rho2() noexcept { return (*this)[1]; }
		scalar rho2() const noexcept { return (*this)[1]; }
		scalar &rho_u(int i) noexcept { return (*this)[2 + i]; }
		scalar rho_u(int i) const noexcept { return (*this)[2 + i]; }
		scalar &rho_E() noexcept { return (*this)[ND + 2]; }
		scalar rho_E() const noexcept { return (*this)[ND + 2]; }
		scalar &rho_e1() noexcept { return (*this)[ND + 3]; }
		scalar rho_e1() const noexcept { return (*this)[ND + 3]; }
		scalar &rho_e2() noexcept { return (*this)[ND + 4]; }
		scalar rho_e2() const noexcept { return (*this)[ND + 4]; }
		scalar &a() noexcept { return (*this)[ND + 5]; }
		scalar a() const noexcept { return (*this)[ND + 5]; }
		scalar rho() const noexcept { return (*this)[0] + (*this)[1]; }
	};

	// -----------------------------------------------------------------------------
	// Multi6 primitive variables
	// 	W[0] 			: alpha * rho_1
	// 	W[1] 			: (1-alpha) * rho_2
	// 	W[2 ... ND+1]	: velocities
	// 	W[ND+2]			: pressure of fluid 1
	// 	W[ND+3]			: pressure of fluid 2
	// 	W[ND+4]			: pressure from the MIXTURE energy
	// 	W[ND+5]			: alpha
	// All three equal when relaxed; fluxes carry p() = alpha p_1 + (1-alpha) p_2.
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Multi6Primitive : Variable<ND + 6> {
		using Variable<ND + 6>::Variable;
		Multi6Primitive(const Variable<ND + 6> &v) :
		    Variable<ND + 6>(v) {}

		// ----- build an equilibrium state from named values ------
		// a: volume fraction of phase 1; rho_1, rho_2: PHASE densities; p for all three.
		static Multi6Primitive make(scalar a, scalar rho_1, scalar rho_2,
		                            const vect<ND> &u, scalar p) noexcept {
			Multi6Primitive W{};
			W.rho1() = a * rho_1;
			W.rho2() = (1.0 - a) * rho_2;
			for (int i = 0; i < ND; i++) W.u(i) = u[i];
			W.p1()    = p;
			W.p2()    = p;
			W.p_mix() = p;
			W.a()     = a;
			return W;
		}

		scalar &rho1() noexcept { return (*this)[0]; }
		scalar rho1() const noexcept { return (*this)[0]; }
		scalar &rho2() noexcept { return (*this)[1]; }
		scalar rho2() const noexcept { return (*this)[1]; }
		scalar &u(int i) noexcept { return (*this)[2 + i]; }
		scalar u(int i) const noexcept { return (*this)[2 + i]; }
		scalar &p1() noexcept { return (*this)[ND + 2]; }
		scalar p1() const noexcept { return (*this)[ND + 2]; }
		scalar &p2() noexcept { return (*this)[ND + 3]; }
		scalar p2() const noexcept { return (*this)[ND + 3]; }
		scalar &p_mix() noexcept { return (*this)[ND + 4]; }
		scalar p_mix() const noexcept { return (*this)[ND + 4]; }
		scalar &a() noexcept { return (*this)[ND + 5]; }
		scalar a() const noexcept { return (*this)[ND + 5]; }

		scalar rho() const noexcept { return (*this)[0] + (*this)[1]; }
		// the mixture pressure, as the momentum and energy fluxes carry it
		scalar p() const noexcept {
			const scalar a = (*this)[ND + 5];
			return a * (*this)[ND + 2] + (1.0 - a) * (*this)[ND + 3];
		}

		vect<ND> u() const {
			vect<ND> res;
			for (int i = 0; i < ND; i++) res[i] = (*this)[2 + i];
			return res;
		}
	};

	// -----------------------------------------------------------------------------
	// Multi6 gradients of primitive variables
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Multi6Gradient : Gradient<ND + 6, ND> {
		scalar &rho1(int dim) noexcept { return (*this)[dim][0]; }
		scalar rho1(int dim) const noexcept { return (*this)[dim][0]; }
		scalar &rho2(int dim) noexcept { return (*this)[dim][1]; }
		scalar rho2(int dim) const noexcept { return (*this)[dim][1]; }
		scalar &u(int dim, int i) noexcept { return (*this)[dim][2 + i]; }
		scalar u(int dim, int i) const noexcept { return (*this)[dim][2 + i]; }
		scalar &p1(int dim) noexcept { return (*this)[dim][ND + 2]; }
		scalar p1(int dim) const noexcept { return (*this)[dim][ND + 2]; }
		scalar &p2(int dim) noexcept { return (*this)[dim][ND + 3]; }
		scalar p2(int dim) const noexcept { return (*this)[dim][ND + 3]; }
		scalar &p_mix(int dim) noexcept { return (*this)[dim][ND + 4]; }
		scalar p_mix(int dim) const noexcept { return (*this)[dim][ND + 4]; }
		scalar &a(int dim) noexcept { return (*this)[dim][ND + 5]; }
		scalar a(int dim) const noexcept { return (*this)[dim][ND + 5]; }
		scalar rho(int dim) const noexcept { return (*this)[dim][0] + (*this)[dim][1]; }

		vect<ND> u(int dim) const {
			vect<ND> res;
			for (int i = 0; i < ND; i++) res[i] = (*this)[dim][2 + i];
			return res;
		}
	};

	// ----- Multi6 equation struct ------------------------------------------------
	template<int _ND>
	struct Multi6 {
		static constexpr int ND = _ND;        // num of spatial dimensions
		static constexpr int NE = _ND + 6;    // num of equations

		// below TOL_PRESENT a phase is a trace: admissible() does not check its pressure
		static constexpr scalar TOL_PRESENT  = 1e-8;
		static constexpr scalar TOL_ROUNDOFF = 1e-12;

		using solu_t = Multi6Solution<ND>;
		using prim_t = Multi6Primitive<ND>;
		using grad_t = Multi6Gradient<ND>;
		using matr_t = std::array<solu_t, NE>;
		using vect_t = vect<ND>;

		Fluid f1, f2;

		bool viscous_on     = true;                // viscous and heat fluxes
		bool relax_on       = true;                // stiff pressure relaxation
		bool compression_on = true;                // artificial interface compression
		Capillary capillary = Capillary::force;    // surface tension formulation; the tensor form heats (example/droplet_osc)

		scalar surface_tension = 0.0;    // surface tension coefficient, [N/m]

		scalar compression_scale    = 1.0;     // interface compression velocity scale
		scalar compression_width    = 3.0;     // interface compression width in cells
		scalar compression_fraction = 0.5;     // largest fraction of the minority phase can be taken out by i.c.
		scalar compression_band     = 1e-4;    // minority fraction above which a cell is in the interface band

		// Jacobi passes over the alpha field, and over the curvature built from it
		int alpha_smooth_iter = 3;
		int kappa_smooth_iter = 0;

		Multi6(const Fluid &f1, const Fluid &f2) :
		    f1(f1), f2(f2) {}

		// ----- mixture rules -----------------------------------------------------
		// Isobaric closure, only to read p_mix off the mixture energy: rho e = p Gamma + Pi.
		// -------------------------------------------------------------------------
		scalar gamma_factor(scalar a) const noexcept {
			return a / (f1.gamma - 1.0) + (1.0 - a) / (f2.gamma - 1.0);
		}

		scalar stiff_factor(scalar a) const noexcept {
			return a * f1.gamma * f1.p_inf / (f1.gamma - 1.0) +
			       (1.0 - a) * f2.gamma * f2.p_inf / (f2.gamma - 1.0);
		}

		// the mixture's own stiffening pressure, for the weak admissibility test
		scalar p_inf_mix(scalar a) const noexcept {
			return stiff_factor(a) / (1.0 + gamma_factor(a));
		}

		// the pressure a mixture energy implies at this volume fraction
		scalar pressure_from_energy(scalar rho_e, scalar a) const noexcept {
			return (rho_e - stiff_factor(a)) / gamma_factor(a);
		}

		// the mixture pressure the two phasic pressures imply -- what a case or a
		// test should put in p_mix when it builds a state by hand
		scalar mixture_pressure(const prim_t &W) const noexcept {
			return pressure_from_energy(_E1(W) + _E2(W), W.a());
		}

		// ----- mixture rules: transport properties -------------------------------
		scalar mu(const prim_t &W) const noexcept {
			if (!viscous_on) return 0.0;
			return f1.visc0 * W.a() + f2.visc0 * (1.0 - W.a());
		}

		scalar lambda(const prim_t &W) const noexcept {
			if (!viscous_on) return 0.0;
			return f1.cond0 * W.a() + f2.cond0 * (1.0 - W.a());
		}

		// ----- conservative (solution) to primitive variables --------------------
		// Each phase's pressure from its own energy row; an absent phase takes the other's.
		prim_t to_primitive(const solu_t &U) const {
			const scalar rho = U.rho();
			const scalar a   = U.a();

			prim_t W;
			W.rho1() = U.rho1();
			W.rho2() = U.rho2();
			W.a()    = a;

			scalar ke = 0.0;
			for (int i = 0; i < ND; i++) {
				W.u(i)  = U.rho_u(i) / rho;
				ke     += 0.5 * U.rho_u(i) * U.rho_u(i) / rho;
			}

			const bool pure2 = a <= TOL_PRESENT;
			const bool pure1 = 1.0 - a <= TOL_PRESENT;

			W.p1() = pure2 ? 0.0 : (f1.gamma - 1.0) * U.rho_e1() / a - f1.gamma * f1.p_inf;
			W.p2() = pure1 ? 0.0 : (f2.gamma - 1.0) * U.rho_e2() / (1.0 - a) - f2.gamma * f2.p_inf;
			if (pure2) W.p1() = W.p2();
			if (pure1) W.p2() = W.p1();

			W.p_mix() = pressure_from_energy(U.rho_E() - ke, a);
			return W;
		}

		// ----- primitive to conservative (solution) variables --------------------
		solu_t to_solution(const prim_t &W) const {
			const scalar a   = W.a();
			const scalar rho = W.rho();

			solu_t U;
			U.rho1() = W.rho1();
			U.rho2() = W.rho2();
			U.a()    = a;

			scalar u2 = 0.0;
			for (int i = 0; i < ND; i++) {
				U.rho_u(i)  = rho * W.u(i);
				u2         += W.u(i) * W.u(i);
			}

			U.rho_e1() = _E1(W);
			U.rho_e2() = _E2(W);
			U.rho_E()  = W.p_mix() * gamma_factor(a) + stiff_factor(a) + 0.5 * rho * u2;
			return U;
		}

		// ----- fluxes: convective ------------------------------------------------
		solu_t convective_flux(const prim_t &W, int dim) const {
			const scalar un  = W.u(dim);
			const scalar rho = W.rho();
			const scalar p   = W.p();

			solu_t F;
			F.rho1()   = un * W.rho1();
			F.rho2()   = un * W.rho2();
			F.a()      = un * W.a();
			F.rho_e1() = un * _E1(W);
			F.rho_e2() = un * _E2(W);

			scalar u2 = 0.0;
			for (int i = 0; i < ND; i++) {
				F.rho_u(i)  = rho * un * W.u(i) + (i == dim ? p : 0.0);
				u2         += W.u(i) * W.u(i);
			}

			// the mixture energy travels on its own pressure, which is the one the
			// momentum row carries
			F.rho_E() = un * (W.p_mix() * gamma_factor(W.a()) + stiff_factor(W.a()) +
			                  0.5 * rho * u2 + p);
			return F;
		}

		// ----- fluxes: viscous and heat ------------------------------------------
		solu_t viscous_flux(const prim_t &W, const grad_t &dW, int dim) const noexcept {
			solu_t Fv{};

			const scalar visc = mu(W);
			const scalar cond = lambda(W);
			if (visc <= 0.0 && cond <= 0.0) return Fv;

			scalar div_u = 0.0;
			for (int i = 0; i < ND; ++i)
				div_u += dW.u(i, i);

			// tau_{ij} = visc * (du_i/dx_j + du_j/dx_i - (2/3) delta_{ij} div u)
			scalar visc_work = 0.0;
			for (int i = 0; i < ND; ++i) {
				scalar tau = visc * (dW.u(dim, i) + dW.u(i, dim));
				if (i == dim)
					tau -= (2.0 / 3.0) * visc * div_u;
				Fv.rho_u(i)  = tau;
				visc_work   += tau * W.u(i);
			}

			Fv.rho_E() = visc_work + cond * _temperature_gradient(W, dW, dim);
			return Fv;
		}

		// ----- fluxes: surface tension, as a conservative stress -----------------
		// The capillary work enters the mixture energy. The phasic split is left
		// alone: surface energy is mechanical, and the relaxation redistributes it.
		solu_t capillary_flux(const prim_t &Wf, const grad_t &dWL,
		                      const grad_t &dWR, int dim) const noexcept {
			solu_t Fc{};
			if (surface_tension <= 0.0 || capillary != Capillary::tensor) return Fc;

			scalar g[ND], g2 = 0.0;
			for (int i = 0; i < ND; ++i) {
				g[i]  = 0.5 * (dWL.a(i) + dWR.a(i));
				g2   += g[i] * g[i];
			}
			if (g2 <= 0.0) return Fc;

			const scalar gn = std::sqrt(g2);

			scalar work = 0.0;
			for (int i = 0; i < ND; ++i) {
				const scalar T = surface_tension *
				                 ((i == dim ? gn : 0.0) - g[i] * g[dim] / gn);
				Fc.rho_u(i)  = T;
				work        += T * Wf.u(i);
			}
			Fc.rho_E() = work;
			return Fc;
		}

		// ----- fluxes: artificial interface compression --------------------------
		// Moves volume between phases; other rows follow at fixed phasic p and rho:
		// 		d(a1 r1)/da   =  rho_1                 (phasic, not partial)
		// 		d(a2 r2)/da   = -rho_2
		// 		d(rho u)/da   =  (rho_1 - rho_2) u
		// 		d(a1r1e1)/da  =  rho_1 e_1
		// 		d(a2r2e2)/da  = -rho_2 e_2
		// 		d(rho E)/da   =  rho_1 e_1 - rho_2 e_2 + (rho_1 - rho_2) |u|^2 / 2
		// -------------------------------------------------------------------------
		solu_t compression_flux(const prim_t &Wf, const grad_t &dWL,
		                        const grad_t &dWR, int dim, scalar h) const {
			solu_t F{};
			if (!compression_on || compression_scale <= 0.0) return F;

			const scalar a = Wf.a();
			if (a <= 0.0 || a >= 1.0) return F;

			const scalar n_dim = interface_normal(dWL, dWR, dim);
			if (n_dim == 0.0) return F;

			// the jump in alpha across this face, in units of alpha
			scalar g2 = 0.0;
			for (int i = 0; i < ND; ++i) {
				const scalar g  = 0.5 * (dWL.a(i) + dWR.a(i));
				g2             += g * g;
			}
			const scalar a_jump = std::sqrt(g2) * h;

			// control the interface width: absolute taper
			scalar taper = 1.0;
			if (compression_width > 0.0) {
				taper = 1.0 - a_jump * compression_width;
				if (taper <= 0.0) return F;
			}

			// control the interface width: relative taper
			if (compression_fraction > 0.0 && compression_fraction < 1.0) {
				const scalar a_minor = std::min(a, 1.0 - a);    // the minority phase
				const scalar r       = a_jump / std::max(2.0 * a_minor, MIN_VAL);
				const scalar keep    = std::clamp((1.0 - r) / (1.0 - compression_fraction),
                                       0.0,
                                       1.0);
				if (keep <= 0.0) return F;
				taper *= keep;
			}

			const scalar uc = taper * compression_scale * std::abs(Wf.u(dim)) * n_dim;
			const scalar dm = (1.0 - a) * Wf.rho1() - a * Wf.rho2();

			// the partial rows carry their phase's density, and the energy rows
			// their phase's energy density, exactly as the mass rows do
			F.a()      = uc * (1.0 - a) * a;
			F.rho1()   = uc * (1.0 - a) * Wf.rho1();
			F.rho2()   = uc * (-a) * Wf.rho2();
			F.rho_e1() = uc * (1.0 - a) * _E1(Wf);
			F.rho_e2() = uc * (-a) * _E2(Wf);

			scalar u2 = 0.0;
			for (int i = 0; i < ND; ++i) {
				F.rho_u(i)  = uc * dm * Wf.u(i);
				u2         += Wf.u(i) * Wf.u(i);
			}

			// the internal energy the two phases exchange per unit volume moved
			const scalar de = _e1_per_volume(Wf) - _e2_per_volume(Wf);
			F.rho_E()       = uc * dm * 0.5 * u2 + F.a() * de;

			return F;
		}

		bool compression_active(const prim_t &W) const noexcept {
			if (!compression_on || compression_scale <= 0.0) return false;
			// not a bare (0, 1): diffusion leaves alpha ~ 1e-11 over the whole domain,
			// which put every cell in the band and all of ACTI on one clock
			return std::min(W.a(), 1.0 - W.a()) > compression_band;
		}

		// ----- treating non-conservative terms -----------------------------------
		// div(u) is the face sum sum_f (un_f A_f) / V (flux.hpp).
		// 		d alpha / dt      + div(alpha u)    =  alpha   * div(u)
		// 		d (a1 r1 e1) / dt + div(a1r1e1 u)   = -alpha_1 * p_1 * div(u)
		// 		d (a2 r2 e2) / dt + div(a2r2e2 u)   = -alpha_2 * p_2 * div(u)
		// -------------------------------------------------------------------------
		solu_t transport_rhs(const prim_t &W, scalar div_u) const noexcept {
			solu_t S{};
			S.a()      = W.a() * div_u;
			S.rho_e1() = -W.a() * W.p1() * div_u;
			S.rho_e2() = -(1.0 - W.a()) * W.p2() * div_u;
			return S;
		}

		// ----- the capillary source term -----------------------------------------
		solu_t capillary_rhs(const prim_t &W, scalar kappa, const vect<ND> &grad_a,
		                     const grad_t &dW) const noexcept {
			solu_t S{};
			if (surface_tension <= 0.0) return S;

			// ----- force form: all terms are sources --------------
			if (capillary == Capillary::force) {
				const scalar f = surface_tension * kappa;
				for (int i = 0; i < ND; ++i) {
					S.rho_u(i)  = f * grad_a[i];
					S.rho_E()  += f * grad_a[i] * W.u(i);
				}
				return S;
			}

			// ----- tensor form: energy source ---------------------
			// 		u . div(T) = div(T. u) - T : grad(u)
			// 								 ^ this term
			scalar g2 = 0.0;
			for (int i = 0; i < ND; ++i) g2 += dW.a(i) * dW.a(i);
			if (g2 <= 0.0) return S;
			const scalar gn = std::sqrt(g2);

			scalar div_u = 0.0, ggu = 0.0;
			for (int i = 0; i < ND; ++i) {
				div_u += dW.u(i, i);

				scalar v = 0.0;
				for (int j = 0; j < ND; ++j) v += dW.a(j) * dW.u(j, i);
				ggu += dW.a(i) * v;
			}
			S.rho_E() = -surface_tension * (gn * div_u - ggu / gn);
			return S;
		}

		// ----- stiff pressure relaxation -----------------------------------------
		// Brings one cell to mechanical equilibrium at fixed phasic masses and fixed
		// mixture energy.
		// -------------------------------------------------------------------------
		bool relaxation(solu_t &U) const noexcept {
			if (!relax_on) return false;

			const scalar rho = U.rho();
			if (!(rho > 0.0)) return false;

			scalar ke = 0.0;
			for (int i = 0; i < ND; i++) ke += 0.5 * U.rho_u(i) * U.rho_u(i) / rho;

			const scalar rho_e = U.rho_E() - ke;    // conserved: the target
			const scalar a0    = std::clamp(U.a(), 0.0, 1.0);
			const scalar E1    = U.rho_e1();
			const scalar E2    = U.rho_e2();

			const scalar g1 = f1.gamma, g2 = f2.gamma;
			const scalar P1 = f1.p_inf, P2 = f2.p_inf;

			// ----- one phase fills the cell: its own EOS gives the pressure ------
			if (a0 <= 0.0 || a0 >= 1.0) {
				const scalar p = pressure_from_energy(rho_e, a0);
				if (!(p + P1 > 0.0) && a0 >= 1.0) return false;
				if (!(p + P2 > 0.0) && a0 <= 0.0) return false;

				U.a()      = a0;
				U.rho_e1() = a0 * (p + g1 * P1) / (g1 - 1.0);
				U.rho_e2() = (1.0 - a0) * (p + g2 * P2) / (g2 - 1.0);
				return true;
			}

			// ----- 1. the volume equilibrium, as a quadratic ---------------------
			const scalar k1 = g2 * (g1 - 1.0);
			const scalar k2 = g1 * (g2 - 1.0);

			const scalar C2 = k1 * a0 + k2 * (1.0 - a0) - g1 * g2;
			const scalar C1 = k1 * (E1 + a0 * P2) + k2 * (E2 + (1.0 - a0) * P1) -
			                  g1 * g2 * (P1 + P2);
			const scalar C0 = k1 * E1 * P2 + k2 * E2 * P1 - g1 * g2 * P1 * P2;

			scalar p_relax = 0.0;
			if (std::abs(C2) <= MIN_VAL) {
				if (std::abs(C1) <= MIN_VAL) return false;
				p_relax = -C0 / C1;
			} else {
				const scalar discriminant = C1 * C1 - 4.0 * C2 * C0;
				if (discriminant < 0.0) return false;
				const scalar sq = std::sqrt(discriminant);
				p_relax         = std::max((-C1 + sq) / (2.0 * C2), (-C1 - sq) / (2.0 * C2));
			}

			// both phases present: both must be inside their own EOS
			if (!(p_relax + P1 > 0.0) || !(p_relax + P2 > 0.0)) return false;

			scalar a1 = (g1 - 1.0) * (E1 + a0 * p_relax) / (g1 * (p_relax + P1));
			if (!std::isfinite(a1)) return false;
			a1 = std::clamp(a1, TOL_ROUNDOFF, 1.0 - TOL_ROUNDOFF);

			// ----- 2. the pressure, corrected by the conserved total energy ------
			const scalar p = pressure_from_energy(rho_e, a1);
			if (!(p + P1 > 0.0) || !(p + P2 > 0.0)) return false;

			U.a()      = a1;
			U.rho_e1() = a1 * (p + g1 * P1) / (g1 - 1.0);
			U.rho_e2() = (1.0 - a1) * (p + g2 * P2) / (g2 - 1.0);
			return true;
		}

		// ----- Coefficient matrix for the non-conservative form of equations -----
		//	dW/dt + A * dW/dx = 0
		// 		d p_k / dt + u . grad p_k + gamma_k (p_k + p_inf_k) div(u) = 0
		// 		d (rho e) / dt + u . grad(rho e) + (rho e + p) div(u) = 0   (p_mix: / Gamma)
		// -------------------------------------------------------------------------
		matr_t coefficient_matrix(const prim_t &W, int dim) const {
			const scalar rho = W.rho();
			const scalar a   = W.a();
			const int in     = 2 + dim;    // normal velocity index

			matr_t A;
			for (int i = 0; i < NE; i++)
				for (int j = 0; j < NE; j++)
					A[i][j] = (i == j) ? W.u(dim) : 0.0;

			A[0][in] = W.rho1();
			A[1][in] = W.rho2();

			A[NE - 4][in] = _rho_c2(f1, W.p1());    // p_1 row
			A[NE - 3][in] = _rho_c2(f2, W.p2());    // p_2 row

			// p_mix row: (rho e + p) / Gamma, with rho e read from p_mix itself
			const scalar rho_e = W.p_mix() * gamma_factor(a) + stiff_factor(a);
			A[NE - 2][in]      = (rho_e + W.p()) / gamma_factor(a);

			A[in][NE - 4] = a / rho;
			A[in][NE - 3] = (1.0 - a) / rho;
			A[in][NE - 1] = (W.p1() - W.p2()) / rho;

			return A;
		}

		// ----- the gradient of the mixture pressure ------------------------------
		// p = alpha p_1 + alpha_2 p_2 has no single row; used by indicator.hpp.
		// -------------------------------------------------------------------------
		scalar pressure_gradient(const prim_t &W, const grad_t &dW, int dim) const noexcept {
			return W.a() * dW.p1(dim) +
			       (1.0 - W.a()) * dW.p2(dim) +
			       (W.p1() - W.p2()) * dW.a(dim);
		}

		// ----- the interface normal at a face, along one axis --------------------
		scalar interface_normal(const grad_t &dWL, const grad_t &dWR, int dim) const noexcept {
			scalar n2 = 0.0, g[ND];
			for (int i = 0; i < ND; ++i) {
				g[i]  = 0.5 * (dWL.a(i) + dWR.a(i));
				n2   += g[i] * g[i];
			}
			if (n2 <= 0.0) return 0.0;
			return g[dim] / std::sqrt(n2);
		}

		// ----- solver access: sound speed ----------------------------------------
		// Frozen speed: rho c^2 = sum_k alpha_k gamma_k (p_k + p_inf_k), above Wood's.
		// -------------------------------------------------------------------------
		scalar sound_speed(const prim_t &W) const noexcept {
			const scalar a   = W.a();
			const scalar num = a * _rho_c2(f1, W.p1()) + (1.0 - a) * _rho_c2(f2, W.p2());
			return std::sqrt(std::max(num, 0.0) / W.rho());
		}

		// ----- solver access: mixture temperature --------------------------------
		// from the phasic internal energies at their own pressures
		// -------------------------------------------------------------------------
		scalar temperature(const prim_t &W) const noexcept {
			const scalar heat = W.rho1() * f1.cv() + W.rho2() * f2.cv();
			if (heat <= 0.0) return 0.0;
			return _energy_numerator(W) / heat;
		}

		// ----- For HLLC solver: wave speeds --------------------------------------
		struct HLLCSpeeds {
			scalar SL, SR, Ss;    // 3 wave speeds required by HLLC
			bool upwind_left;     // SL >= 0: all waves travel right, take WL
			bool upwind_right;    // SR <= 0: all waves travel left, take WR

			static HLLCSpeeds from(const Multi6 &eq, const prim_t &WL,
			                       const prim_t &WR, int dim) noexcept {
				const scalar rhoL = WL.rho(), uL = WL.u(dim), pL = WL.p();
				const scalar rhoR = WR.rho(), uR = WR.u(dim), pR = WR.p();
				const scalar cL = eq.sound_speed(WL);
				const scalar cR = eq.sound_speed(WR);

				const scalar u  = 0.5 * (uL + uR);
				const scalar c  = 0.5 * (cL + cR);
				const scalar SL = std::min(uL - cL, u - c);
				const scalar SR = std::max(uR + cR, u + c);

				if (SL >= 0.0) return {SL, SR, uL, true, false};
				if (SR <= 0.0) return {SL, SR, uR, false, true};

				const scalar Ss = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) /
				                  (rhoL * (SL - uL) - rhoR * (SR - uR));
				return {SL, SR, Ss, false, false};
			}
		};

		// ----- For HLLC solver: middle (star) states -----------------------------
		// p_1, p_2 and p_mix all take the same jump rho (S - un)(Ss - un).
		// -------------------------------------------------------------------------
		prim_t star_state(const prim_t &W, scalar S, scalar Ss, int dim) const {
			const scalar un    = W.u(dim);
			const scalar ratio = (S - un) / (S - Ss);
			const scalar dp    = W.rho() * (S - un) * (Ss - un);

			prim_t Wm;
			Wm.rho1() = W.rho1() * ratio;
			Wm.rho2() = W.rho2() * ratio;
			Wm.a()    = W.a();
			for (int i = 0; i < ND; i++)
				Wm.u(i) = (i == dim) ? Ss : W.u(i);
			Wm.p1()    = W.p1() + dp;
			Wm.p2()    = W.p2() + dp;
			Wm.p_mix() = W.p_mix() + dp;
			return Wm;
		}

		scalar max_wave_speed(const prim_t &W, int dim) const noexcept {
			return std::abs(W.u(dim)) + sound_speed(W);
		}

		scalar min_wave_speed(const prim_t &W, int dim) const noexcept {
			return std::abs(W.u(dim)) - sound_speed(W);
		}

		scalar time_step_size(const prim_t &W, scalar h) const {
			scalar max_speed = 0.0;
			for (int dim = 0; dim < ND; dim++)
				max_speed = std::max(max_speed, max_wave_speed(W, dim));

			// CFL limit
			scalar dt = h / max_speed;

			// viscous/diffusion limit
			const scalar k = std::max(mu(W),
			                          lambda(W) / std::min(f1.heat_capacity(),
			                                               f2.heat_capacity()));
			if (k > 0.0)
				dt = std::min(dt, W.rho() * h * h / k / (2.0 * static_cast<scalar>(ND)));

			// capillary limit
			if (surface_tension > 0.0)
				dt = std::min(dt, std::sqrt(W.rho() * h * h * h / (2.0 * PI * surface_tension)));

			return dt;
		}

		// ----- does e.o.s allow the reconstructed face state? --------------------
		// Each present phase inside its own EOS; p_mix above the mixture floor.
		// -------------------------------------------------------------------------
		bool admissible(const prim_t &W) const noexcept {
			const scalar eps = TOL_ROUNDOFF * W.rho();
			if (!(W.rho1() >= -eps) || !(W.rho2() >= -eps) || !(W.rho() > 0.0)) return false;
			if (W.a() < -TOL_ROUNDOFF || W.a() > 1.0 + TOL_ROUNDOFF) return false;

			if (W.a() > TOL_PRESENT && !(W.p1() + f1.p_inf > 0.0)) return false;
			if (1.0 - W.a() > TOL_PRESENT && !(W.p2() + f2.p_inf > 0.0)) return false;
			if (!(W.p_mix() + p_inf_mix(W.a()) > 0.0)) return false;
			return true;
		}

		// ----- clamp unphysical values, purely numerical -------------------------
		bool clamp(prim_t &W) const noexcept {
			bool changed = false;

			if (W.rho1() < 0.0) {
				W.rho1() = 0.0;
				changed  = true;
			}
			if (W.rho2() < 0.0) {
				W.rho2() = 0.0;
				changed  = true;
			}
			if (W.a() < 0.0) {
				W.a()   = 0.0;
				changed = true;
			}
			if (W.a() > 1.0) {
				W.a()   = 1.0;
				changed = true;
			}

			const bool pure2 = W.a() <= TOL_PRESENT;
			const bool pure1 = 1.0 - W.a() <= TOL_PRESENT;

			if (!pure2) changed |= _floor(W.p1(), f1.p_inf);
			if (!pure1) changed |= _floor(W.p2(), f2.p_inf);
			if (pure2) W.p1() = W.p2();
			if (pure1) W.p2() = W.p1();

			changed |= _floor(W.p_mix(), p_inf_mix(W.a()));

			return changed;
		}

	private:
		static bool _floor(scalar &p, scalar p_inf) noexcept {
			const scalar floor = -p_inf * (1.0 - 1e-9) + MIN_VAL;
			if (!(p > floor)) {
				p = floor;
				return true;
			}
			return false;
		}

		// rho_k c_k^2 for a stiffened gas at its own pressure
		static scalar _rho_c2(const Fluid &f, scalar p) noexcept {
			return f.gamma * (p + f.p_inf);
		}

		// the internal energies the two phases hold, per unit mixture volume
		scalar _E1(const prim_t &W) const noexcept {
			return W.a() * _e1_per_volume(W);
		}
		scalar _E2(const prim_t &W) const noexcept {
			return (1.0 - W.a()) * _e2_per_volume(W);
		}

		// and per unit of THAT PHASE's volume, which is what a volume exchange
		// carries: rho_k e_k rather than alpha_k rho_k e_k
		scalar _e1_per_volume(const prim_t &W) const noexcept {
			return (W.p1() + f1.gamma * f1.p_inf) / (f1.gamma - 1.0);
		}
		scalar _e2_per_volume(const prim_t &W) const noexcept {
			return (W.p2() + f2.gamma * f2.p_inf) / (f2.gamma - 1.0);
		}

		// sum_k alpha_k (p_k + p_inf_k) / (gamma_k - 1), which is rho cv T summed
		// over the phases
		scalar _energy_numerator(const prim_t &W) const noexcept {
			return W.a() * (W.p1() + f1.p_inf) / (f1.gamma - 1.0) +
			       (1.0 - W.a()) * (W.p2() + f2.p_inf) / (f2.gamma - 1.0);
		}

		scalar _temperature_gradient(const prim_t &W, const grad_t &dW, int dim) const noexcept {
			const scalar heat = W.rho1() * f1.cv() + W.rho2() * f2.cv();
			if (heat <= 0.0) return 0.0;

			const scalar num  = _energy_numerator(W);
			const scalar dnum = dW.a(dim) * ((W.p1() + f1.p_inf) / (f1.gamma - 1.0) -
			                                 (W.p2() + f2.p_inf) / (f2.gamma - 1.0)) +
			                    W.a() * dW.p1(dim) / (f1.gamma - 1.0) +
			                    (1.0 - W.a()) * dW.p2(dim) / (f2.gamma - 1.0);
			const scalar dheat = dW.rho1(dim) * f1.cv() + dW.rho2(dim) * f2.cv();

			return (dnum - num / heat * dheat) / heat;
		}
	};
}    // namespace dacti::phy
