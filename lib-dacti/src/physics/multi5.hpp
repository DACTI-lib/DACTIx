#pragma once
// ---------------------------------------------------------------------------------
// Allaire's five-equation model for compressible two-phase flow
//
// Two immiscible fluids, each a stiffened gas, sharing one velocity and one
// pressure. The unknowns are the two PARTIAL densities:
// 		rho_1 * alpha		:	partial mass 1
// 		rho_2 * (1 - alpha)	:	partial mass 2
// 		rho   * u			:	mixture momentum
// 		rho   * E			:	mixture energy
// 		alpha				:	volume fraction
//
// The alpha equation is non-conservative, solved by conservative form + source
//
// 		d alpha / dt + div (alpha * u) = alpha * div(u)
// ---------------------------------------------------------------------------------
#include "capillary.hpp"
#include "fluid.hpp"
#include "variable.hpp"

namespace dacti::phy {

	// -----------------------------------------------------------------------------
	// Multi5 solution variables
	// 	U[0] 			: alpha * rho_1     (partial density, fluid 1)
	// 	U[1] 			: (1-alpha) * rho_2 (partial density, fluid 2)
	// 	U[2 ... ND+1]	: momentums/rho_u, rho_v, rho_w
	// 	U[ND+2]			: energy/rho_E
	// 	U[ND+3]			: alpha             (volume fraction of fluid 1)
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Multi5Solution : Variable<ND + 4> {
		using Variable<ND + 4>::Variable;
		Multi5Solution(const Variable<ND + 4> &v) :
		    Variable<ND + 4>(v) {}

		scalar &rho1() noexcept { return (*this)[0]; }
		scalar rho1() const noexcept { return (*this)[0]; }
		scalar &rho2() noexcept { return (*this)[1]; }
		scalar rho2() const noexcept { return (*this)[1]; }
		scalar &rho_u(int i) noexcept { return (*this)[2 + i]; }
		scalar rho_u(int i) const noexcept { return (*this)[2 + i]; }
		scalar &rho_E() noexcept { return (*this)[ND + 2]; }
		scalar rho_E() const noexcept { return (*this)[ND + 2]; }
		scalar &a() noexcept { return (*this)[ND + 3]; }
		scalar a() const noexcept { return (*this)[ND + 3]; }
		scalar rho() const noexcept { return (*this)[0] + (*this)[1]; }
	};

	// -----------------------------------------------------------------------------
	// Multi5 primitive variables
	// 	W[0] 			: alpha * rho_1
	// 	W[1] 			: (1-alpha) * rho_2
	// 	W[2 ... ND+1]	: velocities
	// 	W[ND+2]			: pressure
	// 	W[ND+3]			: alpha
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Multi5Primitive : Variable<ND + 4> {
		using Variable<ND + 4>::Variable;
		Multi5Primitive(const Variable<ND + 4> &v) :
		    Variable<ND + 4>(v) {}

		// ----- build from named values ---------------------------
		// a: volume fraction of phase 1; rho_1, rho_2: the PHASE densities, stored
		// as the partial densities a rho_1 and (1 - a) rho_2
		static Multi5Primitive make(scalar a, scalar rho_1, scalar rho_2,
		                            const vect<ND> &u, scalar p) noexcept {
			Multi5Primitive W{};
			W.rho1() = a * rho_1;
			W.rho2() = (1.0 - a) * rho_2;
			for (int i = 0; i < ND; i++) W.u(i) = u[i];
			W.p() = p;
			W.a() = a;
			return W;
		}

		scalar &rho1() noexcept { return (*this)[0]; }
		scalar rho1() const noexcept { return (*this)[0]; }
		scalar &rho2() noexcept { return (*this)[1]; }
		scalar rho2() const noexcept { return (*this)[1]; }
		scalar &u(int i) noexcept { return (*this)[2 + i]; }
		scalar u(int i) const noexcept { return (*this)[2 + i]; }
		scalar &p() noexcept { return (*this)[ND + 2]; }
		scalar p() const noexcept { return (*this)[ND + 2]; }
		scalar &a() noexcept { return (*this)[ND + 3]; }
		scalar a() const noexcept { return (*this)[ND + 3]; }
		scalar rho() const noexcept { return (*this)[0] + (*this)[1]; }

		vect<ND> u() const {
			vect<ND> res;
			for (int i = 0; i < ND; i++) res[i] = (*this)[2 + i];
			return res;
		}
	};

	// -----------------------------------------------------------------------------
	// Multi5 gradients of primitive variables
	// -----------------------------------------------------------------------------
	template<int ND>
	struct Multi5Gradient : Gradient<ND + 4, ND> {
		scalar &rho1(int dim) noexcept { return (*this)[dim][0]; }
		scalar rho1(int dim) const noexcept { return (*this)[dim][0]; }
		scalar &rho2(int dim) noexcept { return (*this)[dim][1]; }
		scalar rho2(int dim) const noexcept { return (*this)[dim][1]; }
		scalar &u(int dim, int i) noexcept { return (*this)[dim][2 + i]; }
		scalar u(int dim, int i) const noexcept { return (*this)[dim][2 + i]; }
		scalar &p(int dim) noexcept { return (*this)[dim][ND + 2]; }
		scalar p(int dim) const noexcept { return (*this)[dim][ND + 2]; }
		scalar &a(int dim) noexcept { return (*this)[dim][ND + 3]; }
		scalar a(int dim) const noexcept { return (*this)[dim][ND + 3]; }
		scalar rho(int dim) const noexcept { return (*this)[dim][0] + (*this)[dim][1]; }

		vect<ND> u(int dim) const {
			vect<ND> res;
			for (int i = 0; i < ND; i++) res[i] = (*this)[dim][2 + i];
			return res;
		}
	};

	// ----- Multi5 equation struct --------------------------------------------
	template<int _ND>
	struct Multi5 {
		static constexpr int ND = _ND;        // num of spatial dimensions
		static constexpr int NE = _ND + 4;    // num of equations

		static constexpr scalar TOL_PURE     = 1e-20;
		static constexpr scalar TOL_ROUNDOFF = 1e-12;

		using solu_t = Multi5Solution<ND>;
		using prim_t = Multi5Primitive<ND>;
		using grad_t = Multi5Gradient<ND>;
		using matr_t = std::array<solu_t, NE>;
		using vect_t = vect<ND>;

		Fluid f1, f2;

		bool viscous_on     = true;                // viscous and heat fluxes
		bool compression_on = true;                // artificial interface compression
		Capillary capillary = Capillary::force;    // surface tension formulation; the tensor form heats (example/droplet_osc)

		scalar surface_tension = 0.0;    // surface tension coefficient, [N/m]

		scalar compression_scale = 1.0;     // interface compression velocity scale
		scalar compression_width = 3.0;     // interface compression width in cells
		scalar compression_band  = 1e-4;    // minority fraction above which a cell is in the interface band

		// Jacobi passes over the alpha field, and over the curvature built from
		int alpha_smooth_iter = 3;
		int kappa_smooth_iter = 0;

		Multi5(const Fluid &f1, const Fluid &f2) :
		    f1(f1), f2(f2) {}

		// ----- Mixture rules: effective heat ratio -------------------------------
		// From pressure equilibrium between the phases:
		// 		1/(gamma - 1) = alpha/(gamma_1 - 1) + (1 - alpha)/(gamma_2 - 1)
		// -------------------------------------------------------------------------
		scalar inv_gamma_minus_1(scalar a) const noexcept {
			return a / (f1.gamma - 1.0) + (1.0 - a) / (f2.gamma - 1.0);
		}

		scalar gamma(scalar a) const noexcept {
			if (a < TOL_PURE) return f2.gamma;
			if (a > 1.0 - TOL_PURE) return f1.gamma;
			return 1.0 + 1.0 / inv_gamma_minus_1(a);
		}

		// ----- Mixture rules: effective stiffening pressure ----------------------
		// From energy additivity:
		// 		gamma*p_inf/(gamma - 1) = sum_k alpha_k gamma_k p_inf_k/(gamma_k - 1)
		// -------------------------------------------------------------------------
		scalar p_inf(scalar a) const noexcept {
			if (a < TOL_PURE) return f2.p_inf;
			if (a > 1.0 - TOL_PURE) return f1.p_inf;

			const scalar num = a * f1.gamma * f1.p_inf / (f1.gamma - 1.0) +
			                   (1.0 - a) * f2.gamma * f2.p_inf / (f2.gamma - 1.0);
			return num / (1.0 + inv_gamma_minus_1(a));
		}

		// ----- Mixture rules: transport properties -------------------------------
		scalar mu(const prim_t &W) const noexcept {
			if (!viscous_on) return 0.0;
			return f1.visc0 * W.a() + f2.visc0 * (1.0 - W.a());
		}

		scalar lambda(const prim_t &W) const noexcept {
			if (!viscous_on) return 0.0;
			return f1.cond0 * W.a() + f2.cond0 * (1.0 - W.a());
		}

		// ----- conservative (solution) to primitive variables --------------------
		prim_t to_primitive(const solu_t &U) const {
			const scalar rho = U.rho();

			prim_t W;
			W.rho1() = U.rho1();
			W.rho2() = U.rho2();
			W.a()    = U.a();

			scalar ke = 0.0;    // 0.5 * rho * |u|^2
			for (int i = 0; i < ND; i++) {
				W.u(i)  = U.rho_u(i) / rho;
				ke     += 0.5 * U.rho_u(i) * U.rho_u(i) / rho;
			}

			const scalar a = U.a();
			W.p()          = (gamma(a) - 1.0) * (U.rho_E() - ke) - gamma(a) * p_inf(a);
			return W;
		}

		// ----- primitive to conservative (solution) variables --------------------
		solu_t to_solution(const prim_t &W) const {
			const scalar a = W.a();

			solu_t U;
			U.rho1() = W.rho1();
			U.rho2() = W.rho2();
			U.a()    = a;

			scalar u2 = 0.0;
			for (int i = 0; i < ND; i++) {
				U.rho_u(i)  = W.rho() * W.u(i);
				u2         += W.u(i) * W.u(i);
			}
			U.rho_E() = (W.p() + gamma(a) * p_inf(a)) / (gamma(a) - 1.0) +
			            0.5 * W.rho() * u2;
			return U;
		}


		// ----- fluxes: convective ------------------------------------------------
		solu_t convective_flux(const prim_t &W, int dim) const {
			const scalar un  = W.u(dim);
			const scalar a   = W.a();
			const scalar rho = W.rho();

			solu_t F;
			F.rho1() = un * W.rho1();
			F.rho2() = un * W.rho2();
			F.a()    = un * a;

			scalar u2 = 0.0;
			for (int i = 0; i < ND; i++) {
				F.rho_u(i)  = rho * un * W.u(i) + (i == dim ? W.p() : 0.0);
				u2         += W.u(i) * W.u(i);
			}

			F.rho_E() = un * (gamma(a) / (gamma(a) - 1.0) * (W.p() + p_inf(a)) +
			                  0.5 * rho * u2);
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
		solu_t compression_flux(const prim_t &Wf, const grad_t &dWL,
		                        const grad_t &dWR, int dim, scalar h) const {
			solu_t F{};
			if (!compression_on || compression_scale <= 0.0) return F;

			const scalar a = Wf.a();
			if (a <= 0.0 || a >= 1.0) return F;

			const scalar n_dim = interface_normal(dWL, dWR, dim);
			if (n_dim == 0.0) return F;

			// control the interface width
			scalar taper = 1.0;
			if (compression_width > 0.0) {
				scalar g2 = 0.0;
				for (int i = 0; i < ND; ++i) {
					const scalar g  = 0.5 * (dWL.a(i) + dWR.a(i));
					g2             += g * g;
				}
				taper = 1.0 - std::sqrt(g2) * h * compression_width;
				if (taper <= 0.0) return F;
			}

			const scalar uc = taper * compression_scale * std::abs(Wf.u(dim)) * n_dim;
			const scalar dm = (1.0 - a) * Wf.rho1() - a * Wf.rho2();

			scalar u2 = 0.0;
			for (int i = 0; i < ND; ++i) {
				F.rho_u(i)  = uc * dm * Wf.u(i);
				u2         += Wf.u(i) * Wf.u(i);
			}

			F.rho1() = uc * (1.0 - a) * Wf.rho1();
			F.rho2() = uc * (-a) * Wf.rho2();
			F.a()    = uc * (1.0 - a) * a;

			const scalar de = Wf.p() * (1.0 / (f1.gamma - 1.0) - 1.0 / (f2.gamma - 1.0)) +
			                  f1.gamma * f1.p_inf / (f1.gamma - 1.0) -
			                  f2.gamma * f2.p_inf / (f2.gamma - 1.0);
			F.rho_E() = uc * dm * 0.5 * u2 + uc * (1.0 - a) * a * de;

			return F;
		}

		bool compression_active(const prim_t &W) const noexcept {
			if (!compression_on || compression_scale <= 0.0) return false;
			// not a bare (0, 1): diffusion leaves alpha ~ 1e-11 over the whole domain,
			// which put every cell in the band and all of ACTI on one clock
			return std::min(W.a(), 1.0 - W.a()) > compression_band;
		}

		// ----- Coefficient matrix for the non-conservative form of equations -----
		//	dW/dt + A * dW/dx = 0,
		// 	where A is the Jacobian of the fluxes with respect to W.
		// -------------------------------------------------------------------------
		matr_t coefficient_matrix(const prim_t &W, int dim) const {
			const scalar c   = sound_speed(W);
			const scalar rho = W.rho();
			const int in     = 2 + dim;    // normal velocity index

			matr_t A;
			for (int i = 0; i < NE; i++)
				for (int j = 0; j < NE; j++)
					A[i][j] = (i == j) ? W.u(dim) : 0.0;

			A[0][in]      = W.rho1();
			A[1][in]      = W.rho2();
			A[NE - 2][in] = rho * c * c;
			A[in][NE - 2] = 1.0 / rho;

			/// TODO: maybe need the capillary contribution

			return A;
		}

		// ----- the interface normal at a face, along one axis --------------------
		// Normals given by alpha gradients
		// 		n = grad(alpha)/|grad(alpha)|
		//
		// The two cells' gradients are averaged and then normalized
		// -------------------------------------------------------------------------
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
		scalar sound_speed(const prim_t &W) const noexcept {
			const scalar a = W.a();
			return std::sqrt(gamma(a) * (W.p() + p_inf(a)) / W.rho());
		}

		// ----- solver access: mixture temperature --------------------------------
		// rho*e = rho*cv*T + (contribution of the stiffening pressures), with
		// rho*cv summed over the phases by partial density.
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

			static HLLCSpeeds from(const Multi5 &eq, const prim_t &WL,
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
		prim_t star_state(const prim_t &W, scalar S, scalar Ss, int dim) const {
			const scalar un    = W.u(dim);
			const scalar ratio = (S - un) / (S - Ss);

			prim_t Wm;
			Wm.rho1() = W.rho1() * ratio;
			Wm.rho2() = W.rho2() * ratio;
			Wm.a()    = W.a();
			for (int i = 0; i < ND; i++)
				Wm.u(i) = (i == dim) ? Ss : W.u(i);
			Wm.p() = W.p() + W.rho() * (S - un) * (Ss - un);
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

		// ----- treating non-conservative terms -----------------------------------
		// 		d alpha / dt + div(alpha * u) = alpha * div(u)
		// div(u) is the face sum sum_f (un_f * A_f) / V (flux.hpp).
		// -------------------------------------------------------------------------
		solu_t transport_rhs(const prim_t &W, scalar div_u) const noexcept {
			solu_t S{};
			S.a() = W.a() * div_u;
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

		// ----- does e.o.s allow the reconstructed face state? --------------------
		bool admissible(const prim_t &W) const noexcept {
			const scalar eps = TOL_ROUNDOFF * W.rho();
			return W.rho1() >= -eps &&
			       W.rho2() >= -eps &&
			       W.rho() > 0.0 &&
			       W.a() >= -TOL_ROUNDOFF &&
			       W.a() <= 1.0 + TOL_ROUNDOFF &&
			       W.p() + p_inf(W.a()) > 0.0;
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

			const scalar floor = -p_inf(W.a()) * (1.0 - 1e-9) + MIN_VAL;
			if (!(W.p() > floor)) {
				W.p()   = floor;
				changed = true;
			}

			return changed;
		}

	private:
		scalar _energy_numerator(const prim_t &W) const noexcept {
			const scalar a = W.a();
			return W.p() * inv_gamma_minus_1(a) +
			       a * f1.p_inf / (f1.gamma - 1.0) +
			       (1.0 - a) * f2.p_inf / (f2.gamma - 1.0);
		}

		scalar _temperature_gradient(const prim_t &W, const grad_t &dW, int dim) const noexcept {
			const scalar heat = W.rho1() * f1.cv() + W.rho2() * f2.cv();
			if (heat <= 0.0) return 0.0;

			const scalar d_inv_gamma = 1.0 / (f1.gamma - 1.0) - 1.0 / (f2.gamma - 1.0);
			const scalar d_p_inf     = f1.p_inf / (f1.gamma - 1.0) - f2.p_inf / (f2.gamma - 1.0);

			const scalar num  = _energy_numerator(W);
			const scalar dnum = dW.p(dim) * inv_gamma_minus_1(W.a()) +
			                    dW.a(dim) * (W.p() * d_inv_gamma + d_p_inf);
			const scalar dheat = dW.rho1(dim) * f1.cv() + dW.rho2(dim) * f2.cv();

			return (dnum - num / heat * dheat) / heat;
		}
	};
}    // namespace dacti::phy
